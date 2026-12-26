require "./spec_helper"
require "./support/cells"

private def field(type : Arrow::DataType, nullable = true) : Arrow::Schema
  Arrow::Schema.new([Arrow::Field.new("a", type, nullable)])
end

private def offsets(values : Array(Int32)) : Arrow::AlignedBuffer
  Arrow::AlignedBuffer.from_bytes(Slice.new(values.to_unsafe.as(UInt8*), values.size * 4))
end

private def write(schema : Arrow::Schema, column : Arrow::ColumnArray, options = Arrow::Vortex::WriterOptions.new) : IO::Memory
  batch = Arrow::RecordBatch.new(field(column.data_type), [column] of Arrow::ColumnArray)
  io = IO::Memory.new
  Arrow::Vortex::Writer.write_batches(schema, [batch], io, options)
  io.rewind
ensure
  batch.try(&.release)
end

private def rows(io : IO::Memory) : {Arrow::Vortex::FileMetadata, Array(String)}
  meta = Arrow::Vortex::Reader.read_metadata(io)
  batch = Arrow::Vortex::Reader.read_range(io, meta, 0_i64, meta.num_rows, [0], Arrow::MemoryPool.default)
  {meta, Cells.render(batch.columns[0])}
ensure
  batch.try(&.release)
end

# Fails once `left` bytes were written, until `left` is raised.
private class FullDisk < IO
  property left : Int64

  def initialize(@left : Int64)
  end

  def read(slice : Bytes) : Int32
    0
  end

  def write(slice : Bytes) : Nil
    raise IO::Error.new("disk full") if slice.size > @left
    @left -= slice.size
  end
end

describe Arrow::Vortex::WriterOptions do
  it "refuses alignments that Vortex does not read" do
    Arrow::Vortex::WriterOptions.new(alignment_exponent: 16_u8).alignment_bytes.should eq 65_536
    expect_raises(ArgumentError, /alignment_exponent/) { Arrow::Vortex::WriterOptions.new(alignment_exponent: 17_u8) }
    expect_raises(ArgumentError, /alignment_exponent/) { Arrow::Vortex::WriterOptions.new(alignment_exponent: 255_u8) }
  end

  it "refuses chunks of no bytes" do
    expect_raises(ArgumentError, /chunk_bytes/) { Arrow::Vortex::WriterOptions.new(chunk_bytes: 0_i64) }
  end

  it "keeps batches whole without a positive chunk_rows" do
    {0, -1, Int32::MAX}.each do |chunk_rows|
      options = Arrow::Vortex::WriterOptions.new(chunk_rows: chunk_rows)
      meta, cells = rows(write(field(Arrow::DataType.int64), Arrow::Int64Array.from_values(Array.new(70_000, &.to_i64)), options))
      meta.num_chunks.should eq 1
      cells.size.should eq 70_000
    end
  end
end

describe Arrow::Vortex::Writer do
  it "does not complete a file after a batch failed" do
    column = Arrow::Int64Array.from_values(Array.new(3000) { |i| (i.to_u64 &* 0x9E3779B97F4A7C15_u64).to_i64! })
    schema = field(column.data_type)
    batch = Arrow::RecordBatch.new(schema, [column] of Arrow::ColumnArray)
    io = FullDisk.new(10_000_i64)
    writer = Arrow::Vortex::Writer.new(io, schema, Arrow::Vortex::WriterOptions.new(chunk_rows: 1000))
    expect_raises(IO::Error, "disk full") { writer.write_batch(batch) }
    io.left = Int64::MAX
    expect_raises(Arrow::Error, /incomplete/) { writer.write_batch(batch) }
    2.times { expect_raises(Arrow::Error, /incomplete/) { writer.finish } }
    batch.release
  end

  it "does not report a file as finished whose footer failed" do
    io = FullDisk.new(100_i64)
    writer = Arrow::Vortex::Writer.new(io, field(Arrow::DataType.int64))
    2.times { expect_raises(Exception) { writer.finish } }
  end

  it "accepts batches after one with other columns" do
    io = IO::Memory.new
    writer = Arrow::Vortex::Writer.new(io, field(Arrow::DataType.int64))
    good, bad = {Arrow::Int64Array.from_values([1_i64]), Arrow::Int32Array.from_values([2])}.map do |column|
      Arrow::RecordBatch.new(field(column.data_type), [column] of Arrow::ColumnArray)
    end
    expect_raises(Arrow::SchemaError) { writer.write_batch(bad) }
    writer.write_batch(good)
    writer.finish.should eq 1
    rows(io)[1].should eq ["1"]
    good.release
    bad.release
  end

  it "ends the chunks of a stream at chunk_bytes" do
    schema = field(Arrow::DataType.binary_view)
    batches = Array.new(30) do |i|
      Arrow::RecordBatch.new(schema, [Arrow::BinaryViewArray.from_values([Bytes.new(10_000, i.to_u8)])] of Arrow::ColumnArray)
    end
    io = IO::Memory.new
    stream = Arrow::ArrayBatchStream.from_retained(schema, batches)
    Arrow::Vortex::Writer.write_stream(stream, io, options: Arrow::Vortex::WriterOptions.new(chunk_bytes: 50_000_i64)).should eq 30
    batches.each(&.release)
    meta, cells = rows(io)
    meta.num_chunks.should eq 8
    cells.should eq Array.new(30) { |i| Bytes.new(10_000, i.to_u8).hexstring }
  end

  describe "with a batch that is not what the schema declares" do
    integers = -> { Arrow::Int64Array.from_values([5_i64, 1_i64 << 40, -3_i64]).as(Arrow::ColumnArray) }

    {
      Arrow::DataType.int32, Arrow::DataType.float64, Arrow::DataType.uint64, Arrow::DataType.utf8_view,
      Arrow::DataType.timestamp(Arrow::TimeUnit::Microsecond), Arrow::DataType.list(Arrow::DataType.int64),
    }.each do |declared|
      it "refuses an Int64 column declared as #{declared}" do
        expect_raises(Arrow::SchemaError, /Column "a" is/) { write(field(declared), integers.call) }
      end
    end

    it "refuses another unit, scale, or nested type" do
      seconds = Arrow::Int64Array.from_values([1_i64], data_type: Arrow::DataType.timestamp(Arrow::TimeUnit::Second))
      expect_raises(Arrow::SchemaError) { write(field(Arrow::DataType.timestamp(Arrow::TimeUnit::Millisecond)), seconds) }
      cents = Arrow::Decimal128Array.from_values([1_i128], 10_u8, 2_i8)
      expect_raises(Arrow::SchemaError) { write(field(Arrow::DataType.decimal(10_u8, 3_i8)), cents) }
      # Official readers refuse values with more digits than the type has.
      expect_raises(Arrow::SchemaError) { write(field(Arrow::DataType.decimal(5_u8, 2_i8)), cents) }
      nested = -> { Arrow::ListArray.new(offsets([0, 3]), integers.call, 1, nil).as(Arrow::ColumnArray) }
      expect_raises(Arrow::SchemaError) { write(field(Arrow::DataType.list(Arrow::DataType.float64)), nested.call) }
      rows(write(field(Arrow::DataType.list(Arrow::DataType.int64)), nested.call))[1].should eq ["[5,1099511627776,-3]"]
    end

    it "refuses another number of columns" do
      two = Arrow::Schema.new([Arrow::Field.new("a", Arrow::DataType.int64), Arrow::Field.new("b", Arrow::DataType.int64)])
      expect_raises(Arrow::SchemaError, /2 fields, got 1/) { write(two, integers.call) }
      batch = Arrow::RecordBatch.new(two, [integers.call, integers.call] of Arrow::ColumnArray)
      expect_raises(Arrow::SchemaError, /1 fields, got 2/) do
        Arrow::Vortex::Writer.write_batches(field(Arrow::DataType.int64), [batch], IO::Memory.new)
      end
      batch.release
    end

    it "takes the encoded forms of the declared type" do
      runs = Arrow::RunEndEncodedArray.new(Arrow::Int32Array.from_values([2, 5]), Arrow::Int64Array.from_values([7_i64, 8_i64]), 5)
      rows(write(field(Arrow::DataType.int64), runs))[1].should eq %w[7 7 8 8 8]
      wide = Arrow::Decimal128Array.from_values([123_i128, 45_i128], 10_u8, 2_i8)
      rows(write(field(Arrow::DataType.decimal(12_u8, 2_i8)), wide))[1].should eq %w[123 45]
    end
  end

  it "writes the selected rows of a dictionary to a plain column" do
    keys = Arrow::Int32Array.from_nullable([1, 0, nil, 1])
    column = Arrow::DictionaryArray.new(keys, Arrow::Utf8ViewArray.from_values(["a", "a value that is not inlined"]))
    batch = Arrow::RecordBatch.new(field(column.data_type), [column] of Arrow::ColumnArray)
    selected = batch.with_selection(Arrow::SelectionVector.from_indices([3_u32, 2_u32, 1_u32]))
    io = IO::Memory.new
    Arrow::Vortex::Writer.write_batches(field(Arrow::DataType.utf8_view), [selected], io)
    rows(io)[1].should eq ["a value that is not inlined".to_slice.hexstring, "null", "a".to_slice.hexstring]
    batch.release
  end

  describe "with rows that take much space" do
    it "splits chunks by bytes, down to single rows" do
      random = Random.new(3)
      values = Array.new(500) { |i| random.random_bytes(i == 250 ? 40_000 : 100 + i) }
      options = Arrow::Vortex::WriterOptions.new(write_zone_maps: false, chunk_bytes: 16_384_i64)
      meta, cells = rows(write(field(Arrow::DataType.binary_view), Arrow::BinaryViewArray.from_values(values), options))
      cells.should eq values.map(&.hexstring)
      meta.num_chunks.should be > 10
      meta.footer.segment_specs.count { |segment| segment.length > 20_000 }.should eq 1
    end

    it "counts the elements of lists" do
      starts = Array.new(65) { |i| i * 1000 }
      lists = Arrow::ListArray.new(offsets(starts), Arrow::Int64Array.from_values(Array.new(64_000) { |i| (i.to_u64 &* 0x9E3779B97F4A7C15_u64).to_i64! }), 64, nil)
      meta, cells = rows(write(field(Arrow::DataType.list(Arrow::DataType.int64)), lists, Arrow::Vortex::WriterOptions.new(chunk_bytes: 100_000_i64)))
      cells.size.should eq 64
      cells[63].should end_with "#{(63_999_u64 &* 0x9E3779B97F4A7C15_u64).to_i64!}]"
      meta.num_chunks.should eq 8
    end

    it "reads values of more than 256 MiB back" do
      value = Bytes.new((256 << 20) + 5, 7_u8)
      value[-1] = 9_u8
      io = write(field(Arrow::DataType.binary_view), Arrow::BinaryViewArray.from_values([value]))
      meta = Arrow::Vortex::Reader.read_metadata(io)
      batch = Arrow::Vortex::Reader.read_range(io, meta, 0_i64, 1_i64, [0], Arrow::MemoryPool.default)
      batch.columns[0].as(Arrow::BinaryViewArray).raw_bytes(0).should eq value
      batch.release
    end
  end
end

describe "Arrow::Vortex::Format#write_stream" do
  it "closes the stream when it refuses the schema" do
    with_checked_pool do |pool|
      column = Arrow::IntervalArray.from_day_time([Arrow::IntervalDayTime.new(1, 2)], pool: pool)
      schema = Arrow::Schema.new([Arrow::Field.new("a", column.data_type, nullable: true)])
      batch = Arrow::RecordBatch.new(schema, [column] of Arrow::ColumnArray)
      stream = Arrow::ArrayBatchStream.from_retained(schema, [batch])
      batch.release
      expect_raises(Arrow::Error) { Arrow::Vortex::Format.new.write_stream(IO::Memory.new, stream) }
    end
  end
end

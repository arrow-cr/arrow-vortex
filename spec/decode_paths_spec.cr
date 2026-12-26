require "./spec_helper"
require "./support/cells"

private alias V = Arrow::Vortex

private ROWS = 5000

# Columns that lead the writer to its different encodings, each with a share of nulls.
private def columns(nulls : Int32, pool : Arrow::MemoryPool) : Hash(String, Arrow::ColumnArray)
  random = Random.new(nulls)
  null = -> { nulls > 0 && random.rand(100) < nulls }
  result = {} of String => Arrow::ColumnArray
  int64 = ->(block : Proc(Int32, Int64)) { Arrow::Int64Array.from_nullable(Array.new(ROWS) { |i| null.call ? nil : block.call(i) }, pool: pool) }
  text = ->(block : Proc(Int32, String)) { Arrow::Utf8ViewArray.from_nullable(Array.new(ROWS) { |i| null.call ? nil : block.call(i) }, pool: pool) }

  result["small"] = int64.call(->(i : Int32) { (i % 100).to_i64 })
  result["patched"] = int64.call(->(i : Int32) { i % 97 == 0 ? 1_i64 << 45 : (i * 7 % 60).to_i64 })
  result["sparse"] = int64.call(->(i : Int32) { i % 211 == 0 ? i.to_i64 * 1_000_003 : 0_i64 })
  result["runs"] = int64.call(->(i : Int32) { (i // 300).to_i64 * 1_000_000_007 })
  result["codes"] = int64.call(->(i : Int32) { (i * 31 % 9).to_i64 * 1_000_000_007_i64 })
  result["constant"] = int64.call(->(_i : Int32) { 42_i64 })
  result["dictionary"] = text.call(->(i : Int32) { "one of a few values: #{i * 31 % 9}" })
  result["urls"] = text.call(->(i : Int32) { "https://example.com/items/#{i * 7919 % 100_000}?page=#{i % 10}" })
  result["constant_text"] = text.call(->(_i : Int32) { "the same text in every row" })
  result["sparse_text"] = text.call(->(i : Int32) { i % 211 == 0 ? "a value of its own, #{i}" : "" })
  result["decimals"] = Arrow::Float64Array.from_nullable(Array.new(ROWS) { |i| null.call ? nil : (i * 37 % 10_000) / 100.0 }, pool: pool)
  result["floats"] = Arrow::Float32Array.from_nullable(Array.new(ROWS) { |i| null.call ? nil : [1.5_f32, -0.25_f32, 1e9_f32][i % 3] }, pool: pool)
  result["shorts"] = Arrow::Int16Array.from_nullable(Array.new(ROWS) { |i| null.call ? nil : [1000_i16, -7_i16, 31_000_i16][i % 3] }, pool: pool)
  times = Array.new(ROWS) { |i| null.call ? nil : 1_700_000_000_000_000_i64 + i.to_i64 * 61_000_123 }
  type = Arrow::DataType.timestamp(Arrow::TimeUnit::Microsecond, "UTC")
  result["times"] = Arrow::Int64Array.from_nullable(times, pool: pool, data_type: type)
  result
end

# A file whose reads fail while `fail` is set.
private class FlakyIO < IO
  property? fail = false

  def initialize(@io : IO::Memory)
  end

  def read(slice : Bytes) : Int32
    raise IO::Error.new("connection lost") if fail?
    @io.read(slice)
  end

  def write(slice : Bytes) : Nil
    raise IO::Error.new("read only")
  end

  def seek(offset, whence : IO::Seek = IO::Seek::Set)
    @io.seek(offset, whence)
  end

  def pos
    @io.pos
  end
end

# A file with one column of the numbers below `count`, in chunks of 1000 rows.
private def numbers(count : Int32, pool : Arrow::MemoryPool) : IO::Memory
  column = Arrow::Int64Array.from_values((0_i64...count.to_i64).to_a, pool: pool)
  schema = Arrow::Schema.new([Arrow::Field.new("n", column.data_type)])
  batch = Arrow::RecordBatch.new(schema, [column.as(Arrow::ColumnArray)])
  io = IO::Memory.new
  V::Writer.write_batches(schema, [batch], io, V::WriterOptions.new(chunk_rows: 1000), pool)
  batch.release
  io
end

describe "Arrow::Vortex decoding paths" do
  {V::CompressionStrategy::Auto, V::CompressionStrategy::Compact}.each do |strategy|
    {0, 20, 100}.each do |nulls|
      it "returns the same rows from reads, slices and lookups (#{strategy}, #{nulls}% nulls)" do
        with_checked_pool do |pool|
          arrays = columns(nulls, pool)
          fields = arrays.map { |name, array| Arrow::Field.new(name, array.data_type, nullable: true) }
          batch = Arrow::RecordBatch.new(Arrow::Schema.new(fields), arrays.values)
          expected = arrays.values.map { |array| Cells.render(array) }
          io = IO::Memory.new
          V::Writer.write_batches(batch.schema, [batch], io, V::WriterOptions.new(chunk_rows: 2000, strategy: strategy, onpair: strategy.compact?), pool)
          batch.release
          meta = V::Reader.read_metadata(io)

          check = ->(back : Arrow::RecordBatch, rows : Array(Int32)) do
            begin
              back.column_count.times { |c| Cells.render(back[c]).should eq(rows.map { |row| expected[c][row] }) }
            ensure
              back.release
            end
          end
          check.call(V::Reader.read_slice(io, meta, 0_i64, ROWS.to_i64, pool), (0...ROWS).to_a)
          check.call(V::Reader.read_slice(io, meta, 1990_i64, 2100_i64, pool), (1990...4090).to_a)
          check.call(V::Reader.read_slice(io, meta, 4999_i64, 1_i64, pool), [4999])
          sorted = (0...ROWS).step(37).to_a
          shuffled = sorted.shuffle(Random.new(1)) + [0, 0, 4999, 2000, 1999, 97, 194, 211]
          {[3], sorted, shuffled}.each do |rows|
            check.call(V::Reader.take_rows(io, meta, rows.map(&.to_i64), pool), rows)
          end
        end
      end
    end
  end

  it "writes maps the way the official library reads them" do
    with_checked_pool do |pool|
      keys = Arrow::Utf8ViewArray.from_values(["a", "b", "c", "d"], pool: pool)
      values = Arrow::Int64Array.from_nullable([1_i64, nil, 3_i64, 4_i64], pool: pool)
      offsets = Arrow::AlignedBuffer.allocate(5 * 4_i64, pool: pool)
      [0, 2, 2, 3, 4].each_with_index { |offset, i| offsets.as_ptr(Int32)[i] = offset }
      type = Arrow::DataType.map(Arrow::DataType.utf8_view, Arrow::DataType.int64)
      entries = Arrow::StructArray.new(["key", "value"], [keys, values] of Arrow::ColumnArray, 4)
      map = Arrow::MapArray.new(offsets, entries, 4, data_type: type)
      expected = Cells.render(map)
      batch = Arrow::RecordBatch.new(Arrow::Schema.new([Arrow::Field.new("m", type)]), [map] of Arrow::ColumnArray)
      io = IO::Memory.new
      V::Writer.write_batches(batch.schema, [batch], io, V::WriterOptions.new, pool)
      batch.release
      meta = V::Reader.read_metadata(io)
      meta.schema[0].data_type.kind.map?.should be_true
      meta.footer.array_specs.should contain(V::ENC_LISTVIEW)
      back = V::Reader.read_slice(io, meta, 0_i64, 4_i64, pool)
      Cells.render(back[0]).should eq(expected)
      back.release
      taken = V::Reader.take_rows(io, meta, [3_i64, 0_i64], pool)
      Cells.render(taken[0]).should eq([expected[3], expected[0]])
      taken.release
    end
  end
end

describe "Arrow::Vortex OnPair strings" do
  it "writes vortex.onpair only when asked to and where it is smaller" do
    with_checked_pool do |pool|
      random = Random.new(9)
      words = Array.new(300) { String.build { |s| (3 + random.rand(9)).times { s << ('a' + random.rand(26)) } } }
      texts = Array.new(20_000) { |i| i % 13 == 0 ? nil : Array.new(6) { words.sample(random) }.join(' ') }
      column = Arrow::Utf8ViewArray.from_nullable(texts, pool: pool)
      batch = Arrow::RecordBatch.new(Arrow::Schema.new([Arrow::Field.new("s", Arrow::DataType.utf8_view)]), [column] of Arrow::ColumnArray)
      sizes = {false, true}.map do |onpair|
        io = IO::Memory.new
        V::Writer.write_batches(batch.schema, [batch], io, V::WriterOptions.new(onpair: onpair), pool)
        meta = V::Reader.read_metadata(io)
        meta.footer.array_specs.includes?(V::ENC_ONPAIR).should eq(onpair)
        back = V::Reader.read_slice(io, meta, 0_i64, 20_000_i64, pool)
        back[0].as(Arrow::Utf8ViewArray).length.times { |i| back[0].as(Arrow::Utf8ViewArray)[i]?.should eq(texts[i]) }
        back.release
        io.size
      end
      sizes[1].should be < sizes[0]
      batch.release
    end
  end
end

describe "Arrow::Vortex row access" do
  it "reads to the end of the file for any larger number of rows" do
    with_checked_pool do |pool|
      io = numbers(5000, pool)
      meta = V::Reader.read_metadata(io)
      rest = V::Reader.read_slice(io, meta, 4990_i64, Int64::MAX, pool)
      rest[0].as(Arrow::Int64Array).to_a.should eq((4990_i64...5000_i64).to_a)
      rest.release
    end
  end

  it "rejects rows of a column that lie outside the file" do
    with_checked_pool do |pool|
      io = numbers(5000, pool)
      meta = V::Reader.read_metadata(io)
      rows = [10_u32, 1500_u32, 6000_u32]
      selection = Arrow::SelectionVector.from_indices(rows, pool: pool)
      expect_raises(Arrow::IndexOutOfBoundsError) { V::Reader.read_range_column_rows(io, meta, 0_i64, 5000_i64, 0, rows, selection, pool) }
      selection.release
    end
  end

  it "returns every row from a stream read again after a failure" do
    with_checked_pool do |pool|
      io = FlakyIO.new(numbers(5000, pool))
      format = V::Format.new
      stream = format.open_stream(io, Arrow::File::ReadOptions.new(pool: pool))
      found = [] of Int64
      failures = 0
      loop do
        io.fail = failures == found.size // 1000 && failures < 5
        begin
          break unless batch = stream.next_batch
          found.concat(batch[0].as(Arrow::Int64Array).to_a.compact)
          batch.release
        rescue ::IO::Error
          failures += 1
        end
      end
      stream.close
      failures.should eq(5)
      found.should eq((0_i64...5000_i64).to_a)
    end
  end
end

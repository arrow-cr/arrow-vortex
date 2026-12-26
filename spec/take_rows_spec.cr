require "./spec_helper"
require "./support/cells"

# Counts the bytes that are read from a file in memory.
private class CountingIO < IO
  getter bytes = 0_i64

  def initialize(@io : IO::Memory)
  end

  def read(slice : Bytes) : Int32
    count = @io.read(slice)
    @bytes += count
    count
  end

  def write(slice : Bytes) : Nil
    @io.write(slice)
  end

  def seek(offset, whence : IO::Seek = IO::Seek::Set)
    @io.seek(offset, whence)
  end

  def pos : Int64
    @io.pos.to_i64
  end
end

describe "Arrow::Vortex::Reader.take_rows" do
  it "reads each segment once for rows in any order" do
    rows = 5_000
    with_checked_pool do |pool|
      numbers = Arrow::Int64Array.from_nullable(Array.new(rows) { |i| i % 7 == 3 ? nil : i.to_i64 }, pool: pool)
      texts = Arrow::Utf8ViewArray.from_values(Array.new(rows) { |i| "text number #{i}" }, pool: pool)
      schema = Arrow::Schema.new([Arrow::Field.new("n", Arrow::DataType.int64), Arrow::Field.new("t", Arrow::DataType.utf8_view)])
      batch = Arrow::RecordBatch.new(schema, [numbers, texts] of Arrow::ColumnArray)
      file = IO::Memory.new
      Arrow::Vortex::Writer.write_batches(schema, [batch], file, Arrow::Vortex::WriterOptions.new(chunk_rows: 100), pool)
      batch.release

      metadata = Arrow::Vortex::Reader.read_metadata(file)
      wanted = Array.new(400) { |i| (i * 7919 % 1000).to_i64 * 5 } + [4_999_i64, 0_i64, 0_i64, 4_999_i64]
      io = CountingIO.new(file)
      taken = Arrow::Vortex::Reader.take_rows(io, metadata, wanted, pool)
      Cells.render(taken.columns[0]).should eq wanted.map { |row| row % 7 == 3 ? "null" : row.to_s }
      Cells.render(taken.columns[1]).should eq wanted.map { |row| "text number #{row}".to_slice.hexstring }
      taken.release
      io.bytes.should be <= file.size
    end
  end

  it "names a row that does not exist" do
    column = Arrow::Int64Array.from_values([1_i64, 2_i64])
    batch = Arrow::RecordBatch.new(Arrow::Schema.new([Arrow::Field.new("n", Arrow::DataType.int64)]), [column] of Arrow::ColumnArray)
    file = IO::Memory.new
    Arrow::Vortex::Writer.write_batches(batch.schema, [batch], file)
    metadata = Arrow::Vortex::Reader.read_metadata(file)
    [[1_i64, 7_i64, 0_i64], [1_i64, -1_i64]].each do |rows|
      expect_raises(Arrow::IndexOutOfBoundsError, /Row index (7|-1) out of bounds/) do
        Arrow::Vortex::Reader.take_rows(file, metadata, rows, Arrow::MemoryPool.default)
      end
    end
    batch.release
  end
end

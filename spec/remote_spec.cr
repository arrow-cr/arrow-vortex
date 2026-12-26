require "./spec_helper"
require "./support/cells"
require "http/server"

private alias V = Arrow::Vortex

# An object store that counts requests, and makes each of them take a while.
private class CountingStore
  include ::ObjectStore

  getter ranges = [] of {Int64, Int64}
  getter peak = 0
  @active = 0

  def initialize(@data : Bytes, @delay : Time::Span = 1.millisecond)
  end

  def reset : Nil
    @ranges.clear
    @peak = 0
  end

  def get_range(path : String, offset : Int64, length : Int64) : Bytes
    @ranges << {offset, length}
    @active += 1
    @peak = Math.max(@peak, @active)
    sleep @delay
    @active -= 1
    @data[offset, length]
  end

  def head_size(path : String) : Int64
    @data.size.to_i64
  end

  def open_read_io(path : String) : IO
    ObjectStore::RangeReadIO.new(self, path, chunk_size: 4096)
  end

  def get(path : String) : Bytes
    raise "The whole object must not be read"
  end

  def put(path : String, data : Bytes) : Nil
    raise "read only"
  end

  def list(prefix : String = "") : Array(String)
    [] of String
  end

  def exists?(path : String) : Bool
    true
  end

  def delete(path : String) : Nil
    raise "read only"
  end
end

private ROWS = 40_000

# A file of three columns in 31 chunks, of which `noise` makes up the most, and its cells as text.
private class Sample
  class_getter instance : Sample { new }

  getter bytes : Bytes
  getter cells : Hash(String, Array(String))

  def initialize
    pool = Arrow::MemoryPool.new
    random = Random.new(1)
    schema = Arrow::Schema.new([
      Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
      Arrow::Field.new("noise", Arrow::DataType.float64, nullable: false),
      Arrow::Field.new("name", Arrow::DataType.utf8_view, nullable: true),
    ])
    names = Array.new(ROWS) { |i| i % 7 == 0 ? nil : "name #{random.rand(100_000)} of #{i}" }
    batch = Arrow::RecordBatch.new(schema, [
      Arrow::Int64Array.from_values(Array.new(ROWS) { random.rand(1_i64 << 40) }, pool: pool),
      Arrow::Float64Array.from_values(Array.new(ROWS) { random.next_float * 1e9 }, pool: pool),
      Arrow::Utf8ViewArray.from_nullable(names, pool: pool),
    ] of Arrow::ColumnArray)
    io = IO::Memory.new
    V::Writer.write_batches(schema, [batch], io, V::WriterOptions.new(chunk_rows: 1300), pool)
    @bytes = io.to_slice
    @cells = schema.column_names.zip(batch.columns.map { |column| Cells.render(column) }).to_h
    batch.release
  end
end

private def with_file(& : CountingStore, V::FileMetadata ->) : Nil
  store = CountingStore.new(Sample.instance.bytes)
  yield store, V::Reader.read_metadata(store, "f")
end

private def expect_rows(actual : Arrow::RecordBatch, rows : Enumerable) : Nil
  actual.column_count.times do |c|
    cells = Sample.instance.cells[actual.schema[c].name]
    different = rows.each_with_index.reject { |row, i| Cells.render(actual[c], i) == cells[row] }
    different.to_a.should be_empty
  end
end

describe "Arrow::Vortex reads from object stores" do
  it "reads the metadata of a file in one request" do
    with_checked_pool do |pool|
      with_file do |store, meta|
        meta.num_rows.should eq(ROWS)
        store.ranges.size.should eq(1)
      end
    end
  end

  it "reads all columns in a few requests at the same time" do
    with_checked_pool do |pool|
      with_file do |store, meta|
        store.reset
        store.open_read("f") do |io|
          back = V::Reader.read_range(io, meta, 0_i64, meta.num_rows, [0, 1, 2], pool)
          expect_rows(back, 0...ROWS)
          back.release
        end
        store.ranges.size.should be <= 3
        store.ranges.max_of(&.[1]).should be <= V::RangeBlocks::MAX_REQUEST
      end
    end
  end

  it "streams ahead of the consumer" do
    with_checked_pool do |pool|
      with_file do |store, meta|
        store.reset
        store.open_read("f") do |io|
          stream = V::Format.new.open_stream(io, Arrow::File::ReadOptions.new(pool: pool))
          row = 0
          while part = stream.next_batch
            expect_rows(part, row...row + part.row_count)
            row += part.row_count
            part.release
          end
          stream.close
          row.should eq(ROWS)
        end
        # One request per chunk and column would make 93.
        store.ranges.size.should be <= 6
      end
    end
  end

  it "looks up scattered rows without a request for each of them" do
    with_checked_pool do |pool|
      with_file do |store, meta|
        store.reset
        rows = Array.new(60) { |i| (i * 659).to_i64 }
        store.open_read("f") do |io|
          back = V::Reader.take_rows(io, meta, rows, pool)
          expect_rows(back, rows)
          back.release
        end
        store.ranges.size.should be <= 4
      end
    end
  end

  it "does not read far beyond the only column that is asked for" do
    with_checked_pool do |pool|
      with_file do |store, meta|
        store.reset
        store.open_read("f") do |io|
          back = V::Reader.read_range(io, meta, 0_i64, 1300_i64, [0], pool)
          expect_rows(back, 0...1300)
          back.release
        end
        store.ranges.sum(&.[1]).should be < store.head_size("f") // 2
      end
    end
  end
end

describe Arrow::Vortex::RangeBlocks do
  it "merges ranges that are near each other and drops those outside of the object" do
    gap = V::RangeBlocks::MAX_GAP
    most = V::RangeBlocks::MAX_REQUEST
    size = 1_i64 << 40
    merge = ->(ranges : Array({Int64, Int64})) { V::RangeBlocks.coalesce(ranges, size) }
    merge.call([{100_i64, 10_i64}, {0_i64, 10_i64}, {5_i64, 10_i64}]).should eq([{0_i64, 110_i64}])
    merge.call([{0_i64, 10_i64}, {gap + 10, 5_i64}]).should eq([{0_i64, gap + 15}])
    merge.call([{0_i64, 10_i64}, {gap + 11, 5_i64}]).size.should eq(2)
    merge.call([{0_i64, most}, {most, 1_i64}]).should eq([{0_i64, most}, {most, 1_i64}])
    merge.call([{0_i64, most * 2}]).should eq([{0_i64, most * 2}])
    merge.call([{-1_i64, 5_i64}, {size - 1, 2_i64}, {Int64::MAX, 1_i64}, {3_i64, 0_i64}]).should be_empty
    held = merge.call(Array.new(100) { |i| {i.to_i64 * most * 2, most} }).sum(&.[1])
    held.should be <= V::RangeBlocks::MAX_BYTES
  end

  it "bounds the bytes read in vain by the bytes needed" do
    waste = ->(ranges : Array({Int64, Int64})) do
      merged = V::RangeBlocks.coalesce(ranges, 1_i64 << 40)
      needed = ranges.sum(&.[1])
      (merged.sum(&.[1]) - needed).should be <= Math.max(V::RangeBlocks::MAX_WASTE, needed // 4)
      merged.size
    end
    # Small ranges all over an object, a few of them next to each other.
    ranges = Array.new(200) { |i| {i.to_i64 * 200_000 + i % 10 * 1000, 10_000_i64} }
    waste.call(ranges).should be > 100
    waste.call(Array.new(200) { |i| {i.to_i64 * 11_000, 10_000_i64} }).should eq(1)

    # The narrow gaps are closed first.
    near = [{0_i64, 1000_i64}, {2000_i64, 1000_i64}]
    far = Array.new(6) { |i| {(i + 1).to_i64 * 250_000 + 2000, 1000_i64} }
    V::RangeBlocks.coalesce(near + far, 1_i64 << 40).first.should eq({0_i64, 3000_i64})
  end

  it "asks an HTTP server for the size of a file only once" do
    methods = [] of String
    bytes = Sample.instance.bytes
    server = HTTP::Server.new do |context|
      methods << context.request.method
      context.response.headers["Accept-Ranges"] = "bytes"
      if range = context.request.headers["Range"]?
        first, last = range.lchop("bytes=").split('-').map(&.to_i)
        last = Math.min(last, bytes.size - 1)
        context.response.status_code = 206
        context.response.headers["Content-Range"] = "bytes #{first}-#{last}/#{bytes.size}"
        context.response.write(bytes[first..last])
      else
        context.response.content_length = bytes.size
        context.response.write(bytes) unless context.request.method == "HEAD"
      end
    end
    address = server.bind_tcp("127.0.0.1", 0)
    spawn { server.listen }
    begin
      store = ObjectStore::HttpObjectStore.new("http://#{address}", max_retries: 0)
      metadata = V::Reader.read_metadata(store, "f")
      methods.count("HEAD").should eq(1)
      zones = V::Reader.load_cached_zone_maps(store, "f", metadata, [0, 1, 2], Arrow::MemoryPool.new)
      zones.keys.sort!.should eq([0, 1, 2])
      methods.count("HEAD").should eq(1)
      methods.count("GET").should be > 1
    ensure
      server.close
    end
  end
end

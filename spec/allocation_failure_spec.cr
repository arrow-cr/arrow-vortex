require "./spec_helper"

# Runs `action` with every limit from nothing to what it needs, and checks that it always
# gives its memory back.
private def starve(name : String, & : Arrow::MemoryPool ->) : Nil
  probe = Arrow::MemoryPool.new
  yield probe
  probe.live_allocations.should eq(0)
  peak = probe.peak_bytes
  11.times do |step|
    pool = Arrow::MemoryPool.new(limit_bytes: peak * step // 10)
    begin
      yield pool
    rescue Arrow::MemoryLimitError
    end
    {name, step, pool.live_allocations}.should eq({name, step, 0})
  end
end

private def starve_all(batch : Arrow::RecordBatch, options : Arrow::Vortex::WriterOptions) : Nil
  rows = batch.row_count.to_i64
  columns = (0...batch.column_count).to_a
  file = IO::Memory.new
  Arrow::Vortex::Writer.write_batches(batch.schema, [batch], file, options, Arrow::MemoryPool.new)
  metadata = Arrow::Vortex::Reader.read_metadata(file)
  starve("write") { |pool| Arrow::Vortex::Writer.write_batches(batch.schema, [batch], IO::Memory.new, options, pool) }
  starve("read") { |pool| Arrow::Vortex::Reader.read_range(file, metadata, 0_i64, rows, columns, pool).release }
  starve("slice") { |pool| Arrow::Vortex::Reader.read_range(file, metadata, rows // 3, rows * 2 // 3, columns, pool).release }
  starve("take") { |pool| Arrow::Vortex::Reader.take_rows(file, metadata, [3_i64, rows // 2, rows // 2 + 1, rows - 1], pool).release }
  starve("zones") { |pool| Arrow::Vortex::Reader.load_zone_maps(file, metadata, columns, pool).each_value(&.release) }
  starve("basic types") { |pool| Arrow::Vortex::BasicTypes.convert(batch, pool).release }
end

# Every read and write must give back all of its memory when the pool runs out half-way.
describe "Arrow::Vortex under a memory limit" do
  rows = 700
  names = Array.new(rows) { |i| i % 5 == 0 ? nil : "https://example.com/items/#{i * 7919 % 1000}?page=#{i % 3}" }
  colors = Array.new(rows) { |i| i % 11 == 0 ? nil : "a colour that is not inlined #{i % 4}" }
  columns = {
    "integers" => ->(pool : Arrow::MemoryPool) { Arrow::Int64Array.from_nullable(Array.new(rows) { |i| i % 7 == 0 ? nil : i.to_i64 * i }, pool: pool).as(Arrow::ColumnArray) },
    "runs"     => ->(pool : Arrow::MemoryPool) { Arrow::Int32Array.from_nullable(Array.new(rows) { |i| i % 90 == 0 ? nil : i // 40 }, pool: pool).as(Arrow::ColumnArray) },
    "bools"    => ->(pool : Arrow::MemoryPool) { Arrow::BooleanArray.from_values(Array.new(rows) { |i| (i // 50).even? }, pool: pool).as(Arrow::ColumnArray) },
    "decimals" => ->(pool : Arrow::MemoryPool) { Arrow::Float64Array.from_nullable(Array.new(rows) { |i| i % 9 == 0 ? nil : (i * 37 % 1000) / 100.0 }, pool: pool).as(Arrow::ColumnArray) },
    "waves"    => ->(pool : Arrow::MemoryPool) { Arrow::Float64Array.from_nullable(Array.new(rows) { |i| i % 9 == 0 ? nil : Math.sin(i / 30.0) }, pool: pool).as(Arrow::ColumnArray) },
    "urls"     => ->(pool : Arrow::MemoryPool) { Arrow::Utf8ViewArray.from_nullable(names, pool: pool).as(Arrow::ColumnArray) },
    "colors"   => ->(pool : Arrow::MemoryPool) { Arrow::Utf8ViewArray.from_nullable(colors, pool: pool).as(Arrow::ColumnArray) },
    "lists"    => ->(pool : Arrow::MemoryPool) {
      offsets = Arrow::AlignedBuffer.from_bytes(Slice(Int32).new(rows + 1) { |i| i * 2 }.to_unsafe_bytes, pool)
      values = Arrow::Int32Array.from_values(Array.new(rows * 2) { |i| i * 31 % 97 }, pool: pool)
      Arrow::ListArray.new(offsets, values, rows, nil, 0, Arrow::DataType.list(Arrow::DataType.int32)).as(Arrow::ColumnArray)
    },
  }

  columns.each do |name, build|
    {Arrow::Vortex::CompressionStrategy::Auto, Arrow::Vortex::CompressionStrategy::Compact}.each do |strategy|
      it "leaks nothing for #{name} written with #{strategy}" do
        source = Arrow::MemoryPool.new
        column = build.call(source)
        batch = Arrow::RecordBatch.new(Arrow::Schema.new([Arrow::Field.new("c", column.data_type)]), [column])
        options = Arrow::Vortex::WriterOptions.new(chunk_rows: 300, strategy: strategy, onpair: true)
        starve_all(batch, options)
        batch.release
        source.live_allocations.should eq(0)
      end
    end
  end

  {
    "a dictionary"    => ->(i : Int32) { (i % 300).to_s },
    "compressed text" => ->(i : Int32) { "https://example.com/items/#{i * 7919}" },
  }.each do |name, text|
    it "leaks nothing at any limit for #{name} of many rows with nulls" do
      source = Arrow::MemoryPool.new
      column = Arrow::Utf8ViewArray.from_nullable(Array.new(20_000) { |i| i % 11 == 0 ? nil : text.call(i) }, pool: source)
      batch = Arrow::RecordBatch.new(Arrow::Schema.new([Arrow::Field.new("c", Arrow::DataType.utf8_view)]), [column] of Arrow::ColumnArray)
      probe = Arrow::MemoryPool.new
      Arrow::Vortex::Writer.write_batches(batch.schema, [batch], IO::Memory.new, pool: probe)
      100.times do |step|
        pool = Arrow::MemoryPool.new(limit_bytes: probe.peak_bytes * step // 100)
        begin
          Arrow::Vortex::Writer.write_batches(batch.schema, [batch], IO::Memory.new, pool: pool)
        rescue Arrow::MemoryLimitError
        end
        pool.live_allocations.should eq(0)
      end
      batch.release
      source.live_allocations.should eq(0)
    end
  end

  it "leaks nothing for the types of an official file" do
    source = Arrow::MemoryPool.new
    batch = File.open("#{__DIR__}/fixtures/types/arrow-0.99.vortex") do |io|
      metadata = Arrow::Vortex::Reader.read_metadata(io)
      Arrow::Vortex::Reader.read_range(io, metadata, 0_i64, metadata.num_rows, (0...metadata.schema.size).to_a, source)
    end
    starve_all(batch, Arrow::Vortex::WriterOptions.new(chunk_rows: 100, strategy: Arrow::Vortex::CompressionStrategy::Compact))
    batch.release
    source.live_allocations.should eq(0)
  end
end

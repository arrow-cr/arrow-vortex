require "digest/crc32"
require "./spec_helper"
require "./support/cells"

private alias V = Arrow::Vortex
private alias P = V::PcoCodec

private record PcoChunk, ptype : V::PType, major : UInt8, count : Int32, meta : Bytes, page : Bytes, checksum : UInt32 do
  def decode(meta = self.meta, page = self.page, count = self.count) : Bytes
    header = major < 4 ? Bytes[major] : Bytes[major, 1]
    P.decompress(ptype, header, [meta], [1_u32], [page], [count.to_u32], count)
  end
end

# One chunk per number type, mode and delta encoding, compressed by the Rust crate `pco` 1.1.0.
private def rust_chunks : Array(PcoChunk)
  chunks = [] of PcoChunk
  little = IO::ByteFormat::LittleEndian
  File.open("#{__DIR__}/fixtures/pco-1.1.0.bin") do |io|
    while tag = io.read_byte
      major = io.read_byte.not_nil!
      count = io.read_bytes(UInt16, little).to_i32
      meta = Bytes.new(io.read_bytes(UInt16, little)).tap { |bytes| io.read_fully(bytes) }
      page = Bytes.new(io.read_bytes(UInt16, little)).tap { |bytes| io.read_fully(bytes) }
      chunks << PcoChunk.new(V::PType.from_value(tag), major, count, meta, page, io.read_bytes(UInt32, little))
    end
  end
  chunks
end

private def bytes_of(values : Array(T)) : Bytes forall T
  Bytes.new(values.to_unsafe.as(UInt8*), values.size * sizeof(T)).dup
end

# Compresses `values`, checks that they come back bit for bit, and returns the compressed size.
private def roundtrip(ptype : V::PType, values : Array(T)) : Int32 forall T
  chunks = P.compress(ptype, values.to_unsafe.as(UInt8*), values.size)
  back = P.decompress(ptype, P::HEADER, chunks.map(&.meta), chunks.map(&.pages.size.to_u32),
    chunks.flat_map(&.pages.map(&.[1])), chunks.flat_map(&.pages.map(&.[0].to_u32)), values.size)
  back.should eq(bytes_of(values))
  chunks.sum { |chunk| chunk.meta.size + chunk.pages.sum(&.[1].size) }
end

private def roundtrip_integers(type : T.class, ptype : V::PType, random : Random) : Nil forall T
  roundtrip(ptype, [T::MIN, T::MAX, T.zero])
  roundtrip(ptype, [T.new(7)])
  roundtrip(ptype, Array(T).new(1000, T::MAX))
  roundtrip(ptype, Array.new(1000) { T.new!(random.rand(UInt64)) })
  roundtrip(ptype, Array.new(1000) { |i| T.new!(i * 3 + random.rand(4)) })
  roundtrip(ptype, Array.new(1000) { T.new!(random.rand(50) * 100 + 7) })
  roundtrip(ptype, Array.new(1000) { random.rand(100) == 0 ? T.new!(random.rand(UInt64)) : T.zero })
end

private def roundtrip_floats(type : T.class, ptype : V::PType, random : Random) : Nil forall T
  special = [T::NAN, -T::NAN, T::INFINITY, -T::INFINITY, T.new(-0.0), T.zero, T::MAX, T::MIN_POSITIVE]
  roundtrip(ptype, special)
  roundtrip(ptype, Array.new(1000) { |i| i % 50 == 0 ? special[i // 50 % 8] : T.new(random.rand(10_000) / 100.0) })
  roundtrip(ptype, Array.new(1000) { T.new(random.next_float) })
  roundtrip(ptype, Array.new(1000) { |i| T.new(i * 0.25) })
end

describe Arrow::Vortex::PcoCodec do
  it "decodes every number type, mode and delta encoding of the Rust implementation" do
    chunks = rust_chunks
    chunks.size.should eq(134)
    chunks.map(&.ptype).uniq!.size.should eq(11)
    chunks.each { |chunk| Digest::CRC32.checksum(chunk.decode).should eq(chunk.checksum) }
  end

  it "rejects truncated and overlong chunks" do
    rust_chunks.each do |chunk|
      expect_raises(Arrow::Error) { chunk.decode(meta: chunk.meta[0, chunk.meta.size - 1]) }
      expect_raises(Arrow::Error) { chunk.decode(meta: chunk.meta + Bytes[0]) }
      expect_raises(Arrow::Error) { chunk.decode(page: chunk.page + Bytes[0]) }
      expect_raises(Arrow::Error) { chunk.decode(page: chunk.page[0, chunk.page.size - 1]) } unless chunk.page.empty?
    end
  end

  it "fails cleanly or decodes something when bits are flipped" do
    random = Random.new(5)
    raised = 0
    rust_chunks.each do |chunk|
      20.times do
        meta, page = chunk.meta.dup, chunk.page.dup
        target = random.rand(3) == 0 && !page.empty? ? page : meta
        target[random.rand(target.size)] ^= 1_u8 << random.rand(8)
        begin
          chunk.decode(meta: meta, page: page)
        rescue Arrow::Error
          raised += 1
        end
      end
    end
    raised.should be > 200
  end

  it "detects a page whose entropy coder does not end where it began" do
    values = Array.new(1000) { |i| (i * i % 97).to_i64 }
    chunk = P.compress(:i64, values.to_unsafe.as(UInt8*), values.size).first
    count, page = chunk.pages.first
    page = page.dup
    page[0] ^= 1_u8 # The first bits of a page are the initial states.
    expect_raises(Arrow::Error, /Pco/) do
      P.decompress(:i64, P::HEADER, [chunk.meta], [1_u32], [page], [count.to_u32], count)
    end
  end

  it "compresses all number types losslessly" do
    random = Random.new(1)
    roundtrip_integers(UInt8, :u8, random)
    roundtrip_integers(UInt16, :u16, random)
    roundtrip_integers(UInt32, :u32, random)
    roundtrip_integers(UInt64, :u64, random)
    roundtrip_integers(Int8, :i8, random)
    roundtrip_integers(Int16, :i16, random)
    roundtrip_integers(Int32, :i32, random)
    roundtrip_integers(Int64, :i64, random)
    roundtrip_floats(Float32, :f32, random)
    roundtrip_floats(Float64, :f64, random)
    roundtrip(:f16, Array.new(1000) { random.rand(UInt16) })
    roundtrip(:f16, Array.new(1000) { |i| P.f32_to_f16(i.to_f32) })
  end

  it "picks modes and deltas that suit the data" do
    random = Random.new(2)
    raw = 8 * 5000
    roundtrip(:i64, Array.new(5000) { |i| i.to_i64 * 1000 }).should be < raw // 100
    roundtrip(:i64, Array.new(5000) { random.rand(1000).to_i64 * 1_000_000 }).should be < raw // 5
    roundtrip(:f64, Array.new(5000) { random.rand(10_000) / 100.0 }).should be < raw // 4
    roundtrip(:f64, Array.new(5000) { random.next_float.to_f32.to_f64 }).should be < raw // 2 + 200
    roundtrip(:i64, Array.new(5000) { random.rand(UInt64).to_i64! }).should be < raw + 200
  end

  it "splits long columns into chunks and pages" do
    values = Array.new(P::CHUNK_VALUES + 10) { |i| (i % 1000).to_i32 }
    chunks = P.compress(:i32, values.to_unsafe.as(UInt8*), values.size)
    chunks.map(&.pages.sum(&.[0])).should eq([P::CHUNK_VALUES, 10])
    chunks.each(&.pages.each { |count, _| count.should be <= P::PAGE_VALUES })
    roundtrip(:i32, values)
  end

  it "is used by the Compact strategy where it is the smallest encoding" do
    with_checked_pool do |pool|
      random = Random.new(3)
      rows = 20_000
      noisy = Array.new(rows) { |i| random.rand(4) == 0 ? nil : Math.sin(i / 500.0) * 1e6 + random.rand(1000) }
      steps = Array.new(rows) { |i| (i.to_i64 * i + random.rand(200)).as(Int64?) }
      schema = Arrow::Schema.new([Arrow::Field.new("f", Arrow::DataType.float64), Arrow::Field.new("i", Arrow::DataType.int64)])
      batch = Arrow::RecordBatch.new(schema, [
        Arrow::Float64Array.from_nullable(noisy, pool: pool), Arrow::Int64Array.from_nullable(steps, pool: pool),
      ] of Arrow::ColumnArray)
      sizes = {V::CompressionStrategy::Auto, V::CompressionStrategy::Compact}.map do |strategy|
        io = IO::Memory.new
        V::Writer.write_batches(schema, [batch], io, V::WriterOptions.new(strategy: strategy), pool)
        meta = V::Reader.read_metadata(io)
        meta.footer.array_specs.includes?(V::ENC_PCO).should eq(strategy.compact?)
        back = V::Reader.read_slice(io, meta, 0_i64, rows.to_i64, pool)
        begin
          Cells.render(back[0]).should eq(Cells.render(batch[0]))
          Cells.render(back[1]).should eq(Cells.render(batch[1]))
        ensure
          back.release
        end
        io.size
      end
      sizes[1].should be < sizes[0]
      batch.release
    end
  end
end

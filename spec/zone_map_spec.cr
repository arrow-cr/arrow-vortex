require "./spec_helper"
require "./support/cells"

private alias V = Arrow::Vortex
private alias Z = V::ZonePredicate

# Written by `vortex.io.write` of vortex-data 0.99 with its default settings: 20,000 rows of a
# nullable string, a list, a timestamp and a float with a NaN in the first zone.
private FILE = "#{__DIR__}/fixtures/zones/default-0.99.vortex"

private def kept(io : IO, meta : V::FileMetadata, column : Int32, predicate : Z, pool : Arrow::MemoryPool) : Array(Int64)
  maps = V::Reader.load_zone_maps(io, meta, [column], pool)
  begin
    maps.has_key?(column).should be_true
    cached = maps.transform_values(&.to_cached)
    meta.chunk_ranges.reject { |from, to| V::ZonePruner.can_prune_range?(from, to, cached, meta.schema, [predicate]) }.map(&.first)
  ensure
    maps.each_value(&.release)
  end
end

describe "Arrow::Vortex zone maps of the official 0.99 writer" do
  it "prunes by bounds that are cut off or absent" do
    with_checked_pool do |pool|
      File.open(FILE) do |io|
        meta = V::Reader.read_metadata(io)
        starts = meta.chunk_ranges.map(&.first)
        starts.size.should be > 1
        text = "a rather long common prefix"
        kept(io, meta, 0, Z.eq("s", "#{text} 00"), pool).should eq([0])
        kept(io, meta, 0, Z.eq("s", "#{text} 49"), pool).should eq([starts.last])
        kept(io, meta, 0, Z.gt("s", "b"), pool).should be_empty
        kept(io, meta, 0, Z.is_null("s"), pool).should eq(starts)
        kept(io, meta, 1, Z.is_null("l"), pool).should be_empty
        kept(io, meta, 3, Z.gt("f", 18.5), pool).should contain(starts.last)
      end
    end
  end

  it "never drops a range with a match" do
    with_checked_pool do |pool|
      File.open(FILE) do |io|
        meta = V::Reader.read_metadata(io)
        batch = V::Reader.read_slice(io, meta, 0_i64, meta.num_rows, pool)
        begin
          floats = batch[3].as(Arrow::Float64Array)
          (0..19).each do |value|
            matches = meta.chunk_ranges.select { |from, to| (from...to).any? { |i| floats.values_ptr[i] == value } }.map(&.first)
            (matches - kept(io, meta, 3, Z.eq("f", value.to_f64), pool)).should be_empty
          end
        ensure
          batch.release
        end
      end
    end
  end
end

describe "Arrow::Vortex zone maps of long values" do
  it "encloses values between bounds of at most 64 bytes" do
    random = Random.new(9)
    alphabet = ['a', '~', '\u007f', 'é', '\u07ff', '\ud7ff', '\uffff', '漢', '🎉', Char::MAX]
    2000.times do
      few = alphabet.sample(1 + random.rand(3), random)
      text = String.build { |str| (10 + random.rand(90)).times { str << few.sample(random) } }
      bytes = Bytes.new(60 + random.rand(10)) { random.rand(3) == 0 ? random.rand(256).to_u8 : 0xff_u8 }
      [V::VortexScalar.utf8(text), V::VortexScalar.bytes(bytes)].each do |value|
        low, high = V::Bounds.lower(value), V::Bounds.upper(value)
        (low.nil? && high.nil?).should eq(value.as_bytes.size <= 64)
        next unless low && high
        low.as_bytes.size.should be <= 64
        (low.as_bytes <=> value.as_bytes).should be < 0
        next if high.null?
        high.as_bytes.size.should be <= 64
        (high.as_bytes <=> value.as_bytes).should be > 0
        high.str_val.valid_encoding?.should be_true
      end
    end
    V::Bounds.upper(V::VortexScalar.bytes(Bytes.new(65, 0xff_u8))).not_nil!.null?.should be_true
    V::Bounds.upper(V::VortexScalar.utf8(Char::MAX.to_s * 17)).not_nil!.null?.should be_true
    V::Bounds.upper(V::VortexScalar.utf8("b" + "\u007f" * 80)).not_nil!.str_val.should eq "c"
  end

  it "keeps the footer small and still prunes" do
    # Chunks of 7, 7 and 2 rows make zones of a single row.
    long = "x" * 100_000
    values = Array(String?).new(16) { |i| i == 3 ? nil : "#{(97 + i).chr}#{long}" }
    values[15] = Char::MAX.to_s * 17
    schema = Arrow::Schema.new([Arrow::Field.new("s", Arrow::DataType.utf8_view, true)])
    batch = Arrow::RecordBatch.new(schema, [Arrow::Utf8ViewArray.from_nullable(values)] of Arrow::ColumnArray)
    io = IO::Memory.new
    V::Writer.write_batches(schema, [batch], io, V::WriterOptions.new(chunk_rows: 7, strategy: V::CompressionStrategy::Canonical))
    batch.release
    io.size.should be < 1_600_000

    with_checked_pool do |pool|
      meta = V::Reader.read_metadata(io)
      kept(io, meta, 0, Z.eq("s", "b#{long}"), pool).should eq [0]
      kept(io, meta, 0, Z.eq("s", "h#{long}"), pool).should eq [7]
      kept(io, meta, 0, Z.gt("s", "p"), pool).should eq [14]
      kept(io, meta, 0, Z.eq("s", values[15].not_nil!), pool).should eq [14]
      kept(io, meta, 0, Z.lt("s", "a"), pool).should be_empty
      kept(io, meta, 0, Z.is_null("s"), pool).should eq [0]
    end
  end

  it "keeps exact bounds of short values and none of wide fixed-size ones" do
    short = Arrow::Utf8ViewArray.from_values(["y" * 64, "z" * 64])
    wide = Arrow::FixedSizeBinaryArray.from_nullable([Bytes.new(2000, 1_u8), Bytes.new(2000, 2_u8)] of Bytes?, 2000)
    schema = Arrow::Schema.new([Arrow::Field.new("s", short.data_type, true), Arrow::Field.new("w", wide.data_type, true)])
    batch = Arrow::RecordBatch.new(schema, [short, wide] of Arrow::ColumnArray)
    io = IO::Memory.new
    V::Writer.write_batches(schema, [batch], io)
    batch.release
    with_checked_pool do |pool|
      maps = V::Reader.load_zone_maps(io, V::Reader.read_metadata(io), [0, 1], pool)
      maps[0].to_cached.maxs.should eq ["z" * 64]
      maps[1].to_cached.maxs.should be_nil
      maps.each_value(&.release)
    end
  end
end

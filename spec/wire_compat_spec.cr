require "./spec_helper"

private alias V = Arrow::Vortex

# Hand-assembles Vortex array trees the way the official Rust/Python writers do,
# including deliberately malformed ones.
private class TreeBuilder
  getter registry = V::EncodingRegistry.new
  getter buffers = [] of V::BufferEntry

  def initialize(@pool : Arrow::MemoryPool)
  end

  def node(enc : String, meta : Bytes = Bytes.empty, children = [] of V::ArrayNode, buffers = [] of Bytes) : V::ArrayNode
    ids = buffers.map do |data|
      @buffers << V::BufferEntry.new(data, 0_u8)
      (@buffers.size - 1).to_u16
    end
    V::ArrayNode.new(@registry.intern(enc), meta, children: children, buffers: ids)
  end

  def prim(values : Array(T)) : V::ArrayNode forall T
    node(V::ENC_PRIMITIVE, buffers: [Slice.new(values.to_unsafe, values.size).to_unsafe_bytes.clone])
  end

  def bools(values : Array(Bool)) : V::ArrayNode
    bits = Bytes.new((values.size + 7) // 8)
    values.each_with_index { |v, i| bits[i >> 3] |= 1_u8 << (i & 7) if v }
    node(V::ENC_BOOL, buffers: [bits])
  end

  def meta(& : V::Proto::Writer ->) : Bytes
    w = V::Proto::Writer.new
    yield w
    w.to_slice
  end

  def segment(root : V::ArrayNode) : Bytes
    V::ArraySegmentCodec.pack(root, @buffers)
  end

  def decode(root : V::ArrayNode, dtype : V::DType, len : Int32, start : Int32 = 0, slice : Int32? = nil, & : Arrow::ColumnArray ->) : Nil
    arr = V::Codec.decode_segment(segment(root), dtype, len, @registry, @pool, start_row: start, slice_len: slice)
    begin
      yield arr
    ensure
      arr.release
    end
  end

  def lookup(root : V::ArrayNode, dtype : V::DType, len : Int32, rows : Array(UInt32), & : Arrow::ColumnArray ->) : Nil
    sel = Arrow::SelectionVector.from_indices(rows, pool: @pool)
    arr = begin
      V::Codec.decode_segment_rows(segment(root), dtype, len, @registry, @pool, rows, sel)
    ensure
      sel.release
    end
    begin
      yield arr
    ensure
      arr.release
    end
  end

  # Full, sliced and point-lookup decoding of a corrupt tree must all raise.
  def rejects(root : V::ArrayNode, dtype : V::DType, len : Int32) : Nil
    seg = segment(root)
    expect_raises(Arrow::Error) { V::Codec.decode_segment(seg, dtype, len, @registry, @pool).release }
    expect_raises(Arrow::Error) { V::Codec.decode_segment(seg, dtype, len, @registry, @pool, start_row: 1, slice_len: len - 1).release }
    rows = [(len - 1).to_u32]
    sel = Arrow::SelectionVector.from_indices(rows, pool: @pool)
    begin
      expect_raises(Arrow::Error) { V::Codec.decode_segment_rows(seg, dtype, len, @registry, @pool, rows, sel).release }
    ensure
      sel.release
    end
  end
end

private def prim_dt(pt : V::PType, nullable = false) : V::DType
  V::DType.primitive(pt, nullable)
end

private def ints(arr : Arrow::ColumnArray) : Array(Int128?)
  case arr
  when Arrow::UInt8Array, Arrow::UInt16Array, Arrow::UInt32Array, Arrow::UInt64Array,
       Arrow::Int8Array, Arrow::Int16Array, Arrow::Int32Array, Arrow::Int64Array, Arrow::Decimal128Array
    Array(Int128?).new(arr.length) { |i| arr.null?(i) ? nil : arr.values_ptr[i].to_i128 }
  else
    raise "unexpected #{arr.class}"
  end
end

private def roundtrip_file(batch : Arrow::RecordBatch, strategy : V::CompressionStrategy, pool : Arrow::MemoryPool, & : Arrow::RecordBatch ->) : Nil
  io = IO::Memory.new
  V::Writer.write_batches(batch.schema, [batch], io, V::WriterOptions.new(strategy: strategy), pool)
  io.rewind
  meta = V::Reader.read_metadata(io)
  back = V::Reader.read_range(io, meta, 0_i64, meta.num_rows, [0, 1], pool)
  begin
    yield back
  ensure
    back.release
  end
end

describe "Arrow::Vortex wire compatibility with the official writer" do
  it "decodes unsigned vortex.sequence whose multiplier is a signed scalar" do
    with_checked_pool do |pool|
      {V::PType::U8, V::PType::U16, V::PType::U32, V::PType::U64}.each do |pt|
        {3_i64, -2_i64}.each do |mult|
          t = TreeBuilder.new(pool)
          meta = t.meta do |w|
            w.write_bytes(1, V::VortexScalar.from_u64(100_u64).to_proto)
            w.write_bytes(2, V::VortexScalar.from_i64(mult).to_proto)
          end
          seq = t.node(V::ENC_SEQUENCE, meta)
          expected = Array(Int128?).new(50) { |i| (100 + i * mult).to_i128 }
          t.decode(seq, prim_dt(pt), 50) { |a| ints(a).should eq(expected) }
          t.decode(seq, prim_dt(pt), 50, start: 7, slice: 9) { |a| ints(a).should eq(expected[7, 9]) }
          rows = [3_u32, 40_u32]
          sel = Arrow::SelectionVector.from_indices(rows, pool: pool)
          got = V::Codec.decode_segment_rows(t.segment(seq), prim_dt(pt), 50, t.registry, pool, rows, sel)
          begin
            ints(got).should eq([expected[3], expected[40]])
          ensure
            got.release
            sel.release
          end
        end
      end
    end
  end

  it "accepts integer scalars of either signedness for constants and FoR references" do
    with_checked_pool do |pool|
      t = TreeBuilder.new(pool)
      c = t.node(V::ENC_CONSTANT, buffers: [V::VortexScalar.from_i64(77_i64).to_proto])
      t.decode(c, prim_dt(:u32), 3) { |a| ints(a).should eq([77, 77, 77]) }
      c = t.node(V::ENC_CONSTANT, buffers: [V::VortexScalar.from_u64(77_u64).to_proto])
      t.decode(c, prim_dt(:i16), 3) { |a| ints(a).should eq([77, 77, 77]) }
      f = t.node(V::ENC_FL_FOR, V::VortexScalar.from_i64(1000_i64).to_proto, [t.prim([1_u32, 2_u32])])
      t.decode(f, prim_dt(:u32), 2) { |a| ints(a).should eq([1001, 1002]) }
    end
  end

  it "decodes vortex.decimal_byte_parts" do
    with_checked_pool do |pool|
      t = TreeBuilder.new(pool)
      meta = t.meta { |w| w.write_u32(1, V::PType::I32.value.to_u32) }
      msp = t.node(V::ENC_PRIMITIVE, children: [t.bools([true, false, true])],
        buffers: [Slice[-12_345_i32, 9_i32, Int32::MAX].to_unsafe_bytes.dup])
      root = t.node("vortex.decimal_byte_parts", meta, [msp])
      t.decode(root, V::DType.decimal(9_u8, 2_i8, true), 3) do |a|
        a.should be_a(Arrow::Decimal128Array)
        a.data_type.should eq(V::DType.decimal(9_u8, 2_i8, true).to_data_type)
        ints(a).should eq([-12_345, nil, Int32::MAX])
      end

      # Lower parts are not produced by any released writer and must not be ignored.
      bad = t.meta { |w| w.write_u32(1, V::PType::I32.value.to_u32); w.write_u32(2, 1_u32) }
      t.rejects(t.node("vortex.decimal_byte_parts", bad, [msp, msp]), V::DType.decimal(9_u8, 2_i8, true), 3)
    end
  end

  it "treats omitted fastlanes.rle ptypes as U8, the protobuf default" do
    with_checked_pool do |pool|
      t = TreeBuilder.new(pool)
      idx = Array(UInt8).new(1024) { |i| (i // 40 % 2).to_u8 }
      meta = t.meta { |w| w.write_u64(1, 2_u64); w.write_u64(2, 1024_u64); w.write_u64(4, 1_u64) }
      root = t.node(V::ENC_FL_RLE, meta, [t.prim([10_i32, 20_i32]), t.prim(idx), t.prim([0_u8])])
      t.decode(root, prim_dt(:i32), 65) { |a| ints(a).should eq(Array(Int128?).new(65) { |i| i < 40 ? 10_i128 : 20_i128 }) }
    end
  end

  it "decodes vortex.sparse over nested types" do
    with_checked_pool do |pool|
      t = TreeBuilder.new(pool)
      lists = t.node(V::ENC_LIST, t.meta { |w| w.write_u64(1, 3_u64); w.write_u32(2, V::PType::U32.value.to_u32) }, [t.prim([7_i32, 8_i32, 9_i32]), t.prim([0_u32, 2_u32, 3_u32])])
      patches = t.meta { |w| w.write_u64(1, 2_u64) }
      root = t.node(V::ENC_SPARSE, t.meta { |w| w.write_bytes(1, patches) }, [t.prim([1_u8, 3_u8]), lists], [V::VortexScalar.null.to_proto])
      {0, 1}.each do |start|
        t.decode(root, V::DType.list(prim_dt(:i32)), 5, start: start, slice: 5 - start) do |a|
          list = a.as(Arrow::ListArray)
          sizes = Array.new(list.length) { |i| list.null?(i) ? nil : list.list_length(i) }
          sizes.should eq([nil, 2, nil, 1, nil][start..])
          ints(list.values).should eq([7, 8, 9])
        end
      end
    end
  end

  it "looks up single rows of vortex.datetimeparts and vortex.alprd like a full decode" do
    with_checked_pool do |pool|
      n = 400
      picks = [399_u32, 0_u32, 7_u32, 7_u32, 250_u32]

      t = TreeBuilder.new(pool)
      flags = Array(Bool).new(n) { |i| i != 7 }
      days = t.prim(Array(Int32).new(n) { |i| i - 200 })
      days.children << t.bools(flags)
      secs = t.prim(Array(Int32).new(n) { |i| i * 100 })
      subs = t.prim(Array(Int64).new(n) { |i| i.to_i64 })
      meta = t.meta do |w|
        w.write_u32(1, V::PType::I32.value.to_u32)
        w.write_u32(2, V::PType::I32.value.to_u32)
        w.write_u32(3, V::PType::I64.value.to_u32)
      end
      dtype = V::DType.from_data_type(Arrow::DataType.timestamp(Arrow::TimeUnit::Microsecond), nullable: true)
      root = t.node(V::ENC_DATETIMEPARTS, meta, [days, secs, subs])
      expected = Array(Int128?).new(n) { |i| i == 7 ? nil : ((i.to_i128 - 200) * 86_400 + i * 100) * 1_000_000 + i }
      t.decode(root, dtype, n) { |a| ints(a).should eq(expected) }
      t.lookup(root, dtype, n, picks) { |a| ints(a).should eq(picks.map { |i| expected[i] }) }

      t = TreeBuilder.new(pool)
      # Patch positions carry an offset of 5: rows 7 and 250 override their dictionary code.
      patches = t.meta { |w| w.write_u64(1, 2_u64); w.write_u64(2, 5_u64); w.write_u32(3, V::PType::U16.value.to_u32) }
      meta = t.meta do |w|
        w.write_u32(1, 48_u32)
        w.write_u32(2, 2_u32)
        w.write_bytes(3, Bytes[0x80, 0x80, 0x01, 0x80, 0x80, 0x02]) # 0x4000, 0x8000
        w.write_u32(4, V::PType::U16.value.to_u32)
        w.write_bytes(5, patches)
      end
      codes = t.prim(Array(UInt16).new(n) { |i| (i % 2).to_u16 })
      right = t.prim(Array(UInt64).new(n) { |i| i.to_u64 })
      root = t.node(V::ENC_ALPRD, meta, [codes, right, t.prim([12_u16, 255_u16]), t.prim([0x3ff0_u16, 0x7ff0_u16])])
      bits = Array(UInt64).new(n) do |i|
        left = {7 => 0x3ff0_u64, 250 => 0x7ff0_u64}[i]? || (i.even? ? 0x4000_u64 : 0x8000_u64)
        (left << 48) | i.to_u64
      end
      read_bits = ->(a : Arrow::ColumnArray) { Array(UInt64).new(a.length) { |i| a.as(Arrow::Float64Array).values_ptr[i].unsafe_as(UInt64) } }
      t.decode(root, prim_dt(:f64), n) { |a| read_bits.call(a).should eq(bits) }
      t.lookup(root, prim_dt(:f64), n, picks) { |a| read_bits.call(a).should eq(picks.map { |i| bits[i] }) }
    end
  end

  it "decodes a sliced fastlanes.rle whose value offsets do not start at zero" do
    with_checked_pool do |pool|
      t = TreeBuilder.new(pool)
      idx = Array(UInt16).new(2048) { |i| ((i % 1024) // 512).to_u16 }
      meta = t.meta do |w|
        w.write_u64(1, 4_u64)
        w.write_u64(2, 2048_u64)
        w.write_u32(3, V::PType::U16.value.to_u32)
        w.write_u64(4, 2_u64)
        w.write_u32(5, V::PType::U64.value.to_u32)
      end
      # Chunks 0-1 of the parent held 5 values that were sliced away.
      root = t.node(V::ENC_FL_RLE, meta, [t.prim([10_i32, 20_i32, 30_i32, 40_i32]), t.prim(idx), t.prim([5_u64, 7_u64])])
      t.decode(root, prim_dt(:i32), 2048) do |a|
        got = ints(a)
        {0 => 10, 512 => 20, 1024 => 30, 2047 => 40}.each { |i, v| got[i].should eq(v) }
      end
    end
  end

  it "reads both nullable fastlanes.delta layouts and never writes the version-specific one" do
    with_checked_pool do |pool|
      dt = prim_dt(:i64, true)
      vals = Array(Int64?).new(3000) { |i| i % 11 == 0 ? nil : 1_000_000_000_i64 + i * 13 }
      col = Arrow::Int64Array.from_nullable(vals, pool: pool)
      begin
        t = TreeBuilder.new(pool)
        # Current layout: non-null bases/deltas plus an explicit validity child (has_validity = field 3).
        dense = Arrow::Int64Array.from_values(vals.map { |v| v || 1_000_000_000_i64 }, pool: pool)
        begin
          inner = V::Codec.encode_fl_delta(dense, Int64, UInt64, V::PType::I64, prim_dt(:i64), t.registry, t.buffers, pool: pool)
        ensure
          dense.release
        end
        meta = t.meta { |w| w.write_u64(1, 3072_u64); w.write_bool(3, true) }
        root = t.node(V::ENC_FL_DELTA, meta, inner.children + [t.bools(vals.map { |v| !v.nil? })])
        t.decode(root, dt, 3000) { |a| a.as(Arrow::Int64Array).to_a.should eq(vals) }
        t.decode(root, dt, 3000, start: 1500, slice: 700) { |a| a.as(Arrow::Int64Array).to_a.should eq(vals[1500, 700]) }

        # The writer must pick a tree every reader version agrees on.
        t2 = TreeBuilder.new(pool)
        auto = V::Codec.encode_node(col, dt, t2.registry, t2.buffers, V::CompressionStrategy::Auto, 0, pool)
        t2.registry.resolve(auto.encoding_idx).should_not eq(V::ENC_FL_DELTA)
        t2.buffers.sum(&.data.size).should be < 3000 * 3
        t2.decode(auto, dt, 3000) { |a| a.as(Arrow::Int64Array).to_a.should eq(vals) }
        t2.decode(auto, dt, 3000, start: 1500, slice: 700) { |a| a.as(Arrow::Int64Array).to_a.should eq(vals[1500, 700]) }
      ensure
        col.release
      end
    end
  end

  it "patches Float16 columns" do
    with_checked_pool do |pool|
      t = TreeBuilder.new(pool)
      patches = t.meta { |w| w.write_u64(1, 1_u64) }
      fill = V::VortexScalar.new(V::VortexScalar::Kind::F16, u64_val: 0x3C00_u64).to_proto
      root = t.node(V::ENC_SPARSE, t.meta { |w| w.write_bytes(1, patches) },
        [t.prim([2_u8]), t.prim([0x4000_u16])], [fill])
      t.decode(root, prim_dt(:f16), 4) { |a| a.as(Arrow::Float16Array).to_a.map(&.try(&.to_f32)).should eq([1_f32, 1_f32, 2_f32, 1_f32]) }
    end
  end

  it "roundtrips Null columns with every strategy" do
    with_checked_pool do |pool|
      {0, 1, 5}.each do |n|
        schema = Arrow::Schema.new([
          Arrow::Field.new("n", Arrow::DataType.null, nullable: true),
          Arrow::Field.new("i", Arrow::DataType.int64, nullable: false),
        ])
        batch = Arrow::RecordBatch.new(schema, [
          Arrow::NullColumnArray.new(n).as(Arrow::ColumnArray),
          Arrow::Int64Array.from_values(Array.new(n, &.to_i64), pool: pool).as(Arrow::ColumnArray),
        ], n)
        begin
          V::CompressionStrategy.each do |strategy|
            roundtrip_file(batch, strategy, pool) do |back|
              back.row_count.should eq(n)
              back.columns[0].null_count.should eq(n)
            end
          end
        ensure
          batch.release
        end
      end
    end
  end

  it "does not reuse an FSST symbol table for a different table with the same outline" do
    cache = V::Fsst::DecodeTableCache.new
    a = Bytes.new(8 * 40) { |i| (i % 251).to_u8 }
    b = a.dup
    b[8 * 13] ^= 0xFF_u8
    lens = Bytes.new(40, 8_u8)
    ta = cache.get_or_prepare_by_key(1_u64, a, lens)
    tb = cache.get_or_prepare_by_key(1_u64, b, lens)
    tb.sym_u64[13].should_not eq(ta.sym_u64[13])
  end

  it "ignores zone maps whose aggregates it cannot place in the stats struct" do
    dt = prim_dt(:i64)
    known = V::ZoneLayoutMeta.encode_zoned(100_u32, ["vortex.min", "vortex.max", "vortex.null_count"])
    V::ZoneLayoutMeta.parse_zoned(known, dt).not_nil!.min_field.should eq("vortex.min")
    unknown = V::ZoneLayoutMeta.encode_zoned(100_u32, ["vortex.future", "vortex.min", "vortex.max"])
    V::ZoneLayoutMeta.parse_zoned(unknown, dt).should be_nil

    # Official writers store decimal bounds, so the struct has fields for them.
    dec = V::ZoneLayoutMeta.parse_zoned(known, V::DType.decimal(9_u8, 2_i8)).not_nil!
    dec.stats_dtype.not_nil!.field_names.should eq(["vortex.min", "vortex.max", "vortex.null_count"])
  end
end

describe "Arrow::Vortex corrupt array trees" do
  it "rejects buffers shorter than the declared length instead of zero-filling" do
    with_checked_pool do |pool|
      t = TreeBuilder.new(pool)
      t.rejects(t.prim([1_i32, 2_i32]), prim_dt(:i32), 3)
      t.rejects(t.node(V::ENC_BOOL, buffers: [Bytes[1]]), V::DType.bool(false), 20)
      t.rejects(t.node(V::ENC_BYTEBOOL, buffers: [Bytes[1]]), V::DType.bool(false), 4)
      dec_meta = t.meta { |w| w.write_u32(1, 3_u32) }
      t.rejects(t.node(V::ENC_DECIMAL, dec_meta, buffers: [Bytes.new(8)]), V::DType.decimal(9_u8, 2_i8, false), 3)
      zmeta = t.meta { |w| w.write_bytes(2, t.meta { |f| f.write_u64(1, 8_u64) }) }
      t.rejects(t.node(V::ENC_ZSTD, zmeta, buffers: [V::ZstdCodec.compress(Bytes.new(8))]), prim_dt(:i32), 3)
      zmeta = t.meta { |w| w.write_bytes(2, t.meta { |f| f.write_u64(1, 12_u64) }) }
      t.rejects(t.node(V::ENC_ZSTD, zmeta, buffers: [V::ZstdCodec.compress(Bytes.new(8))]), prim_dt(:i32), 3)
    end
  end

  it "rejects FastLanes buffers and bit widths that would be read out of bounds" do
    with_checked_pool do |pool|
      t = TreeBuilder.new(pool)
      bp = ->(bw : Int32, bytes : Int32) { t.node(V::ENC_FL_BITPACKED, t.meta { |w| w.write_u32(1, bw.to_u32) }, buffers: [Bytes.new(bytes)]) }
      one = V::VortexScalar.from_i64(1_i64).to_proto
      {bp.call(7, 128 * 7), bp.call(33, 128 * 33 * 2)}.each do |packed|
        t.rejects(packed, prim_dt(:i32), 1500)
        t.rejects(t.node(V::ENC_FL_FOR, one, [packed]), prim_dt(:i32), 1500)
        t.rejects(t.node(V::ENC_ALP, Bytes.empty, [packed]), prim_dt(:f32), 1500)
        bases = t.prim(Array(Int32).new(64, 0))
        t.rejects(t.node(V::ENC_FL_DELTA, t.meta { |w| w.write_u64(1, 2048_u64) }, [bases, packed]), prim_dt(:i32), 1500)
      end
      deltas = t.prim(Array(Int32).new(1024, 0))
      t.rejects(t.node(V::ENC_FL_DELTA, t.meta { |w| w.write_u64(1, 1024_u64) }, [t.prim(Array(Int32).new(32, 0)), deltas]), prim_dt(:i32), 1500)
      t.rejects(t.node(V::ENC_ALP, t.meta { |w| w.write_u32(1, 200_u32) }, [t.prim([1_i64, 2_i64])]), prim_dt(:f64), 2)
    end
  end

  it "rejects dictionary codes, list offsets, runs and patches outside their targets" do
    with_checked_pool do |pool|
      t = TreeBuilder.new(pool)
      dict = ->(codes : V::ArrayNode, pt : V::PType, values : V::ArrayNode) do
        t.node(V::ENC_DICT, t.meta { |w| w.write_u32(1, 2_u32); w.write_u32(2, pt.value.to_u32) }, [codes, values])
      end
      utf8 = t.node(V::ENC_CONSTANT, buffers: [V::VortexScalar.from_string("a string beyond inline").to_proto])
      t.rejects(dict.call(t.prim([0_u8, 1_u8, 200_u8]), V::PType::U8, t.prim([1_i64, 2_i64])), prim_dt(:i64), 3)
      t.rejects(dict.call(t.prim([0_u16, 1_u16, 9_u16]), V::PType::U16, t.prim([1_i16, 2_i16])), prim_dt(:i16), 3)
      t.rejects(dict.call(t.prim([0_u32, 1_u32, UInt32::MAX]), V::PType::U32, utf8), V::DType.utf8(false), 3)
      # Null slots may hold any code, valid ones may not.
      codes = t.prim([0_u8, 200_u8, 1_u8])
      codes.children << t.bools([true, false, true])
      t.decode(dict.call(codes, V::PType::U8, t.prim([1_i64, 2_i64])), prim_dt(:i64, true), 3) { |x| ints(x).should eq([1, nil, 2]) }
      codes = t.prim([0_u8, 200_u8, 100_u8])
      codes.children << t.bools([true, false, true])
      t.rejects(dict.call(codes, V::PType::U8, t.prim([1_i64, 2_i64])), prim_dt(:i64, true), 3)
      packed = Bytes.new(128 * 4, 0xFF_u8)
      bp = t.node(V::ENC_FL_BITPACKED, t.meta { |w| w.write_u32(1, 4_u32) }, buffers: [packed])
      t.rejects(dict.call(bp, V::PType::U8, utf8), V::DType.utf8(false), 3)

      list_meta = t.meta { |w| w.write_u64(1, 2_u64); w.write_u32(2, V::PType::U32.value.to_u32) }
      list_dt = V::DType.list(prim_dt(:i64), false)
      t.rejects(t.node(V::ENC_LIST, list_meta, [t.prim([1_i64, 2_i64]), t.prim([0_u32, 1_u32, 1_u32, 50_u32])]), list_dt, 3)
      t.rejects(t.node(V::ENC_LIST, list_meta, [t.prim([1_i64, 2_i64]), t.prim([0_u32, 2_u32, 1_u32, 2_u32])]), list_dt, 3)

      run_meta = t.meta { |w| w.write_u32(1, V::PType::U32.value.to_u32); w.write_u64(2, 2_u64) }
      t.rejects(t.node(V::ENC_RUNEND, run_meta, [t.prim([1_u32, 2_u32]), t.prim([5_i64, 6_i64])]), prim_dt(:i64), 3)
      t.rejects(t.node(V::ENC_RUNEND, run_meta, [t.prim([1_u32, 2_u32]), t.prim([5_i8, 6_i8])]), prim_dt(:i8), 3)

      patches = t.meta { |w| w.write_u64(1, 1_u64) }
      zero = V::VortexScalar.from_i64(0_i64).to_proto
      t.rejects(t.node(V::ENC_SPARSE, t.meta { |w| w.write_bytes(1, patches) }, [t.prim([9_u8]), t.prim([1_i32])], [zero]), prim_dt(:i32), 3)

      chunks = [t.prim([0_u64, 1_u64, 2_u64]), t.prim([1_i32]), t.prim([2_i32])]
      t.rejects(t.node(V::ENC_CHUNKED, children: chunks), prim_dt(:i32), 3)
    end
  end

  it "rejects vortex.pco trees that do not cover the column" do
    with_checked_pool do |pool|
      t = TreeBuilder.new(pool)
      t.rejects(t.node(V::ENC_PCO), prim_dt(:i32), 3)
      page = t.meta { |p| p.write_u32(1, 3_u32) }
      chunk = t.meta { |c| c.write_bytes(1, page) }
      meta = t.meta { |w| w.write_bytes(1, Bytes[4, 1]); w.write_bytes(2, chunk) }
      t.rejects(t.node(V::ENC_PCO, meta), prim_dt(:i32), 3)
      t.rejects(t.node(V::ENC_PCO, meta, buffers: [Bytes[1]]), prim_dt(:i32), 3)
      t.rejects(t.node(V::ENC_PCO, meta, buffers: [Bytes.new(40, 0xFF_u8), Bytes.new(3, 0xFF_u8)]), prim_dt(:i32), 3)
    end
  end

  it "reports structurally invalid trees as Arrow errors" do
    with_checked_pool do |pool|
      t = TreeBuilder.new(pool)
      t.rejects(t.node(V::ENC_DICT), prim_dt(:i32), 3)
      t.rejects(t.node(V::ENC_LIST, t.meta { |w| w.write_u32(2, 99_u32) }, [t.prim([1_i32]), t.prim([1_i32])]), V::DType.list(prim_dt(:i32), false), 3)
      t.rejects(t.node(V::ENC_FL_BITPACKED), V::DType.utf8(false), 3)
      t.rejects(V::ArrayNode.new(t.registry.intern(V::ENC_PRIMITIVE), buffers: [999_u16]), prim_dt(:i32), 3)
    end
  end
end

describe "Arrow::Vortex zone maps over NaN" do
  it "keeps zones whose NaN rows may match although no bound does" do
    with_checked_pool do |pool|
      schema = Arrow::Schema.new([Arrow::Field.new("f", Arrow::DataType.float64, nullable: false)])
      batches = {[1.0, Float64::NAN, 1.0], [1.0, 1.0, 1.0]}.map do |values|
        Arrow::RecordBatch.new(schema, [Arrow::Float64Array.from_values(values, pool: pool)] of Arrow::ColumnArray)
      end.to_a
      {3, 2}.each do |chunk_rows| # uniform zones, then zones projected from odd chunks
        io = IO::Memory.new
        V::Writer.write_batches(schema, batches, io, V::WriterOptions.new(chunk_rows: chunk_rows), pool)
        io.rewind
        read = ->(pred : V::ZonePredicate) do
          out = V::Format.new.read_all(io, Arrow::File::ReadOptions.new(predicates: [pred], pool: pool))
          nans = out.sum { |b| b[0].as(Arrow::Float64Array).to_a.count { |v| v.as(Float64).nan? } }
          rows = out.sum(&.row_count)
          out.each(&.release)
          {rows, nans}
        end
        read.call(V::ZonePredicate.neq("f", 1.0))[1].should eq(1)
        read.call(V::ZonePredicate.gt("f", 5.0))[1].should eq(1)
        # Zones known to be free of NaN are still pruned.
        read.call(V::ZonePredicate.gt("f", 5.0))[0].should be < 6
        read.call(V::ZonePredicate.lt("f", 0.0))[0].should eq(0)
      end
      batches.each(&.release)
    end
  end
end

describe "Arrow::Vortex FSST tables for official readers" do
  # Official readers answer `==` by compressing the literal with the file's symbol table and
  # comparing codes. That aborts when two symbols of 3+ bytes share a slot of fsst-rs's lossy
  # hash table, and misses rows when a symbol ending in NUL matches its zero-padded tail.
  it "trains symbol tables that fsst-rs can rebuild" do
    rng = Random.new(7)
    corpora = [
      Array.new(400) { |i| "https://api.example.com/v1/#{%w[users orders items].sample(rng)}/#{i * 7919}?q=#{i % 97}" },
      Array.new(400) { |i| "#{rng.rand(100_000)}:#{i}" },
      Array.new(400) { |i| "ab\u0000\u0000#{i % 13}\u0000" },
    ]
    corpora.each do |corpus|
      table = V::Fsst.train_table(corpus.map(&.to_slice))
      slots = Set(UInt64).new
      table.num_syms.times do |code|
        symbol = table.symbol_bytes(code)
        symbol.last.should_not eq(0_u8) if symbol.size > 1
        next if symbol.size < 3
        prefix = symbol[0].to_u64 | (symbol[1].to_u64 << 8) | (symbol[2].to_u64 << 16)
        slots.add?((prefix &* 2_971_215_073_u64 ^ (prefix >> 15)) & 2047).should be_true
      end
      corpus.each do |text|
        io = IO::Memory.new
        table.compress_into(text.to_slice, io)
        io.size.should be <= text.bytesize * 2
        V::Fsst.decompress(table.symbols, table.symbol_lengths, io.to_slice, text.bytesize).should eq(text.to_slice)
      end
    end
  end
end

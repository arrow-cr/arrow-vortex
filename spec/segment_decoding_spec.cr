require "./spec_helper"
require "./support/cells"

private alias V = Arrow::Vortex

# Builds one segment from nodes written by hand, as other writers of the format may.
private class Segment
  @registry = V::EncodingRegistry.new
  @buffers = [] of V::BufferEntry

  def node(id : String, metadata : Bytes = Bytes.empty, children = [] of V::ArrayNode, buffers = [] of Bytes) : V::ArrayNode
    indices = buffers.map do |bytes|
      @buffers << V::BufferEntry.new(bytes, 6_u8)
      (@buffers.size - 1).to_u16
    end
    V::ArrayNode.new(@registry.intern(id), metadata, children, indices)
  end

  def metadata(& : ::Protobuf::FastWriterRef ->) : Bytes
    V::Proto.encode { |writer| yield writer }
  end

  def primitive(values : Array(T), validity : V::ArrayNode? = nil) : V::ArrayNode forall T
    bytes = Slice.new(values.to_unsafe.as(UInt8*), values.size * sizeof(T)).dup
    node(V::ENC_PRIMITIVE, children: validity ? [validity] : [] of V::ArrayNode, buffers: [bytes])
  end

  def bits(*bytes : UInt8) : V::ArrayNode
    node(V::ENC_BOOL, buffers: [Slice.new(bytes.size) { |i| bytes[i] }])
  end

  def decode(root : V::ArrayNode, dtype : V::DType, rows : Int32, pool : Arrow::MemoryPool, start : Int32 = 0, length : Int32? = nil) : Arrow::ColumnArray
    segment = V::ArraySegmentCodec.pack(root, @buffers)
    V::Codec.decode_segment(segment, dtype, rows, @registry, pool, start_row: start, slice_len: length)
  end

  # Decodes all rows, a slice and single rows, and compares each with `expected`.
  def expect(root : V::ArrayNode, dtype : V::DType, expected : Array(String), pool : Arrow::MemoryPool) : Nil
    rows = expected.size
    check(decode(root, dtype, rows, pool), expected)
    check(decode(root, dtype, rows, pool, 1, rows - 1), expected[1..])
    picks = [0_u32, (rows - 1).to_u32]
    selection = Arrow::SelectionVector.from_indices(picks, pool: pool)
    begin
      segment = V::ArraySegmentCodec.pack(root, @buffers)
      check(V::Codec.decode_segment_rows(segment, dtype, rows, @registry, pool, picks, selection), [expected.first, expected.last])
    ensure
      selection.release
    end
  end

  private def check(array : Arrow::ColumnArray, expected : Array(String)) : Nil
    Cells.render(array).should eq(expected)
  ensure
    array.release
  end
end

# A scalar of `depth` lists inside each other.
private def nested_lists(depth : Int32) : Bytes
  bytes = V::VortexScalar.null.to_proto
  depth.times do
    inner = bytes
    bytes = V::Proto.encode { |scalar| scalar.write_message(9) { |list| list.write_bytes_field(1, inner) } }
  end
  bytes
end

describe "Arrow::Vortex segment decoding" do
  it "rejects scalars nested too deeply instead of exhausting the stack" do
    V::VortexScalar.from_proto(nested_lists(20)).kind.should eq(V::VortexScalar::Kind::List)
    expect_raises(Arrow::Error, /nested/) { V::VortexScalar.from_proto(nested_lists(20_000)) }
    with_checked_pool do |pool|
      segment = Segment.new
      root = segment.node(V::ENC_CONSTANT, buffers: [nested_lists(20_000)])
      expect_raises(Arrow::Error, /nested/) { segment.decode(root, V::DType.primitive(V::PType::I64, false), 3, pool) }
    end
  end

  it "reads Float16 constants which older writers stored as unsigned integers" do
    with_checked_pool do |pool|
      segment = Segment.new
      root = segment.node(V::ENC_CONSTANT, buffers: [V::VortexScalar.from_u64(0x3e00_u64).to_proto])
      segment.expect(root, V::DType.primitive(V::PType::F16, false), Array.new(3, "1.5"), pool)
      wide = segment.node(V::ENC_CONSTANT, buffers: [V::VortexScalar.from_u64(0x13e00_u64).to_proto])
      expect_raises(Arrow::Error) { segment.decode(wide, V::DType.primitive(V::PType::F16, false), 3, pool) }
    end
  end

  it "reads dictionaries without values whose codes are all null" do
    types = [
      V::DType.utf8(true), V::DType.binary(true), V::DType.bool(true), V::DType.primitive(V::PType::I64, true),
      V::DType.primitive(V::PType::F16, true), V::DType.decimal(20, 2, true), V::DType.decimal(60, 2, true),
      V::DType.list(V::DType.utf8(true), true), V::DType.struct(["a"], [V::DType.utf8(true)], true),
      V::DType.fixed_size_binary(3, true),
    ]
    types.each do |dtype|
      with_checked_pool do |pool|
        segment = Segment.new
        metadata = segment.metadata do |writer|
          writer.write_uint64_field(2, V::PType::U8.value.to_u64)
          writer.write_bool_field(3, true)
        end
        codes = segment.primitive([7_u8, 9_u8, 0_u8], segment.bits(0_u8))
        values = segment.node(V::ENC_CHUNKED, children: [segment.primitive([0_u64])])
        segment.expect(segment.node(V::ENC_DICT, metadata, [codes, values]), dtype, Array.new(3, "null"), pool)
      end
    end
  end

  it "releases everything when run ends do not fit the array" do
    {V::DType.primitive(V::PType::U64, false), V::DType.primitive(V::PType::I8, false), V::DType.utf8(false)}.each do |dtype|
      with_checked_pool do |pool|
        segment = Segment.new
        metadata = segment.metadata do |writer|
          writer.write_uint64_field(1, V::PType::U64.value.to_u64)
          writer.write_uint64_field(2, 2_u64)
          writer.write_uint64_field(3, 5_u64)
        end
        ends = segment.primitive([1_u64 << 63, 12_u64])
        text = dtype.storage_dtype.tag.utf8?
        value = text ? V::VortexScalar.from_string("x") : V::VortexScalar.from_i64(3_i64)
        values = segment.node(V::ENC_CONSTANT, buffers: [value.to_proto])
        begin
          array = segment.decode(segment.node(V::ENC_RUNEND, metadata, [ends, values]), dtype, 7, pool)
          Cells.render(array).size.should eq(7)
          array.release
        rescue Arrow::Error
        end
      end
    end
  end

  it "rejects FSST strings whose compressed bytes are missing" do
    Arrow::Vortex::Fsst.decompress("ab".to_slice, Bytes[2], Bytes.empty, 100).size.should eq(0)
    [20, 5000].each do |length|
      with_checked_pool do |pool|
        segment = Segment.new
        metadata = segment.metadata { |writer| writer.write_uint64_field(1, V::PType::I32.value.to_u64); writer.write_uint64_field(2, V::PType::I32.value.to_u64) }
        symbols = "ab\0\0\0\0\0\0".to_slice
        lengths = segment.primitive([length, 0])
        offsets = segment.primitive([0, 0, 0])
        root = segment.node(V::ENC_FSST, metadata, [lengths, offsets], [symbols, Bytes[2], Bytes.empty])
        expect_raises(Arrow::Error) { segment.decode(root, V::DType.utf8(false), 2, pool) }
      end
    end
  end

  it "releases validity when a bit-packed offset does not fit" do
    i64 = V::DType.primitive(V::PType::I64, true)
    f64 = V::DType.primitive(V::PType::F64, true)
    [{0, i64}, {1, i64}, {2, f64}].each do |wrappers, dtype|
      with_checked_pool do |pool|
        segment = Segment.new
        metadata = segment.metadata { |writer| writer.write_uint64_field(1, 3_u64); writer.write_uint64_field(2, Int32::MAX.to_u64) }
        root = segment.node(V::ENC_FL_BITPACKED, metadata, [segment.bits(0b10110101_u8, 1_u8)], [Bytes.new(384)])
        root = segment.node(V::ENC_FL_FOR, V::VortexScalar.from_i64(5_i64).to_proto, [root]) if wrappers > 0
        root = segment.node(V::ENC_ALP, segment.metadata { |writer| writer.write_uint64_field(1, 2_u64); writer.write_uint64_field(2, 1_u64) }, [root]) if wrappers > 1
        expect_raises(Arrow::Error) { segment.decode(root, dtype, 9, pool, 1, 8) }
        expect_raises(Arrow::Error) { segment.decode(root, dtype, 9, pool) }
      end
    end
  end
end

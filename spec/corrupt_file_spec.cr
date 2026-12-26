require "./spec_helper"

private alias V = Arrow::Vortex
private alias FB = V::FB

# Assembles `.vortex` containers from hand-written layout trees.
private class FileBuilder
  getter arrays = V::EncodingRegistry.new
  getter layouts = V::EncodingRegistry.new
  @segments = [] of V::SegmentSpec
  @io = IO::Memory.new

  def initialize
    @io.write(V::MAGIC)
  end

  def segment(bytes : Bytes) : V::SegmentSpec
    while @io.pos % 64 != 0
      @io.write_byte(0_u8)
    end
    spec = V::SegmentSpec.new(@io.pos.to_u64, bytes.size.to_u32, 6_u8)
    @io.write(bytes)
    spec
  end

  def flat(arr : Arrow::ColumnArray, dtype : V::DType, rows : Int32 = arr.length) : V::LayoutNode
    @segments << segment(V::Codec.encode_segment(arr, dtype, @arrays, V::CompressionStrategy::Canonical))
    arr.release
    V::LayoutNode.new(@layouts.intern(V::LAYOUT_FLAT), rows.to_u64, segments: [(@segments.size - 1).to_u32])
  end

  def raw_flat(bytes : Bytes, rows : Int) : V::LayoutNode
    @segments << segment(bytes)
    V::LayoutNode.new(@layouts.intern(V::LAYOUT_FLAT), rows.to_u64, segments: [(@segments.size - 1).to_u32])
  end

  def ints(values : Array(Int32), rows : Int32 = values.size) : V::LayoutNode
    flat(Arrow::Int32Array.from_values(values), V::DType.primitive(:i32, false), rows)
  end

  def node(id : String, rows : Int, children : Array(V::LayoutNode), meta : Bytes = Bytes.empty) : V::LayoutNode
    V::LayoutNode.new(@layouts.intern(id), rows.to_u64, children: children, metadata: meta)
  end

  def finish(root : V::LayoutNode, dtype : V::DType, version : UInt16 = V::FORMAT_VERSION) : IO::Memory
    finish(root.to_flatbuffer, dtype.to_flatbuffer, version)
  end

  def finish(layout : Bytes, dtype : Bytes, version : UInt16 = V::FORMAT_VERSION) : IO::Memory
    dtype_seg = segment(dtype)
    layout_seg = segment(layout)
    footer_seg = segment(V::Footer.new(@arrays.ids, @layouts.ids, @segments).to_flatbuffer)
    ps = V::Postscript.new(dtype_seg, layout_seg, footer_seg).to_flatbuffer
    @io.write(ps)
    @io.write_bytes(version, IO::ByteFormat::LittleEndian)
    @io.write_bytes(ps.size.to_u16, IO::ByteFormat::LittleEndian)
    @io.write(V::MAGIC)
    @io.rewind
    @io
  end
end

private def one_column(nullable_root = false) : V::DType
  V::DType.struct(["a"], [V::DType.primitive(:i32, false)], nullable_root)
end

# A FlatBuffers tree of `depth` levels whose every node lists the same child `fanout` times.
private def shared_tree(depth : Int32, fanout : Int32, slots : Int32, child_slot : Int32) : Bytes
  b = FB::Builder.new(512)
  child = 0_u32
  depth.times do
    vec = child == 0_u32 ? 0_u32 : b.create_offset_vector(Array.new(fanout, child))
    b.start_object(slots)
    b.add_uoffset(child_slot, vec) if vec != 0_u32
    child = b.end_object
  end
  b.finish(child)
end

private def read_all(io : IO, pool : Arrow::MemoryPool) : Array(Int32)
  meta = V::Reader.read_metadata(io)
  batch = V::Reader.read_range(io, meta, 0_i64, meta.num_rows, [0], pool)
  begin
    batch[0].as(Arrow::Int32Array).to_a.map(&.as(Int32))
  ensure
    batch.release
  end
end

describe "Arrow::Vortex corrupt containers" do
  it "reads well-formed hand-built containers" do
    with_checked_pool do |pool|
      f = FileBuilder.new
      col = f.node(V::LAYOUT_CHUNKED, 5, [f.ints([1, 2]), f.ints([3, 4, 5])])
      read_all(f.finish(f.node(V::LAYOUT_STRUCT, 5, [col]), one_column), pool).should eq([1, 2, 3, 4, 5])
    end
  end

  it "rejects unknown container versions" do
    f = FileBuilder.new
    io = f.finish(f.node(V::LAYOUT_STRUCT, 1, [f.ints([1])]), one_column, version: V::FORMAT_VERSION + 1)
    expect_raises(Arrow::UnsupportedError, /version/) { V::Reader.read_metadata(io) }
  end

  it "rejects layouts whose children disagree about the row count" do
    f = FileBuilder.new
    chunked = f.node(V::LAYOUT_CHUNKED, 5, [f.ints([1, 2]), f.ints([3, 4])])
    expect_raises(Arrow::Error, /row/) { V::Reader.read_metadata(f.finish(f.node(V::LAYOUT_STRUCT, 5, [chunked]), one_column)) }

    f = FileBuilder.new
    short = f.node(V::LAYOUT_STRUCT, 5, [f.ints([1, 2])])
    expect_raises(Arrow::Error, /row/) { V::Reader.read_metadata(f.finish(short, one_column)) }

    f = FileBuilder.new
    huge = f.node(V::LAYOUT_STRUCT, UInt64::MAX, [f.ints([1, 2])])
    expect_raises(Arrow::Error, /row/) { V::Reader.read_metadata(f.finish(huge, one_column)) }
  end

  it "does not enumerate billions of zones from a corrupt zone length" do
    f = FileBuilder.new
    rows = 1_i64 << 40
    data = V::LayoutNode.new(f.layouts.intern(V::LAYOUT_FLAT), rows.to_u64, segments: [0_u32])
    stats = V::LayoutNode.new(f.layouts.intern(V::LAYOUT_FLAT), 1_u64, segments: [0_u32])
    zoned = f.node(V::LAYOUT_ZONED, rows, [data, stats], V::ZoneLayoutMeta.encode_zoned(1_u32, ["vortex.null_count"]))
    meta = V::Reader.read_metadata(f.finish(f.node(V::LAYOUT_STRUCT, rows, [zoned]), one_column))
    # Neither the zone length nor the row count decides how many ranges there are, or how long.
    meta.chunk_ranges.size.should be <= 1 << 22
    meta.chunk_ranges.max_of { |from, to| to - from }.should be <= V::FileMetadata::MAX_RANGE_ROWS
    meta.chunk_ranges.last[1].should eq(rows)
  end

  it "scans a constant column of two billion rows in ranges that fit into memory" do
    limit = V::FileMetadata::MAX_RANGE_ROWS * 8 + (1 << 20)
    with_checked_pool(limit_bytes: limit) do |pool|
      f = FileBuilder.new
      rows = Int32::MAX.to_i64
      node = V::ArrayNode.new(f.arrays.intern(V::ENC_CONSTANT), Bytes.empty, buffers: [0_u16])
      scalar = V::Proto::Writer.new.tap(&.write_sint64(3, 7_i64)).to_slice
      column = f.raw_flat(V::ArraySegmentCodec.pack(node, [V::BufferEntry.new(scalar, 0_u8)]), rows)
      dtype = V::DType.struct(["a"], [V::DType.primitive(:i64, false)])
      io = f.finish(f.node(V::LAYOUT_STRUCT, rows, [column]), dtype)
      meta = V::Reader.read_metadata(io)
      meta.num_rows.should eq(rows)
      stream = V::Format.new.open_stream(io, Arrow::File::ReadOptions.new(pool: pool))
      2.times do
        batch = stream.next_batch || raise "stream ended"
        batch.row_count.should eq(V::FileMetadata::MAX_RANGE_ROWS)
        batch[0].as(Arrow::Int64Array).values_ptr[batch.row_count - 1].should eq(7)
        batch.release
      end
      stream.close
      picked = V::Reader.take_rows(io, meta, [rows - 1, 0_i64], pool)
      picked[0].as(Arrow::Int64Array).raw_value(0).should eq(7)
      picked.release
    end
  end

  it "bounds the depth and size of layout, dtype and array trees" do
    # The official writer aliases identical empty children, e.g. the columns of a 0-row file.
    V::LayoutNode.from_flatbuffer(shared_tree(2, 174, 5, 3)).children.size.should eq(174)

    # Layout children live in slot 3, array children in slot 2.
    expect_raises(Arrow::Error, /nested/) { V::LayoutNode.from_flatbuffer(shared_tree(20_000, 1, 5, 3)) }
    expect_raises(Arrow::Error, /nodes/) { V::LayoutNode.from_flatbuffer(shared_tree(40, 2, 5, 3)) }
    expect_raises(Arrow::Error, /nested/) { V::ArrayNode.read_fb(FB::Table.root(deep = shared_tree(20_000, 1, 5, 2)), V::TreeBudget.new(deep)) }
    expect_raises(Arrow::Error, /nodes/) { V::ArrayNode.read_fb(FB::Table.root(wide = shared_tree(40, 2, 5, 2)), V::TreeBudget.new(wide)) }

    dtype = V::DType.primitive(:i32, false)
    100.times { dtype = V::DType.list(dtype, false) }
    expect_raises(Arrow::Error, /nested/) { V::DType.from_flatbuffer(dtype.to_flatbuffer) }
  end

  it "raises instead of surfacing null root rows as values" do
    with_checked_pool do |pool|
      {[true, true, true], [true, false, true]}.each do |valid|
        f = FileBuilder.new
        validity = f.flat(Arrow::BooleanArray.from_values(valid), V::DType.bool(false))
        io = f.finish(f.node(V::LAYOUT_STRUCT, 3, [validity, f.ints([1, 2, 3])]), one_column(true))
        meta = V::Reader.read_metadata(io)
        if valid.all?
          read_all(io, pool).should eq([1, 2, 3])
        else
          expect_raises(Arrow::UnsupportedError, /null rows/) { read_all(io, pool) }
          expect_raises(Arrow::UnsupportedError, /null rows/) { V::Reader.take_rows(io, meta, [0_i64, 1_i64], pool).release }
        end
      end
    end
  end

  it "releases every buffer exactly once when the pool limit is hit mid-read" do
    f = FileBuilder.new
    chunks = Array.new(4) { |c| f.ints(Array.new(500) { |i| c * 500 + i }) }
    columns = f.finish(f.node(V::LAYOUT_STRUCT, 2000, [f.node(V::LAYOUT_CHUNKED, 2000, chunks)]), one_column)
    f = FileBuilder.new
    structs = Array.new(4) { |c| f.node(V::LAYOUT_STRUCT, 500, [f.ints(Array.new(500) { |i| c * 500 + i })]) }
    root_chunks = f.finish(f.node(V::LAYOUT_CHUNKED, 2000, structs), one_column)
    rows = Array.new(100) { |i| i.to_i64 * 19 }

    failures = 0
    {columns, root_chunks}.each do |io|
      (500_i64..40_000_i64).step(500) do |limit|
        with_checked_pool(limit) do |pool|
          begin
            read_all(io, pool).should eq((0...2000).to_a)
          rescue ex : Arrow::Error
            ex.message.to_s.should_not match(/release/)
            failures += 1
          end
          begin
            taken = V::Reader.take_rows(io, V::Reader.read_metadata(io), rows, pool)
            taken.release
          rescue ex : Arrow::Error
            ex.message.to_s.should_not match(/release/)
          end
        end
      end
    end
    failures.should be > 0
  end

  it "releases dictionary values when the codes cannot be decoded" do
    with_checked_pool do |pool|
      f = FileBuilder.new
      dtype = V::DType.utf8(false)
      values = f.flat(Arrow::Utf8ViewArray.from_values(["a string too long to be inlined", "b"]), dtype)
      dict = f.node(V::LAYOUT_DICT, 3, [values, f.node("vortex.unknown", 3, [] of V::LayoutNode)])
      io = f.finish(f.node(V::LAYOUT_STRUCT, 3, [dict]), V::DType.struct(["s"], [dtype]))
      meta = V::Reader.read_metadata(io)
      expect_raises(Arrow::UnsupportedError, /vortex.unknown/) do
        V::Reader.read_layout_range(io, meta, meta.layout.children[0], dtype, 0_i64, 3_i64, pool, nil).release
      end
    end
  end

  it "rejects temporal extensions over storage that cannot hold them" do
    {
      V::EXT_TIMESTAMP => [V::DType.decimal(10_u8, 2_i8), V::DType.primitive(:f64), V::DType.primitive(:i32)],
      V::EXT_DURATION  => [V::DType.utf8, V::DType.primitive(:i32)],
      V::EXT_DATE      => [V::DType.primitive(:u32), V::DType.bool],
      V::EXT_TIME      => [V::DType.primitive(:f32), V::DType.binary],
    }.each do |id, storages|
      storages.each do |storage|
        f = FileBuilder.new
        dtype = V::DType.struct(["a"], [V::DType.extension(id, storage, Bytes[1, 0, 0])])
        io = f.finish(f.node(V::LAYOUT_STRUCT, 1, [f.ints([1])]), dtype)
        expect_raises(Arrow::Error, /#{id} cannot be stored/) { V::Reader.read_metadata(io) }
      end
    end
  end

  it "reads the other columns of a file with a column that has no Arrow type" do
    with_checked_pool do |pool|
      f = FileBuilder.new
      dtype = V::DType.struct(["wide", "a"], [V::DType.fixed_size_binary(1_u32 << 31, false), V::DType.primitive(:i32, false)])
      io = f.finish(f.node(V::LAYOUT_STRUCT, 2, [f.ints([1, 2]), f.ints([3, 4])]), dtype)
      meta = V::Reader.read_metadata(io)
      meta.dtype.field_names.should eq(["wide", "a"])
      meta.project_schema([1]).column_names.should eq(["a"])
      expect_raises(Arrow::IndexOutOfBoundsError) { meta.project_schema([2]) }

      reads = [
        ->(columns : Array(Int32)) { V::Reader.read_range(io, meta, 0_i64, 2_i64, columns, pool) },
        ->(columns : Array(Int32)) { V::Reader.read_slice(io, meta, 0_i64, 2_i64, pool, projection: columns) },
        ->(columns : Array(Int32)) { V::Reader.take_rows(io, meta, [0_i64, 1_i64], pool, projection: columns) },
        ->(columns : Array(Int32)) do
          options = Arrow::File::ReadOptions.new(projection: columns, pool: pool)
          V::Format.new.open_stream(io, options).next_batch || raise "no batch"
        end,
      ]
      reads.each do |read|
        batch = read.call([1])
        batch[0].as(Arrow::Int32Array).to_a.should eq([3, 4])
        batch.release
        expect_raises(Arrow::UnsupportedError, /"wide".*size 2147483648/) { read.call([0, 1]) }
      end
      expect_raises(Arrow::UnsupportedError, /"wide".*size 2147483648/) { meta.schema }
      expect_raises(Arrow::UnsupportedError, /size 2147483648/) { V::Format.new.open_stream(io) }
      V::Reader.load_zone_maps(io, meta, [0, 1], pool).should be_empty
    end
  end

  it "rejects implausible compressed segments" do
    # Single-segment frame header claiming 2 GiB - 1 of content.
    bomb = Bytes[0x28, 0xB5, 0x2F, 0xFD, 0xA0, 0xFF, 0xFF, 0xFF, 0x7F, 0x01, 0x00, 0x00]
    expect_raises(Arrow::Error, /cannot hold/) { V::ZstdCodec.decompress_frame(bomb) }
  end

  describe "whose root is not a struct layout" do
    build = ->(values : Array(Int32?), declared : V::DType) do
      file = FileBuilder.new
      column = Arrow::Int32Array.from_nullable(values)
      array = Arrow::StructArray.new(["a"], [column] of Arrow::ColumnArray, values.size)
      stored = V::DType.struct(["a"], [V::DType.primitive(:i32, true)], false)
      chunks = [file.flat(array.retain, stored), file.flat(array, stored)]
      file.finish(file.node(V::LAYOUT_CHUNKED, values.size * 2, chunks), declared)
    end

    it "gives columns back which hold nulls against the schema" do
      io = build.call([1, nil, 3] of Int32?, one_column)
      metadata = V::Reader.read_metadata(io)
      with_checked_pool do |pool|
        expect_raises(Arrow::Error, /nulls/) { V::Reader.read_range(io, metadata, 0_i64, 6_i64, [0], pool) }
        expect_raises(Arrow::Error, /nulls/) { V::Reader.take_rows(io, metadata, [1_i64, 4_i64], pool) }
      end
    end

    it "leaks nothing at any memory limit" do
      io = build.call([1, nil, 3] of Int32?, V::DType.struct(["a"], [V::DType.primitive(:i32, true)], false))
      metadata = V::Reader.read_metadata(io)
      take = ->(pool : Arrow::MemoryPool) do
        batch = V::Reader.take_rows(io, metadata, [1_i64, 2_i64, 3_i64], pool)
        batch[0].as(Arrow::Int32Array).to_a.should eq([nil, 3, 1])
        batch.release
      end
      probe = Arrow::MemoryPool.new
      take.call(probe)
      0_i64.step(to: probe.peak_bytes, by: 16) do |limit|
        pool = Arrow::MemoryPool.new(limit_bytes: limit)
        begin
          take.call(pool)
        rescue Arrow::MemoryLimitError
        end
        {limit, pool.live_allocations}.should eq({limit, 0})
      end
    end
  end
end

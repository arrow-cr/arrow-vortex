require "arrow-array"
require "arrow-select"
require "flatbuffers"
require "./dtype"
require "./proto"
require "./native"
require "./fastlanes"

module Arrow
  module Vortex
    # Official Vortex 0.76.0 array encoding Wire ID for constant-value arrays (`Footer.array_specs`).
    ENC_CONSTANT = "vortex.constant"
    # Wire ID for canonical primitive numeric arrays (`Footer.array_specs`).
    ENC_PRIMITIVE = "vortex.primitive"
    # Wire ID for bit-packed canonical boolean arrays (`Footer.array_specs`).
    ENC_BOOL = "vortex.bool"
    # Wire ID for byte-per-element boolean arrays (`Footer.array_specs`).
    ENC_BYTEBOOL = "vortex.bytebool"
    # Wire ID for all-null arrays (`Footer.array_specs`).
    ENC_NULL = "vortex.null"
    # Wire ID for German-string `VarBinView` arrays (`Footer.array_specs`).
    ENC_VARBINVIEW = "vortex.varbinview"
    # Wire ID for offset-based `VarBin` string/binary arrays (`Footer.array_specs`).
    ENC_VARBIN = "vortex.varbin"
    # Wire ID for canonical struct arrays (`Footer.array_specs`).
    ENC_STRUCT = "vortex.struct"
    # Wire ID for offset-based variable-length list arrays (`Footer.array_specs`).
    ENC_LIST = "vortex.list"
    # Wire ID for offset+size `ListView` arrays (`Footer.array_specs`).
    ENC_LISTVIEW = "vortex.listview"
    # Wire ID for fixed-size list arrays (`Footer.array_specs`).
    ENC_FIXED_SIZE_LIST = "vortex.fixed_size_list"
    # Wire ID for logical extension wrapper arrays (`Footer.array_specs`).
    ENC_EXT = "vortex.ext"
    # Wire ID for masked validity wrapper arrays (`Footer.array_specs`).
    ENC_MASKED = "vortex.masked"
    # Wire ID for chunked multi-child arrays (`Footer.array_specs`).
    ENC_CHUNKED = "vortex.chunked"
    # Wire ID for run-end encoded arrays (`Footer.array_specs`).
    ENC_RUNEND = "vortex.runend"
    # Wire ID for dictionary-encoded arrays (`Footer.array_specs`).
    ENC_DICT = "vortex.dict"
    # Wire ID for arithmetic sequence arrays (`Footer.array_specs`).
    ENC_SEQUENCE = "vortex.sequence"
    # Wire ID for sparse fill-value + patches arrays (`Footer.array_specs`).
    ENC_SPARSE = "vortex.sparse"
    # Wire ID for split days/seconds/subseconds temporal arrays (`Footer.array_specs`).
    ENC_DATETIMEPARTS = "vortex.datetimeparts"
    # Wire ID for zigzag-encoded signed integer arrays (`Footer.array_specs`).
    ENC_ZIGZAG = "vortex.zigzag"
    # Wire ID for FastLanes bit-packed integer arrays (`Footer.array_specs`).
    ENC_FL_BITPACKED = "fastlanes.bitpacked"
    # Wire ID for FastLanes frame-of-reference (FOR) arrays (`Footer.array_specs`).
    ENC_FL_FOR = "fastlanes.for"
    # Wire ID for FastLanes delta-encoded integer arrays (`Footer.array_specs`).
    ENC_FL_DELTA = "fastlanes.delta"
    # Wire ID for FastLanes run-length encoded arrays (`Footer.array_specs`).
    ENC_FL_RLE = "fastlanes.rle"
    # Wire ID for Zstandard frame-compressed arrays (`Footer.array_specs`).
    ENC_ZSTD = "vortex.zstd"
    # Wire ID for Zstandard buffer-compressed arrays (`Footer.array_specs`).
    ENC_ZSTD_BUFFERS = "vortex.zstd_buffers"
    # Wire ID for FSST symbol-compressed string arrays (`Footer.array_specs`).
    ENC_FSST = "vortex.fsst"
    # Wire ID for ALP floating-point encoded arrays (`Footer.array_specs`).
    ENC_ALP = "vortex.alp"
    # Wire ID for ALP-RD floating-point encoded arrays (`Footer.array_specs`).
    ENC_ALPRD = "vortex.alprd"
    # Wire ID for Pco (Pcodec) compressed numeric arrays (`Footer.array_specs`).
    ENC_PCO = "vortex.pco"
    # Wire ID for fixed-precision decimal arrays (`Footer.array_specs`).
    ENC_DECIMAL = "vortex.decimal"
    # Wire ID for decimals stored as a narrower signed integer column (`Footer.array_specs`).
    ENC_DECIMAL_BYTE_PARTS = "vortex.decimal_byte_parts"

    # Compression strategy controlling how `Arrow::Vortex::Codec` and
    # `Arrow::Vortex::Writer` choose encodings for column chunks.
    #
    # ```
    # opts = Arrow::Vortex::WriterOptions.new(
    #   strategy: Arrow::Vortex::CompressionStrategy::Auto,
    # )
    # ```
    enum CompressionStrategy : UInt8
      # BtrBlocks-style adaptive cascading compressor (Constant -> RunEnd -> Dict -> FOR+BitPacked / Zstd -> Canonical).
      Auto = 0
      # Always emit canonical encodings (Primitive / Bool / VarBinView / List / Struct / Ext).
      Canonical = 1
      # Aggressive cascading compression (lower cardinality / run-length thresholds + Zstd).
      Compact = 2
    end

    # :nodoc:
    # Malformed files trip Crystal's own bounds, overflow and cast checks; report those
    # as `Arrow::Error` so callers only have to rescue Arrow errors.
    def self.translate_corruption(&)
      yield
    rescue ex
      raise corrupt(ex)
    end

    # :nodoc:
    # The error to raise for `ex`, which is `ex` itself unless malformed input caused it.
    def self.corrupt(ex : Exception) : Exception
      case ex
      when IndexError, OverflowError, ArgumentError, TypeCastError, NilAssertionError, IO::EOFError,
           ::FlatBuffers::Error, ::Protobuf::Error, Compress::Zlib::Error, Compress::Deflate::Error
        Error.new("Corrupt Vortex data: #{ex.message}", cause: ex)
      else
        ex
      end
    end

    # :nodoc:
    # Bounds the recursive FlatBuffers readers: offsets may alias, so a small buffer can
    # describe an arbitrarily deep or exponentially large tree.
    class TreeBudget
      MAX_DEPTH = 64

      @remaining : Int32
      @depth = 0

      # Every child reference takes 4 bytes; official writers do alias identical empty leaves.
      def initialize(bytes : Bytes)
        @remaining = bytes.size
      end

      def node(&)
        raise Error.new("Vortex tree is nested deeper than #{MAX_DEPTH}") if @depth >= MAX_DEPTH
        raise Error.new("Vortex tree has more nodes than its buffer can hold") if @remaining == 0
        @remaining -= 1
        @depth += 1
        begin
          yield
        ensure
          @depth -= 1
        end
      end
    end

    # Registry interning encoding string IDs into compact `UInt16` indices for `Footer.array_specs`.
    #
    # ```
    # reg = Arrow::Vortex::EncodingRegistry.new
    # idx = reg.intern(Arrow::Vortex::ENC_PRIMITIVE)
    # reg.resolve(idx) # => "vortex.primitive"
    # ```
    class EncodingRegistry
      # Ordered list of interned encoding ID strings indexed by their `UInt16` code.
      getter ids : Array(String)
      @index : Hash(String, UInt16)

      # Whether the compressor may pick `vortex.onpair`, which only Vortex 0.99 and newer read.
      getter? onpair : Bool

      # Creates an `EncodingRegistry`, optionally pre-populated with `initial` encoding IDs.
      def initialize(initial : Array(String) = [] of String, @onpair : Bool = false)
        @ids = initial.dup
        @index = Hash(String, UInt16).new
        @ids.each_with_index { |id, i| @index[id] = i.to_u16 }
      end

      # Interns `id` and returns its compact `UInt16` registry index.
      def intern(id : String) : UInt16
        if idx = @index[id]?
          return idx
        end
        idx = @ids.size.to_u16
        @ids << id
        @index[id] = idx
        idx
      end

      # Resolves `idx` back to its interned encoding string ID, raising `Error` if unknown.
      def resolve(idx : UInt16) : String
        @ids[idx.to_i]? || raise Error.new("Unknown Vortex array encoding index: #{idx}")
      end
    end

    # Buffer descriptor entry matching `array.fbs::Buffer` (8-byte inline FlatBuffers struct).
    # Optionally owns an off-GC `AlignedBuffer` released after the segment is serialized.
    struct BufferEntry
      # Raw byte slice backing this segment buffer.
      getter data : Bytes
      # Power-of-two byte alignment exponent (`2^alignment_exponent`).
      getter alignment_exponent : UInt8
      # Optional off-GC `Arrow::AlignedBuffer` owned by this entry and freed on `#release`.
      getter owned_buffer : Arrow::AlignedBuffer?

      # Creates a `BufferEntry` for `data` with optional `alignment_exponent` and `owned_buffer`.
      def initialize(
        @data : Bytes,
        @alignment_exponent : UInt8 = 0_u8,
        @owned_buffer : Arrow::AlignedBuffer? = nil,
      )
      end

      # Releases `#owned_buffer`, if present.
      def release : Nil
        @owned_buffer.try(&.release)
      end
    end

    # FlatBuffers-serializable Vortex 0.76 `ArrayNode` (`array.fbs::ArrayNode`).
    #
    # ```
    # reg = Arrow::Vortex::EncodingRegistry.new
    # node = Arrow::Vortex::ArrayNode.new(reg.intern(Arrow::Vortex::ENC_PRIMITIVE), buffers: [0_u16])
    # reg.resolve(node.encoding_idx) # => "vortex.primitive"
    # ```
    class ArrayNode
      # Index into `Footer.array_specs` / `EncodingRegistry` identifying this node's encoding.
      getter encoding_idx : UInt16
      # Encoding-specific Protobuf metadata bytes.
      getter metadata : Bytes
      # Child encoding tree nodes (e.g., codes/values, validity, or patches).
      getter children : Array(ArrayNode)
      # Indices into the enclosing segment's buffer table owned by this node.
      getter buffers : Array(UInt16)

      # Creates an `ArrayNode` with the given encoding index, metadata, child nodes, and buffer indices.
      def initialize(
        @encoding_idx : UInt16,
        @metadata : Bytes = Bytes.empty,
        @children : Array(ArrayNode) = [] of ArrayNode,
        @buffers : Array(UInt16) = [] of UInt16,
      )
      end

      # :nodoc:
      def write_fb(b : FB::Builder) : UInt32
        meta_off = @metadata.empty? ? 0_u32 : b.create_byte_vector(@metadata)
        child_offs = @children.map { |c| c.write_fb(b) }
        children_vec = child_offs.empty? ? 0_u32 : b.create_offset_vector(child_offs)
        bufs_vec = if @buffers.empty?
                     0_u32
                   else
                     b.start_vector(2, @buffers.size, 2)
                     (@buffers.size - 1).downto(0) { |i| b.place_u16(@buffers[i]) }
                     b.end_vector(@buffers.size)
                   end

        # table ArrayNode { encoding: u16(0), metadata: [u8](1), children: [ArrayNode](2), buffers: [u16](3), stats: ArrayStats(4) }
        b.start_object(5)
        b.add_u16(0, @encoding_idx)
        b.add_uoffset(1, meta_off) if meta_off != 0_u32
        b.add_uoffset(2, children_vec) if children_vec != 0_u32
        b.add_uoffset(3, bufs_vec) if bufs_vec != 0_u32
        b.end_object
      end

      # :nodoc:
      def self.read_fb(t : FB::Table, budget : TreeBudget) : ArrayNode
        enc_idx = t.get_u16(0)
        meta = t.get_byte_vector(1) || Bytes.empty
        children = budget.node { t.get_table_vector(2).map { |ct| read_fb(ct, budget) } }
        buffers = if info = t.vector_info(3)
                    dpos, len = info
                    Array(UInt16).new(len) { |i| t.read_u16(dpos + i * 2) }
                  else
                    [] of UInt16
                  end
        new(enc_idx, meta, children, buffers)
      end

      # Remaps encoding indices recursively from a local thread-private `EncodingRegistry`
      # into a shared file-level `EncodingRegistry` (enabling lock-free parallel column encoding).
      def remap_encodings(from_reg : EncodingRegistry, to_reg : EncodingRegistry) : ArrayNode
        new_idx = to_reg.intern(from_reg.resolve(@encoding_idx))
        new_children = @children.empty? ? @children : @children.map(&.remap_encodings(from_reg, to_reg))
        ArrayNode.new(new_idx, @metadata, new_children, @buffers)
      end

      # :nodoc:
      # This tree with `delta` added to all buffer indices.
      def rebase_buffers(delta : Int32) : ArrayNode
        ArrayNode.new(@encoding_idx, @metadata, @children.map(&.rebase_buffers(delta)), @buffers.map { |i| (i.to_i32 + delta).to_u16 })
      end
    end

    # Official Vortex 0.76 `SerializedArray` segment codec:
    # `[aligned buffers...][table Array FlatBuffer][u32 LE fb_length]`
    # Also supports reading external `array_encoding_tree` from `FlatLayoutMetadata`.
    #
    # ```
    # reg = Arrow::Vortex::EncodingRegistry.new
    # node = Arrow::Vortex::ArrayNode.new(reg.intern(Arrow::Vortex::ENC_NULL))
    # seg = Arrow::Vortex::ArraySegmentCodec.pack(node, [] of Arrow::Vortex::BufferEntry)
    # unpacked_node, unpacked_bufs = Arrow::Vortex::ArraySegmentCodec.unpack(seg)
    # unpacked_node.encoding_idx == node.encoding_idx # => true
    # ```
    module ArraySegmentCodec
      extend self

      private PACK_ZERO_PAD = StaticArray(UInt8, 64).new(0_u8)

      # Streams a `SerializedArray` segment directly to `io` without allocating or
      # copying into an intermediate packed `Bytes` buffer. Returns total bytes written.
      def pack_to_io(root : ArrayNode, buffers : Array(BufferEntry), io : IO) : UInt32
        paddings = Array(UInt16).new(buffers.size)
        data_size = 0
        buffers.each do |be|
          align = 1 << be.alignment_exponent.to_i32
          pad = align > 1 ? ((align - (data_size % align)) % align) : 0
          paddings << pad.to_u16
          data_size += pad + be.data.size
        end

        b = FB::Builder.new(256)
        root_off = root.write_fb(b)

        b.start_vector(8, buffers.size, 4)
        (buffers.size - 1).downto(0) do |i|
          be = buffers[i]
          b.prep(4, 8)
          b.place_u32(be.data.size.to_u32)
          b.place_u8(0_u8) # Compression::None
          b.place_u8(be.alignment_exponent)
          b.place_u16(paddings[i])
        end
        bufs_vec = b.end_vector(buffers.size)

        b.start_object(2)
        b.add_uoffset(0, root_off)
        b.add_uoffset(1, bufs_vec)
        fb_bytes = b.finish(b.end_object)

        z = PACK_ZERO_PAD
        zslice = z.to_slice
        buffers.each_with_index do |be, i|
          rem = paddings[i].to_i32
          while rem > 0
            n = rem > 64 ? 64 : rem
            io.write(zslice[0, n])
            rem -= n
          end
          io.write(be.data) unless be.data.empty?
        end
        io.write(fb_bytes) unless fb_bytes.empty?
        len_buf = uninitialized StaticArray(UInt8, 4)
        IO::ByteFormat::LittleEndian.encode(fb_bytes.size.to_u32, len_buf.to_slice)
        io.write(len_buf.to_slice)
        (data_size + fb_bytes.size + 4).to_u32
      end

      # Packs `root` and `buffers` into a single `SerializedArray` segment byte slice
      # containing aligned buffers, the `array.fbs::Array` FlatBuffer, and its 4-byte LE length.
      def pack(root : ArrayNode, buffers : Array(BufferEntry)) : Bytes
        paddings = Array(UInt16).new(buffers.size)
        data_size = 0
        buffers.each do |be|
          align = 1 << be.alignment_exponent.to_i32
          pad = align > 1 ? ((align - (data_size % align)) % align) : 0
          paddings << pad.to_u16
          data_size += pad + be.data.size
        end

        # Build `table Array { root: ArrayNode(0), buffers: [Buffer](1) }`
        b = FB::Builder.new(256)
        root_off = root.write_fb(b)

        b.start_vector(8, buffers.size, 4)
        (buffers.size - 1).downto(0) do |i|
          be = buffers[i]
          # struct Buffer { padding: u16(0), alignment_exponent: u8(2), compression: u8(3), length: u32(4) }
          b.prep(4, 8)
          b.place_u32(be.data.size.to_u32)
          b.place_u8(0_u8) # Compression::None
          b.place_u8(be.alignment_exponent)
          b.place_u16(paddings[i])
        end
        bufs_vec = b.end_vector(buffers.size)

        b.start_object(2)
        b.add_uoffset(0, root_off)
        b.add_uoffset(1, bufs_vec)
        fb_bytes = b.finish(b.end_object)

        # Single exact-sized allocation (avoids IO::Memory geometric reallocations on Boehm GC)
        packed = Bytes.new(data_size + fb_bytes.size + 4)
        pos = 0
        buffers.each_with_index do |be, i|
          pad = paddings[i].to_i32
          if pad > 0
            packed[pos, pad].fill(0_u8)
            pos += pad
          end
          unless be.data.empty?
            be.data.copy_to(packed + pos)
            pos += be.data.size
          end
        end
        fb_bytes.copy_to(packed + pos) unless fb_bytes.empty?
        pos += fb_bytes.size
        IO::ByteFormat::LittleEndian.encode(fb_bytes.size.to_u32, packed[pos, 4])
        packed
      end

      # Unpacks a `SerializedArray` `segment` (and optional external `inline_array_tree`
      # from `FlatLayoutMetadata`) into its root `ArrayNode` and ordered buffer slices.
      def unpack(segment : Bytes, inline_array_tree : Bytes? = nil) : {ArrayNode, Array(Bytes)}
        fb_slice, data_slice = if tree = inline_array_tree
                                 {tree, segment}
                               else
                                 raise Error.new("Vortex SerializedArray segment too short (#{segment.size})") if segment.size < 4
                                 fb_len = IO::ByteFormat::LittleEndian.decode(UInt32, segment[segment.size - 4, 4]).to_i32
                                 raise Error.new("Vortex SerializedArray flatbuffer length #{fb_len} exceeds segment size #{segment.size}") if 4 + fb_len > segment.size
                                 fb_off = segment.size - 4 - fb_len
                                 {segment[fb_off, fb_len], segment[0, fb_off]}
                               end

        arr_tbl = FB::Table.root(fb_slice)
        root_tbl = arr_tbl.get_table(0) || raise Error.new("Vortex Array flatbuffer missing root ArrayNode")
        root = ArrayNode.read_fb(root_tbl, TreeBudget.new(fb_slice))

        buffers = [] of Bytes
        if info = arr_tbl.vector_info(1)
          dpos, cnt = info
          offset = 0
          cnt.times do |i|
            bpos = dpos + i * 8
            padding = arr_tbl.read_u16(bpos).to_i32
            # align_exp = arr_tbl.read_u8(bpos + 2)
            compression = arr_tbl.read_u8(bpos + 3)
            blen = arr_tbl.read_u32(bpos + 4).to_i32
            offset += padding
            raw_buf = blen > 0 ? data_slice[offset, blen] : Bytes.empty
            offset += blen
            case compression
            when 0_u8
              buffers << raw_buf
            when 1_u8
              # Compression::LZ4
              buffers << (raw_buf.empty? ? Bytes.empty : Lz4Codec.decompress_size_prepended(raw_buf))
            else
              raise UnsupportedError.new("Unsupported Vortex Array Buffer compression code: #{compression}")
            end
          end
        end

        {root, buffers}
      end
    end

    # Complete Vortex 0.76.0 wire-compatible encoder & decoder.
    #
    # ```
    # pool = Arrow::MemoryPool.new
    # col = Arrow::Int64Array.from_values([10_i64, 20_i64, 30_i64], pool: pool)
    # dtype = Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, nullable: false)
    # reg = Arrow::Vortex::EncodingRegistry.new
    # begin
    #   seg = Arrow::Vortex::Codec.encode_segment(col, dtype, reg, pool: pool)
    #   decoded = Arrow::Vortex::Codec.decode_segment(seg, dtype, 3, reg, pool)
    #   begin
    #     decoded.as(Arrow::Int64Array).to_a # => [10_i64, 20_i64, 30_i64]
    #   ensure
    #     decoded.release
    #   end
    # ensure
    #   col.release
    # end
    # ```
    module Codec
      extend self

      # Maximum recursive cascading encoding depth allowed during adaptive compression.
      MAX_CASCADE_DEPTH = 3

      # Encodes `col` (with logical type `dtype`) into a packed Vortex `SerializedArray`
      # segment, interning any used encoding IDs into `registry`.
      def encode_segment(
        col : Arrow::ColumnArray,
        dtype : DType,
        registry : EncodingRegistry,
        strategy : CompressionStrategy = CompressionStrategy::Auto,
        pool : Arrow::MemoryPool = Arrow::MemoryPool.default,
        execution_context : Fiber::ExecutionContext? = nil,
      ) : Bytes
        buffers = [] of BufferEntry
        begin
          root = encode_node(col, dtype, registry, buffers, strategy, depth: 0, pool: pool, execution_context: execution_context, allow_owned_buffers: true)
          ArraySegmentCodec.pack(root, buffers)
        ensure
          buffers.each(&.release)
        end
      end

      # Decodes a packed Vortex `SerializedArray` `segment` (or a slice starting at
      # `start_row` of length `slice_len` / `max_rows`) into a newly allocated
      # `Arrow::ColumnArray` owned by the caller.
      def decode_segment(
        segment : Bytes,
        dtype : DType,
        row_count : Int32,
        registry : EncodingRegistry,
        pool : Arrow::MemoryPool,
        inline_array_tree : Bytes? = nil,
        max_rows : Int32? = nil,
        preserve_dictionary : Bool = false,
        fsst_cache_key : UInt64? = nil,
        start_row : Int32 = 0,
        slice_len : Int32? = nil,
        execution_context : Fiber::ExecutionContext? = nil,
      ) : Arrow::ColumnArray
        Vortex.translate_corruption do
          decode_segment_range(segment, dtype, row_count, registry, pool, inline_array_tree, max_rows,
            preserve_dictionary, fsst_cache_key, start_row, slice_len, execution_context)
        end
      end

      private def decode_segment_range(
        segment : Bytes,
        dtype : DType,
        row_count : Int32,
        registry : EncodingRegistry,
        pool : Arrow::MemoryPool,
        inline_array_tree : Bytes?,
        max_rows : Int32?,
        preserve_dictionary : Bool,
        fsst_cache_key : UInt64?,
        start_row : Int32,
        slice_len : Int32?,
        execution_context : Fiber::ExecutionContext?,
      ) : Arrow::ColumnArray
        root, buffers = ArraySegmentCodec.unpack(segment, inline_array_tree)
        eff_start = start_row
        eff_len = if sl = slice_len
                    Math.min(sl, Math.max(0, row_count - eff_start))
                  elsif mr = max_rows
                    Math.min(mr, Math.max(0, row_count - eff_start))
                  else
                    Math.max(0, row_count - eff_start)
                  end

        if eff_start > 0 || eff_len < row_count
          if fast = try_decode_node_slice(
               root,
               dtype,
               row_count,
               eff_start,
               eff_len,
               registry,
               buffers,
               pool,
               preserve_dictionary: preserve_dictionary,
               fsst_cache_key: fsst_cache_key,
               execution_context: execution_context,
             )
            return fast
          end
          # Fallback: prefix-decode up to eff_start + eff_len (or full decode) then slice
          full = if eff_start + eff_len < row_count
                   try_decode_node_slice(root, dtype, row_count, 0, eff_start + eff_len, registry, buffers, pool, preserve_dictionary: preserve_dictionary, fsst_cache_key: fsst_cache_key, execution_context: execution_context) ||
                     decode_node(root, dtype, row_count, registry, buffers, pool)
                 else
                   decode_node(root, dtype, row_count, registry, buffers, pool)
                 end
          return full if eff_start == 0 && full.length == eff_len
          begin
            return full.slice(eff_start, eff_len)
          ensure
            full.release
          end
        end

        if preserve_dictionary && registry.resolve(root.encoding_idx) == ENC_DICT && dtype.storage_dtype.tag.utf8?
          return decode_dict(root.metadata, root.children, dtype, row_count, registry, buffers, pool, preserve_dictionary: true)
        end
        if registry.resolve(root.encoding_idx) == ENC_FSST
          node_bufs = root.buffers.map { |bi| buffers[bi.to_i32] }
          return check_kind(decode_fsst(root.metadata, root.children, node_bufs, dtype, row_count, registry, buffers, pool, fsst_cache_key: fsst_cache_key, execution_context: execution_context), dtype)
        end
        decode_node(root, dtype, row_count, registry, buffers, pool)
      end

      # Decodes a Vortex segment preserving `ENC_DICT` UTF-8 columns directly as
      # `Arrow::DictionaryArray` without materializing duplicate strings.
      def decode_segment_dict_preserving(
        segment : Bytes,
        dtype : DType,
        row_count : Int32,
        registry : EncodingRegistry,
        pool : Arrow::MemoryPool,
        inline_array_tree : Bytes? = nil,
        max_rows : Int32? = nil,
      ) : Arrow::ColumnArray
        decode_segment(
          segment,
          dtype,
          row_count,
          registry,
          pool,
          inline_array_tree,
          max_rows: max_rows,
          preserve_dictionary: true,
        )
      end

      # Evaluates an exact UTF-8 equality predicate `col == target` directly inside
      # a `vortex.flat` 3-buffer `ENC_FSST` segment with zero string materialization
      # (register-only symbol compare with early exit on first mismatch).
      # Returns matching local row indices, or `nil` if the segment is not 3-buffer FSST.
      def eval_segment_eq_utf8_rows(
        segment : Bytes,
        dtype : DType,
        row_count : Int32,
        registry : EncodingRegistry,
        pool : Arrow::MemoryPool,
        target : Bytes,
        inline_array_tree : Bytes? = nil,
        fsst_cache_key : UInt64? = nil,
      ) : Array(UInt32)?
        return [] of UInt32 if row_count <= 0
        root, buffers = ArraySegmentCodec.unpack(segment, inline_array_tree)
        enc_id = registry.resolve(root.encoding_idx)
        return nil unless enc_id == ENC_FSST

        node_bufs = root.buffers.map { |bi| buffers[bi.to_i32] }
        return nil unless node_bufs.size >= 3

        uncomp_pt = PType::U8
        offsets_pt = PType::U8
        r = Proto::Reader.new(root.metadata)
        r.each_field do |f, w|
          case f
          when 1 then uncomp_pt = PType.from_value(r.read_varint.to_u8)
          when 2 then offsets_pt = PType.from_value(r.read_varint.to_u8)
          else        r.skip(w)
          end
        end

        symbols = node_bufs[0]
        sym_lens_bytes = node_bufs[1]
        require_bytes(symbols, sym_lens_bytes.size.to_i64 * 8, "FSST symbol")
        fsst_table = Fsst.cached_decode_table(symbols, sym_lens_bytes, fsst_cache_key)
        sym_u64_ptr = fsst_table.sym_u64_ptr
        sym_lens_ptr = fsst_table.sym_lens_ptr
        sym_masks_ptr = fsst_table.sym_masks_ptr
        sym_last_ptr = fsst_table.sym_last_byte_ptr
        sym_prev_ptr = fsst_table.sym_prev_byte_ptr

        comp_codes = node_bufs[2]
        comp_ptr = comp_codes.to_unsafe
        comp_size = comp_codes.size

        tlen = target.size
        const_ulen = try_constant_i32(root.children[0], DType.primitive(uncomp_pt, false), registry, buffers)
        if !const_ulen.nil? && const_ulen != tlen
          return [] of UInt32
        end

        ulens : Arrow::ColumnArray? = nil
        coffs : Arrow::ColumnArray? = nil
        validity : Arrow::ValidityBitmap? = nil
        ulen_buf : Arrow::AlignedBuffer? = nil
        coff_buf : Arrow::AlignedBuffer? = nil
        begin
          up = Pointer(Int32).null
          if const_ulen.nil?
            u = decode_node(root.children[0], DType.primitive(uncomp_pt, false), row_count, registry, buffers, pool)
            ulens = u
            up, ulen_buf = borrow_i32_values(u, row_count, pool)
          end
          c = decode_node(root.children[1], DType.primitive(offsets_pt, false), row_count + 1, registry, buffers, pool)
          coffs = c
          cp, coff_buf = borrow_i32_values(c, row_count + 1, pool)
          validity = decode_validity_child(root.children[2]?, row_count, registry, buffers, pool)

          tptr = target.to_unsafe
          matches = [] of UInt32
          has_nulls = !validity.nil? && validity.null_count > 0

          # Precompute exact 1-to-2-byte suffix match mask per FSST symbol code:
          # Whenever the final compressed byte `last_code < 255` is NOT preceded by an
          # escape byte `255`, the last 1..2 uncompressed bytes MUST match `target`'s tail.
          # Rejects ~94-99.6% of non-matching rows (e.g. hex trace_ids sharing 27 leading '0's!)
          # in 2 instructions before entering the forward symbol loop.
          sym_tail_ok = StaticArray(UInt8, 256).new(1_u8)
          if tlen > 0
            t_last = tptr[tlen - 1]
            t_prev = tlen >= 2 ? tptr[tlen - 2] : 0_u8
            255.times do |code|
              sl = sym_lens_ptr[code].to_i32
              if sl <= 0 || sl > tlen || sym_last_ptr[code] != t_last || (sl >= 2 && sym_prev_ptr[code] != t_prev)
                sym_tail_ok[code] = 0_u8
              end
            end
          end
          tail_ok_ptr = sym_tail_ok.to_unsafe

          check_ulen = const_ulen.nil?
          i = 0
          while i < row_count
            if check_ulen && up[i] != tlen
              i += 1
              next
            end
            if has_nulls && validity.not_nil!.null?(i)
              i += 1
              next
            end

            s = cp[i]
            e = cp[i + 1]
            if s < 0 || e < s || e > comp_size
              raise Error.new("Vortex FSST compressed offsets [#{s}, #{e}) out of bounds for size #{comp_size}")
            end

            if tlen > 0 && e > s
              last_code = comp_ptr[e - 1]
              if last_code < 255_u8 && (e - s == 1 || comp_ptr[e - 2] != 255_u8)
                if tail_ok_ptr[last_code] == 0_u8
                  i += 1
                  next
                end
              end
            end

            p = comp_ptr + s
            pend = comp_ptr + e
            pos = 0
            matched = true
            while p < pend
              code = p.value
              p += 1
              if code == 255_u8
                if p >= pend || pos >= tlen || p.value != tptr[pos]
                  matched = false
                  break
                end
                p += 1
                pos += 1
              else
                sl = sym_lens_ptr[code].to_i32
                if pos + sl > tlen
                  matched = false
                  break
                end
                sym_word = sym_u64_ptr[code]
                if pos + 8 <= tlen
                  tgt_word = 0_u64
                  Intrinsics.memcpy(pointerof(tgt_word).as(Void*), (tptr + pos).as(Void*), 8_u64, false)
                  mask = sym_masks_ptr[code]
                  if ((sym_word ^ tgt_word) & mask) != 0_u64
                    matched = false
                    break
                  end
                else
                  k = 0
                  while k < sl
                    if ((sym_word >> (k * 8)) & 0xFF_u64).to_u8 != tptr[pos + k]
                      matched = false
                      break
                    end
                    k += 1
                  end
                  break unless matched
                end
                pos += sl
              end
            end

            if matched && pos == tlen
              matches << i.to_u32
            end
            i += 1
          end

          matches
        ensure
          coff_buf.try(&.release)
          ulen_buf.try(&.release)
          validity.try(&.release)
          ulens.try(&.release)
          coffs.try(&.release)
        end
      rescue ex
        raise Vortex.corrupt(ex)
      end

      @[AlwaysInline]
      private def bytes_contains?(hay : Pointer(UInt8), hlen : Int32, needle : Pointer(UInt8), nlen : Int32) : Bool
        return true if nlen == 0
        return false if hlen < nlen
        first = needle[0].to_i32
        last_start = hlen - nlen
        pos = 0
        while pos <= last_start
          hit = LibC.memchr((hay + pos).as(Void*), first, (last_start - pos + 1).to_u64)
          return false if hit.null?
          hptr = hit.as(Pointer(UInt8))
          return true if nlen == 1 || Arrow::AlignedLibC.memcmp((hptr + 1).as(Void*), (needle + 1).as(Void*), (nlen - 1).to_u64) == 0
          pos = (hptr - hay).to_i32 + 1
        end
        false
      end

      # Evaluates a case-sensitive substring predicate `col LIKE '%needle%'` directly
      # inside a `vortex.flat` 3-buffer `ENC_FSST` segment, decompressing each row into
      # a stack scratch buffer and materializing ONLY the matching rows (with optional
      # early stop after `limit` matches, returning `{matches, matched_col, next_local}`).
      # Returns `nil` if the segment is not 3-buffer FSST.
      def eval_segment_contains_utf8_rows(
        segment : Bytes,
        dtype : DType,
        row_count : Int32,
        registry : EncodingRegistry,
        pool : Arrow::MemoryPool,
        needle : Bytes,
        start_local : Int32 = 0,
        limit : Int32 = 0,
        inline_array_tree : Bytes? = nil,
        fsst_cache_key : UInt64? = nil,
      ) : {Array(UInt32), Arrow::Utf8ViewArray, Int32}?
        if row_count <= 0 || start_local >= row_count
          return {[] of UInt32, Arrow::Utf8ViewArrayBuilder.new(0, pool: pool).finish, row_count}
        end
        root, buffers = ArraySegmentCodec.unpack(segment, inline_array_tree)
        enc_id = registry.resolve(root.encoding_idx)
        return nil unless enc_id == ENC_FSST

        node_bufs = root.buffers.map { |bi| buffers[bi.to_i32] }
        return nil unless node_bufs.size >= 3

        uncomp_pt = PType::U8
        offsets_pt = PType::U8
        r = Proto::Reader.new(root.metadata)
        r.each_field do |f, w|
          case f
          when 1 then uncomp_pt = PType.from_value(r.read_varint.to_u8)
          when 2 then offsets_pt = PType.from_value(r.read_varint.to_u8)
          else        r.skip(w)
          end
        end

        symbols = node_bufs[0]
        sym_lens_bytes = node_bufs[1]
        require_bytes(symbols, sym_lens_bytes.size.to_i64 * 8, "FSST symbol")
        fsst_table = Fsst.cached_decode_table(symbols, sym_lens_bytes, fsst_cache_key)
        sym_u64_ptr = fsst_table.sym_u64_ptr
        sym_lens_ptr = fsst_table.sym_lens_ptr

        comp_codes = node_bufs[2]
        comp_ptr = comp_codes.to_unsafe
        comp_size = comp_codes.size

        nlen = needle.size
        const_ulen = try_constant_i32(root.children[0], DType.primitive(uncomp_pt, false), registry, buffers)
        if !const_ulen.nil? && const_ulen < nlen
          return {[] of UInt32, Arrow::Utf8ViewArrayBuilder.new(0, pool: pool).finish, row_count}
        end

        ulens : Arrow::ColumnArray? = nil
        coffs : Arrow::ColumnArray? = nil
        validity : Arrow::ValidityBitmap? = nil
        ulen_buf : Arrow::AlignedBuffer? = nil
        coff_buf : Arrow::AlignedBuffer? = nil
        builder = Arrow::Utf8ViewArrayBuilder.new(limit > 0 ? Math.min(limit, 256) : 64, pool: pool)
        begin
          up = Pointer(Int32).null
          if const_ulen.nil?
            u = decode_node(root.children[0], DType.primitive(uncomp_pt, false), row_count, registry, buffers, pool)
            ulens = u
            up, ulen_buf = borrow_i32_values(u, row_count, pool)
          end
          c = decode_node(root.children[1], DType.primitive(offsets_pt, false), row_count + 1, registry, buffers, pool)
          coffs = c
          cp, coff_buf = borrow_i32_values(c, row_count + 1, pool)
          validity = decode_validity_child(root.children[2]?, row_count, registry, buffers, pool)

          nptr = needle.to_unsafe
          matches = [] of UInt32
          has_nulls = !validity.nil? && validity.null_count > 0

          stack_scratch = uninitialized StaticArray(UInt8, 1032)
          heap_scratch : Bytes? = nil

          next_local = row_count
          i = start_local
          while i < row_count
            ul = const_ulen || up[i]
            if ul < nlen || (has_nulls && validity.not_nil!.null?(i))
              i += 1
              next
            end

            s = cp[i]
            e = cp[i + 1]
            if s < 0 || e < s || e > comp_size
              raise Error.new("Vortex FSST compressed offsets [#{s}, #{e}) out of bounds for size #{comp_size}")
            end

            check_fsst_ratio(e - s, ul)
            dst_ptr = if ul <= 1024
                        stack_scratch.to_unsafe
                      else
                        hs = heap_scratch
                        if hs.nil? || hs.size < ul + 8
                          hs = Bytes.new(ul + 8)
                          heap_scratch = hs
                        end
                        hs.to_unsafe
                      end

            actual = Fsst.decompress_into_padded(sym_u64_ptr, sym_lens_ptr, comp_ptr + s, e - s, dst_ptr, ul)
            check_fsst_length(actual, ul)
            if bytes_contains?(dst_ptr, actual, nptr, nlen)
              matches << i.to_u32
              builder.append_bytes(Slice.new(dst_ptr, actual))
              if limit > 0 && matches.size >= limit
                next_local = i + 1
                break
              end
            end
            i += 1
          end

          {matches, builder.finish, next_local}
        rescue ex
          builder.release
          raise ex
        ensure
          coff_buf.try(&.release)
          ulen_buf.try(&.release)
          validity.try(&.release)
          ulens.try(&.release)
          coffs.try(&.release)
        end
      rescue ex
        raise Vortex.corrupt(ex)
      end

      # Decodes ONLY the local `row_indices` from a `vortex.flat` segment
      # (used by late materialization and `take_rows` so sparse lookups avoid
      # decompressing entire chunks).
      def decode_segment_rows(
        segment : Bytes,
        dtype : DType,
        row_count : Int32,
        registry : EncodingRegistry,
        pool : Arrow::MemoryPool,
        row_indices : Array(UInt32),
        sel : Arrow::SelectionVector,
        inline_array_tree : Bytes? = nil,
        preserve_dictionary : Bool = false,
        fsst_cache_key : UInt64? = nil,
      ) : Arrow::ColumnArray
        return build_empty_array(dtype, pool) if row_indices.empty?
        Vortex.translate_corruption do
          decode_segment_selection(segment, dtype, row_count, registry, pool, row_indices, sel,
            inline_array_tree, preserve_dictionary, fsst_cache_key)
        end
      end

      private def decode_segment_selection(
        segment : Bytes,
        dtype : DType,
        row_count : Int32,
        registry : EncodingRegistry,
        pool : Arrow::MemoryPool,
        row_indices : Array(UInt32),
        sel : Arrow::SelectionVector,
        inline_array_tree : Bytes?,
        preserve_dictionary : Bool,
        fsst_cache_key : UInt64?,
      ) : Arrow::ColumnArray
        root, buffers = ArraySegmentCodec.unpack(segment, inline_array_tree)
        if fast = try_decode_node_rows(
             root,
             dtype,
             row_count,
             row_indices,
             sel,
             registry,
             buffers,
             pool,
             preserve_dictionary: preserve_dictionary,
             fsst_cache_key: fsst_cache_key,
           )
          return fast
        end

        min_idx = row_indices[0].to_i32
        max_idx = min_idx
        row_indices.each do |idx|
          v = idx.to_i32
          min_idx = v if v < min_idx
          max_idx = v if v > max_idx
        end
        span = max_idx - min_idx + 1
        if span < row_count
          if sliced = try_decode_node_slice(root, dtype, row_count, min_idx, span, registry, buffers, pool, preserve_dictionary: preserve_dictionary, fsst_cache_key: fsst_cache_key)
            begin
              if min_idx == 0
                return Arrow::Kernels.take(sliced, sel, pool)
              else
                adj = Array(UInt32).new(row_indices.size) { |i| row_indices[i] - min_idx.to_u32 }
                adj_sel = Arrow::SelectionVector.from_indices(adj, pool: pool)
                begin
                  return Arrow::Kernels.take(sliced, adj_sel, pool)
                ensure
                  adj_sel.release
                end
              end
            ensure
              sliced.release
            end
          end
        end

        arr = decode_node(root, dtype, row_count, registry, buffers, pool)
        begin
          Arrow::Kernels.take(arr, sel, pool)
        ensure
          arr.release
        end
      end

      # Attempts an O(row_indices.size) sparse random-access decode directly on `node`
      # without materializing unrequested rows. Returns `nil` when fallback is better.
      private def try_decode_node_rows(
        node : ArrayNode,
        dtype : DType,
        row_count : Int32,
        row_indices : Array(UInt32),
        sel : Arrow::SelectionVector?,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
        preserve_dictionary : Bool = false,
        fsst_cache_key : UInt64? = nil,
      ) : Arrow::ColumnArray?
        return build_empty_array(dtype, pool) if row_indices.empty?
        enc_id = registry.resolve(node.encoding_idx)
        node_bufs = node.buffers.map { |bi| all_buffers[bi.to_i32] }

        arr = case enc_id
              when ENC_CONSTANT
                decode_constant(node_bufs, dtype, row_indices.size, pool)
              when ENC_NULL
                decode_null(dtype, row_indices.size, pool)
              when ENC_EXT
                inner = try_decode_node_rows(node.children[0], dtype.storage_dtype, row_count, row_indices, sel, registry, all_buffers, pool, preserve_dictionary: preserve_dictionary, fsst_cache_key: fsst_cache_key)
                inner ? rewrap_data_type(inner, dtype.to_data_type) : nil
              when ENC_SEQUENCE
                decode_sequence_rows(node.metadata, dtype, row_indices, pool)
              when ENC_SPARSE
                decode_sparse(node.metadata, node.children, node_bufs, dtype, row_count, registry, all_buffers, pool, picks: row_indices)
              when ENC_PRIMITIVE
                if row_indices.size <= (row_count // 2)
                  decode_primitive_rows(node.children, node_bufs, dtype, row_count, row_indices, registry, all_buffers, pool)
                else
                  nil
                end
              when ENC_FL_BITPACKED
                if row_indices.size <= (row_count // 4) || row_indices.size <= 4096
                  decode_fl_bitpacked_rows(node.metadata, node.children, node_bufs, dtype, row_count, row_indices, registry, all_buffers, pool)
                else
                  nil
                end
              when ENC_FL_FOR
                if row_indices.size <= (row_count // 4) || row_indices.size <= 4096
                  decode_fl_for_rows(node.metadata, node.children, dtype, row_count, row_indices, sel, registry, all_buffers, pool)
                else
                  nil
                end
              when ENC_ALP
                if row_indices.size <= (row_count // 4) || row_indices.size <= 4096
                  decode_alp_rows(node.metadata, node.children, dtype, row_count, row_indices, sel, registry, all_buffers, pool)
                else
                  nil
                end
              when ENC_FSST
                if node_bufs.size >= 3 && row_indices.size <= (row_count // 4)
                  decode_fsst_rows(node.metadata, node.children, node_bufs, dtype, row_count, registry, all_buffers, pool, row_indices, fsst_cache_key: fsst_cache_key)
                else
                  nil
                end
              when ENC_ONPAIR
                if row_indices.size <= (row_count // 4)
                  decode_onpair(node.metadata, node.children, node_bufs, dtype, row_count, Source.new(registry, all_buffers, pool), picks: row_indices)
                else
                  nil
                end
              when ENC_VARBINVIEW
                if row_indices.size <= (row_count // 2)
                  decode_varbinview_rows(node.children, node_bufs, dtype, row_count, registry, all_buffers, pool, row_indices)
                else
                  nil
                end
              when ENC_DICT
                if sel && node.children.size >= 2 && (row_indices.size <= (row_count // 4) || (preserve_dictionary && dtype.storage_dtype.tag.utf8?))
                  decode_dict_rows(
                    node.metadata,
                    node.children,
                    dtype,
                    row_count,
                    registry,
                    all_buffers,
                    pool,
                    row_indices,
                    sel,
                    preserve_dictionary: preserve_dictionary,
                  )
                else
                  nil
                end
              when ENC_DATETIMEPARTS
                if sel && row_indices.size <= (row_count // 4)
                  decode_datetimeparts(node.metadata, node.children, dtype, row_count, registry, all_buffers, pool, row_indices, sel)
                else
                  nil
                end
              when ENC_ALPRD
                if sel && row_indices.size <= (row_count // 4)
                  decode_alprd(node.metadata, node.children, dtype, row_count, registry, all_buffers, pool, row_indices, sel)
                else
                  nil
                end
              else
                nil
              end
        arr.try { |a| check_kind(a, dtype) }
      end

      # Decodes only `row_indices` of a child when given, otherwise all `len` rows.
      private def decode_child_rows(
        node : ArrayNode,
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
        row_indices : Array(UInt32)?,
        sel : Arrow::SelectionVector?,
      ) : Arrow::ColumnArray
        return decode_node(node, dtype, len, registry, all_buffers, pool) unless row_indices && sel
        if picked = try_decode_node_rows(node, dtype, len, row_indices, sel, registry, all_buffers, pool)
          return picked
        end
        full = decode_node(node, dtype, len, registry, all_buffers, pool)
        begin
          Arrow::Kernels.take(full, sel, pool)
        ensure
          full.release
        end
      end

      # Attempts a true O(slice_len) range decode of `[start_row, start_row + slice_len)`
      # without decoding rows before `start_row` or after `start_row + slice_len`.
      # Returns `nil` when the encoding requires full-chunk decoding.
      private def try_decode_node_slice(
        node : ArrayNode,
        dtype : DType,
        row_count : Int32,
        start_row : Int32,
        slice_len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
        preserve_dictionary : Bool = false,
        fsst_cache_key : UInt64? = nil,
        execution_context : Fiber::ExecutionContext? = nil,
      ) : Arrow::ColumnArray?
        return build_empty_array(dtype, pool) if slice_len <= 0
        enc_id = registry.resolve(node.encoding_idx)
        node_bufs = node.buffers.map { |bi| all_buffers[bi.to_i32] }

        arr = case enc_id
              when ENC_CONSTANT
                decode_constant(node_bufs, dtype, slice_len, pool)
              when ENC_NULL
                decode_null(dtype, slice_len, pool)
              when ENC_EXT
                inner = try_decode_node_slice(node.children[0], dtype.storage_dtype, row_count, start_row, slice_len, registry, all_buffers, pool, preserve_dictionary: preserve_dictionary, fsst_cache_key: fsst_cache_key, execution_context: execution_context)
                inner ? rewrap_data_type(inner, dtype.to_data_type) : nil
              when ENC_SEQUENCE
                decode_sequence_slice(node.metadata, dtype, start_row, slice_len, pool)
              when ENC_PRIMITIVE
                decode_primitive_slice(node.children, node_bufs, dtype, row_count, start_row, slice_len, registry, all_buffers, pool)
              when ENC_VARBINVIEW
                decode_varbinview(node.children, node_bufs, dtype, row_count, registry, all_buffers, pool, start_row: start_row, slice_len: slice_len)
              when ENC_FSST
                decode_fsst(node.metadata, node.children, node_bufs, dtype, row_count, registry, all_buffers, pool, start_row: start_row, slice_len: slice_len, fsst_cache_key: fsst_cache_key, execution_context: execution_context)
              when ENC_ONPAIR
                decode_onpair(node.metadata, node.children, node_bufs, dtype, row_count, Source.new(registry, all_buffers, pool), start: start_row, count: slice_len)
              when ENC_FL_BITPACKED
                decode_fl_bitpacked_slice(node.metadata, node.children, node_bufs, dtype, row_count, start_row, slice_len, registry, all_buffers, pool)
              when ENC_FL_FOR
                decode_fl_for_slice(node.metadata, node.children, dtype, row_count, start_row, slice_len, registry, all_buffers, pool)
              when ENC_ALP
                decode_alp_slice(node.metadata, node.children, dtype, row_count, start_row, slice_len, registry, all_buffers, pool)
              when ENC_FL_DELTA
                decode_fl_delta_slice(node.metadata, node.children, dtype, row_count, start_row, slice_len, registry, all_buffers, pool)
              when ENC_DICT
                decode_dict(node.metadata, node.children, dtype, row_count, registry, all_buffers, pool, start_row: start_row, slice_len: slice_len, preserve_dictionary: preserve_dictionary)
              else
                nil
              end
        arr.try { |a| check_kind(a, dtype) }
      end

      # =======================================================================
      # Vortex 0.76.0 Spec-Compliant Cascading Encoder
      # =======================================================================
      def encode_node(
        col : Arrow::ColumnArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool = Arrow::MemoryPool.default,
        execution_context : Fiber::ExecutionContext? = nil,
        allow_owned_buffers : Bool = false,
        mask : Arrow::ValidityBitmap? = nil,
      ) : ArrayNode
        # A column that cannot have nulls has none in the file, not even in rows that `mask`,
        # the validity of its parents, hides.
        if !dtype.nullable? && !dtype.storage_dtype.tag.union? && nulls?(col)
          plain = without_nulls(col, dtype, mask, pool)
          begin
            return encode_node(plain, dtype, registry, buffers, strategy, depth, pool, execution_context, mask: mask)
          ensure
            plain.release
          end
        end
        len = col.length

        # Extension types wrap storage in `vortex.ext`
        if dtype.tag.extension?
          storage_dt = dtype.storage_dtype
          if dtype.uuid? && col.is_a?(Arrow::FixedSizeBinaryArray)
            inner = encode_uuids(col, storage_dt, registry, buffers)
          else
            inner = encode_node(col, storage_dt, registry, buffers, strategy, depth, pool, execution_context, allow_owned_buffers: allow_owned_buffers, mask: mask)
          end
          return ArrayNode.new(registry.intern(ENC_EXT), children: [inner])
        end

        # ConstantArray fast path
        if col.is_a?(Arrow::ConstantArray)
          if scalar = extract_scalar(col.value, 0, dtype)
            return encode_constant_scalar(scalar, registry, buffers)
          end
          repeated = Arrow::Kernels.materialize_constant(col, pool)
          begin
            return encode_node(repeated, dtype, registry, buffers, strategy, depth, pool, execution_context, mask: mask)
          ensure
            repeated.release
          end
        end

        # Arrays that Vortex, or this strategy, has no counterpart for are rewritten first.
        if rewritten = rewrite_layout(col, strategy, pool)
          begin
            return encode_node(rewritten, dtype, registry, buffers, strategy, depth, pool, execution_context, mask: mask)
          ensure
            rewritten.release
          end
        end

        # Pre-encoded DictionaryArray -> native `vortex.dict`
        if col.is_a?(Arrow::DictionaryArray)
          codes_buf = Arrow::AlignedBuffer.allocate(len.to_i64 * 4_i64, pool: pool, zero: false)
          codes_ptr = codes_buf.as_ptr(UInt32)
          has_nulls = col.null_count > 0
          if has_nulls
            len.times { |i| codes_ptr[i] = col.null?(i) ? 0_u32 : col.key_at(i).to_u32 }
          else
            len.times { |i| codes_ptr[i] = col.key_at(i).to_u32 }
          end
          codes_val = col.validity.try(&.retain)
          codes_col = Arrow::UInt32Array.new(codes_buf, len, codes_val)
          begin
            codes_dt = DType.primitive(PType::U32, nullable: !codes_val.nil?)
            codes_node = encode_dict_codes_u32(codes_col, col.values.length, codes_dt, registry, buffers, strategy, pool)
            vals_node = encode_masked(col.values, dtype, registry, buffers, strategy, depth + 1, pool) do
              used = Array(Bool).new(col.values.length, false)
              len.times { |i| used[codes_ptr[i]] = true if col.valid?(i) }
              Arrow::ValidityBitmap.from_bools(used, pool: pool)
            end
            mw = Proto::Writer.new
            mw.write_u32(1, col.values.length.to_u32)
            mw.write_u32(2, PType::U32.value.to_u32)
            mw.write_bool(3, !codes_val.nil?)
            return ArrayNode.new(registry.intern(ENC_DICT), mw.to_slice, children: [codes_node, vals_node])
          ensure
            codes_col.release
          end
        end

        if col.is_a?(Arrow::NullColumnArray)
          return ArrayNode.new(registry.intern(ENC_NULL))
        end

        # 1. Constant / All-null check
        if !strategy.canonical? && len > 0
          if node = try_encode_constant(col, dtype, registry, buffers)
            return node
          end
        end

        return encode_small_decimal(col, dtype, registry, buffers, strategy, depth, pool) if dtype.tag.decimal? && col.is_a?(Arrow::Int32Array | Arrow::Int64Array)

        # 2. Dispatch by column class
        case col
        when Arrow::ListArray
          encode_list(col, dtype, registry, buffers, strategy, depth, pool, mask)
        when Arrow::StructArray
          encode_struct(col, dtype, registry, buffers, strategy, depth, pool, mask)
        when Arrow::MapArray
          encode_map(col, dtype, registry, buffers, strategy, depth, pool, mask)
        when Arrow::FixedSizeListArray
          encode_fixed_size_list(col, dtype, registry, buffers, strategy, depth, pool, mask)
        when Arrow::ListViewArray
          encode_list_view(col, dtype, registry, buffers, strategy, depth, pool)
        when Arrow::UnionArray
          encode_union(col, dtype, registry, buffers, strategy, depth, pool, mask)
        when Arrow::RunEndEncodedArray
          encode_run_ends(col, dtype, registry, buffers, strategy, depth, pool)
        when Arrow::FixedSizeBinaryArray
          encode_fixed_size_binary(col, registry, buffers)
        when Arrow::BooleanArray
          if !strategy.canonical? && depth < MAX_CASCADE_DEPTH && len >= 16 && col.null_count == 0
            if node = try_encode_runend_bool(col, dtype, registry, buffers, strategy, depth, pool)
              return node
            end
          end
          encode_bool(col, registry, buffers)
        when Arrow::Utf8ViewArray
          if !strategy.canonical? && depth < MAX_CASCADE_DEPTH && len >= 8
            if node = try_encode_runend_utf8(col, dtype, registry, buffers, strategy, depth, pool)
              return node
            end
            if node = try_encode_dict_utf8(col, dtype, registry, buffers, strategy, depth, pool)
              return node
            end
            if node = try_encode_fsst_utf8(col, dtype, registry, buffers, strategy, depth, pool, execution_context, allow_owned_buffers: allow_owned_buffers)
              return node
            end
            if strategy.compact?
              if node = try_encode_zstd_utf8(col, dtype, registry, buffers)
                return node
              end
            end
          end
          encode_varbinview(col, registry, buffers)
        when Arrow::BinaryViewArray
          encode_varbinview(col, registry, buffers)
        when Arrow::Decimal128Array
          encode_decimal(col, 4_u8, registry, buffers)
        when Arrow::Int256Array
          encode_decimal(col, 5_u8, registry, buffers)
        when Arrow::Float16Array
          or_pco(col, PType::F16, registry, buffers, strategy) do
            encode_primitive(col, Arrow::Float16, PType::F16, registry, buffers)
          end
        when Arrow::Int8Array
          or_pco(col, PType::I8, registry, buffers, strategy) do
            encode_int_cascade(col, Int8, UInt8, PType::I8, dtype, registry, buffers, strategy, depth, pool)
          end
        when Arrow::Int16Array
          or_pco(col, PType::I16, registry, buffers, strategy) do
            encode_int_cascade(col, Int16, UInt16, PType::I16, dtype, registry, buffers, strategy, depth, pool)
          end
        when Arrow::Int32Array
          or_pco(col, PType::I32, registry, buffers, strategy) do
            encode_int_cascade(col, Int32, UInt32, PType::I32, dtype, registry, buffers, strategy, depth, pool)
          end
        when Arrow::Int64Array
          or_pco(col, PType::I64, registry, buffers, strategy) do
            encode_int_cascade(col, Int64, UInt64, PType::I64, dtype, registry, buffers, strategy, depth, pool)
          end
        when Arrow::UInt8Array
          or_pco(col, PType::U8, registry, buffers, strategy) do
            encode_int_cascade(col, UInt8, UInt8, PType::U8, dtype, registry, buffers, strategy, depth, pool)
          end
        when Arrow::UInt16Array
          or_pco(col, PType::U16, registry, buffers, strategy) do
            encode_int_cascade(col, UInt16, UInt16, PType::U16, dtype, registry, buffers, strategy, depth, pool)
          end
        when Arrow::UInt32Array
          or_pco(col, PType::U32, registry, buffers, strategy) do
            encode_int_cascade(col, UInt32, UInt32, PType::U32, dtype, registry, buffers, strategy, depth, pool)
          end
        when Arrow::UInt64Array
          or_pco(col, PType::U64, registry, buffers, strategy) do
            encode_int_cascade(col, UInt64, UInt64, PType::U64, dtype, registry, buffers, strategy, depth, pool)
          end
        when Arrow::Float32Array
          or_pco(col, PType::F32, registry, buffers, strategy) do
            encode_float_cascade(col, Float32, PType::F32, dtype, registry, buffers, strategy, depth, pool)
          end
        when Arrow::Float64Array
          or_pco(col, PType::F64, registry, buffers, strategy) do
            encode_float_cascade(col, Float64, PType::F64, dtype, registry, buffers, strategy, depth, pool)
          end
        else
          raise UnsupportedError.new("Vortex encoder does not support #{col.class}")
        end
      ensure
        Arrow.keep_alive(codes_buf)
      end

      # Encodes dictionary `UInt32` codes directly via FastLanes bitpacking (never
      # recursively re-dictionary-encoding the codes!).
      private def encode_dict_codes_u32(
        codes_col : Arrow::UInt32Array,
        unique_count : Int32,
        codes_dt : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        pool : Arrow::MemoryPool,
      ) : ArrayNode
        if !strategy.canonical? && codes_col.length > 0
          if node = try_encode_for_fastlanes(codes_col, UInt32, UInt32, PType::U32, codes_dt, registry, buffers)
            return node
          end
        end
        encode_primitive(codes_col, UInt32, PType::U32, registry, buffers)
      end

      # Encodes narrow dictionary codes (UInt8/UInt16/UInt32 based on `unique_count`)
      # directly via FastLanes bitpacking, returning `{codes_ptype, codes_node}`.
      private def encode_dict_codes_narrow(
        codes_buf : Arrow::AlignedBuffer,
        len : Int32,
        unique_count : Int32,
        codes_val : Arrow::ValidityBitmap?,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        pool : Arrow::MemoryPool,
      ) : {PType, ArrayNode}
        has_nulls = !codes_val.nil?
        src_ptr = codes_buf.as_ptr(UInt32)

        if unique_count <= 256
          nbuf = Arrow::AlignedBuffer.allocate(len.to_i64, pool: pool, zero: false)
          nptr = nbuf.as_ptr(UInt8)
          len.times { |i| nptr[i] = src_ptr[i].to_u8! }
          ncol = Arrow::UInt8Array.new(nbuf, len, codes_val.try(&.retain))
          begin
            ndt = DType.primitive(PType::U8, nullable: has_nulls)
            node = if !strategy.canonical? && len > 0
                     try_encode_for_fastlanes(ncol, UInt8, UInt8, PType::U8, ndt, registry, buffers) ||
                       encode_primitive(ncol, UInt8, PType::U8, registry, buffers)
                   else
                     encode_primitive(ncol, UInt8, PType::U8, registry, buffers)
                   end
            return {PType::U8, node}
          ensure
            ncol.release
          end
        elsif unique_count <= 65_536
          nbuf = Arrow::AlignedBuffer.allocate(len.to_i64 * 2_i64, pool: pool, zero: false)
          nptr = nbuf.as_ptr(UInt16)
          len.times { |i| nptr[i] = src_ptr[i].to_u16! }
          ncol = Arrow::UInt16Array.new(nbuf, len, codes_val.try(&.retain))
          begin
            ndt = DType.primitive(PType::U16, nullable: has_nulls)
            node = if !strategy.canonical? && len > 0
                     try_encode_for_fastlanes(ncol, UInt16, UInt16, PType::U16, ndt, registry, buffers) ||
                       encode_primitive(ncol, UInt16, PType::U16, registry, buffers)
                   else
                     encode_primitive(ncol, UInt16, PType::U16, registry, buffers)
                   end
            return {PType::U16, node}
          ensure
            ncol.release
          end
        else
          ncol = Arrow::UInt32Array.new(codes_buf.retain, len, codes_val.try(&.retain))
          begin
            ndt = DType.primitive(PType::U32, nullable: has_nulls)
            node = encode_dict_codes_u32(ncol, unique_count, ndt, registry, buffers, strategy, pool)
            return {PType::U32, node}
          ensure
            ncol.release
          end
        end
      ensure
        Arrow.keep_alive(codes_buf)
      end

      private def encode_validity_child(
        col : Arrow::ColumnArray,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
      ) : ArrayNode?
        nc = col.null_count
        return nil if nc == 0
        if nc == col.length
          return encode_constant_scalar(VortexScalar.from_bool(false), registry, buffers)
        end
        len = col.length
        byte_len = (len + 7) // 8
        bmp = Bytes.new(byte_len, 0_u8)
        len.times { |i| bmp[i >> 3] |= (1_u8 << (i & 7)) if col.valid?(i) }
        bi = add_buffer(buffers, bmp, 0_u8)
        ArrayNode.new(registry.intern(ENC_BOOL), buffers: [bi])
      end

      private def encode_constant_scalar(scalar : VortexScalar, registry : EncodingRegistry, buffers : Array(BufferEntry)) : ArrayNode
        bi = add_buffer(buffers, scalar.to_proto, 0_u8)
        ArrayNode.new(registry.intern(ENC_CONSTANT), buffers: [bi])
      end

      private def try_encode_constant(
        col : Arrow::ColumnArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
      ) : ArrayNode?
        len = col.length
        # The nulls of a union are those of its children, and there may be several of them.
        return nil if len < 2 || dtype.tag.union?
        if col.null_count == len
          return encode_constant_scalar(VortexScalar.null, registry, buffers)
        end
        return nil if col.null_count > 0
        if dtype.tag.decimal? && col.is_a?(Arrow::Int32Array | Arrow::Int64Array)
          same = col.is_a?(Arrow::Int32Array) ? all_same_prim?(col) : all_same_prim?(col.as(Arrow::Int64Array))
          return same ? extract_scalar(col, 0, dtype).try { |sc| encode_constant_scalar(sc, registry, buffers) } : nil
        end

        case col
        when Arrow::BooleanArray
          first = col.raw_value(0)
          (1...len).each { |i| return nil if col.raw_value(i) != first }
          encode_constant_scalar(VortexScalar.from_bool(first), registry, buffers)
        when Arrow::Utf8ViewArray
          first = col.raw_bytes(0)
          (1...len).each { |i| return nil if col.raw_bytes(i) != first }
          sc = dtype.tag.binary? ? VortexScalar.from_bytes(copy_slice(first)) : VortexScalar.from_string(String.new(first))
          encode_constant_scalar(sc, registry, buffers)
        when Arrow::BinaryViewArray
          first = col.raw_bytes(0)
          (1...len).each { |i| return nil if col.raw_bytes(i) != first }
          encode_constant_scalar(VortexScalar.from_bytes(copy_slice(first)), registry, buffers)
        when Arrow::Decimal128Array
          ptr = col.values_ptr
          first = ptr[0]
          (1...len).each { |i| return nil if ptr[i] != first }
          encode_constant_scalar(VortexScalar.from_bytes(encode_i128_le(first)), registry, buffers)
        when Arrow::Int256Array
          all_same_prim?(col) ? encode_constant_scalar(VortexScalar.from_bytes(encode_i256_le(col.values_ptr[0])), registry, buffers) : nil
        when Arrow::Float16Array
          all_same_prim?(col) ? extract_scalar(col, 0, dtype).try { |sc| encode_constant_scalar(sc, registry, buffers) } : nil
        when Arrow::FixedSizeBinaryArray
          first = col.raw_bytes(0)
          (1...len).each { |i| return nil if col.raw_bytes(i) != first }
          encode_constant_scalar(VortexScalar.from_bytes(copy_slice(first)), registry, buffers)
        when Arrow::Int8Array    then all_same_prim?(col) ? encode_constant_scalar(VortexScalar.from_i64(col.values_ptr[0].to_i64), registry, buffers) : nil
        when Arrow::Int16Array   then all_same_prim?(col) ? encode_constant_scalar(VortexScalar.from_i64(col.values_ptr[0].to_i64), registry, buffers) : nil
        when Arrow::Int32Array   then all_same_prim?(col) ? encode_constant_scalar(VortexScalar.from_i64(col.values_ptr[0].to_i64), registry, buffers) : nil
        when Arrow::Int64Array   then all_same_prim?(col) ? encode_constant_scalar(VortexScalar.from_i64(col.values_ptr[0]), registry, buffers) : nil
        when Arrow::UInt8Array   then all_same_prim?(col) ? encode_constant_scalar(VortexScalar.from_u64(col.values_ptr[0].to_u64), registry, buffers) : nil
        when Arrow::UInt16Array  then all_same_prim?(col) ? encode_constant_scalar(VortexScalar.from_u64(col.values_ptr[0].to_u64), registry, buffers) : nil
        when Arrow::UInt32Array  then all_same_prim?(col) ? encode_constant_scalar(VortexScalar.from_u64(col.values_ptr[0].to_u64), registry, buffers) : nil
        when Arrow::UInt64Array  then all_same_prim?(col) ? encode_constant_scalar(VortexScalar.from_u64(col.values_ptr[0]), registry, buffers) : nil
        when Arrow::Float32Array then all_same_prim?(col) ? encode_constant_scalar(VortexScalar.from_f32(col.values_ptr[0]), registry, buffers) : nil
        when Arrow::Float64Array then all_same_prim?(col) ? encode_constant_scalar(VortexScalar.from_f64(col.values_ptr[0]), registry, buffers) : nil
        else                          nil
        end
      ensure
        Arrow.keep_alive(col)
      end

      private def all_same_prim?(col : Arrow::PrimitiveArray(T)) : Bool forall T
        ptr = col.values_ptr
        first = ptr[0]
        if first.is_a?(Float32) || first.is_a?(Float64) || first.is_a?(Arrow::Float16)
          return false if first.nan?
        end
        (1...col.length).each { |i| return false unless bits_eq?(ptr[i], first) }
        true
      ensure
        Arrow.keep_alive(col)
      end

      # Detects exact non-overflowing arithmetic progressions `base + i * mult`
      # and emits compact 0-buffer `vortex.sequence`. Rejects non-sequences in O(1).
      private def try_encode_sequence(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        ptype : PType,
        registry : EncodingRegistry,
      ) : ArrayNode? forall T
        len = col.length
        return nil if len < FastLanes::CHUNK || col.null_count > 0
        ptr = col.values_ptr
        v0 = ptr[0]
        v1 = ptr[1]
        return nil if v1 == v0

        {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
          b = v0.to_i128
          m = v1.to_i128 - b
          return nil if m == 0_i128 || m < T::MIN.to_i128 || m > T::MAX.to_i128
          # Fast O(1) rejection on element 2 and last element before full scan
          return nil if (ptr[2].to_i128 - v1.to_i128) != m
          last_expected = b + (len - 1).to_i128 * m
          return nil if last_expected < T::MIN.to_i128 || last_expected > T::MAX.to_i128
          return nil if ptr[len - 1].to_i128 != last_expected

          step = m.to_i64
          expected = v1.to_i64
          i = 2
          while i < len
            expected &+= step
            return nil if ptr[i].to_i64 != expected
            i += 1
          end

          mw = Proto::Writer.new
          mw.write_bytes(1, VortexScalar.from_i64(v0.to_i64).to_proto)
          mw.write_bytes(2, VortexScalar.from_i64(step).to_proto)
          ArrayNode.new(registry.intern(ENC_SEQUENCE), mw.to_slice)
        {% else %}
          return nil if v1 < v0
          b = v0.to_u128
          m = v1.to_u128 - b
          return nil if m == 0_u128 || m > T::MAX.to_u128
          return nil if ptr[2] < v1 || (ptr[2].to_u128 - v1.to_u128) != m
          last_expected = b + (len - 1).to_u128 * m
          return nil if last_expected > T::MAX.to_u128
          return nil if ptr[len - 1].to_u128 != last_expected

          step = m.to_u64
          expected = v1.to_u64
          i = 2
          while i < len
            expected &+= step
            return nil if ptr[i].to_u64 != expected
            i += 1
          end

          mw = Proto::Writer.new
          mw.write_bytes(1, VortexScalar.from_u64(v0.to_u64).to_proto)
          mw.write_bytes(2, VortexScalar.from_u64(step).to_proto)
          ArrayNode.new(registry.intern(ENC_SEQUENCE), mw.to_slice)
        {% end %}
      ensure
        Arrow.keep_alive(col)
      end

      private def encode_int_cascade(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        ut : UT.class,
        ptype : PType,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode forall T, UT
        len = col.length
        if !strategy.canonical? && depth < MAX_CASCADE_DEPTH && len >= 8
          if col.null_count == 0
            if node = try_encode_sequence(col, t, ptype, registry)
              return node
            end
            if node = try_encode_runend_prim(col, t, dtype, registry, buffers, strategy, depth, pool)
              return node
            end
          else
            # Nullable run-heavy columns: FastLanes RLE supports nulls cleanly via fill-forward + validity!
            if node = try_encode_fl_rle(col, t, ptype, dtype, registry, buffers, strategy, depth, pool)
              return node
            end
          end

          # Single fast min/max scan to determine FoR+BitPacked width up-front:
          # when FoR bit-width is already <= 16 (e.g. group_id in 0..99), FoR+BitPacked
          # beats Dict on size, write speed, AND read speed (no hashing, no dict gather).
          min_v, max_v = compute_prim_min_max(col, preserve_null_slots: false)
          for_bw = if !min_v.nil? && !max_v.nil?
                     bit_width_u64(unsigned_delta(max_v, min_v))
                   else
                     sizeof(T) * 8
                   end

          if col.null_count == 0 && sizeof(T) >= 2 && for_bw > 16
            if node = try_encode_dict_prim(col, t, dtype, registry, buffers, strategy, depth, pool)
              return node
            end
          end
          if for_bw >= 12
            if node = try_encode_fl_delta(col, t, ut, ptype, dtype, registry, buffers, strategy, depth, pool)
              return node
            end
          end
          if !min_v.nil? && !max_v.nil?
            if node = try_encode_for_fastlanes(col, t, ut, ptype, dtype, registry, buffers, pre_min: min_v, pre_max: max_v)
              return node
            end
          end
          if strategy.compact? && len >= 64
            if node = try_encode_zstd_prim(col, t, ptype, registry, buffers)
              return node
            end
          end
        end
        encode_primitive(col, t, ptype, registry, buffers)
      ensure
        Arrow.keep_alive(col)
      end

      @[AlwaysInline]
      private def compute_prim_min_max(col : Arrow::PrimitiveArray(T), preserve_null_slots : Bool = false) : {T?, T?} forall T
        len = col.length
        return {nil, nil} if len == 0
        ptr = col.values_ptr
        if preserve_null_slots || col.null_count == 0
          mn = ptr[0]
          mx = mn
          i = 1
          while i < len
            v = ptr[i]
            mn = v if v < mn
            mx = v if v > mx
            i += 1
          end
          return {mn, mx}
        end
        mn_n : T? = nil
        mx_n : T? = nil
        len.times do |i|
          next if col.null?(i)
          v = ptr[i]
          mn_n = v if mn_n.nil? || v < mn_n
          mx_n = v if mx_n.nil? || v > mx_n
        end
        {mn_n, mx_n}
      ensure
        Arrow.keep_alive(col)
      end

      private def encode_float_cascade(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        ptype : PType,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode forall T
        len = col.length
        if !strategy.canonical? && depth < MAX_CASCADE_DEPTH && len >= 8
          if col.null_count == 0
            if node = try_encode_runend_prim(col, t, dtype, registry, buffers, strategy, depth, pool)
              return node
            end
            if node = try_encode_dict_prim(col, t, dtype, registry, buffers, strategy, depth, pool)
              return node
            end
          else
            if node = try_encode_fl_rle(col, t, ptype, dtype, registry, buffers, strategy, depth, pool)
              return node
            end
          end
          if len >= 16
            if node = try_encode_alp(col, t, ptype, dtype, registry, buffers, strategy, depth, pool)
              return node
            end
          end
          if strategy.compact? && len >= 64
            if node = try_encode_zstd_prim(col, t, ptype, registry, buffers)
              return node
            end
          end
        end
        encode_primitive(col, t, ptype, registry, buffers)
      end

      # Under the Compact strategy, replaces the node the block encodes by `vortex.pco` if that
      # is at least 5% smaller. Anything less is not worth the slower decoding.
      private def or_pco(
        col : Arrow::PrimitiveArray(T),
        ptype : PType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        & : -> ArrayNode
      ) : ArrayNode forall T
        start = buffers.size
        node = yield
        return node unless strategy.compact? && sizeof(T) >= 2 && col.length >= 64
        limit = encoded_size(buffers, start) * 95 // 100
        return node if limit < 64

        chunks = pco_chunks(col, ptype)
        return node if chunks.sum(0_i64, &.size) + (col.null_count > 0 ? col.length // 8 : 0) >= limit
        drop_buffers(buffers, start)
        encode_pco(col, chunks, registry, buffers)
      end

      # Compresses the valid values of `col`.
      private def pco_chunks(col : Arrow::PrimitiveArray(T), ptype : PType) : Array(PcoCodec::EncodedChunk) forall T
        values = col.values_ptr
        count = col.length
        if col.null_count > 0
          count -= col.null_count
          valid = Slice(T).new(count, T.zero)
          at = 0
          col.length.times do |i|
            next if col.null?(i)
            valid[at] = values[i]
            at += 1
          end
          values = valid.to_unsafe
        end
        PcoCodec.compress(ptype, values.as(Pointer(UInt8)), count)
      ensure
        Arrow.keep_alive(col)
      end

      # Encodes `col` as `vortex.pco`, which stores no nulls.
      def encode_pco(
        col : Arrow::PrimitiveArray(T),
        ptype : PType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
      ) : ArrayNode forall T
        encode_pco(col, pco_chunks(col, ptype), registry, buffers)
      end

      private def encode_pco(
        col : Arrow::ColumnArray,
        chunks : Array(PcoCodec::EncodedChunk),
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
      ) : ArrayNode
        meta = Proto::Writer.new
        meta.write_bytes(1, PcoCodec::HEADER)
        chunks.each do |chunk|
          info = Proto::Writer.new
          chunk.pages.each do |count, _|
            page = Proto::Writer.new
            page.write_u32(1, count.to_u32)
            info.write_bytes(1, page.to_slice)
          end
          meta.write_bytes(2, info.to_slice)
        end
        indices = chunks.map { |chunk| add_buffer(buffers, chunk.meta, 0_u8) }
        chunks.each do |chunk|
          chunk.pages.each { |_, body| indices << add_buffer(buffers, body, 0_u8) }
        end
        children = [] of ArrayNode
        if validity = encode_validity_child(col, registry, buffers)
          children << validity
        end
        ArrayNode.new(registry.intern(ENC_PCO), meta.to_slice, children: children, buffers: indices)
      end

      # Spec-compliant `fastlanes.for` wrapping `fastlanes.bitpacked` (exact FastLanes 1024-elem layout!).
      private def try_encode_for_fastlanes(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        ut : UT.class,
        ptype : PType,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        preserve_null_slots : Bool = false,
        pre_min : T? = nil,
        pre_max : T? = nil,
      ) : ArrayNode? forall T, UT
        len = col.length
        return nil if len == 0
        ptr = col.values_ptr
        has_nulls = !preserve_null_slots && col.null_count > 0

        min_v, max_v = if !pre_min.nil? && !pre_max.nil?
                         {pre_min, pre_max}
                       else
                         compute_prim_min_max(col, preserve_null_slots: preserve_null_slots)
                       end
        return nil if min_v.nil? || max_v.nil?

        max_delta = unsigned_delta(max_v, min_v)
        # Signed FastLanes bitpacked stores non-negative values in [0, 2^(T-1)-1]
        max_allowed_bits = ptype.signed_int? ? (sizeof(T) * 8 - 1) : (sizeof(T) * 8)
        bw = bit_width_u64(max_delta)
        return nil if bw >= max_allowed_bits

        num_chunks = (len + FastLanes::CHUNK - 1) // FastLanes::CHUNK
        packed_bytes = num_chunks * 128 * bw
        raw_bytes = len * sizeof(T)
        # Only use FastLanes if it actually saves bytes over canonical Primitive!
        return nil if packed_bytes >= raw_bytes

        packed = Bytes.new(packed_bytes, 0_u8)
        chunk_arr = uninitialized StaticArray(UT, 1024)
        chunk_buf = Slice.new(chunk_arr.to_unsafe, FastLanes::CHUNK)
        chunk_ptr = chunk_arr.to_unsafe
        is_zero_min = min_v == T.zero

        num_chunks.times do |c|
          base_i = c * FastLanes::CHUNK
          n = Math.min(FastLanes::CHUNK, len - base_i)
          if n < FastLanes::CHUNK || has_nulls
            chunk_buf.fill(UT.zero)
          end
          if !has_nulls
            if is_zero_min
              k = 0
              while k < n
                chunk_ptr[k] = reinterpret_to_unsigned(ptr[base_i + k], UT)
                k += 1
              end
            else
              k = 0
              while k < n
                chunk_ptr[k] = cast_unsigned(unsigned_delta(ptr[base_i + k], min_v), UT)
                k += 1
              end
            end
          else
            n.times do |k|
              idx = base_i + k
              unless col.null?(idx)
                chunk_ptr[k] = cast_unsigned(unsigned_delta(ptr[idx], min_v), UT)
              end
            end
          end
          FastLanes.pack_chunk(chunk_buf, bw, UT, packed, c * 128 * bw)
        end

        bi = add_buffer(buffers, packed, align_exp_for(sizeof(T)))
        bp_children = [] of ArrayNode
        if vc = encode_validity_child(col, registry, buffers)
          bp_children << vc
        end

        bp_meta = Proto::Writer.new
        bp_meta.write_u32(1, bw.to_u32)
        bp_node = ArrayNode.new(registry.intern(ENC_FL_BITPACKED), bp_meta.to_slice, children: bp_children, buffers: [bi])

        # If min_v == 0, no FoR wrapper needed!
        if min_v == T.zero
          return bp_node
        end

        ref_scalar = ptype.signed_int? ? VortexScalar.from_i64(min_v.to_i64) : VortexScalar.from_u64(min_v.to_u64)
        ArrayNode.new(registry.intern(ENC_FL_FOR), ref_scalar.to_proto, children: [bp_node])
      ensure
        Arrow.keep_alive(col)
      end

      # Public direct encoder for `fastlanes.delta` (1024-element transposed delta chunks).
      def encode_fl_delta(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        ut : UT.class,
        ptype : PType,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy = CompressionStrategy::Auto,
        depth : Int32 = 0,
        pool : Arrow::MemoryPool = Arrow::MemoryPool.default,
      ) : ArrayNode forall T, UT
        len = col.length
        return encode_primitive(col, t, ptype, registry, buffers) if len == 0
        t_bits = sizeof(T) * 8
        lanes = FastLanes::CHUNK // t_bits
        num_chunks = (len + FastLanes::CHUNK - 1) // FastLanes::CHUNK
        padded_len = num_chunks * FastLanes::CHUNK
        bases_len = num_chunks * lanes

        ptr = col.values_ptr
        has_nulls = col.null_count > 0

        bases_buf = Arrow::AlignedBuffer.allocate(bases_len.to_i64 * sizeof(T), pool: pool, zero: false)
        deltas_buf = begin
          Arrow::AlignedBuffer.allocate(padded_len.to_i64 * sizeof(T), pool: pool, zero: false)
        rescue ex
          bases_buf.release
          raise ex
        end

        begin
          bases_slice = Slice.new(bases_buf.as_ptr(UT), bases_len)
          deltas_slice = Slice.new(deltas_buf.as_ptr(UT), padded_len)

          if !has_nulls
            # Zero-copy fast path: read full 1024-element chunks straight from `col.values_ptr`
            # without allocating or copying an intermediate `filled_buf`!
            in_u_ptr = ptr.as(Pointer(UT))
            full_chunks = len // FastLanes::CHUNK
            full_chunks.times do |c|
              chunk_in = Slice.new(in_u_ptr + c * FastLanes::CHUNK, FastLanes::CHUNK)
              FastLanes.delta_chunk(chunk_in, bases_slice, c * lanes, deltas_slice, c * FastLanes::CHUNK, UT)
            end
            if full_chunks < num_chunks
              tail_tmp = uninitialized StaticArray(UT, 1024)
              tail_ptr = tail_tmp.to_unsafe
              base_i = full_chunks * FastLanes::CHUNK
              rem = len - base_i
              Arrow::AlignedLibC.memcpy(tail_ptr.as(Void*), (in_u_ptr + base_i).as(Void*), (rem * sizeof(UT)).to_u64) if rem > 0
              last_v = rem > 0 ? tail_ptr[rem - 1] : UT.zero
              k = rem
              while k < FastLanes::CHUNK
                tail_ptr[k] = last_v
                k += 1
              end
              FastLanes.delta_chunk(Slice.new(tail_ptr, FastLanes::CHUNK), bases_slice, full_chunks * lanes, deltas_slice, full_chunks * FastLanes::CHUNK, UT)
            end
          else
            first_valid = UT.zero
            len.times do |i|
              unless col.null?(i)
                first_valid = reinterpret_to_unsigned(ptr[i], UT)
                break
              end
            end
            chunk_tmp = uninitialized StaticArray(UT, 1024)
            tmp_ptr = chunk_tmp.to_unsafe
            tmp_slice = Slice.new(tmp_ptr, FastLanes::CHUNK)
            last_v = first_valid
            num_chunks.times do |c|
              base_i = c * FastLanes::CHUNK
              rem = Math.min(FastLanes::CHUNK, len - base_i)
              k = 0
              while k < rem
                idx = base_i + k
                if col.null?(idx)
                  tmp_ptr[k] = last_v
                else
                  last_v = reinterpret_to_unsigned(ptr[idx], UT)
                  tmp_ptr[k] = last_v
                end
                k += 1
              end
              while k < FastLanes::CHUNK
                tmp_ptr[k] = last_v
                k += 1
              end
              FastLanes.delta_chunk(tmp_slice, bases_slice, c * lanes, deltas_slice, c * FastLanes::CHUNK, UT)
            end
          end
        rescue ex
          bases_buf.release
          deltas_buf.release
          raise ex
        end

        transposed_val = if cv = col.validity
                           FastLanes.transpose_bits(cv, len, padded_len, pool)
                         else
                           nil
                         end

        bases_col = Arrow::PrimitiveArray(T).new(bases_buf, bases_len, nil, col.data_type)
        deltas_col = Arrow::PrimitiveArray(T).new(deltas_buf, padded_len, transposed_val, col.data_type)
        begin
          bases_node = encode_node(bases_col, dtype.with_nullability(false), registry, buffers, strategy, depth + 1, pool)
          # FastLanes Delta's cumulative sum (`undelta`) reads EVERY delta lane value
          # including null positions, so nullable `deltas_col` MUST preserve exact values
          # at null slots (lossy-at-nulls encoders like RLE/Dict would corrupt later rows!).
          deltas_node = if transposed_val
                          (!strategy.canonical? ? try_encode_for_fastlanes(deltas_col, t, ut, ptype, dtype, registry, buffers, preserve_null_slots: true) : nil) ||
                            encode_primitive(deltas_col, t, ptype, registry, buffers)
                        else
                          (!strategy.canonical? ? try_encode_for_fastlanes(deltas_col, t, ut, ptype, dtype, registry, buffers) : nil) ||
                            encode_node(deltas_col, dtype, registry, buffers, strategy, depth + 1, pool)
                        end
          mw = Proto::Writer.new
          mw.write_u64(1, padded_len.to_u64)
          # offset = 0 (field 2 omitted when 0)
          ArrayNode.new(registry.intern(ENC_FL_DELTA), mw.to_slice, children: [bases_node, deltas_node])
        ensure
          bases_col.release
          deltas_col.release
        end
      ensure
        Arrow.keep_alive(col)
      end

      # Vortex 0.78 moved the validity of `fastlanes.delta` out of the deltas child, so a
      # nullable delta array is only readable by one side of that change. `vortex.masked`
      # over a dense delta array is understood by both.
      private def encode_masked_fl_delta(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        ut : UT.class,
        ptype : PType,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode forall T, UT
        ptr = col.values_ptr
        last = ptr[(0...col.length).find! { |i| col.valid?(i) }]
        filled = fill_buffer(T, col.length, pool) do |dst|
          col.length.times do |i|
            last = ptr[i] if col.valid?(i)
            dst[i] = last
          end
        end
        dense = Arrow::PrimitiveArray(T).new(filled, col.length, nil, col.data_type)
        begin
          delta = encode_fl_delta(dense, t, ut, ptype, dtype.with_nullability(false), registry, buffers, strategy, depth, pool)
        ensure
          dense.release
        end
        validity = encode_validity_child(col, registry, buffers).not_nil!
        ArrayNode.new(registry.intern(ENC_MASKED), children: [delta, validity])
      ensure
        Arrow.keep_alive(col)
      end

      private def try_encode_fl_delta(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        ut : UT.class,
        ptype : PType,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode? forall T, UT
        len = col.length
        return nil if sizeof(T) < 4
        min_len = strategy.compact? ? 64 : FastLanes::CHUNK
        return nil if len < min_len

        ptr = col.values_ptr
        min_v : T? = nil
        max_v : T? = nil
        prev_u : UInt64? = nil
        max_step = 0_u64
        non_mono = 0

        # Sample or scan first min(len, 2048) elements to evaluate monotonicity & delta bit-width
        sample_n = Math.min(len, 2048)
        sample_n.times do |i|
          next if col.null?(i)
          v = ptr[i]
          min_v = v if min_v.nil? || v < min_v
          max_v = v if max_v.nil? || v > max_v
          u = reinterpret_to_unsigned(v, UT).to_u64
          if p = prev_u
            if u < p
              non_mono += 1
              return nil if non_mono > sample_n // 32
            else
              d = u &- p
              max_step = d if d > max_step
            end
          end
          prev_u = u
        end
        return nil if min_v.nil? || max_v.nil?

        # Compute full min/max range if len > sample_n (at least tail element)
        if len > sample_n
          last_i = len - 1
          while last_i >= sample_n && col.null?(last_i)
            last_i -= 1
          end
          if last_i >= sample_n
            lv = ptr[last_i]
            min_v = lv if lv < min_v
            max_v = lv if lv > max_v
          end
        end

        for_bw = bit_width_u64(unsigned_delta(max_v, min_v))
        # FastLanes delta steps by `lanes` elements per lane
        lanes = (FastLanes::CHUNK // (sizeof(T) * 8)).to_u64
        est_lane_delta = max_step &* lanes
        delta_bw = bit_width_u64(est_lane_delta)
        return nil if for_bw < 12 || delta_bw + 4 > for_bw

        saved_bufs = buffers.size
        node = if col.null_count > 0
                 encode_masked_fl_delta(col, t, ut, ptype, dtype, registry, buffers, strategy, depth, pool)
               else
                 encode_fl_delta(col, t, ut, ptype, dtype, registry, buffers, strategy, depth, pool)
               end
        encoded_bytes = 0
        (saved_bufs...buffers.size).each { |bi| encoded_bytes += buffers[bi].data.size }
        raw_bytes = len * sizeof(T)
        if encoded_bytes >= raw_bytes
          buffers.truncate(0, saved_bufs)
          return nil
        end
        node
      ensure
        Arrow.keep_alive(col)
      end

      # Public direct encoder for `fastlanes.rle` (1024-element chunked RLE).
      def encode_fl_rle(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        ptype : PType,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy = CompressionStrategy::Auto,
        depth : Int32 = 0,
        pool : Arrow::MemoryPool = Arrow::MemoryPool.default,
      ) : ArrayNode forall T
        len = col.length
        return encode_primitive(col, t, ptype, registry, buffers) if len == 0

        num_chunks = (len + FastLanes::CHUNK - 1) // FastLanes::CHUNK
        padded_len = num_chunks * FastLanes::CHUNK
        ptr = col.values_ptr

        first_valid = T.zero
        len.times do |i|
          unless col.null?(i)
            first_valid = ptr[i]
            break
          end
        end

        vals_arr = [] of T
        indices_arr = Array(UInt16).new(padded_len, 0_u16)
        offsets_arr = Array(UInt32).new(num_chunks, 0_u32)

        last_v = first_valid
        num_chunks.times do |c|
          offsets_arr[c] = vals_arr.size.to_u32
          base_i = c * FastLanes::CHUNK
          local_idx = 0_u16
          prev = T.zero
          FastLanes::CHUNK.times do |k|
            idx = base_i + k
            v = if idx < len
                  if col.null?(idx)
                    last_v
                  else
                    last_v = ptr[idx]
                    last_v
                  end
                else
                  last_v
                end

            if k == 0
              vals_arr << v
              prev = v
              indices_arr[idx] = 0_u16
            else
              same = if v.is_a?(Float32) || v.is_a?(Float64)
                       bits_eq?(v, prev)
                     else
                       v == prev
                     end
              unless same
                local_idx += 1_u16
                vals_arr << v
                prev = v
              end
              indices_arr[idx] = local_idx
            end
          end
        end

        with_children do |owned|
          owned << (vals_col = Arrow::PrimitiveArray(T).from_values(vals_arr, pool: pool, data_type: col.data_type))
          owned << (off_col = Arrow::UInt32Array.from_values(offsets_arr, pool: pool))
          idx_col = Arrow::Handles.collect do |handles|
            idx_buf = handles.add(fill_buffer(UInt16, padded_len, pool) { |dst| indices_arr.to_unsafe.copy_to(dst, padded_len) })
            padded_val = col.validity.try do |cv|
              words = Arrow::ValidityBitmap.words_for_bits(padded_len)
              vbuf = fill_buffer(UInt8, words * 8, pool, zero: true) do |vptr|
                padded_len.times { |i| vptr[i >> 3] |= (1_u8 << (i & 7)) if i >= len || cv.valid?(i) }
              end
              Arrow::ValidityBitmap.new(handles.add(vbuf), 0, padded_len)
            end
            Arrow::UInt16Array.new(idx_buf, padded_len, padded_val, Arrow::DataType.uint16)
          end
          owned << idx_col
          v_node = encode_node(vals_col, dtype.with_nullability(false), registry, buffers, strategy, depth + 1, pool)
          # Official Vortex `fastlanes.rle` carries nullability/validity on child 1 (`indices`),
          # with exactly 3 children `[values, indices, values_idx_offsets]`.
          i_dt = DType.primitive(PType::U16, dtype.nullable?)
          i_node = if !strategy.canonical? && depth + 1 < MAX_CASCADE_DEPTH
                     try_encode_for_fastlanes(idx_col, UInt16, UInt16, PType::U16, i_dt, registry, buffers) ||
                       encode_primitive(idx_col, UInt16, PType::U16, registry, buffers)
                   else
                     encode_primitive(idx_col, UInt16, PType::U16, registry, buffers)
                   end
          o_node = encode_node(off_col, DType.primitive(PType::U32, false), registry, buffers, strategy, depth + 1, pool)
          children = [v_node, i_node, o_node]

          mw = Proto::Writer.new
          mw.write_u64(1, vals_arr.size.to_u64)
          mw.write_u64(2, padded_len.to_u64)
          mw.write_u32(3, PType::U16.value.to_u32)
          mw.write_u64(4, num_chunks.to_u64)
          mw.write_u32(5, PType::U32.value.to_u32)
          ArrayNode.new(registry.intern(ENC_FL_RLE), mw.to_slice, children: children)
        end
      ensure
        Arrow.keep_alive(col, indices_arr)
      end

      private def try_encode_fl_rle(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        ptype : PType,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode? forall T
        len = col.length
        return nil if len < 16
        ptr = col.values_ptr
        runs = 1
        prev : T? = nil
        max_runs = strategy.compact? ? (len // 2) : (len // 3)
        len.times do |i|
          next if col.null?(i)
          v = ptr[i]
          if p = prev
            same = (v.is_a?(Float32) || v.is_a?(Float64)) ? bits_eq?(v, p) : (v == p)
            unless same
              runs += 1
              return nil if runs > max_runs
              prev = v
            end
          else
            prev = v
          end
        end
        return nil if prev.nil?

        saved_bufs = buffers.size
        node = encode_fl_rle(col, t, ptype, dtype, registry, buffers, strategy, depth, pool)
        encoded_bytes = 0
        (saved_bufs...buffers.size).each { |bi| encoded_bytes += buffers[bi].data.size }
        if encoded_bytes >= len * sizeof(T)
          buffers.truncate(0, saved_bufs)
          return nil
        end
        node
      ensure
        Arrow.keep_alive(col)
      end

      # Public direct encoder for `vortex.alp` (decimal-scaled float compression + exception patches).
      def encode_alp(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        ptype : PType,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy = CompressionStrategy::Auto,
        depth : Int32 = 0,
        pool : Arrow::MemoryPool = Arrow::MemoryPool.default,
        max_exception_ratio : Float64 = 0.15,
      ) : ArrayNode? forall T
        len = col.length
        return nil if len == 0

        {% if T == Float64 %}
          res = Alp.encode_f64_pooled(col.as(Arrow::Float64Array), pool, max_exception_ratio)
          return nil unless res
          exp_e, exp_f, enc_buf, p_idxs, p_vals = res
          enc_col = Arrow::Int64Array.new(enc_buf, len, col.validity.try(&.retain))
          enc_dt = DType.primitive(PType::I64, dtype.nullable?)
          finish_encode_alp(col, Float64, enc_col, enc_dt, exp_e, exp_f, p_idxs, p_vals, dtype, registry, buffers, strategy, depth, pool)
        {% elsif T == Float32 %}
          res = Alp.encode_f32_pooled(col.as(Arrow::Float32Array), pool, max_exception_ratio)
          return nil unless res
          exp_e, exp_f, enc_buf, p_idxs, p_vals = res
          enc_col = Arrow::Int32Array.new(enc_buf, len, col.validity.try(&.retain))
          enc_dt = DType.primitive(PType::I32, dtype.nullable?)
          finish_encode_alp(col, Float32, enc_col, enc_dt, exp_e, exp_f, p_idxs, p_vals, dtype, registry, buffers, strategy, depth, pool)
        {% else %}
          nil
        {% end %}
      end

      private def finish_encode_alp(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        enc_col : Arrow::ColumnArray,
        enc_dt : DType,
        exp_e : Int32,
        exp_f : Int32,
        p_idxs : Array(UInt32),
        p_vals : Array(T),
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode forall T
        p_idxs_col : Arrow::UInt32Array? = nil
        p_vals_col : Arrow::PrimitiveArray(T)? = nil
        begin
          enc_node = encode_node(enc_col, enc_dt, registry, buffers, strategy, depth + 1, pool)
          children = [enc_node]

          mw = Proto::Writer.new
          mw.write_u32(1, exp_e.to_u32)
          mw.write_u32(2, exp_f.to_u32)

          unless p_idxs.empty?
            p_idxs_col = Arrow::UInt32Array.from_values(p_idxs, pool: pool)
            p_vals_col = Arrow::PrimitiveArray(T).from_values(p_vals, pool: pool, data_type: col.data_type)
            pi_node = encode_node(p_idxs_col, DType.primitive(PType::U32, false), registry, buffers, strategy, depth + 1, pool)
            pv_node = encode_node(p_vals_col, dtype.with_nullability(false), registry, buffers, strategy, depth + 1, pool)
            children << pi_node
            children << pv_node

            pmw = Proto::Writer.new
            pmw.write_u64(1, p_idxs.size.to_u64)
            pmw.write_u32(3, PType::U32.value.to_u32)
            mw.write_bytes(3, pmw.to_slice)
          end

          ArrayNode.new(registry.intern(ENC_ALP), mw.to_slice, children: children)
        ensure
          enc_col.release
          p_idxs_col.try(&.release)
          p_vals_col.try(&.release)
        end
      end

      private def try_encode_alp(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        ptype : PType,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode? forall T
        max_exc = strategy.compact? ? 0.20 : 0.10
        saved_bufs = buffers.size
        node = encode_alp(col, t, ptype, dtype, registry, buffers, strategy, depth, pool, max_exception_ratio: max_exc)
        return nil unless node

        encoded_bytes = 0
        (saved_bufs...buffers.size).each { |bi| encoded_bytes += buffers[bi].data.size }
        if encoded_bytes >= col.length * sizeof(T)
          buffers.truncate(0, saved_bufs)
          return nil
        end
        node
      end

      # Public direct encoder for `vortex.fsst` (3-buffer FSST wire layout).
      def encode_fsst(
        col : Arrow::Utf8ViewArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy = CompressionStrategy::Auto,
        depth : Int32 = 0,
        pool : Arrow::MemoryPool = Arrow::MemoryPool.default,
        execution_context : Fiber::ExecutionContext? = nil,
        allow_owned_buffers : Bool = false,
      ) : ArrayNode
        symbols, sym_lens, comp_buf, comp_len, ul_col, co_col = Fsst.train_and_compress_to_buffer(col, pool, execution_context)
        owned_comp : Arrow::AlignedBuffer? = comp_buf
        begin
          ul_node = encode_node(ul_col, DType.primitive(PType::U32, false), registry, buffers, strategy, depth + 1, pool)
          co_node = encode_node(co_col, DType.primitive(PType::U32, false), registry, buffers, strategy, depth + 1, pool)
          children = [ul_node, co_node]
          if vc = encode_validity_child(col, registry, buffers)
            children << vc
          end

          b_sym = add_buffer(buffers, symbols, 3_u8)
          b_len = add_buffer(buffers, sym_lens, 0_u8)
          b_cmp = if allow_owned_buffers
                    comp_slice = comp_len > 0 ? Bytes.new(comp_buf.data_ptr, comp_len) : Bytes.empty
                    owned_comp = nil
                    add_owned_buffer(buffers, comp_slice, 0_u8, comp_buf)
                  else
                    comp_bytes = Bytes.new(comp_len)
                    Arrow::AlignedLibC.memcpy(comp_bytes.to_unsafe.as(Void*), comp_buf.data_ptr.as(Void*), comp_len.to_u64) if comp_len > 0
                    add_buffer(buffers, comp_bytes, 0_u8)
                  end

          mw = Proto::Writer.new
          mw.write_u32(1, PType::U32.value.to_u32)
          mw.write_u32(2, PType::U32.value.to_u32)
          ArrayNode.new(registry.intern(ENC_FSST), mw.to_slice, children: children, buffers: [b_sym, b_len, b_cmp])
        ensure
          owned_comp.try(&.release)
          ul_col.release
          co_col.release
        end
      ensure
        Arrow.keep_alive(comp_buf)
      end

      private def try_encode_fsst_utf8(
        col : Arrow::Utf8ViewArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
        execution_context : Fiber::ExecutionContext? = nil,
        allow_owned_buffers : Bool = false,
      ) : ArrayNode?
        len = col.length
        return nil if len < 16
        # Compute total raw string bytes via direct StringView length sum
        raw_str_bytes = 0_i64
        views_ptr = col.views_ptr
        if col.null_count == 0
          len.times { |i| raw_str_bytes += views_ptr[i].length.to_i64 }
        else
          len.times { |i| raw_str_bytes += views_ptr[i].length.to_i64 unless col.null?(i) }
        end
        min_bytes = strategy.compact? ? 512_i64 : 2048_i64
        return nil if raw_str_bytes < min_bytes

        # Baseline VarBinView size: len * 16 views + non-inline data bytes
        raw_vbv_bytes = len.to_i64 * 16_i64 + raw_str_bytes
        saved_bufs = buffers.size
        node = encode_fsst(col, dtype, registry, buffers, strategy, depth, pool, execution_context, allow_owned_buffers: allow_owned_buffers)
        encoded_bytes = encoded_size(buffers, saved_bufs)
        if registry.onpair? && raw_str_bytes <= MAX_ONPAIR_TEXT
          onpair_from = buffers.size
          onpair = encode_onpair(col, registry, buffers, strategy, depth, pool)
          onpair_bytes = encoded_size(buffers, onpair_from)
          if onpair_bytes < encoded_bytes
            # Buffer ids of the kept node count from the start of the array it leaves.
            node = onpair.rebase_buffers(saved_bufs - onpair_from)
            encoded_bytes = onpair_bytes
            (saved_bufs...onpair_from).each { |bi| buffers[bi].release }
            buffers.delete_at(saved_bufs, onpair_from - saved_bufs)
          else
            drop_buffers(buffers, onpair_from)
          end
        end

        threshold = strategy.compact? ? (raw_vbv_bytes * 90 // 100) : (raw_vbv_bytes * 80 // 100)
        if encoded_bytes >= threshold
          drop_buffers(buffers, saved_bufs)
          return nil
        end
        node
      ensure
        Arrow.keep_alive(col)
      end

      private def encoded_size(buffers : Array(BufferEntry), from : Int32) : Int64
        (from...buffers.size).sum(0_i64) { |bi| buffers[bi].data.size.to_i64 }
      end

      private def drop_buffers(buffers : Array(BufferEntry), from : Int32) : Nil
        (from...buffers.size).each { |bi| buffers[bi].release }
        buffers.truncate(0, from)
      end

      # Public direct encoder for `vortex.zstd` (strings or primitive columns).
      def encode_zstd(
        col : Arrow::ColumnArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        level : Int32 = 3,
      ) : ArrayNode
        len = col.length
        raw : Bytes
        case col
        when Arrow::Utf8ViewArray
          raw_io = IO::Memory.new(Math.max(64, len * 16))
          len.times do |i|
            next if col.null?(i)
            s = col.raw_bytes(i)
            raw_io.write_bytes(s.size.to_u32, IO::ByteFormat::LittleEndian)
            raw_io.write(s) unless s.empty?
          end
          raw = raw_io.to_slice
        else
          bw = dtype.storage_dtype.ptype.not_nil!.byte_width
          src_ptr = raw_prim_ptr(col)
          if col.null_count == 0
            # Zero-copy direct compression from primitive AlignedBuffer!
            raw = len > 0 ? Bytes.new(src_ptr, len * bw) : Bytes.empty
          else
            raw_io = IO::Memory.new(Math.max(64, (len - col.null_count) * bw))
            len.times do |i|
              next if col.null?(i)
              raw_io.write(Slice.new(src_ptr + i * bw, bw))
            end
            raw = raw_io.to_slice
          end
        end

        comp = raw.empty? ? Bytes.empty : ZstdCodec.compress(raw, level: level)
        bi = add_buffer(buffers, comp, 0_u8)

        children = [] of ArrayNode
        if vc = encode_validity_child(col, registry, buffers)
          children << vc
        end

        fw = Proto::Writer.new
        fw.write_u64_always(1, raw.size.to_u64)
        mw = Proto::Writer.new
        mw.write_bytes(2, fw.to_slice)
        ArrayNode.new(registry.intern(ENC_ZSTD), mw.to_slice, children: children, buffers: [bi])
      ensure
        Arrow.keep_alive(col)
      end

      private def try_encode_zstd_utf8(
        col : Arrow::Utf8ViewArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
      ) : ArrayNode?
        len = col.length
        return nil if len < 16
        raw_bytes = len.to_i64 * 16_i64
        len.times { |i| raw_bytes += col.raw_bytes(i).size.to_i64 unless col.null?(i) }
        return nil if raw_bytes < 512_i64

        saved_bufs = buffers.size
        node = encode_zstd(col, dtype, registry, buffers)
        encoded_bytes = 0_i64
        (saved_bufs...buffers.size).each { |bi| encoded_bytes += buffers[bi].data.size.to_i64 }
        if encoded_bytes >= (raw_bytes * 85 // 100)
          buffers.truncate(0, saved_bufs)
          return nil
        end
        node
      end

      private def try_encode_zstd_prim(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        ptype : PType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
      ) : ArrayNode? forall T
        raw_bytes = col.length.to_i64 * sizeof(T).to_i64
        return nil if raw_bytes < 512_i64

        saved_bufs = buffers.size
        node = encode_zstd(col, DType.primitive(ptype, col.null_count > 0), registry, buffers)
        encoded_bytes = 0_i64
        (saved_bufs...buffers.size).each { |bi| encoded_bytes += buffers[bi].data.size.to_i64 }
        if encoded_bytes >= (raw_bytes * 85 // 100)
          buffers.truncate(0, saved_bufs)
          return nil
        end
        node
      end

      @[AlwaysInline]
      private def reinterpret_to_unsigned(v : T, ut : UT.class) : UT forall T, UT
        {% if T == Int8 %}
          v.to_u8!
        {% elsif T == Int16 %}
          v.to_u16!
        {% elsif T == Int32 %}
          v.to_u32!
        {% elsif T == Int64 %}
          v.to_u64!
        {% else %}
          v
        {% end %}
      end

      @[AlwaysInline]
      private def bits_eq?(a : T, b : T) : Bool forall T
        {% if T == Float32 %}
          a.unsafe_as(UInt32) == b.unsafe_as(UInt32)
        {% elsif T == Float64 %}
          a.unsafe_as(UInt64) == b.unsafe_as(UInt64)
        {% elsif T == Arrow::Float16 %}
          a.bits == b.bits
        {% else %}
          a == b
        {% end %}
      end

      private def try_encode_runend_prim(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode? forall T
        len = col.length
        ptr = col.values_ptr
        max_runs = strategy.compact? ? (len * 2 // 3) : (len // 3)
        # Fast 128-element prefix probe to reject random/high-cardinality arrays in nanoseconds
        probe_runs = 1
        if len >= 256
          p_prev = ptr[0]
          {% if T == Float32 || T == Float64 %}
            return nil if p_prev.nan?
          {% end %}
          i = 1
          while i < 128
            v = ptr[i]
            {% if T == Float32 || T == Float64 %}
              return nil if v.nan?
            {% end %}
            unless bits_eq?(v, p_prev)
              probe_runs += 1
              p_prev = v
            end
            i += 1
          end
          return nil if probe_runs > (strategy.compact? ? 104 : 64)
        end

        # Single-pass run-end scan directly into growable pool-backed AlignedBuffers!
        est_runs = len >= 256 ? Math.max(64, Math.min(max_runs, ((probe_runs.to_i64 * len.to_i64) // 128_i64 + 64_i64).to_i32 * 2)) : Math.max(16, max_runs)
        cap = Math.min(max_runs + 1, Math.max(64, est_runs))
        ends_buf = Arrow::AlignedBuffer.allocate(cap.to_i64 * sizeof(UInt32), pool: pool, zero: false)
        vals_buf = begin
          Arrow::AlignedBuffer.allocate(cap.to_i64 * sizeof(T), pool: pool, zero: false)
        rescue ex
          ends_buf.release
          raise ex
        end

        ends_ptr = ends_buf.as_ptr(UInt32)
        vals_ptr = vals_buf.as_ptr(T)
        runs = 0
        aborted = false

        begin
          cur = ptr[0]
          {% if T == Float32 || T == Float64 %}
            if cur.nan?
              ends_buf.release
              vals_buf.release
              return nil
            end
          {% end %}
          i = 1
          while i < len
            v = ptr[i]
            {% if T == Float32 || T == Float64 %}
              if v.nan?
                aborted = true
                break
              end
            {% end %}
            unless bits_eq?(v, cur)
              if runs + 1 >= max_runs
                aborted = true
                break
              end
              if runs >= cap
                new_cap = Math.min(max_runs + 1, cap * 2)
                new_eb = Arrow::AlignedBuffer.allocate(new_cap.to_i64 * sizeof(UInt32), pool: pool, zero: false)
                Arrow::AlignedLibC.memcpy(new_eb.data_ptr.as(Void*), ends_ptr.as(Void*), (runs.to_i64 * sizeof(UInt32)).to_u64)
                ends_buf.release
                ends_buf = new_eb
                ends_ptr = new_eb.as_ptr(UInt32)

                new_vb = Arrow::AlignedBuffer.allocate(new_cap.to_i64 * sizeof(T), pool: pool, zero: false)
                Arrow::AlignedLibC.memcpy(new_vb.data_ptr.as(Void*), vals_ptr.as(Void*), (runs.to_i64 * sizeof(T)).to_u64)
                vals_buf.release
                vals_buf = new_vb
                vals_ptr = new_vb.as_ptr(T)
                cap = new_cap
              end
              ends_ptr[runs] = i.to_u32
              vals_ptr[runs] = cur
              runs += 1
              cur = v
            end
            i += 1
          end

          if aborted
            ends_buf.release
            vals_buf.release
            return nil
          end

          if runs >= cap
            new_cap = runs + 1
            new_eb = Arrow::AlignedBuffer.allocate(new_cap.to_i64 * sizeof(UInt32), pool: pool, zero: false)
            Arrow::AlignedLibC.memcpy(new_eb.data_ptr.as(Void*), ends_ptr.as(Void*), (runs.to_i64 * sizeof(UInt32)).to_u64)
            ends_buf.release
            ends_buf = new_eb
            ends_ptr = new_eb.as_ptr(UInt32)

            new_vb = Arrow::AlignedBuffer.allocate(new_cap.to_i64 * sizeof(T), pool: pool, zero: false)
            Arrow::AlignedLibC.memcpy(new_vb.data_ptr.as(Void*), vals_ptr.as(Void*), (runs.to_i64 * sizeof(T)).to_u64)
            vals_buf.release
            vals_buf = new_vb
            vals_ptr = new_vb.as_ptr(T)
          end
          ends_ptr[runs] = len.to_u32
          vals_ptr[runs] = cur
          runs += 1
        rescue ex
          ends_buf.release
          vals_buf.release
          raise ex
        end

        ends_col = Arrow::UInt32Array.new(ends_buf, runs)
        vals_col = Arrow::PrimitiveArray(T).new(vals_buf, runs, nil, col.data_type)
        begin
          ends_node = encode_node(ends_col, DType.primitive(PType::U32, false), registry, buffers, strategy, depth + 1, pool)
          vals_node = encode_node(vals_col, dtype, registry, buffers, strategy, depth + 1, pool)
          mw = Proto::Writer.new
          mw.write_u32(1, PType::U32.value.to_u32)
          mw.write_u64(2, runs.to_u64)
          ArrayNode.new(registry.intern(ENC_RUNEND), mw.to_slice, children: [ends_node, vals_node])
        ensure
          ends_col.release
          vals_col.release
        end
      ensure
        Arrow.keep_alive(col)
      end

      private def try_encode_runend_bool(
        col : Arrow::BooleanArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode?
        len = col.length
        runs = 1
        prev = col.raw_value(0)
        max_runs = len // 6
        (1...len).each do |i|
          v = col.raw_value(i)
          if v != prev
            runs += 1
            return nil if runs > max_runs
            prev = v
          end
        end
        ends_arr = Array(UInt32).new(runs)
        vals_arr = Array(Bool).new(runs)
        cur = col.raw_value(0)
        (1...len).each do |i|
          v = col.raw_value(i)
          if v != cur
            ends_arr << i.to_u32
            vals_arr << cur
            cur = v
          end
        end
        ends_arr << len.to_u32
        vals_arr << cur

        with_children do |owned|
          owned << (ends_col = Arrow::UInt32Array.from_values(ends_arr, pool: pool))
          owned << (vals_col = Arrow::BooleanArray.from_values(vals_arr, pool: pool))
          ends_node = encode_node(ends_col, DType.primitive(PType::U32, false), registry, buffers, strategy, depth + 1, pool)
          vals_node = encode_node(vals_col, dtype, registry, buffers, strategy, depth + 1, pool)
          mw = Proto::Writer.new
          mw.write_u32(1, PType::U32.value.to_u32)
          mw.write_u64(2, runs.to_u64)
          ArrayNode.new(registry.intern(ENC_RUNEND), mw.to_slice, children: [ends_node, vals_node])
        end
      end

      private def try_encode_runend_utf8(
        col : Arrow::Utf8ViewArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode?
        return nil if col.null_count > 0
        len = col.length
        max_runs = strategy.compact? ? (len * 2 // 3) : (len // 3)
        if len >= 256
          probe_runs = 1
          p_prev = col.raw_bytes(0)
          (1...128).each do |i|
            v = col.raw_bytes(i)
            if v != p_prev
              probe_runs += 1
              p_prev = v
            end
          end
          return nil if probe_runs > (strategy.compact? ? 104 : 64)
        end
        runs = 1
        prev = col.raw_bytes(0)
        (1...len).each do |i|
          v = col.raw_bytes(i)
          if v != prev
            runs += 1
            return nil if runs > max_runs
            prev = v
          end
        end

        ends_buf = Arrow::AlignedBuffer.allocate(runs.to_i64 * sizeof(UInt32), pool: pool, zero: false)
        vals_builder = begin
          Arrow::Utf8ViewArrayBuilder.new(runs, pool: pool)
        rescue ex
          ends_buf.release
          raise ex
        end
        ends_col : Arrow::UInt32Array? = Arrow::UInt32Array.new(ends_buf, runs)
        vals_col : Arrow::Utf8ViewArray? = nil
        begin
          ends_ptr = ends_buf.as_ptr(UInt32)
          out_idx = 0
          cur = col.raw_bytes(0)
          (1...len).each do |i|
            v = col.raw_bytes(i)
            if v != cur
              ends_ptr[out_idx] = i.to_u32
              out_idx += 1
              vals_builder.append_bytes(cur)
              cur = v
            end
          end
          ends_ptr[out_idx] = len.to_u32
          vals_builder.append_bytes(cur)

          vals_col = vals_builder.finish
          ends_node = encode_node(ends_col.not_nil!, DType.primitive(PType::U32, false), registry, buffers, strategy, depth + 1, pool)
          vals_node = encode_node(vals_col.not_nil!, dtype, registry, buffers, strategy, depth + 1, pool)
          mw = Proto::Writer.new
          mw.write_u32(1, PType::U32.value.to_u32)
          mw.write_u64(2, runs.to_u64)
          ArrayNode.new(registry.intern(ENC_RUNEND), mw.to_slice, children: [ends_node, vals_node])
        rescue ex
          vals_builder.release if vals_col.nil?
          raise ex
        ensure
          ends_col.try(&.release)
          vals_col.try(&.release)
        end
      ensure
        Arrow.keep_alive(col, ends_buf)
      end

      private def try_encode_dict_utf8(
        col : Arrow::Utf8ViewArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode?
        len = col.length
        max_ratio = strategy.compact? ? 0.75 : 0.5
        max_unique = strategy.compact? ? (len * 3 // 4) : (len // 2)
        return nil if max_unique < 2

        res = Arrow::DictionaryEncoder.encode_utf8_view?(
          col,
          pool: pool,
          max_unique_ratio: max_ratio,
          max_unique_count: max_unique,
          max_dict_bytes: Int64::MAX,
          dense_non_null: false,
        )
        return nil unless res

        begin
          has_nulls = col.null_count > 0
          codes_val = has_nulls ? col.validity : nil
          codes_pt, codes_node = encode_dict_codes_narrow(
            res.codes,
            len,
            res.unique_count,
            codes_val,
            registry,
            buffers,
            strategy,
            pool,
          )
          vals_node = encode_node(res.dictionary, dtype.with_nullability(false), registry, buffers, strategy, depth + 1, pool)
          meta = Proto.encode do |mw|
            mw.write_uint32_field(1, res.unique_count.to_u32)
            mw.write_uint32_field(2, codes_pt.value.to_u32)
            mw.write_bool_field(3, has_nulls, emit_default: true)
            mw.write_bool_field(4, true, emit_default: true)
          end
          ArrayNode.new(registry.intern(ENC_DICT), meta, children: [codes_node, vals_node])
        ensure
          res.release
        end
      end

      private def try_encode_dict_prim(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode? forall T
        len = col.length
        max_ratio = strategy.compact? ? 0.5 : 0.25
        max_unique = strategy.compact? ? (len // 2) : (len // 4)
        return nil if max_unique < 2

        res = Arrow::DictionaryEncoder.encode_primitive?(
          col,
          pool: pool,
          max_unique_ratio: max_ratio,
          max_unique_count: max_unique,
          dense_non_null: false,
        )
        return nil unless res

        begin
          {% if T == Float32 || T == Float64 %}
            dict_arr = res.dictionary.as(Arrow::PrimitiveArray(T))
            dptr = dict_arr.values_ptr
            res.unique_count.times { |i| return nil if dptr[i].nan? }
          {% end %}

          codes_pt, codes_node = encode_dict_codes_narrow(
            res.codes,
            len,
            res.unique_count,
            nil,
            registry,
            buffers,
            strategy,
            pool,
          )
          vals_node = encode_node(res.dictionary, dtype.with_nullability(false), registry, buffers, strategy, depth + 1, pool)
          meta = Proto.encode do |mw|
            mw.write_uint32_field(1, res.unique_count.to_u32)
            mw.write_uint32_field(2, codes_pt.value.to_u32)
            mw.write_bool_field(3, false, emit_default: true)
            mw.write_bool_field(4, true, emit_default: true)
          end
          ArrayNode.new(registry.intern(ENC_DICT), meta, children: [codes_node, vals_node])
        ensure
          res.release
        end
      end

      # Writes the unscaled values as `vortex.decimal` of the type `values_type` (4 for `I128`, 5
      # for `I256`).
      private def encode_decimal(
        col : Arrow::Decimal128Array | Arrow::Int256Array,
        values_type : UInt8,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
      ) : ArrayNode
        len = col.length
        width = 1 << values_type
        raw = Bytes.new(len.to_i64 * width)
        {% if flag?(:big_endian) %}
          len.times do |i|
            value = col.values_ptr[i]
            (value.is_a?(Int128) ? encode_i128_le(value) : encode_i256_le(value)).copy_to(raw + i * width)
          end
        {% else %}
          raw.to_unsafe.copy_from(col.values_ptr.as(Pointer(UInt8)), raw.size)
        {% end %}
        bi = add_buffer(buffers, raw, 4_u8) # aligned to 16 bytes
        children = [] of ArrayNode
        if vc = encode_validity_child(col, registry, buffers)
          children << vc
        end
        meta = Proto.encode(&.write_uint32_field(1, values_type.to_u32))
        ArrayNode.new(registry.intern(ENC_DECIMAL), meta, children: children, buffers: [bi])
      ensure
        Arrow.keep_alive(col)
      end

      # Writes Decimal32 and Decimal64 values as the integers that they are, which compress like
      # any others.
      private def encode_small_decimal(
        col : Arrow::Int32Array | Arrow::Int64Array,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode
        ptype = col.is_a?(Arrow::Int32Array) ? PType::I32 : PType::I64
        values = encode_node(col, DType.primitive(ptype, dtype.nullable?), registry, buffers, strategy, depth + 1, pool)
        meta = Proto.encode(&.write_uint32_field(1, ptype.value.to_u32))
        ArrayNode.new(registry.intern(ENC_DECIMAL_BYTE_PARTS), meta, children: [values])
      end

      # Writes the bytes of all values as `vortex.fixed_size_binary`.
      private def encode_fixed_size_binary(col : Arrow::FixedSizeBinaryArray, registry : EncodingRegistry, buffers : Array(BufferEntry)) : ArrayNode
        bytes = Bytes.new(col.values_ptr, col.length.to_i64 * col.byte_width, read_only: true)
        bi = add_buffer(buffers, copy_slice(bytes), fixed_binary_alignment(col.byte_width))
        validity = encode_validity_child(col, registry, buffers)
        meta = Proto.encode(&.write_bool_field(1, !validity.nil?))
        ArrayNode.new(registry.intern(ENC_FIXED_SIZE_BINARY), meta, children: validity ? [validity] : [] of ArrayNode, buffers: [bi])
      end

      # UUIDs are fixed-size lists of 16 bytes.
      private def encode_uuids(col : Arrow::FixedSizeBinaryArray, dtype : DType, registry : EncodingRegistry, buffers : Array(BufferEntry)) : ArrayNode
        bytes = Bytes.new(col.values_ptr, col.length.to_i64 * 16, read_only: true)
        bi = add_buffer(buffers, copy_slice(bytes), 0_u8)
        children = [ArrayNode.new(registry.intern(ENC_PRIMITIVE), buffers: [bi])]
        if validity = encode_validity_child(col, registry, buffers)
          children << validity
        end
        ArrayNode.new(registry.intern(ENC_FIXED_SIZE_LIST), children: children)
      end

      private def encode_primitive(
        col : Arrow::PrimitiveArray(T),
        t : T.class,
        ptype : PType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
      ) : ArrayNode forall T
        len = col.length
        byte_len = len * sizeof(T)
        raw = Bytes.new(byte_len)
        if len > 0
          Slice.new(col.values_ptr.as(Pointer(UInt8)), byte_len).copy_to(raw)
        end
        bi = add_buffer(buffers, raw, align_exp_for(sizeof(T)))
        children = [] of ArrayNode
        if vc = encode_validity_child(col, registry, buffers)
          children << vc
        end
        ArrayNode.new(registry.intern(ENC_PRIMITIVE), children: children, buffers: [bi])
      end

      private def encode_bool(
        col : Arrow::BooleanArray,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
      ) : ArrayNode
        len = col.length
        byte_len = (len + 7) // 8
        raw = Bytes.new(byte_len, 0_u8)
        len.times do |i|
          raw[i >> 3] |= (1_u8 << (i & 7)) if !col.null?(i) && col.raw_value(i)
        end
        bi = add_buffer(buffers, raw, 0_u8)
        children = [] of ArrayNode
        if vc = encode_validity_child(col, registry, buffers)
          children << vc
        end
        ArrayNode.new(registry.intern(ENC_BOOL), children: children, buffers: [bi])
      end

      # Spec-compliant `vortex.varbinview`: `[data_buf?, views_buf]` where each view is 16 bytes LE.
      private def encode_varbinview(
        col : Arrow::Utf8ViewArray | Arrow::BinaryViewArray,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
      ) : ArrayNode
        len = col.length
        has_nulls = col.null_count > 0
        total_outline = 0
        len.times do |i|
          next if has_nulls && col.null?(i)
          sz = col.raw_bytes(i).size
          total_outline += sz if sz > 12
        end

        views = Bytes.new(len * 16, 0_u8)
        data_buf = total_outline > 0 ? Bytes.new(total_outline) : Bytes.empty
        data_pos = 0

        len.times do |i|
          next if has_nulls && col.null?(i)
          s = col.raw_bytes(i)
          vpos = i * 16
          IO::ByteFormat::LittleEndian.encode(s.size.to_u32, views[vpos, 4])
          if s.size <= 12
            s.copy_to(views[vpos + 4, s.size]) unless s.empty?
          else
            # Ref view: [size: u32][prefix: 4B][buf_idx: u32 = 0][offset: u32]
            s[0, 4].copy_to(views[vpos + 4, 4])
            IO::ByteFormat::LittleEndian.encode(0_u32, views[vpos + 8, 4])
            IO::ByteFormat::LittleEndian.encode(data_pos.to_u32, views[vpos + 12, 4])
            s.copy_to(data_buf + data_pos)
            data_pos += s.size
          end
        end

        buf_ids = [] of UInt16
        if data_pos > 0
          buf_ids << add_buffer(buffers, data_buf, 0_u8)
        end
        buf_ids << add_buffer(buffers, views, 4_u8) # 16-byte aligned views!

        children = [] of ArrayNode
        if vc = encode_validity_child(col, registry, buffers)
          children << vc
        end
        ArrayNode.new(registry.intern(ENC_VARBINVIEW), children: children, buffers: buf_ids)
      ensure
        Arrow.keep_alive(col)
      end

      private def encode_list(
        col : Arrow::ListArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
        mask : Arrow::ValidityBitmap? = nil,
      ) : ArrayNode
        len = col.length
        base_off = col.offsets_ptr[0]
        norm_offs = Array(Int32).new(len + 1) { |i| col.offsets_ptr[i] - base_off }
        end_off = norm_offs.last
        with_children do |owned|
          owned << (sliced_vals = col.values.slice(base_off, end_off))
          owned << (offs_col = Arrow::Int32Array.from_values(norm_offs, pool: pool))
          elem_dt = dtype.element_dtype.not_nil!
          elems_node = encode_masked(sliced_vals, elem_dt, registry, buffers, strategy, depth + 1, pool) do
            list_mask(col, mask, end_off, pool) { |i| {norm_offs[i], norm_offs[i + 1]} }
          end
          offs_node = encode_node(offs_col, DType.primitive(PType::I32, false), registry, buffers, strategy, depth + 1, pool)
          children = [elems_node, offs_node]
          if vc = encode_validity_child(col, registry, buffers)
            children << vc
          end
          mw = Proto::Writer.new
          mw.write_u64(1, end_off.to_u64)
          mw.write_u32(2, PType::I32.value.to_u32)
          ArrayNode.new(registry.intern(ENC_LIST), mw.to_slice, children: children)
        end
      end

      # Like `#encode_list`, but stores where each list starts and how long it is.
      private def encode_listview(
        col : Arrow::ListArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
        mask : Arrow::ValidityBitmap? = nil,
      ) : ArrayNode
        ends = col.offsets_ptr
        first = ends[0]
        i32 = DType.primitive(PType::I32, false)
        with_children do |owned|
          owned << (elements = col.values.slice(first, ends[col.length] - first))
          owned << (starts = Arrow::Int32Array.from_values(Array(Int32).new(col.length) { |i| ends[i] - first }, pool: pool))
          owned << (sizes = Arrow::Int32Array.from_values(Array(Int32).new(col.length) { |i| ends[i + 1] - ends[i] }, pool: pool))
          children = [
            encode_masked(elements, dtype.element_dtype.not_nil!, registry, buffers, strategy, depth + 1, pool) do
              list_mask(col, mask, elements.length, pool) { |i| {ends[i] - first, ends[i + 1] - first} }
            end,
            encode_node(starts, i32, registry, buffers, strategy, depth + 1, pool),
            encode_node(sizes, i32, registry, buffers, strategy, depth + 1, pool),
          ]
          if validity = encode_validity_child(col, registry, buffers)
            children << validity
          end
          meta = Proto::Writer.new
          meta.write_u64(1, elements.length.to_u64)
          meta.write_u32(2, PType::I32.value.to_u32)
          meta.write_u32(3, PType::I32.value.to_u32)
          ArrayNode.new(registry.intern(ENC_LISTVIEW), meta.to_slice, children: children)
        end
      ensure
        Arrow.keep_alive(col)
      end

      # A map is a list of its entries. Vortex wants that list as `vortex.listview`.
      private def encode_map(
        col : Arrow::MapArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
        mask : Arrow::ValidityBitmap? = nil,
      ) : ArrayNode
        raise ArgumentError.new("Vortex map keys cannot be null") if col.keys.null_count > 0
        list_dtype = map_list_dtype(dtype)
        list = Arrow::ListArray.new(col.offsets.retain, col.entries.retain, col.length, col.validity.try(&.retain), col.offset, list_dtype.to_data_type)
        begin
          entries = encode_listview(list, list_dtype, registry, buffers, strategy, depth, pool, mask)
          ArrayNode.new(registry.intern(ENC_MAP), children: [entries])
        ensure
          list.release
        end
      end

      private def encode_struct(
        col : Arrow::StructArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
        mask : Arrow::ValidityBitmap? = nil,
      ) : ArrayNode
        hidden = nil
        if (col.null_count > 0 || mask) && dtype.field_dtypes.any? { |type| !type.nullable? }
          hidden = Arrow::ValidityBitmap.combine(col.validity, mask, pool)
        end
        # Vortex 0.76 `vortex.struct`: validity child is FIRST when present!
        children = [] of ArrayNode
        if vc = encode_validity_child(col, registry, buffers)
          children << vc
        end
        col.children.each_with_index do |c, i|
          children << encode_node(c, dtype.field_dtypes[i], registry, buffers, strategy, depth + 1, pool, mask: hidden)
        end
        ArrayNode.new(registry.intern(ENC_STRUCT), children: children)
      ensure
        hidden.try(&.release)
      end

      private def encode_fixed_size_list(
        col : Arrow::FixedSizeListArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
        mask : Arrow::ValidityBitmap?,
      ) : ArrayNode
        size = col.list_size
        elements = col.values.slice(0, col.length * size)
        begin
          children = [encode_masked(elements, dtype.element_dtype.not_nil!, registry, buffers, strategy, depth + 1, pool) do
            list_mask(col, mask, elements.length, pool) { |i| {i * size, (i + 1) * size} }
          end]
          if validity = encode_validity_child(col, registry, buffers)
            children << validity
          end
          ArrayNode.new(registry.intern(ENC_FIXED_SIZE_LIST), children: children)
        ensure
          elements.release
        end
      end

      private def encode_list_view(
        col : Arrow::ListViewArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode
        i32 = DType.primitive(PType::I32, false)
        ranges = Array({Int32, Int32}).new(col.length) do |i|
          next {0, 0} if col.null?(i) || col.sizes_ptr[i] == 0
          from, to = col.value_range(i)
          {from, to - from}
        end
        # Only the elements in use are written, which a slice may have few of.
        first = ranges.min_of? { |from, size| size > 0 ? from : Int32::MAX } || 0
        last = ranges.max_of? { |from, size| from + size } || 0
        first = Math.min(first, last)
        used = Array(Bool).new(last - first, false)
        ranges.each { |from, size| used.fill(true, from - first, size) if size > 0 }
        count = used.count(true)
        with_children do |owned|
          if count < used.size // 2
            position = 0
            places = used.map { |taken| (position += taken ? 1 : 0) - 1 }
            ranges.map! { |from, size| size > 0 ? {places[from - first], size} : {0, 0} }
            sel = Arrow::SelectionVector.from_indices((first...last).select { |k| used[k - first] }.map(&.to_u32), pool: pool)
            begin
              owned << (elements = Arrow::Kernels.take(col.values, sel, pool))
            ensure
              sel.release
            end
            used = Array(Bool).new(count, true)
          else
            ranges.map! { |from, size| size > 0 ? {from - first, size} : {0, 0} }
            owned << (elements = col.values.slice(first, last - first))
          end
          owned << (starts = Arrow::Int32Array.from_values(ranges.map(&.first), pool: pool))
          owned << (sizes = Arrow::Int32Array.from_values(ranges.map(&.last), pool: pool))
          children = [
            encode_masked(elements, dtype.element_dtype.not_nil!, registry, buffers, strategy, depth + 1, pool) { Arrow::ValidityBitmap.from_bools(used, pool: pool) },
            encode_node(starts, i32, registry, buffers, strategy, depth + 1, pool),
            encode_node(sizes, i32, registry, buffers, strategy, depth + 1, pool),
          ]
          if validity = encode_validity_child(col, registry, buffers)
            children << validity
          end
          meta = Proto::Writer.new
          meta.write_u64(1, elements.length.to_u64)
          meta.write_u32(2, PType::I32.value.to_u32)
          meta.write_u32(3, PType::I32.value.to_u32)
          ArrayNode.new(registry.intern(ENC_LISTVIEW), meta.to_slice, children: children)
        end
      end

      # `rewrite_layout` made the union sparse already.
      private def encode_union(
        col : Arrow::UnionArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
        mask : Arrow::ValidityBitmap?,
      ) : ArrayNode
        len = col.length
        with_children do |owned|
          type_ids = fill_buffer(UInt8, len, pool) do |dst|
            len.times { |i| dst[i] = dtype.union_type_ids[col.child_index_of(col.type_ids_ptr[i])] }
          end
          owned << (ids = Arrow::UInt8Array.new(type_ids, len))
          children = [encode_node(ids, DType.primitive(PType::U8, dtype.nullable?), registry, buffers, strategy, depth + 1, pool)]
          col.children.each_with_index do |child, k|
            owned << (rows = child.slice(0, len))
            children << encode_masked(rows, dtype.field_dtypes[k], registry, buffers, strategy, depth + 1, pool) do
              Arrow::ValidityBitmap.from_bools(Array(Bool).new(len) { |i| !!mask.try(&.null?(i)) ? false : col.child_index_of(col.type_ids_ptr[i]) == k }, pool: pool)
            end
          end
          ArrayNode.new(registry.intern(ENC_UNION), children: children)
        end
      ensure
        Arrow.keep_alive(col)
      end

      # Writes run-end encoded columns as `vortex.runend`, only the runs in use.
      private def encode_run_ends(
        col : Arrow::RunEndEncodedArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode
        ends = [] of UInt32
        first : Int32? = nil
        col.each_run do |start, count, run|
          first ||= run
          ends << (start + count).to_u32
        end
        with_children do |owned|
          owned << (run_ends = Arrow::UInt32Array.from_values(ends, pool: pool))
          owned << (values = col.values.slice(first || 0, ends.size))
          children = [
            encode_node(run_ends, DType.primitive(PType::U32, false), registry, buffers, strategy, depth + 1, pool),
            encode_node(values, dtype, registry, buffers, strategy, depth + 1, pool),
          ]
          meta = Proto::Writer.new
          meta.write_u32(1, PType::U32.value.to_u32)
          meta.write_u64(2, ends.size.to_u64)
          ArrayNode.new(registry.intern(ENC_RUNEND), meta.to_slice, children: children)
        end
      end

      # Encodes the child `col` of a nested array. The block makes the mask of the elements
      # that are in use; it only runs if there is something to hide.
      private def encode_masked(
        col : Arrow::ColumnArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
        & : -> Arrow::ValidityBitmap?
      ) : ArrayNode
        mask = yield if hides_nulls?(col, dtype)
        encode_node(col, dtype, registry, buffers, strategy, depth, pool, mask: mask)
      ensure
        mask.try(&.release)
      end

      # Whether a column in `col` that cannot have nulls has some.
      private def hides_nulls?(col : Arrow::ColumnArray, dtype : DType) : Bool
        return true if !dtype.nullable? && !dtype.tag.union? && col.null_count > 0
        case col
        when Arrow::StructArray, Arrow::UnionArray
          col.children.each_with_index { |child, i| return true if hides_nulls?(child, dtype.field_dtypes[i]) }
          false
        when Arrow::ListArray, Arrow::FixedSizeListArray, Arrow::ListViewArray
          hides_nulls?(col.values, dtype.element_dtype.not_nil!)
        when Arrow::MapArray
          hides_nulls?(col.entries, dtype.element_dtype.not_nil!)
        else
          false
        end
      end

      # The elements of `col` in rows that are neither null nor hidden by `mask`. The block
      # returns the range of the elements of a row.
      private def list_mask(col : Arrow::ColumnArray, mask : Arrow::ValidityBitmap?, elements : Int32, pool : Arrow::MemoryPool, & : Int32 -> {Int32, Int32}) : Arrow::ValidityBitmap?
        return nil if col.null_count == 0 && mask.nil?
        used = Array(Bool).new(elements, false)
        col.length.times do |i|
          next if col.null?(i) || mask.try(&.null?(i))
          from, to = yield i
          used.fill(true, from, to - from)
        end
        Arrow::ValidityBitmap.from_bools(used, pool: pool)
      end

      # Whether row `i` of `col` is null, also if it is so because its dictionary entry is.
      private def null_value?(col : Arrow::ColumnArray, i : Int32) : Bool
        col.null?(i) || (col.is_a?(Arrow::DictionaryArray) && col.values.null?(col.key_at(i)))
      end

      # Whether `col` may have rows for which `#null_value?` is true.
      private def nulls?(col : Arrow::ColumnArray) : Bool
        col.null_count > 0 || (col.is_a?(Arrow::DictionaryArray) && col.values.null_count > 0)
      end

      # Returns `col` without its nulls, all of which must be hidden by `mask`.
      private def without_nulls(col : Arrow::ColumnArray, dtype : DType, mask : Arrow::ValidityBitmap?, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        col.length.times do |i|
          next unless null_value?(col, i) && (mask.nil? || mask.valid?(i))
          raise Arrow::SchemaError.new("Row #{i} of a #{col.data_type} column is null, but the column is declared not nullable")
        end
        len = col.length
        Arrow::Handles.collect do |handles|
          case col
          when Arrow::Utf8ViewArray, Arrow::BinaryViewArray
            views = handles.add(fill_buffer(Arrow::StringView, len, pool, zero: true) do |dst|
              len.times { |i| dst[i] = col.views_ptr[i] if col.valid?(i) }
            end)
            data = col.data_buffers.map { |buffer| handles.add(buffer.retain).as(Arrow::AlignedBuffer) }
            col.is_a?(Arrow::Utf8ViewArray) ? Arrow::Utf8ViewArray.new(views, data, len, nil) : Arrow::BinaryViewArray.new(views, data, len, nil)
          when Arrow::StructArray
            Arrow::StructArray.new(col.field_names, col.children.map { |child| handles.add(child.retain).as(Arrow::ColumnArray) }, len, nil, col.data_type)
          when Arrow::ListArray
            Arrow::ListArray.new(handles.add(col.offsets.retain), handles.add(col.values.retain), len, nil, col.offset, col.data_type)
          when Arrow::MapArray
            Arrow::MapArray.new(handles.add(col.offsets.retain), handles.add(col.entries.retain), len, nil, col.offset, col.data_type)
          when Arrow::FixedSizeListArray
            Arrow::FixedSizeListArray.new(handles.add(col.values.retain), col.list_size, len, nil, col.data_type)
          when Arrow::ListViewArray
            offsets = handles.add(fill_buffer(Int32, len, pool, zero: true) { |dst| len.times { |i| dst[i] = col.offsets_ptr[i] if col.valid?(i) } })
            sizes = handles.add(fill_buffer(Int32, len, pool, zero: true) { |dst| len.times { |i| dst[i] = col.sizes_ptr[i] if col.valid?(i) } })
            Arrow::ListViewArray.new(offsets, sizes, handles.add(col.values.retain), len, nil, col.data_type)
          when Arrow::FixedSizeBinaryArray
            Arrow::FixedSizeBinaryArray.new(handles.add(col.values.retain), len, nil, col.data_type)
          when Arrow::BooleanArray
            Arrow::BooleanArray.new(handles.add(col.values.retain), nil, len)
          when Arrow::Decimal128Array
            Arrow::Decimal128Array.new(handles.add(col.values.retain), len, nil, col.data_type)
          when Arrow::DictionaryArray, Arrow::RunEndEncodedArray, Arrow::ConstantArray, Arrow::NullColumnArray
            fill_nulls(col, dtype, pool)
          else
            {% begin %}
              case col
              {% for type in %w[Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float16 Float32 Float64 Int256] %}
                when Arrow::{{type.id}}Array then Arrow::{{type.id}}Array.new(handles.add(col.values.retain), len, nil, col.data_type)
              {% end %}
              else raise UnsupportedError.new("Vortex encoder does not support #{col.class}")
              end
            {% end %}
          end
        end
      ensure
        Arrow.keep_alive(col)
      end

      # Expands `col` with zeros in place of its nulls.
      private def fill_nulls(col : Arrow::ColumnArray, dtype : DType, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        case col
        when Arrow::DictionaryArray
          values = col.values
          rows = Array(UInt32?).new(col.length) { |i| col.key_at(i).to_u32 unless null_value?(col, i) }
        when Arrow::RunEndEncodedArray
          values = col.values
          rows = Array(UInt32?).new(col.length) { |i| col.physical_index(i).to_u32 if col.valid?(i) }
        else
          raise UnsupportedError.new("Vortex encoder does not support #{col.class}") unless col.null_count == col.length
          return decode_unselected(dtype, col.length, pool)
        end
        some = rows.find(&.itself)
        return decode_unselected(dtype, col.length, pool) unless some
        sel = Arrow::SelectionVector.from_indices(rows.map { |row| row || some }, pool: pool)
        begin
          Arrow::Kernels.take(values, sel, pool)
        ensure
          sel.release
        end
      end

      # Bytes that rows `from...to` of `col` take without compression, not counting validity.
      # Dictionaries count as their codes, since every slice of them has all values.
      def plain_bytes(col : Arrow::ColumnArray, from : Int32, to : Int32) : Int64
        rows = (to - from).to_i64
        return 0_i64 if rows == 0
        case col
        when Arrow::Utf8ViewArray, Arrow::BinaryViewArray
          views = col.views_ptr
          (from...to).sum(rows * sizeof(Arrow::StringView)) { |i| col.null?(i) ? 0_i64 : views[i].length.to_i64 }
        when Arrow::ListArray
          offsets = col.offsets_ptr
          rows * 4 + plain_bytes(col.values, offsets[from], offsets[to])
        when Arrow::ListViewArray
          (from...to).sum(rows * 8) { |i| col.null?(i) ? 0_i64 : plain_bytes(col.values, *col.value_range(i)) }
        when Arrow::MapArray
          rows * 4 + plain_bytes(col.entries, col.entry_range(from)[0], col.entry_range(to - 1)[1])
        when Arrow::FixedSizeListArray then plain_bytes(col.values, from * col.list_size, to * col.list_size)
        when Arrow::StructArray        then col.children.sum(0_i64) { |child| plain_bytes(child, from, to) }
        when Arrow::UnionArray
          (from...to).sum(rows) { |i| child, at = col.locate(i); plain_bytes(child, at, at + 1) }
        when Arrow::RunEndEncodedArray
          (from...to).sum(0_i64) { |i| at = col.physical_index(i); plain_bytes(col.values, at, at + 1) }
        when Arrow::ConstantArray                        then plain_bytes(col.value, 0, 1)
        when Arrow::BooleanArray, Arrow::NullColumnArray then rows // 8
        when Arrow::DictionaryArray                      then rows * 4
        when Arrow::FixedSizeBinaryArray                 then rows * col.byte_width
        when Arrow::Decimal128Array                      then rows * 16
        when Arrow::Int256Array                          then rows * 32
        else                                                  rows * 8
        end
      ensure
        Arrow.keep_alive(col)
      end

      # Returns the array to write in place of `col`, or `nil` if that is `col` itself.
      private def rewrite_layout(col : Arrow::ColumnArray, strategy : CompressionStrategy, pool : Arrow::MemoryPool) : Arrow::ColumnArray?
        case col
        when Arrow::RunEndEncodedArray
          return nil unless strategy.canonical? || col.empty?
          sel = col.value_indices(pool)
          begin
            Arrow::Kernels.take(col.values, sel, pool)
          ensure
            sel.release
          end
        when Arrow::UnionArray
          col.mode.dense? ? sparse_union(col, pool) : nil
        end
      end

      # Vortex only has sparse unions. Rows that a child has no value for repeat its first one.
      private def sparse_union(col : Arrow::UnionArray, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        len = col.length
        offsets = col.offsets_ptr?.not_nil!
        fields = col.data_type.child_fields || [] of Arrow::Field
        Arrow::Handles.collect do |handles|
          children = col.children.map_with_index do |child, k|
            next handles.add(decode_unselected(DType.from_field(fields[k]), len, pool)).as(Arrow::ColumnArray) if child.empty?
            rows = Arrow::SelectionVector.new(fill_buffer(UInt32, len, pool, zero: true) do |dst|
              len.times { |i| dst[i] = offsets[i].to_u32! if col.child_index(i) == k }
            end, len)
            begin
              handles.add(Arrow::Kernels.take(child, rows, pool)).as(Arrow::ColumnArray)
            ensure
              rows.release
            end
          end
          type = Arrow::DataType.union(fields, Arrow::UnionMode::Sparse, col.data_type.union_type_ids)
          Arrow::UnionArray.new(handles.add(col.type_ids.retain), children, len, type)
        end
      end

      # =======================================================================
      # Full Vortex 0.76.0 Recursive Decoder (All 25+ Encodings!)
      # =======================================================================
      def decode_node(
        node : ArrayNode,
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        raise Error.new("Negative Vortex array length #{len}") if len < 0
        enc_id = registry.resolve(node.encoding_idx)
        arr = decode_by_id(enc_id, node.metadata, node.children, node.buffers.map { |bi| buffers[bi.to_i32] }, dtype, len, registry, buffers, pool)
        if arr.length != len
          actual = arr.length
          arr.release
          raise Error.new("Vortex #{enc_id} decoded to #{actual} rows, expected #{len}")
        end
        check_kind(arr, dtype)
      end

      # Raises (releasing `arr`) if an encoding that does not fit `dtype`, such as `vortex.bool`
      # below an integer column, produced another kind of array.
      private def check_kind(arr : Arrow::ColumnArray, dtype : DType) : Arrow::ColumnArray
        stor = dtype.storage_dtype
        ok = case stor.tag
             when .bool?              then arr.is_a?(Arrow::BooleanArray)
             when .utf8?              then arr.is_a?(Arrow::Utf8ViewArray | Arrow::DictionaryArray)
             when .binary?            then arr.is_a?(Arrow::BinaryViewArray | Arrow::DictionaryArray)
             when .decimal?           then stor.decimal_precision > 38 ? arr.is_a?(Arrow::Int256Array) : arr.is_a?(Arrow::Decimal128Array)
             when .map?               then arr.is_a?(Arrow::MapArray)
             when .list?              then arr.is_a?(Arrow::ListArray)
             when .fixed_size_list?   then dtype.uuid? ? arr.is_a?(Arrow::FixedSizeBinaryArray) : arr.is_a?(Arrow::FixedSizeListArray)
             when .fixed_size_binary? then arr.is_a?(Arrow::FixedSizeBinaryArray)
             when .struct?, .variant? then arr.is_a?(Arrow::StructArray)
             when .union?             then arr.is_a?(Arrow::UnionArray)
             when .primitive?         then kind_of_ptype?(arr, stor.ptype.not_nil!)
             else                          true
             end
        return arr if ok
        arr.release
        raise Error.new("Vortex array decoded to #{arr.class}, which does not fit #{dtype.tag}")
      end

      private def kind_of_ptype?(arr : Arrow::ColumnArray, ptype : PType) : Bool
        case ptype
        in .u8?  then arr.is_a?(Arrow::UInt8Array)
        in .u16? then arr.is_a?(Arrow::UInt16Array)
        in .u32? then arr.is_a?(Arrow::UInt32Array)
        in .u64? then arr.is_a?(Arrow::UInt64Array)
        in .i8?  then arr.is_a?(Arrow::Int8Array)
        in .i16? then arr.is_a?(Arrow::Int16Array)
        in .i32? then arr.is_a?(Arrow::Int32Array)
        in .i64? then arr.is_a?(Arrow::Int64Array)
        in .f16? then arr.is_a?(Arrow::Float16Array)
        in .f32? then arr.is_a?(Arrow::Float32Array)
        in .f64? then arr.is_a?(Arrow::Float64Array)
        end
      end

      private def decode_by_id(
        enc_id : String,
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        case enc_id
        when ENC_PRIMITIVE
          decode_primitive(children, node_bufs, dtype, len, registry, all_buffers, pool)
        when ENC_CONSTANT
          decode_constant(node_bufs, dtype, len, pool)
        when ENC_NULL
          decode_null(dtype, len, pool)
        when ENC_BOOL
          decode_bool(meta, children, node_bufs, dtype, len, registry, all_buffers, pool)
        when ENC_BYTEBOOL
          decode_bytebool(children, node_bufs, dtype, len, registry, all_buffers, pool)
        when ENC_VARBINVIEW
          decode_varbinview(children, node_bufs, dtype, len, registry, all_buffers, pool)
        when ENC_VARBIN
          decode_varbin(meta, children, node_bufs, dtype, len, registry, all_buffers, pool)
        when ENC_STRUCT
          decode_struct(children, dtype, len, registry, all_buffers, pool)
        when ENC_LIST
          decode_list(meta, children, dtype, len, registry, all_buffers, pool)
        when ENC_LISTVIEW
          decode_listview(meta, children, dtype, len, registry, all_buffers, pool)
        when ENC_FIXED_SIZE_LIST
          decode_fixed_size_list(children, dtype, len, registry, all_buffers, pool)
        when ENC_EXT
          decode_ext(children, dtype, len, registry, all_buffers, pool)
        when ENC_MASKED
          decode_masked(children, dtype, len, registry, all_buffers, pool)
        when ENC_CHUNKED
          decode_chunked(meta, children, dtype, len, registry, all_buffers, pool)
        when ENC_DICT
          decode_dict(meta, children, dtype, len, registry, all_buffers, pool)
        when ENC_RUNEND
          decode_runend(meta, children, dtype, len, registry, all_buffers, pool)
        when ENC_SEQUENCE
          decode_sequence(meta, dtype, len, pool)
        when ENC_SPARSE
          decode_sparse(meta, children, node_bufs, dtype, len, registry, all_buffers, pool)
        when ENC_DATETIMEPARTS
          decode_datetimeparts(meta, children, dtype, len, registry, all_buffers, pool)
        when ENC_ZIGZAG
          decode_zigzag(children, dtype, len, registry, all_buffers, pool)
        when ENC_FL_BITPACKED
          decode_fl_bitpacked(meta, children, node_bufs, dtype, len, registry, all_buffers, pool)
        when ENC_FL_FOR
          decode_fl_for(meta, children, dtype, len, registry, all_buffers, pool)
        when ENC_FL_DELTA
          decode_fl_delta(meta, children, dtype, len, registry, all_buffers, pool)
        when ENC_FL_RLE
          decode_fl_rle(meta, children, dtype, len, registry, all_buffers, pool)
        when ENC_ZSTD
          decode_zstd(meta, children, node_bufs, dtype, len, registry, all_buffers, pool)
        when ENC_ZSTD_BUFFERS
          decode_zstd_buffers(meta, children, node_bufs, dtype, len, registry, all_buffers, pool)
        when ENC_FSST
          decode_fsst(meta, children, node_bufs, dtype, len, registry, all_buffers, pool)
        when ENC_ALP
          decode_alp(meta, children, dtype, len, registry, all_buffers, pool)
        when ENC_ALPRD
          decode_alprd(meta, children, dtype, len, registry, all_buffers, pool)
        when ENC_PCO
          decode_pco(meta, children, node_bufs, dtype, len, registry, all_buffers, pool)
        when ENC_DECIMAL
          decode_decimal(meta, children, node_bufs, dtype, len, registry, all_buffers, pool)
        when ENC_DECIMAL_BYTE_PARTS
          decode_decimal_byte_parts(meta, children, dtype, len, registry, all_buffers, pool)
        else
          decode_extended(enc_id, meta, children, node_bufs, dtype, len, Source.new(registry, all_buffers, pool))
        end
      end

      # -----------------------------------------------------------------------
      # Ownership and bounds helpers
      # -----------------------------------------------------------------------

      # Allocates a buffer of `count` elements of `width` bytes and yields its pointer to be
      # filled, releasing the buffer if filling raises.
      private def fill_buffer(t : T.class, count : Int32, pool : Arrow::MemoryPool, zero : Bool = false, width : Int32 = sizeof(T), & : Pointer(T) ->) : Arrow::AlignedBuffer forall T
        buf = Arrow::AlignedBuffer.allocate(count.to_i64 * width, pool: pool, zero: zero)
        begin
          yield buf.as_ptr(T)
        rescue ex
          buf.release
          raise ex
        end
        buf
      end

      # Yields a list for decoded child columns; everything in it is released afterwards.
      private def with_children(& : Array(Arrow::ColumnArray) ->)
        owned = [] of Arrow::ColumnArray
        begin
          yield owned
        ensure
          owned.each(&.release)
        end
      end

      private def require_bytes(raw : Bytes, needed : Int64, what : String) : Nil
        raise Error.new("Vortex #{what} buffer holds #{raw.size} bytes, needs #{needed}") if raw.size < needed
      end

      # Raises unless the first `count` values at `ptr` are all below `limit`, ignoring
      # the null slots of `nulls`.
      @[AlwaysInline]
      private def check_index_range(ptr : Pointer(T), count : Int32, limit : Int32, nulls : Arrow::ColumnArray? = nil) : Nil forall T
        return if count == 0
        {% if T == UInt8 || T == UInt16 %}
          return if limit > T::MAX
        {% end %}
        max = ptr[0]
        min = max
        count.times do |i|
          v = ptr[i]
          max = v if v > max
          {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
            min = v if v < min
          {% end %}
        end
        return unless min < 0 || max >= limit
        if nulls
          bad = (0...count).find { |i| !nulls.null?(i) && !(0 <= ptr[i] < limit) }
          return unless bad
          max = min = ptr[bad]
        end
        raise Error.new("Vortex dictionary code #{min < 0 ? min : max} out of bounds for #{limit} values")
      end

      # Validates every non-null dictionary code of `codes` against `limit` values.
      private def check_codes(codes : Arrow::ColumnArray, count : Int32, limit : Int32) : Nil
        raise Error.new("Vortex dictionary has #{codes.length} codes, needs #{count}") if codes.length < count
        nulls = codes if codes.null_count > 0
        case codes
        when Arrow::UInt8Array  then check_index_range(codes.values_ptr, count, limit, nulls)
        when Arrow::UInt16Array then check_index_range(codes.values_ptr, count, limit, nulls)
        when Arrow::UInt32Array then check_index_range(codes.values_ptr, count, limit, nulls)
        when Arrow::UInt64Array then check_index_range(codes.values_ptr, count, limit, nulls)
        when Arrow::Int8Array   then check_index_range(codes.values_ptr, count, limit, nulls)
        when Arrow::Int16Array  then check_index_range(codes.values_ptr, count, limit, nulls)
        when Arrow::Int32Array  then check_index_range(codes.values_ptr, count, limit, nulls)
        when Arrow::Int64Array  then check_index_range(codes.values_ptr, count, limit, nulls)
        else                         raise UnsupportedError.new("Expected integer dictionary codes, got #{codes.class}")
        end
      ensure
        Arrow.keep_alive(codes)
      end

      # Decodes the patch children starting at `children[first]` and applies them to
      # `base`, whose ownership passes to this method.
      private def decode_and_apply_patches(
        base : Arrow::ColumnArray,
        children : Array(ArrayNode),
        first : Int32,
        meta : PatchesMeta,
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
        preserve_validity : Bool = false,
        chunked : Bool = false,
        picks : Array(UInt32)? = nil,
      ) : Arrow::ColumnArray
        return base if meta.len == 0_u64
        with_children do |owned|
          begin
            count = meta.len.to_i32
            owned << (idxs = decode_node(children[first], DType.primitive(meta.indices_ptype, false), count, registry, all_buffers, pool))
            owned << (vals = decode_node(children[first + 1], dtype, count, registry, all_buffers, pool))
            chunk_offs : Arrow::ColumnArray? = nil
            if chunked && (co_pt = meta.chunk_offsets_ptype) && (co_len = meta.chunk_offsets_len) && co_len > 0_u64
              owned << (chunk_offs = decode_node(children[first + 2], DType.primitive(co_pt, false), co_len.to_i32, registry, all_buffers, pool))
            end
            pairs = resolve_patches(idxs, meta.offset, len, chunk_offs, meta.offset_within_chunk)
            pairs = pick_patches(pairs, picks) if picks
          rescue ex
            base.release
            raise ex
          end
          apply_patches(base, vals, pairs, picks.try(&.size) || len, pool, preserve_validity: preserve_validity)
        end
      end

      # Returns the patches of the rows `picks`, as patches of their positions in `picks`.
      private def pick_patches(pairs : Array({Int32, Int32}), picks : Array(UInt32)) : Array({Int32, Int32})
        unless pairs.each_cons_pair.all? { |a, b| a[1] < b[1] }
          pairs = pairs.sort_by { |_, tidx| tidx }
        end
        picked = [] of {Int32, Int32}
        picks.each_with_index do |row, i|
          at = pairs.bsearch { |_, tidx| tidx >= row }
          picked << {at[0], i} if at && at[1] == row
        end
        picked
      end

      # -----------------------------------------------------------------------
      # Validity child decoding helper
      # -----------------------------------------------------------------------
      private def decode_validity_child(
        child : ArrayNode?,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ValidityBitmap?
        return nil unless child
        bool_arr = decode_node(child, DType.bool(false), len, registry, all_buffers, pool).as(Arrow::BooleanArray)
        begin
          bits = bool_arr.values
          return nil if bits.length == len && bits.all_valid?
          bool_arr.values.retain
        ensure
          bool_arr.release
        end
      end

      # -----------------------------------------------------------------------
      # Core Encodings Decoders
      # -----------------------------------------------------------------------
      private def decode_primitive(
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        raw = node_bufs[0]? || Bytes.empty
        stor = dtype.storage_dtype
        if stor.tag.decimal?
          validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)
          # Infer decimal integer width from raw byte length if encoded via Primitive
          val_type = if len > 0
                       case raw.size // len
                       when  1 then 0_u8
                       when  2 then 1_u8
                       when  4 then 2_u8
                       when  8 then 3_u8
                       when 16 then 4_u8
                       when 32 then 5_u8
                       else         3_u8
                       end
                     else
                       3_u8
                     end
          return build_decimal_from_raw(val_type, dtype.to_data_type, raw, len, validity, pool)
        end
        ptype = stor.ptype || raise Error.new("Primitive encoding requires Primitive DType, got #{dtype.tag}")
        validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)
        build_primitive_from_raw(ptype, dtype.to_data_type, raw, len, validity, pool)
      end

      private def decode_primitive_slice(
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        full_len : Int32,
        start_row : Int32,
        slice_len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray?
        stor = dtype.storage_dtype
        return nil if stor.tag.decimal?
        ptype = stor.ptype
        return nil unless ptype
        raw = node_bufs[0]? || Bytes.empty
        require_bytes(raw, full_len.to_i64 * ptype.byte_width, "primitive")
        full_val = decode_validity_child(children[0]?, full_len, registry, all_buffers, pool)
        validity = if v = full_val
                     sv = v.slice(start_row, slice_len)
                     v.release
                     sv
                   else
                     nil
                   end
        bw = ptype.byte_width
        sub_raw = raw[start_row * bw, slice_len * bw]
        build_primitive_from_raw(ptype, dtype.to_data_type, sub_raw, slice_len, validity, pool)
      end

      private def decode_primitive_rows(
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        full_len : Int32,
        row_indices : Array(UInt32),
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray?
        stor = dtype.storage_dtype
        return nil if stor.tag.decimal?
        ptype = stor.ptype
        return nil unless ptype
        raw = node_bufs[0]? || Bytes.empty
        require_bytes(raw, full_len.to_i64 * ptype.byte_width, "primitive")
        full_val = decode_validity_child(children[0]?, full_len, registry, all_buffers, pool)
        out_len = row_indices.size
        validity = if fv = full_val
                     begin
                       extract_validity_rows(fv, row_indices, pool)
                     ensure
                       fv.release
                     end
                   else
                     nil
                   end
        dt = dtype.to_data_type
        begin
          case ptype
          when .u8?  then gather_prim_raw(UInt8, dt, raw, row_indices, validity, pool)
          when .u16? then gather_prim_raw(UInt16, dt, raw, row_indices, validity, pool)
          when .u32? then gather_prim_raw(UInt32, dt, raw, row_indices, validity, pool)
          when .u64? then gather_prim_raw(UInt64, dt, raw, row_indices, validity, pool)
          when .i8?  then gather_prim_raw(Int8, dt, raw, row_indices, validity, pool)
          when .i16? then gather_prim_raw(Int16, dt, raw, row_indices, validity, pool)
          when .i32? then gather_prim_raw(Int32, dt, raw, row_indices, validity, pool)
          when .i64? then gather_prim_raw(Int64, dt, raw, row_indices, validity, pool)
          when .f16? then gather_prim_raw(Arrow::Float16, dt, raw, row_indices, validity, pool)
          when .f32? then gather_prim_raw(Float32, dt, raw, row_indices, validity, pool)
          when .f64? then gather_prim_raw(Float64, dt, raw, row_indices, validity, pool)
          else            nil
          end
        rescue ex
          validity.try(&.release)
          raise ex
        end
      end

      private def gather_prim_raw(
        t : T.class,
        dt : Arrow::DataType,
        raw : Bytes,
        row_indices : Array(UInt32),
        validity : Arrow::ValidityBitmap?,
        pool : Arrow::MemoryPool,
      ) : Arrow::PrimitiveArray(T) forall T
        out_len = row_indices.size
        src = Slice.new(raw.to_unsafe.as(Pointer(T)), raw.size // sizeof(T))
        buf = fill_buffer(T, out_len, pool) do |dst|
          row_indices.each_with_index { |ri, i| dst[i] = src[ri] }
        end
        Arrow::PrimitiveArray(T).new(buf, out_len, validity, dt)
      end

      private def extract_validity_rows(
        src : Arrow::ValidityBitmap,
        row_indices : Array(UInt32),
        pool : Arrow::MemoryPool,
      ) : Arrow::ValidityBitmap?
        return nil if src.null_count == 0
        vb = Arrow::ValidityBitmapBuilder.new(row_indices.size, pool: pool)
        has_null = false
        begin
          row_indices.each do |ri|
            v = src.valid?(ri.to_i32)
            has_null = true unless v
            vb.append(v)
          end
          if has_null
            vb.finish
          else
            vb.release
            nil
          end
        rescue ex
          vb.release
          raise ex
        end
      end

      # Decodes `vortex.decimal` (`DecimalArray` / `DecimalMetadata`) into the unscaled values of
      # a `Decimal128Array`, or of an `Int256Array` above 38 digits.
      # Supports all Vortex `DecimalType` widths (I8..I256).
      private def decode_decimal(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        raise Error.new("#{ENC_DECIMAL} cannot hold #{dtype.tag}") unless dtype.storage_dtype.tag.decimal?
        values_type = 0_u8
        unless meta.empty?
          r = Proto::Reader.new(meta)
          r.each_field do |f, w|
            if f == 1
              values_type = r.read_varint.to_u8
            else
              r.skip(w)
            end
          end
        end
        validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)
        raw = node_bufs[0]? || Bytes.empty
        build_decimal_from_raw(values_type, dtype.to_data_type, raw, len, validity, pool)
      end

      # Decodes `vortex.decimal_byte_parts`: the unscaled values as a signed integer child.
      private def decode_decimal_byte_parts(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        msp_ptype = PType::U8
        lower_parts = 0_u64
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then msp_ptype = PType.from_value(r.read_varint.to_u8)
          when 2 then lower_parts = r.read_varint
          else        r.skip(w)
          end
        end
        raise UnsupportedError.new("Unsupported vortex.decimal_byte_parts with #{lower_parts} lower parts") if lower_parts != 0
        raise Error.new("vortex.decimal_byte_parts requires a decimal dtype, got #{dtype.tag}") unless dtype.storage_dtype.tag.decimal?

        with_children do |owned|
          owned << (msp = decode_node(children[0], DType.primitive(msp_ptype, dtype.nullable?), len, registry, all_buffers, pool))
          build_decimals(dtype.to_data_type, len, msp.validity.try(&.retain), pool) { |i| read_int_at(msp, i).to_i128 }
        end
      end

      # Builds a decimal array of type `dt` from the unscaled values that the block returns for
      # the valid rows. Takes ownership of `validity`.
      private def build_decimals(dt : Arrow::DataType, len : Int32, validity : Arrow::ValidityBitmap?, pool : Arrow::MemoryPool, & : Int32 -> Int128 | Arrow::Int256) : Arrow::ColumnArray
        if dt.kind.decimal256?
          buf = fill_buffer(Arrow::Int256, len, pool) do |dst|
            len.times do |i|
              value = validity && validity.null?(i) ? 0_i128 : yield(i)
              dst[i] = value.is_a?(Int128) ? Arrow::Int256.new(value) : value
            end
          end
          return Arrow::Int256Array.new(buf, len, validity, dt)
        end
        buf = fill_buffer(Int128, len, pool) do |dst|
          len.times do |i|
            value = validity && validity.null?(i) ? 0_i128 : yield(i)
            dst[i] = value.is_a?(Int128) ? value : narrow_decimal(value)
          end
        end
        Arrow::Decimal128Array.new(buf, len, validity, dt)
      rescue ex
        validity.try(&.release)
        raise ex
      end

      private def narrow_decimal(value : Arrow::Int256) : Int128
        low = value.to_i128!
        raise Error.new("Vortex decimal value #{value} exceeds 38 digits") if Arrow::Int256.new(low) != value
        low
      end

      private def build_decimal_from_raw(
        values_type : UInt8,
        dt : Arrow::DataType,
        raw : Bytes,
        len : Int32,
        validity : Arrow::ValidityBitmap?,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        begin
          raise UnsupportedError.new("Unsupported Vortex DecimalType: #{values_type}") if values_type > 5_u8
          require_bytes(raw, len.to_i64 << values_type, "decimal")
        rescue ex
          validity.try(&.release)
          raise ex
        end
        {% unless flag?(:big_endian) %}
          # The file holds just what the array does.
          wide = dt.kind.decimal256?
          if values_type == (wide ? 5_u8 : 4_u8)
            size = len.to_i64 << values_type
            begin
              buf = fill_buffer(UInt8, len, pool, width: 1 << values_type) { |dst| dst.copy_from(raw.to_unsafe, size) }
            rescue ex
              validity.try(&.release)
              raise ex
            end
            return wide ? Arrow::Int256Array.new(buf, len, validity, dt) : Arrow::Decimal128Array.new(buf, len, validity, dt)
          end
        {% end %}
        build_decimals(dt, len, validity, pool) do |i|
          case values_type
          when 0_u8 then raw[i].to_i8!.to_i128
          when 1_u8 then IO::ByteFormat::LittleEndian.decode(Int16, raw[i * 2, 2]).to_i128
          when 2_u8 then IO::ByteFormat::LittleEndian.decode(Int32, raw[i * 4, 4]).to_i128
          when 3_u8 then IO::ByteFormat::LittleEndian.decode(Int64, raw[i * 8, 8]).to_i128
          when 4_u8 then decode_signed_le_i128(raw[i.to_i64 * 16, 16])
          else           decode_signed_le_i256(raw[i.to_i64 * 32, 32])
          end
        end
      end

      # :nodoc:
      # The bytes of a decimal scalar, and the value that they stand for.
      def decimal_bytes(value : Int32 | Int64 | Int128 | Arrow::Int256) : Bytes
        value.is_a?(Arrow::Int256) ? encode_i256_le(value) : encode_i128_le(value.to_i128)
      end

      # :nodoc:
      def decimal_from(bytes : Bytes) : Arrow::Int256
        decode_signed_le_i256(bytes)
      end

      # Reads a little-endian two's complement integer of up to 32 bytes.
      private def decode_signed_le_i256(slice : Bytes) : Arrow::Int256
        raise Error.new("Vortex decimal value has #{slice.size} bytes") if slice.size > 32
        return Arrow::Int256.new(0) if slice.empty?
        fill = slice[-1] & 0x80 == 0 ? 0_u8 : 0xFF_u8
        big = StaticArray(UInt8, 32).new(fill)
        slice.each_with_index { |byte, i| big[31 - i] = byte }
        Arrow::Int256.from_big_endian(big.to_slice)
      end

      private def encode_i256_le(value : Arrow::Int256) : Bytes
        big = value.to_big_endian
        Bytes.new(32) { |i| big[31 - i] }
      end

      private def decode_signed_le_i128(slice : Bytes) : Int128
        return 0_i128 if slice.empty?
        n = Math.min(slice.size, 16)
        neg = (slice[n - 1] & 0x80_u8) != 0_u8
        u = 0_u128
        n.times do |i|
          u |= slice[i].to_u128 << (i * 8)
        end
        # Wider integers are fine as long as the extra bytes are only sign extension.
        fill = neg ? 0xFF_u8 : 0_u8
        raise UnsupportedError.new("Vortex decimal value exceeds 128 bits") unless slice[n..].all?(fill)
        if neg && n < 16
          (n...16).each { |i| u |= 0xFF_u128 << (i * 8) }
        end
        u.to_i128!
      end

      private def encode_i128_le(v : Int128) : Bytes
        out = Bytes.new(16)
        u = v.to_u128!
        16.times { |i| out[i] = ((u >> (i * 8)) & 0xFF_u128).to_u8 }
        out
      end

      private def build_primitive_from_raw(
        ptype : PType,
        dt : Arrow::DataType,
        raw : Bytes?,
        len : Int32,
        validity : Arrow::ValidityBitmap?,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        begin
          case ptype
          when .u8?  then copy_prim_buf(UInt8, dt, raw, len, validity, pool)
          when .u16? then copy_prim_buf(UInt16, dt, raw, len, validity, pool)
          when .u32? then copy_prim_buf(UInt32, dt, raw, len, validity, pool)
          when .u64? then copy_prim_buf(UInt64, dt, raw, len, validity, pool)
          when .i8?  then copy_prim_buf(Int8, dt, raw, len, validity, pool)
          when .i16? then copy_prim_buf(Int16, dt, raw, len, validity, pool)
          when .i32? then copy_prim_buf(Int32, dt, raw, len, validity, pool)
          when .i64? then copy_prim_buf(Int64, dt, raw, len, validity, pool)
          when .f32? then copy_prim_buf(Float32, dt, raw, len, validity, pool)
          when .f64? then copy_prim_buf(Float64, dt, raw, len, validity, pool)
          when .f16? then copy_prim_buf(Arrow::Float16, dt, raw, len, validity, pool)
          else
            raise UnsupportedError.new("Unsupported Vortex PType: #{ptype}")
          end
        rescue ex
          validity.try(&.release)
          raise ex
        end
      end

      # Wraps `buf`, which holds `len` values of `ptype`, in the matching array class.
      private def primitive_from_buffer(
        ptype : PType,
        dt : Arrow::DataType,
        buf : Arrow::AlignedBuffer,
        len : Int32,
        validity : Arrow::ValidityBitmap?,
      ) : Arrow::ColumnArray
        case ptype
        in .u8?  then Arrow::UInt8Array.new(buf, len, validity, dt)
        in .u16? then Arrow::UInt16Array.new(buf, len, validity, dt)
        in .u32? then Arrow::UInt32Array.new(buf, len, validity, dt)
        in .u64? then Arrow::UInt64Array.new(buf, len, validity, dt)
        in .i8?  then Arrow::Int8Array.new(buf, len, validity, dt)
        in .i16? then Arrow::Int16Array.new(buf, len, validity, dt)
        in .i32? then Arrow::Int32Array.new(buf, len, validity, dt)
        in .i64? then Arrow::Int64Array.new(buf, len, validity, dt)
        in .f16? then Arrow::Float16Array.new(buf, len, validity, dt)
        in .f32? then Arrow::Float32Array.new(buf, len, validity, dt)
        in .f64? then Arrow::Float64Array.new(buf, len, validity, dt)
        end
      end

      private def copy_prim_buf(
        t : T.class,
        dt : Arrow::DataType,
        raw : Bytes?,
        len : Int32,
        validity : Arrow::ValidityBitmap?,
        pool : Arrow::MemoryPool,
      ) : Arrow::PrimitiveArray(T) forall T
        byte_len = len.to_i64 * sizeof(T)
        require_bytes(raw, byte_len, "primitive") if raw
        buf = Arrow::AlignedBuffer.allocate(byte_len, pool: pool, zero: raw.nil?)
        raw.to_unsafe.copy_to(buf.data_ptr, byte_len) if raw
        Arrow::PrimitiveArray(T).new(buf, len, validity, dt)
      end

      private def decode_null(dtype : DType, len : Int32, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        decode_constant_from_scalar(VortexScalar.null, dtype, len, pool)
      end

      private def decode_constant(
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        sc = VortexScalar.from_proto(node_bufs[0]? || Bytes.empty)
        decode_constant_from_scalar(sc, dtype, len, pool)
      end

      private def decode_constant_from_scalar(
        sc : VortexScalar,
        dtype : DType,
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        stor = dtype.storage_dtype
        dt = dtype.to_data_type
        return rewrap_data_type(decode_constant_from_scalar(sc, stor, len, pool), dt) if dtype.uuid?

        if sc.null?
          return build_all_null_array(stor, dt, len, Arrow::ValidityBitmap.new_filled(len, false, pool), pool)
        end

        case stor.tag
        when .null?
          build_all_null_array(stor, dt, len, nil, pool)
        when .bool?
          raise Error.new("Vortex Bool constant holds a #{sc.kind} scalar") unless sc.kind.bool?
          Arrow::BooleanArray.new(Arrow::ValidityBitmap.new_filled(len, sc.bool_val, pool), nil, len)
        when .utf8?
          raise Error.new("Vortex #{stor.tag} constant holds a #{sc.kind} scalar") unless sc.kind.bytes? || sc.kind.string?
          repeat_bytes(Arrow::Utf8ViewArray, sc.as_bytes, len, pool)
        when .binary?
          raise Error.new("Vortex #{stor.tag} constant holds a #{sc.kind} scalar") unless sc.kind.bytes? || sc.kind.string?
          repeat_bytes(Arrow::BinaryViewArray, sc.as_bytes, len, pool)
        when .primitive?
          pt = stor.ptype.not_nil!
          matches = case pt
                    when .f16? then sc.kind.f16? || (sc.kind.u_int64? && sc.as_u64 <= UInt16::MAX) # older writers store the bits as an integer
                    when .f32? then sc.kind.float32?
                    when .f64? then sc.kind.float64?
                    else            sc.kind.int64? || sc.kind.u_int64?
                    end
          raise Error.new("Vortex #{pt} constant holds a #{sc.kind} scalar") unless matches
          case pt
          when .u8?  then fill_prim_const(UInt8, dt, len, sc.as_u64.to_u8!, pool)
          when .u16? then fill_prim_const(UInt16, dt, len, sc.as_u64.to_u16!, pool)
          when .u32? then fill_prim_const(UInt32, dt, len, sc.as_u64.to_u32!, pool)
          when .u64? then fill_prim_const(UInt64, dt, len, sc.as_u64, pool)
          when .i8?  then fill_prim_const(Int8, dt, len, sc.as_i64.to_i8!, pool)
          when .i16? then fill_prim_const(Int16, dt, len, sc.as_i64.to_i16!, pool)
          when .i32? then fill_prim_const(Int32, dt, len, sc.as_i64.to_i32!, pool)
          when .i64? then fill_prim_const(Int64, dt, len, sc.as_i64, pool)
          when .f32? then fill_prim_const(Float32, dt, len, sc.f32_val, pool)
          when .f64? then fill_prim_const(Float64, dt, len, sc.f64_val, pool)
          when .f16? then fill_prim_const(Arrow::Float16, dt, len, Arrow::Float16.from_bits(sc.as_u64.to_u16!), pool)
          else            raise UnsupportedError.new("Unsupported constant PType #{pt}")
          end
        when .decimal?
          unscaled = case sc.kind
                     when .bytes?   then decode_signed_le_i256(sc.bytes_val)
                     when .int64?   then sc.as_i64.to_i128
                     when .u_int64? then sc.as_u64.to_i128
                     else                raise Error.new("Vortex Decimal constant holds a #{sc.kind} scalar")
                     end
          build_decimals(dt, len, nil, pool) { unscaled }
        when .fixed_size_binary?
          width = dt.fixed_byte_width
          raise Error.new("Vortex #{stor.tag} constant holds a #{sc.kind} scalar") unless sc.kind.bytes? && sc.bytes_val.size == width
          buf = fill_buffer(UInt8, len, pool, width: width) do |dst|
            len.times { |i| (dst + i.to_i64 * width).copy_from(sc.bytes_val.to_unsafe, width) }
          end
          Arrow::FixedSizeBinaryArray.new(buf, len, nil, dt)
        when .map?
          map_from_list(decode_constant_from_scalar(sc, map_list_dtype(stor), len, pool), stor)
        when .variant?
          decode_constant_variant(sc, dtype, len, pool)
        when .union?
          decode_constant_union(sc, dtype, len, pool)
        when .list?, .fixed_size_list?
          elem_dt = stor.element_dtype.not_nil!
          if stor.tag.fixed_size_list? && sc.list_val.size != dt.fixed_list_size
            raise Error.new("Vortex constant holds #{sc.list_val.size} items for lists of #{dt.fixed_list_size}")
          end
          repeat_list(sc.list_val, elem_dt, dt, len, pool)
        when .struct?
          decoded_fields = [] of Arrow::ColumnArray
          begin
            stor.field_dtypes.each_with_index do |fdt, i|
              fsc = sc.list_val[i]? || VortexScalar.null
              decoded_fields << decode_constant_from_scalar(fsc, fdt, len, pool)
            end
            Arrow::StructArray.new(stor.field_names.dup, decoded_fields, len, nil, dt)
          rescue ex
            decoded_fields.each(&.release)
            raise ex
          end
        else
          raise UnsupportedError.new("Unsupported Vortex constant DType: #{stor.tag}")
        end
      end

      private def fill_prim_const(t : T.class, dt : Arrow::DataType, len : Int32, val : T, pool : Arrow::MemoryPool) : Arrow::PrimitiveArray(T) forall T
        buf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
        ptr = buf.as_ptr(T)
        len.times { |i| ptr[i] = val }
        Arrow::PrimitiveArray(T).new(buf, len, nil, dt)
      end

      # An array of `len` lists holding the same `items`.
      private def repeat_list(items : Array(VortexScalar), elem_dt : DType, dt : Arrow::DataType, len : Int32, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        size = items.size
        raise Error.new("Vortex constant of #{len} lists has too many items") if size.to_i64 * len > Int32::MAX
        with_children do |owned|
          if size == 0
            owned << (values = build_empty_array(elem_dt, pool))
          else
            items.each { |item| owned << decode_constant_from_scalar(item, elem_dt, 1, pool) }
            owned << (row = Arrow::Kernels.concat_arrays(owned.dup, pool))
            sel = Arrow::SelectionVector.new(fill_buffer(UInt32, size * len, pool) { |dst| (size * len).times { |i| dst[i] = (i % size).to_u32 } }, size * len)
            begin
              owned << (values = Arrow::Kernels.take(row, sel, pool))
            ensure
              sel.release
            end
          end
          next Arrow::FixedSizeListArray.new(values.retain, size, len, nil, dt) if dt.fixed_size_list?
          offsets = fill_buffer(Int32, len + 1, pool) { |dst| (len + 1).times { |i| dst[i] = i * size } }
          Arrow::ListArray.new(offsets, values.retain, len, nil, 0, dt)
        end
      end

      # An array of `len` views of the same bytes.
      private def repeat_bytes(kind : A.class, bytes : Bytes, len : Int32, pool : Arrow::MemoryPool) : A forall A
        data = [] of Arrow::AlignedBuffer
        if bytes.size <= Arrow::StringView::INLINE_MAX_LEN
          view = Arrow::StringView.make_inline(bytes.to_unsafe, bytes.size)
        else
          view = Arrow::StringView.make_outline(bytes.to_unsafe, bytes.size, 0, 0)
          data << fill_buffer(UInt8, bytes.size, pool) { |dst| bytes.copy_to(dst, bytes.size) }
        end
        begin
          views = fill_buffer(Arrow::StringView, len, pool) { |dst| len.times { |i| dst[i] = view } }
        rescue ex
          data.each(&.release)
          raise ex
        end
        A.new(views, data, len, nil)
      end

      # Builds an array of nulls, taking ownership of `validity`.
      private def build_all_null_array(stor : DType, dt : Arrow::DataType, len : Int32, validity : Arrow::ValidityBitmap?, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        null_array(stor, dt, len, validity, pool)
      rescue ex
        validity.try(&.release)
        raise ex
      end

      private def null_array(stor : DType, dt : Arrow::DataType, len : Int32, validity : Arrow::ValidityBitmap?, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        case stor.tag
        when .bool?
          words = Arrow::ValidityBitmap.words_for_bits(len)
          vbuf = Arrow::AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
          Arrow::BooleanArray.new(Arrow::ValidityBitmap.new(vbuf, 0, len), validity, len)
        when .null?
          validity.try(&.release)
          Arrow::NullColumnArray.new(len)
        when .fixed_size_binary?
          Arrow::FixedSizeBinaryArray.new(fill_buffer(UInt8, len, pool, zero: true, width: dt.fixed_byte_width) { }, len, validity, dt)
        when .map?
          list_dt = map_list_dtype(stor)
          map_from_list(null_array(list_dt, list_dt.to_data_type, len, validity, pool), stor)
        when .union?
          union = unselected_union(stor, len, pool)
          validity.try(&.release)
          union
        when .variant?
          fields = stor.variant_fields
          as_struct = DType.struct(fields.map(&.first), fields.map(&.last.as_nullable), true)
          null_array(as_struct, dt, len, validity, pool)
        when .utf8?
          views = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(Arrow::StringView), pool: pool, zero: true)
          Arrow::Utf8ViewArray.new(views, [] of Arrow::AlignedBuffer, len, validity)
        when .binary?
          views = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(Arrow::StringView), pool: pool, zero: true)
          Arrow::BinaryViewArray.new(views, [] of Arrow::AlignedBuffer, len, validity)
        when .primitive?
          array = build_primitive_from_raw(stor.ptype.not_nil!, dt, nil, len, validity.try(&.retain), pool)
          validity.try(&.release)
          array
        when .decimal?
          if dt.kind.decimal256?
            Arrow::Int256Array.new(fill_buffer(Arrow::Int256, len, pool, zero: true) { }, len, validity, dt)
          else
            Arrow::Decimal128Array.new(fill_buffer(Int128, len, pool, zero: true) { }, len, validity, dt)
          end
        when .fixed_size_list?
          elements = decode_unselected(stor.element_dtype.not_nil!, fixed_list_elements(len, dt.fixed_list_size), pool)
          Arrow::FixedSizeListArray.new(elements, dt.fixed_list_size, len, validity, dt)
        when .list?
          elem_dt = stor.element_dtype || DType.primitive(PType::I64, true)
          obuf = Arrow::AlignedBuffer.allocate((len.to_i64 + 1) * 4, pool: pool, zero: true)
          vals = begin
            build_empty_array(elem_dt, pool)
          rescue ex
            obuf.release
            raise ex
          end
          Arrow::ListArray.new(obuf, vals, len, validity, 0, dt)
        when .struct?
          decoded = [] of Arrow::ColumnArray
          begin
            stor.field_dtypes.each do |fdt|
              decoded << decode_unselected(fdt, len, pool)
            end
            Arrow::StructArray.new(stor.field_names.dup, decoded, len, validity, dt)
          rescue ex
            decoded.each(&.release)
            raise ex
          end
        else
          raise UnsupportedError.new("Cannot build all-null array for #{stor.tag}")
        end
      end

      private def decode_bool(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::BooleanArray
        bit_offset = 0
        unless meta.empty?
          r = Proto::Reader.new(meta)
          r.each_field do |f, w|
            if f == 1
              bit_offset = r.read_varint.to_i32
            else
              r.skip(w)
            end
          end
        end
        validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)
        raw = node_bufs[0]? || Bytes.empty
        if raw.size.to_i64 * 8 < bit_offset.to_i64 + len
          validity.try(&.release)
          raise Error.new("Vortex bool buffer holds #{raw.size} bytes, needs #{bit_offset.to_i64 + len} bits")
        end
        boolean_array(len, validity, pool) do |dst|
          if bit_offset == 0
            raw.to_unsafe.copy_to(dst, Math.min((len + 7) // 8, raw.size))
          else
            len.times do |i|
              src_bit = i + bit_offset
              if ((raw[src_bit >> 3] >> (src_bit & 7)) & 1_u8) != 0_u8
                dst[i >> 3] |= (1_u8 << (i & 7))
              end
            end
          end
        end
      end

      # A boolean array of the bits that the block sets in a zeroed buffer. Takes ownership of
      # `validity`.
      private def boolean_array(len : Int32, validity : Arrow::ValidityBitmap?, pool : Arrow::MemoryPool, & : Pointer(UInt8) ->) : Arrow::BooleanArray
        begin
          bits = fill_buffer(UInt8, Arrow::ValidityBitmap.words_for_bits(len) * 8, pool, zero: true) { |dst| yield dst }
        rescue ex
          validity.try(&.release)
          raise ex
        end
        Arrow::BooleanArray.new(Arrow::ValidityBitmap.new(bits, 0, len), validity, len)
      end

      private def decode_bytebool(
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::BooleanArray
        raw = node_bufs[0]? || Bytes.empty
        require_bytes(raw, len.to_i64, "bytebool")
        validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)
        boolean_array(len, validity, pool) do |dst|
          len.times { |i| dst[i >> 3] |= (1_u8 << (i & 7)) if raw[i] != 0_u8 }
        end
      end

      # Returns a builder for `rows` strings. Releases `owned` if there is no memory for it.
      private def views_builder(rows : Int32, pool : Arrow::MemoryPool, *owned) : Arrow::Utf8ViewArrayBuilder
        Arrow::Utf8ViewArrayBuilder.new(rows, pool: pool)
      rescue ex
        owned.each { |handle| handle.try(&.release) }
        raise ex
      end

      private def decode_varbinview(
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
        max_rows : Int32? = nil,
        start_row : Int32 = 0,
        slice_len : Int32? = nil,
      ) : Arrow::ColumnArray
        out_len = if sl = slice_len
                    Math.min(sl, Math.max(0, len - start_row))
                  elsif mr = max_rows
                    Math.min(mr, Math.max(0, len - start_row))
                  else
                    Math.max(0, len - start_row)
                  end
        validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)
        views = node_bufs.last? || Bytes.empty
        data_bufs = node_bufs.size > 1 ? node_bufs[0...-1] : [] of Bytes

        builder = views_builder(out_len, pool, validity)
        begin
          out_len.times do |k|
            i = start_row + k
            if validity && validity.null?(i)
              builder.append_null
            else
              vpos = i * 16
              sz = IO::ByteFormat::LittleEndian.decode(UInt32, views[vpos, 4]).to_i32
              if sz == 0
                builder.append_bytes(Bytes.empty)
              elsif sz <= 12
                builder.append_bytes(views[vpos + 4, sz])
              else
                bidx = IO::ByteFormat::LittleEndian.decode(UInt32, views[vpos + 8, 4]).to_i32
                boff = IO::ByteFormat::LittleEndian.decode(UInt32, views[vpos + 12, 4]).to_i32
                builder.append_bytes(data_bufs[bidx][boff, sz])
              end
            end
          end
          validity.try(&.release)
          rewrap_binary_if_needed(builder.finish, dtype)
        rescue ex
          validity.try(&.release)
          builder.release
          raise ex
        end
      end

      private def decode_varbinview_rows(
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
        row_indices : Array(UInt32),
      ) : Arrow::ColumnArray
        validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)
        views = node_bufs.last? || Bytes.empty
        data_bufs = node_bufs.size > 1 ? node_bufs[0...-1] : [] of Bytes

        builder = views_builder(row_indices.size, pool, validity)
        begin
          row_indices.each do |idx_u32|
            i = idx_u32.to_i32
            if validity && validity.null?(i)
              builder.append_null
            else
              vpos = i * 16
              sz = IO::ByteFormat::LittleEndian.decode(UInt32, views[vpos, 4]).to_i32
              if sz == 0
                builder.append_bytes(Bytes.empty)
              elsif sz <= 12
                builder.append_bytes(views[vpos + 4, sz])
              else
                bidx = IO::ByteFormat::LittleEndian.decode(UInt32, views[vpos + 8, 4]).to_i32
                boff = IO::ByteFormat::LittleEndian.decode(UInt32, views[vpos + 12, 4]).to_i32
                builder.append_bytes(data_bufs[bidx][boff, sz])
              end
            end
          end
          validity.try(&.release)
          rewrap_binary_if_needed(builder.finish, dtype)
        rescue ex
          validity.try(&.release)
          builder.release
          raise ex
        end
      end

      private def decode_varbin(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        offsets_ptype = PType::U8
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          if f == 1
            offsets_ptype = PType.from_value(r.read_varint.to_u8)
          else
            r.skip(w)
          end
        end
        offs_col = decode_node(children[0], DType.primitive(offsets_ptype, false), len + 1, registry, all_buffers, pool)
        validity = begin
          decode_validity_child(children[1]?, len, registry, all_buffers, pool)
        rescue ex
          offs_col.release
          raise ex
        end
        data = node_bufs[0]? || Bytes.empty
        builder = views_builder(len, pool, validity, offs_col)
        begin
          len.times do |i|
            if validity && validity.null?(i)
              builder.append_null
            else
              s = read_int_at(offs_col, i).to_i32
              e = read_int_at(offs_col, i + 1).to_i32
              builder.append_bytes(data[s, e - s])
            end
          end
          validity.try(&.release)
          rewrap_binary_if_needed(builder.finish, dtype)
        rescue ex
          validity.try(&.release)
          builder.release
          raise ex
        ensure
          offs_col.release
        end
      end

      private def decode_struct(
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::StructArray
        nfields = dtype.field_dtypes.size
        has_val = children.size == nfields + 1
        raise Error.new("Vortex struct has #{children.size} children for #{nfields} fields") unless has_val || children.size == nfields
        validity = has_val ? decode_validity_child(children[0], len, registry, all_buffers, pool) : nil
        field_nodes = has_val ? children[1..] : children
        decoded = [] of Arrow::ColumnArray
        begin
          nfields.times do |i|
            decoded << decode_node(field_nodes[i], dtype.field_dtypes[i], len, registry, all_buffers, pool)
          end
          Arrow::StructArray.new(dtype.field_names.dup, decoded, len, validity, dtype.to_data_type)
        rescue ex
          decoded.each(&.release)
          validity.try(&.release)
          raise ex
        end
      end

      private def decode_list(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ListArray
        elements_len = 0
        offset_ptype = PType::U8
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then elements_len = r.read_varint.to_i32
          when 2 then offset_ptype = PType.from_value(r.read_varint.to_u8)
          else        r.skip(w)
          end
        end
        elem_dt = dtype.element_dtype || DType.primitive(PType::I64, true)
        with_children do |owned|
          owned << (elems = decode_node(children[0], elem_dt, elements_len, registry, all_buffers, pool))
          owned << (offs_raw = decode_node(children[1], DType.primitive(offset_ptype, false), len + 1, registry, all_buffers, pool))
          off_buf = fill_buffer(Int32, len + 1, pool) do |dst|
            prev = 0
            (len + 1).times do |i|
              off = read_int_at(offs_raw, i).to_i32
              raise Error.new("Vortex list offset #{off} out of order or beyond #{elements_len} elements") if off < prev || off > elements_len
              dst[i] = prev = off
            end
          end
          validity = begin
            decode_validity_child(children[2]?, len, registry, all_buffers, pool)
          rescue ex
            off_buf.release
            raise ex
          end
          Arrow::ListArray.new(off_buf, elems.retain, len, validity, 0, dtype.to_data_type)
        end
      end

      private def decode_listview(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ListArray
        elements_len = 0
        offset_ptype = PType::U8
        size_ptype = PType::U8
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then elements_len = r.read_varint.to_i32
          when 2 then offset_ptype = PType.from_value(r.read_varint.to_u8)
          when 3 then size_ptype = PType.from_value(r.read_varint.to_u8)
          else        r.skip(w)
          end
        end
        elem_dt = dtype.element_dtype || DType.primitive(PType::I64, true)
        with_children do |owned|
          owned << (elems = decode_node(children[0], elem_dt, elements_len, registry, all_buffers, pool))
          owned << (offs = decode_node(children[1], DType.primitive(offset_ptype, false), len, registry, all_buffers, pool))
          owned << (sizes = decode_node(children[2], DType.primitive(size_ptype, false), len, registry, all_buffers, pool))
          validity = decode_validity_child(children[3]?, len, registry, all_buffers, pool)
          ends : Arrow::AlignedBuffer? = nil
          values : Arrow::ColumnArray? = nil
          begin
            ends = Arrow::AlignedBuffer.allocate((len.to_i64 + 1) * 4, pool: pool, zero: false)
            in_order = listview_ends(offs, sizes, validity, len, elements_len, ends.as_ptr(Int32))
            values = in_order ? elems.retain : gather_listview(elems, offs, ends.as_ptr(Int32), len, pool)
            Arrow::ListArray.new(ends, values, len, validity, 0, dtype.to_data_type)
          rescue ex
            values.try(&.release)
            ends.try(&.release)
            validity.try(&.release)
            raise ex
          end
        end
      end

      # Checks all lists and writes the offsets they have once they follow each other. Returns
      # whether they do so already.
      private def listview_ends(
        offs : Arrow::ColumnArray,
        sizes : Arrow::ColumnArray,
        validity : Arrow::ValidityBitmap?,
        len : Int32,
        elements_len : Int32,
        ends : Pointer(Int32),
      ) : Bool
        total = 0_i64
        in_order = true
        ends[0] = 0
        len.times do |i|
          unless validity && validity.null?(i)
            from = read_int_at(offs, i)
            size = read_int_at(sizes, i)
            unless 0 <= from <= elements_len && 0 <= size <= elements_len - from
              raise Error.new("Vortex listview [#{from}, +#{size}) out of bounds for #{elements_len} elements")
            end
            in_order = false if from != total && size > 0
            total += size
            raise Error.new("Vortex listview has more than #{Int32::MAX} elements") if total > Int32::MAX
          end
          ends[i + 1] = total.to_i32
        end
        in_order && total == elements_len
      end

      # Copies the elements of all lists in the order of the lists.
      private def gather_listview(elems : Arrow::ColumnArray, offs : Arrow::ColumnArray, ends : Pointer(Int32), len : Int32, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        total = ends[len]
        return elems.slice(0, 0) if total == 0
        picks = Arrow::AlignedBuffer.allocate(total.to_i64 * 4, pool: pool, zero: false)
        ptr = picks.as_ptr(UInt32)
        len.times do |i|
          size = ends[i + 1] - ends[i]
          next if size == 0
          from = read_int_at(offs, i).to_u32!
          target = ptr + ends[i]
          size.times { |k| target[k] = from &+ k }
        end
        sel = Arrow::SelectionVector.new(picks, total)
        begin
          Arrow::Kernels.take(elems, sel, pool)
        ensure
          sel.release
        end
      end

      private def decode_fixed_size_list(
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        dt = dtype.storage_dtype.to_data_type
        raise Error.new("#{ENC_FIXED_SIZE_LIST} cannot hold #{dtype.tag}") unless dt.fixed_size_list?
        size = dt.fixed_list_size
        with_children do |owned|
          owned << (elems = decode_node(children[0], dtype.storage_dtype.element_dtype.not_nil!, fixed_list_elements(len, size), registry, all_buffers, pool))
          validity = decode_validity_child(children[1]?, len, registry, all_buffers, pool)
          Arrow::FixedSizeListArray.new(elems.retain, size, len, validity, dt)
        end
      end

      private def fixed_list_elements(len : Int32, size : Int32) : Int32
        total = len.to_i64 * size
        raise UnsupportedError.new("#{len} fixed-size lists of #{size} elements exceed #{Int32::MAX} elements") if total > Int32::MAX
        total.to_i32
      end

      private def decode_ext(
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        stor = decode_node(children[0], dtype.storage_dtype, len, registry, all_buffers, pool)
        rewrap_data_type(stor, dtype.to_data_type)
      end

      private def decode_masked(
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        inner = decode_node(children[0], dtype.with_nullability(false), len, registry, all_buffers, pool)
        mask_val = begin
          decode_validity_child(children[1]?, len, registry, all_buffers, pool)
        rescue ex
          inner.release
          raise ex
        end
        # The type of a union depends on whether it has nulls.
        inner = relabel(inner, dtype.to_data_type) if inner.is_a?(Arrow::UnionArray)
        return inner unless mask_val
        attach_validity(inner, mask_val, pool)
      end

      private def decode_chunked(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        return build_empty_array(dtype, pool) if children.empty?
        # Children[0] in chunked array is chunk_offsets (UInt64) or children are chunks directly;
        # in Vortex 0.76 ChunkedArray: children[0] = chunk_offsets (U64, len = nchunks + 1), children[1..] = chunks!
        # (an array without chunks has only the offsets child).
        if children.size == 1 && len == 0
          build_empty_array(dtype, pool)
        elsif children.size >= 2
          nchunks = children.size - 1
          offs = decode_node(children[0], DType.primitive(PType::U64, false), nchunks + 1, registry, all_buffers, pool)
          parts = [] of Arrow::ColumnArray
          begin
            raise Error.new("Vortex chunk offsets do not cover #{len} rows") if read_int_at(offs, 0) != 0 || read_int_at(offs, nchunks) != len
            nchunks.times do |i|
              s = read_int_at(offs, i).to_i32
              e = read_int_at(offs, i + 1).to_i32
              parts << decode_node(children[i + 1], dtype, e - s, registry, all_buffers, pool)
            end
            Arrow::Kernels.concat_arrays(parts, pool)
          ensure
            offs.release
            parts.each(&.release)
          end
        else
          decode_node(children[0], dtype, len, registry, all_buffers, pool)
        end
      end

      # -----------------------------------------------------------------------
      # Dictionary, RunEnd, Sequence, Sparse, DateTimeParts, ZigZag
      # -----------------------------------------------------------------------
      # Sparse point-lookup decoder for `vortex.dict`: decodes only the small
      # dictionary values and takes ONLY `row_indices.size` codes before gathering,
      # avoiding materializing a 65k-row output array (e.g. 1 MiB Utf8ViewArray).
      private def decode_dict_rows(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
        row_indices : Array(UInt32),
        sel : Arrow::SelectionVector,
        preserve_dictionary : Bool = false,
      ) : Arrow::ColumnArray
        values_len = 0
        codes_ptype = PType::U8
        is_nullable_codes : Bool? = nil
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then values_len = r.read_varint.to_i32
          when 2 then codes_ptype = PType.from_value(r.read_varint.to_u8)
          when 3 then is_nullable_codes = r.read_varint != 0_u64
          else        r.skip(w)
          end
        end
        codes_null = is_nullable_codes.nil? ? dtype.nullable? : is_nullable_codes
        codes_dt = DType.primitive(codes_ptype, codes_null)
        taken_codes = if fast_codes = try_decode_node_rows(children[0], codes_dt, len, row_indices, sel, registry, all_buffers, pool)
                        fast_codes
                      else
                        full_codes = decode_node(children[0], codes_dt, len, registry, all_buffers, pool)
                        begin
                          Arrow::Kernels.take(full_codes, sel, pool)
                        ensure
                          full_codes.release
                        end
                      end
        vals = begin
          decode_node(children[1], dtype, values_len, registry, all_buffers, pool)
        rescue ex
          taken_codes.release
          raise ex
        end
        begin
          if preserve_dictionary && vals.is_a?(Arrow::Utf8ViewArray)
            build_dictionary_array(taken_codes, vals, row_indices.size, pool)
          else
            gather_dict(taken_codes, vals, dtype, row_indices.size, pool)
          end
        ensure
          taken_codes.release
          vals.release
        end
      end

      private def decode_dict(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
        max_rows : Int32? = nil,
        preserve_dictionary : Bool = false,
        start_row : Int32 = 0,
        slice_len : Int32? = nil,
      ) : Arrow::ColumnArray
        out_len = if sl = slice_len
                    Math.min(sl, Math.max(0, len - start_row))
                  elsif mr = max_rows
                    Math.min(mr, Math.max(0, len - start_row))
                  else
                    Math.max(0, len - start_row)
                  end
        values_len = 0
        codes_ptype = PType::U8
        is_nullable_codes : Bool? = nil
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then values_len = r.read_varint.to_i32
          when 2 then codes_ptype = PType.from_value(r.read_varint.to_u8)
          when 3 then is_nullable_codes = r.read_varint != 0_u64
          else        r.skip(w)
          end
        end
        codes_null = is_nullable_codes.nil? ? dtype.nullable? : is_nullable_codes
        codes_dt = DType.primitive(codes_ptype, codes_null)

        # Fused FastLanes BitPacked codes + Utf8View gather fast path (zero intermediate codes buffer!)
        if !preserve_dictionary && dtype.storage_dtype.tag.utf8? && !codes_null &&
           registry.resolve(children[0].encoding_idx) == ENC_FL_BITPACKED
          if fused = try_decode_dict_utf8_fused_bp(children[0], children[1], codes_ptype, values_len, dtype, start_row, out_len, registry, all_buffers, pool)
            return fused
          end
        end

        codes = if start_row > 0 || out_len < len
                  if fast = try_decode_node_slice(children[0], codes_dt, len, start_row, out_len, registry, all_buffers, pool)
                    fast
                  else
                    full_c = decode_node(children[0], codes_dt, len, registry, all_buffers, pool)
                    begin
                      full_c.slice(start_row, out_len)
                    ensure
                      full_c.release
                    end
                  end
                else
                  decode_node(children[0], codes_dt, len, registry, all_buffers, pool)
                end
        vals = begin
          decode_node(children[1], dtype, values_len, registry, all_buffers, pool)
        rescue ex
          codes.release
          raise ex
        end
        begin
          if preserve_dictionary && vals.is_a?(Arrow::Utf8ViewArray)
            build_dictionary_array(codes, vals, out_len, pool)
          else
            gather_dict(codes, vals, dtype, out_len, pool)
          end
        ensure
          codes.release
          vals.release
        end
      end

      # Constructs a `Arrow::DictionaryArray` directly from decoded Vortex
      # dictionary `codes` and `vals : Utf8ViewArray` without materializing a
      # dense `Utf8ViewArray` of duplicate `StringView` slots.
      # Reuses 32-bit code buffers zero-copy when `vals` has no nulls, and
      # combines `codes` + `vals` nullability into the output validity bitmap.
      def build_dictionary_array(
        codes : Arrow::ColumnArray,
        vals : Arrow::Utf8ViewArray,
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::DictionaryArray
        codes_has_null = codes.null_count > 0
        vals_has_null = vals.null_count > 0

        check_codes(codes, len, vals.length)
        # Null slots may hold arbitrary codes: zero them unless the dictionary can index anything.
        if !vals_has_null && !codes_has_null
          keys_arr : Arrow::Int32Array? = nil
          begin
            if codes.is_a?(Arrow::Int32Array)
              kbuf = len < codes.length ? codes.values.slice(0, len * sizeof(Int32)) : codes.values.retain
              keys_arr = Arrow::Int32Array.new(kbuf, len, nil)
            elsif codes.is_a?(Arrow::UInt32Array)
              kbuf = len < codes.length ? codes.values.slice(0, len * sizeof(Int32)) : codes.values.retain
              keys_arr = Arrow::Int32Array.new(kbuf, len, nil)
            else
              kbuf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(Int32), pool: pool, zero: false)
              begin
                fill_i32_values(codes, kbuf.as_ptr(Int32), len) if len > 0
                keys_arr = Arrow::Int32Array.new(kbuf, len, nil)
              rescue ex
                kbuf.release
                raise ex
              end
            end
            return Arrow::DictionaryArray.new(keys_arr.not_nil!, vals.retain, nil)
          rescue ex
            keys_arr.try(&.release)
            raise ex
          end
        end

        # Combine codes + vals nullability
        # into a single output validity bitmap and zero out null keys.
        kbuf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(Int32), pool: pool, zero: false)
        vb = begin
          Arrow::ValidityBitmapBuilder.new(len, pool: pool)
        rescue ex
          kbuf.release
          raise ex
        end
        begin
          kptr = kbuf.as_ptr(Int32)
          i = 0
          while i < len
            null_code = codes_has_null && codes.null?(i)
            kptr[i] = read_int_at(codes, i).to_i32 unless null_code
            if null_code || vals.null?(kptr[i])
              kptr[i] = 0_i32
              vb.append(false)
            else
              vb.append(true)
            end
            i += 1
          end
          keys_arr = Arrow::Int32Array.new(kbuf, len, nil)
          out_val = vb.finish
          Arrow::DictionaryArray.new(keys_arr, vals.retain, out_val)
        rescue ex
          vb.release
          kbuf.release
          raise ex
        end
      end

      # Like the overload for an Arrow type, for dictionaries that may lack values: all rows are
      # null then.
      def gather_dict(
        codes : Arrow::ColumnArray,
        vals : Arrow::ColumnArray,
        dtype : DType,
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        return gather_dict(codes, vals, dtype.to_data_type, len, pool) if vals.length > 0 || len == 0
        check_codes(codes, len, 0)
        decode_constant_from_scalar(VortexScalar.null, dtype, len, pool)
      end

      # Materializes a dictionary-encoded column by gathering `vals` at indices given
      # by `codes`, preserving combined null validity across `len` output rows.
      def gather_dict(
        codes : Arrow::ColumnArray,
        vals : Arrow::ColumnArray,
        dt : Arrow::DataType,
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        check_codes(codes, len, vals.length)
        case vals
        when Arrow::Utf8ViewArray
          gather_dict_utf8(codes, vals, len, pool)
        when Arrow::UInt64Array
          gather_dict_prim(codes, vals, UInt64, dt, len, pool)
        when Arrow::Int64Array
          gather_dict_prim(codes, vals, Int64, dt, len, pool)
        when Arrow::UInt32Array
          gather_dict_prim(codes, vals, UInt32, dt, len, pool)
        when Arrow::Int32Array
          gather_dict_prim(codes, vals, Int32, dt, len, pool)
        when Arrow::Float64Array
          gather_dict_prim(codes, vals, Float64, dt, len, pool)
        when Arrow::Float32Array
          gather_dict_prim(codes, vals, Float32, dt, len, pool)
        when Arrow::UInt16Array
          gather_dict_prim(codes, vals, UInt16, dt, len, pool)
        when Arrow::Int16Array
          gather_dict_prim(codes, vals, Int16, dt, len, pool)
        when Arrow::UInt8Array
          gather_dict_prim(codes, vals, UInt8, dt, len, pool)
        when Arrow::Int8Array
          gather_dict_prim(codes, vals, Int8, dt, len, pool)
        else
          # General gather via SelectionVector + combined validity
          sel_buf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(UInt32), pool)
          sel_ptr = sel_buf.as_ptr(UInt32)
          fill_u32_codes(codes, sel_ptr, len)
          sel = Arrow::SelectionVector.new(sel_buf, len)
          taken = begin
            Arrow::Kernels.take(vals, sel, pool)
          ensure
            sel.release
          end
          return taken unless codes.null_count > 0

          begin
            bits = fill_buffer(UInt8, Arrow::ValidityBitmap.words_for_bits(len) * 8, pool, zero: true) do |dst|
              len.times { |i| dst[i >> 3] |= (1_u8 << (i & 7)) unless codes.null?(i) || taken.null?(i) }
            end
          rescue ex
            taken.release
            raise ex
          end
          attach_validity(taken, Arrow::ValidityBitmap.new(bits, 0, len), pool)
        end
      end

      # Fused FastLanes BitPacked codes -> 16-byte StringView gather in L1 cache
      # (zero intermediate `codes` AlignedBuffer allocation!).
      private def try_decode_dict_utf8_fused_bp(
        codes_node : ArrayNode,
        vals_node : ArrayNode,
        codes_pt : PType,
        values_len : Int32,
        dtype : DType,
        start_row : Int32,
        out_len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::Utf8ViewArray?
        return nil unless codes_pt.u8? || codes_pt.u16? || codes_pt.u32?
        bit_width = 0
        offset = 0
        patches : PatchesMeta? = nil
        r = Proto::Reader.new(codes_node.metadata)
        r.each_field do |f, w|
          case f
          when 1 then bit_width = r.read_varint.to_i32
          when 2 then offset = r.read_varint.to_i32
          when 3 then patches = PatchesMeta.from_proto(r.read_bytes)
          else        r.skip(w)
          end
        end
        return nil if (patches && patches.len > 0_u64) || !codes_node.children.empty?

        vals_raw = decode_node(vals_node, dtype, values_len, registry, all_buffers, pool)
        unless vals_raw.is_a?(Arrow::Utf8ViewArray) && vals_raw.null_count == 0
          vals_raw.release
          return nil
        end

        out_views = begin
          Arrow::AlignedBuffer.allocate(out_len.to_i64 * sizeof(Arrow::StringView), pool: pool, zero: false)
        rescue ex
          vals_raw.release
          raise ex
        end
        begin
          out128 = out_views.data_ptr.as(Pointer(UInt128))
          val128 = vals_raw.views_ptr.as(Pointer(UInt128))
          packed = codes_node.buffers.empty? ? Bytes.empty : all_buffers[codes_node.buffers[0].to_i32]
          eff_off = offset + start_row
          if out_len > 0
            last = eff_off + out_len - 1
            case codes_pt
            when .u8?  then FastLanes.check_packed(packed, last, bit_width, UInt8)
            when .u16? then FastLanes.check_packed(packed, last, bit_width, UInt16)
            else            FastLanes.check_packed(packed, last, bit_width, UInt32)
            end
          end

          if out_len > 0
            limit = vals_raw.length
            if bit_width == 0
              raise Error.new("Vortex dictionary has codes but no values") if limit == 0
              v0 = val128[0]
              out_len.times { |i| out128[i] = v0 }
            else
              chunk_bytes = 128 * bit_width
              first_chunk = eff_off >> 10
              first_in_chunk = eff_off & 1023
              last_chunk = (eff_off + out_len - 1) >> 10

              case codes_pt
              when .u8?
                tmp = uninitialized StaticArray(UInt8, 1024)
                tmp_s = Slice.new(tmp.to_unsafe, FastLanes::CHUNK)
                tp = tmp.to_unsafe
                written = 0
                c = first_chunk
                while c <= last_chunk
                  FastLanes.unpack_chunk(packed, c * chunk_bytes, bit_width, UInt8, tmp_s)
                  c_start = c == first_chunk ? first_in_chunk : 0
                  take = Math.min(FastLanes::CHUNK - c_start, out_len - written)
                  dp = out128 + written
                  sp = tp + c_start
                  check_index_range(sp, take, limit) if bit_width >= 31 || (1 << bit_width) > limit
                  k = 0
                  while k + 4 <= take
                    dp[k] = val128[sp[k].to_i32]
                    dp[k + 1] = val128[sp[k + 1].to_i32]
                    dp[k + 2] = val128[sp[k + 2].to_i32]
                    dp[k + 3] = val128[sp[k + 3].to_i32]
                    k += 4
                  end
                  while k < take
                    dp[k] = val128[sp[k].to_i32]
                    k += 1
                  end
                  written += take
                  break if written >= out_len
                  c += 1
                end
              when .u16?
                tmp16 = uninitialized StaticArray(UInt16, 1024)
                tmp16_s = Slice.new(tmp16.to_unsafe, FastLanes::CHUNK)
                tp16 = tmp16.to_unsafe
                written = 0
                c = first_chunk
                while c <= last_chunk
                  FastLanes.unpack_chunk(packed, c * chunk_bytes, bit_width, UInt16, tmp16_s)
                  c_start = c == first_chunk ? first_in_chunk : 0
                  take = Math.min(FastLanes::CHUNK - c_start, out_len - written)
                  dp = out128 + written
                  sp = tp16 + c_start
                  check_index_range(sp, take, limit) if bit_width >= 31 || (1 << bit_width) > limit
                  k = 0
                  while k + 4 <= take
                    dp[k] = val128[sp[k].to_i32]
                    dp[k + 1] = val128[sp[k + 1].to_i32]
                    dp[k + 2] = val128[sp[k + 2].to_i32]
                    dp[k + 3] = val128[sp[k + 3].to_i32]
                    k += 4
                  end
                  while k < take
                    dp[k] = val128[sp[k].to_i32]
                    k += 1
                  end
                  written += take
                  break if written >= out_len
                  c += 1
                end
              else # .u32?
                tmp32 = uninitialized StaticArray(UInt32, 1024)
                tmp32_s = Slice.new(tmp32.to_unsafe, FastLanes::CHUNK)
                tp32 = tmp32.to_unsafe
                written = 0
                c = first_chunk
                while c <= last_chunk
                  FastLanes.unpack_chunk(packed, c * chunk_bytes, bit_width, UInt32, tmp32_s)
                  c_start = c == first_chunk ? first_in_chunk : 0
                  take = Math.min(FastLanes::CHUNK - c_start, out_len - written)
                  dp = out128 + written
                  sp = tp32 + c_start
                  check_index_range(sp, take, limit) if bit_width >= 31 || (1 << bit_width) > limit
                  k = 0
                  while k + 4 <= take
                    dp[k] = val128[sp[k].to_i32]
                    dp[k + 1] = val128[sp[k + 1].to_i32]
                    dp[k + 2] = val128[sp[k + 2].to_i32]
                    dp[k + 3] = val128[sp[k + 3].to_i32]
                    k += 4
                  end
                  while k < take
                    dp[k] = val128[sp[k].to_i32]
                    k += 1
                  end
                  written += take
                  break if written >= out_len
                  c += 1
                end
              end
            end
          end

          Arrow::Utf8ViewArray.new(out_views, vals_raw.data_buffers.map(&.retain), out_len, nil)
        rescue ex
          out_views.release
          raise ex
        ensure
          vals_raw.release
        end
      end

      private def gather_dict_utf8(
        codes : Arrow::ColumnArray,
        vals : Arrow::Utf8ViewArray,
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::Utf8ViewArray
        # Copies the 16-byte views as integers and shares the string data.
        views, validity = gather_values(codes, vals, vals.views_ptr.as(Pointer(UInt128)), len, pool)
        Arrow::Utf8ViewArray.new(views, vals.data_buffers.map(&.retain), len, validity)
      ensure
        Arrow.keep_alive(vals)
      end

      private def gather_dict_prim(
        codes : Arrow::ColumnArray,
        vals : Arrow::PrimitiveArray(T),
        t : T.class,
        dt : Arrow::DataType,
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::PrimitiveArray(T) forall T
        buffer, validity = gather_values(codes, vals, vals.values_ptr, len, pool)
        Arrow::PrimitiveArray(T).new(buffer, len, validity, dt)
      ensure
        Arrow.keep_alive(vals)
      end

      # Gathers `values[codes[i]]`, the values of `vals`, and which rows are valid. Slots of
      # null codes hold an arbitrary value.
      private def gather_values(
        codes : Arrow::ColumnArray,
        vals : Arrow::ColumnArray,
        values : Pointer(X),
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : {Arrow::AlignedBuffer, Arrow::ValidityBitmap?} forall X
        code_nulls = codes.null_count > 0
        buffer = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(X), pool: pool, zero: false)
        begin
          dst = buffer.as_ptr(X)
          {% begin %}
            case codes
            {% for int in %w[Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64] %}
              when Arrow::{{int.id}}Array
                if code_nulls
                  gather_checked(codes.values_ptr, values, vals.length, dst, len)
                else
                  gather_unchecked(codes.values_ptr, values, dst, len)
                end
            {% end %}
            else
              raise UnsupportedError.new("Expected integer array, got #{codes.class}")
            end
          {% end %}
          {buffer, gathered_validity(codes, vals, len, pool)}
        rescue ex
          buffer.release
          raise ex
        end
      ensure
        Arrow.keep_alive(buffer, codes)
      end

      private def gather_unchecked(codes : Pointer(C), values : Pointer(X), dst : Pointer(X), len : Int32) : Nil forall C, X
        i = 0
        while i &+ 4 <= len
          dst[i] = values[codes[i]]
          dst[i &+ 1] = values[codes[i &+ 1]]
          dst[i &+ 2] = values[codes[i &+ 2]]
          dst[i &+ 3] = values[codes[i &+ 3]]
          i &+= 4
        end
        while i < len
          dst[i] = values[codes[i]]
          i &+= 1
        end
      end

      # Like `gather_unchecked`, but null codes may be out of range.
      private def gather_checked(codes : Pointer(C), values : Pointer(X), limit : Int32, dst : Pointer(X), len : Int32) : Nil forall C, X
        return dst.clear(len) if limit == 0
        limit64 = limit.to_u64
        len.times do |i|
          code = codes[i].to_u64!
          dst[i] = values[code < limit64 ? code : 0_u64]
        end
      end

      # Which gathered rows have neither a null code nor a null value.
      private def gathered_validity(codes : Arrow::ColumnArray, vals : Arrow::ColumnArray, len : Int32, pool : Arrow::MemoryPool) : Arrow::ValidityBitmap?
        code_validity = codes.validity if codes.null_count > 0
        return code_validity.try(&.retain) if vals.null_count == 0

        valid = Bytes.new(vals.length) { |i| vals.null?(i) ? 0_u8 : 1_u8 }
        flags = Bytes.new(len)
        {% begin %}
          case codes
          {% for int in %w[Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64] %}
            when Arrow::{{int.id}}Array then gather_checked(codes.values_ptr, valid.to_unsafe, valid.size, flags.to_unsafe, len)
          {% end %}
          end
        {% end %}
        buffer = Arrow::AlignedBuffer.allocate(Arrow::ValidityBitmap.words_for_bits(len).to_i64 * 8, pool: pool, zero: true)
        words = buffer.as_ptr(UInt64)
        len.times { |i| words[i >> 6] |= flags.unsafe_fetch(i).to_u64.unsafe_shl(i & 63) }
        value_validity = Arrow::ValidityBitmap.new(buffer, 0, len)
        return value_validity unless code_validity
        begin
          code_validity.bitwise_and(value_validity, pool)
        ensure
          value_validity.release
        end
      ensure
        Arrow.keep_alive(codes)
      end

      private def fill_u32_codes(codes : Arrow::ColumnArray, dst : Pointer(UInt32), len : Int32) : Nil
        if codes.null_count == 0
          case codes
          when Arrow::UInt8Array
            p = codes.values_ptr
            len.times { |i| dst[i] = p[i].to_u32 }
          when Arrow::UInt16Array
            p = codes.values_ptr
            len.times { |i| dst[i] = p[i].to_u32 }
          when Arrow::UInt32Array
            p = codes.values_ptr
            len.times { |i| dst[i] = p[i] }
          when Arrow::UInt64Array
            p = codes.values_ptr
            len.times { |i| dst[i] = p[i].to_u32 }
          else
            len.times { |i| dst[i] = read_int_at(codes, i).to_u32 }
          end
        else
          len.times { |i| dst[i] = codes.null?(i) ? 0_u32 : read_int_at(codes, i).to_u32 }
        end
      ensure
        Arrow.keep_alive(codes)
      end

      private def decode_runend(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        ends_ptype = PType::U8
        num_runs = 0
        offset = 0_i64
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then ends_ptype = PType.from_value(r.read_varint.to_u8)
          when 2 then num_runs = r.read_varint.to_i32
          when 3 then offset = r.read_varint.to_i64
          else        r.skip(w)
          end
        end
        with_children do |owned|
          owned << (ends = decode_node(children[0], DType.primitive(ends_ptype, false), num_runs, registry, all_buffers, pool))
          owned << (vals = decode_node(children[1], dtype, num_runs, registry, all_buffers, pool))
          if len > 0 && (num_runs == 0 || read_u64_at(ends, num_runs - 1) < offset.to_u64 + len.to_u64)
            raise Error.new("Vortex run ends stop before row #{len}")
          end
          # Direct off-GC run expansion for common non-null primitive & Utf8View arrays
          # (zero GC Array(UInt32), zero SelectionVector, zero Kernels.take!).
          if vals.null_count == 0
            dt = dtype.to_data_type
            case vals
            when Arrow::UInt64Array
              return expand_runend_prim(ends, vals, UInt64, dt, num_runs, offset, len, pool)
            when Arrow::Int64Array
              return expand_runend_prim(ends, vals, Int64, dt, num_runs, offset, len, pool)
            when Arrow::UInt32Array
              return expand_runend_prim(ends, vals, UInt32, dt, num_runs, offset, len, pool)
            when Arrow::Int32Array
              return expand_runend_prim(ends, vals, Int32, dt, num_runs, offset, len, pool)
            when Arrow::UInt16Array
              return expand_runend_prim(ends, vals, UInt16, dt, num_runs, offset, len, pool)
            when Arrow::UInt8Array
              return expand_runend_prim(ends, vals, UInt8, dt, num_runs, offset, len, pool)
            when Arrow::Float64Array
              return expand_runend_prim(ends, vals, Float64, dt, num_runs, offset, len, pool)
            when Arrow::Utf8ViewArray
              return expand_runend_utf8(ends, vals, num_runs, offset, len, pool)
            end
          end

          # General fallback using off-GC SelectionVector (no GC Array(UInt32))
          sel_buf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(UInt32), pool: pool, zero: true)
          sel_ptr = sel_buf.as_ptr(UInt32)
          pos = 0
          num_runs.times do |r_idx|
            stop = run_stop(read_u64_at(ends, r_idx), offset, len)
            u_idx = r_idx.to_u32
            while pos < stop
              sel_ptr[pos] = u_idx
              pos += 1
            end
            break if pos >= len
          end
          sel = Arrow::SelectionVector.new(sel_buf, len)
          begin
            Arrow::Kernels.take(vals, sel, pool)
          ensure
            sel.release
          end
        end
      end

      # The row before which a run ends, within the `len` rows from `offset`.
      @[AlwaysInline]
      private def run_stop(run_end : UInt64, offset : Int64, len : Int32) : Int32
        first = offset.to_u64!
        run_end <= first ? 0 : Math.min(run_end &- first, len.to_u64!).to_i32!
      end

      private def expand_runend_prim(
        ends : Arrow::ColumnArray,
        vals : Arrow::PrimitiveArray(T),
        t : T.class,
        dt : Arrow::DataType,
        num_runs : Int32,
        offset : Int64,
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::PrimitiveArray(T) forall T
        out_buf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
        out_ptr = out_buf.as_ptr(T)
        vptr = vals.values_ptr
        pos = 0
        case ends
        when Arrow::UInt32Array
          eptr = ends.values_ptr
          num_runs.times do |r_idx|
            stop = run_stop(eptr[r_idx].to_u64, offset, len)
            v = vptr[r_idx]
            while pos < stop
              out_ptr[pos] = v
              pos += 1
            end
            break if pos >= len
          end
        when Arrow::UInt16Array
          eptr = ends.values_ptr
          num_runs.times do |r_idx|
            stop = run_stop(eptr[r_idx].to_u64, offset, len)
            v = vptr[r_idx]
            while pos < stop
              out_ptr[pos] = v
              pos += 1
            end
            break if pos >= len
          end
        when Arrow::UInt64Array
          eptr = ends.values_ptr
          num_runs.times do |r_idx|
            stop = run_stop(eptr[r_idx], offset, len)
            v = vptr[r_idx]
            while pos < stop
              out_ptr[pos] = v
              pos += 1
            end
            break if pos >= len
          end
        else
          num_runs.times do |r_idx|
            stop = run_stop(read_u64_at(ends, r_idx), offset, len)
            v = vptr[r_idx]
            while pos < stop
              out_ptr[pos] = v
              pos += 1
            end
            break if pos >= len
          end
        end
        while pos < len
          out_ptr[pos] = T.zero
          pos += 1
        end
        Arrow::PrimitiveArray(T).new(out_buf, len, nil, dt)
      ensure
        Arrow.keep_alive(ends, vals)
      end

      private def expand_runend_utf8(
        ends : Arrow::ColumnArray,
        vals : Arrow::Utf8ViewArray,
        num_runs : Int32,
        offset : Int64,
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::Utf8ViewArray
        out_views = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(Arrow::StringView), pool: pool, zero: false)
        out_ptr = out_views.as_ptr(Arrow::StringView)
        v_views = vals.views_ptr
        pos = 0
        num_runs.times do |r_idx|
          stop = run_stop(read_u64_at(ends, r_idx), offset, len)
          sv = v_views[r_idx]
          while pos < stop
            out_ptr[pos] = sv
            pos += 1
          end
          break if pos >= len
        end
        while pos < len
          out_ptr[pos] = Arrow::StringView.new
          pos += 1
        end
        Arrow::Utf8ViewArray.new(out_views, vals.data_buffers.map(&.retain), len, nil)
      ensure
        Arrow.keep_alive(vals)
      end

      private def decode_sequence(meta : Bytes, dtype : DType, len : Int32, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        decode_sequence_slice(meta, dtype, 0, len, pool)
      end

      private def decode_sequence_slice(meta : Bytes, dtype : DType, start_row : Int32, len : Int32, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        base_sc = VortexScalar.from_i64(0_i64)
        mult_sc = VortexScalar.from_i64(1_i64)
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then base_sc = VortexScalar.from_proto(r.read_bytes)
          when 2 then mult_sc = VortexScalar.from_proto(r.read_bytes)
          else        r.skip(w)
          end
        end
        pt = dtype.storage_dtype.ptype.not_nil!
        raise UnsupportedError.new("Unsupported vortex.sequence PType #{pt}") unless pt.integer?
        dt = dtype.to_data_type
        if pt.signed_int?
          m = mult_sc.as_i64
          b = base_sc.as_i64 &+ (start_row.to_i64 &* m)
          case pt
          when .i8?  then fill_seq_signed(Int8, dt, len, b, m, pool)
          when .i16? then fill_seq_signed(Int16, dt, len, b, m, pool)
          when .i32? then fill_seq_signed(Int32, dt, len, b, m, pool)
          else            fill_seq_signed(Int64, dt, len, b, m, pool)
          end
        else
          m = mult_sc.as_u64
          b = base_sc.as_u64 &+ (start_row.to_u64 &* m)
          case pt
          when .u8?  then fill_seq_unsigned(UInt8, dt, len, b, m, pool)
          when .u16? then fill_seq_unsigned(UInt16, dt, len, b, m, pool)
          when .u32? then fill_seq_unsigned(UInt32, dt, len, b, m, pool)
          else            fill_seq_unsigned(UInt64, dt, len, b, m, pool)
          end
        end
      end

      private def decode_sequence_rows(meta : Bytes, dtype : DType, row_indices : Array(UInt32), pool : Arrow::MemoryPool) : Arrow::ColumnArray
        base_sc = VortexScalar.from_i64(0_i64)
        mult_sc = VortexScalar.from_i64(1_i64)
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then base_sc = VortexScalar.from_proto(r.read_bytes)
          when 2 then mult_sc = VortexScalar.from_proto(r.read_bytes)
          else        r.skip(w)
          end
        end
        pt = dtype.storage_dtype.ptype.not_nil!
        raise UnsupportedError.new("Unsupported vortex.sequence PType #{pt}") unless pt.integer?
        dt = dtype.to_data_type
        if pt.signed_int?
          b = base_sc.as_i64
          m = mult_sc.as_i64
          case pt
          when .i8?  then fill_seq_rows_signed(Int8, dt, row_indices, b, m, pool)
          when .i16? then fill_seq_rows_signed(Int16, dt, row_indices, b, m, pool)
          when .i32? then fill_seq_rows_signed(Int32, dt, row_indices, b, m, pool)
          else            fill_seq_rows_signed(Int64, dt, row_indices, b, m, pool)
          end
        else
          b = base_sc.as_u64
          m = mult_sc.as_u64
          case pt
          when .u8?  then fill_seq_rows_unsigned(UInt8, dt, row_indices, b, m, pool)
          when .u16? then fill_seq_rows_unsigned(UInt16, dt, row_indices, b, m, pool)
          when .u32? then fill_seq_rows_unsigned(UInt32, dt, row_indices, b, m, pool)
          else            fill_seq_rows_unsigned(UInt64, dt, row_indices, b, m, pool)
          end
        end
      end

      private def fill_seq_rows_signed(t : T.class, dt : Arrow::DataType, row_indices : Array(UInt32), b : Int64, m : Int64, pool : Arrow::MemoryPool) : Arrow::PrimitiveArray(T) forall T
        len = row_indices.size
        buf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
        ptr = buf.as_ptr(T)
        idx_ptr = row_indices.to_unsafe
        len.times do |i|
          v = b &+ (idx_ptr[i].to_i64 &* m)
          {% if T == Int8 %}
            ptr[i] = v.to_i8!
          {% elsif T == Int16 %}
            ptr[i] = v.to_i16!
          {% elsif T == Int32 %}
            ptr[i] = v.to_i32!
          {% else %}
            ptr[i] = v
          {% end %}
        end
        Arrow::PrimitiveArray(T).new(buf, len, nil, dt)
      end

      private def fill_seq_rows_unsigned(t : T.class, dt : Arrow::DataType, row_indices : Array(UInt32), b : UInt64, m : UInt64, pool : Arrow::MemoryPool) : Arrow::PrimitiveArray(T) forall T
        len = row_indices.size
        buf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
        ptr = buf.as_ptr(T)
        idx_ptr = row_indices.to_unsafe
        len.times do |i|
          v = b &+ (idx_ptr[i].to_u64 &* m)
          {% if T == UInt8 %}
            ptr[i] = v.to_u8!
          {% elsif T == UInt16 %}
            ptr[i] = v.to_u16!
          {% elsif T == UInt32 %}
            ptr[i] = v.to_u32!
          {% else %}
            ptr[i] = v
          {% end %}
        end
        Arrow::PrimitiveArray(T).new(buf, len, nil, dt)
      end

      private def fill_seq_signed(t : T.class, dt : Arrow::DataType, len : Int32, b : Int64, m : Int64, pool : Arrow::MemoryPool) : Arrow::PrimitiveArray(T) forall T
        buf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
        ptr = buf.as_ptr(T)
        len.times do |i|
          v = b &+ (i.to_i64 &* m)
          {% if T == Int8 %}
            ptr[i] = v.to_i8!
          {% elsif T == Int16 %}
            ptr[i] = v.to_i16!
          {% elsif T == Int32 %}
            ptr[i] = v.to_i32!
          {% else %}
            ptr[i] = v
          {% end %}
        end
        Arrow::PrimitiveArray(T).new(buf, len, nil, dt)
      end

      private def fill_seq_unsigned(t : T.class, dt : Arrow::DataType, len : Int32, b : UInt64, m : UInt64, pool : Arrow::MemoryPool) : Arrow::PrimitiveArray(T) forall T
        buf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
        ptr = buf.as_ptr(T)
        len.times do |i|
          v = b &+ (i.to_u64 &* m)
          {% if T == UInt8 %}
            ptr[i] = v.to_u8!
          {% elsif T == UInt16 %}
            ptr[i] = v.to_u16!
          {% elsif T == UInt32 %}
            ptr[i] = v.to_u32!
          {% else %}
            ptr[i] = v
          {% end %}
        end
        Arrow::PrimitiveArray(T).new(buf, len, nil, dt)
      end

      private def decode_sparse(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
        picks : Array(UInt32)? = nil,
      ) : Arrow::ColumnArray
        patches : PatchesMeta? = nil
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          if f == 1
            patches = PatchesMeta.from_proto(r.read_bytes)
          else
            r.skip(w)
          end
        end
        fill_sc = VortexScalar.from_proto(node_bufs[0]? || Bytes.empty)
        base = decode_constant_from_scalar(fill_sc, dtype, picks.try(&.size) || len, pool)
        p = patches || return base
        decode_and_apply_patches(base, children, 0, p, dtype, len, registry, all_buffers, pool, picks: picks)
      end

      # Adds the integers of `col` times `factor` to `dst`, wrapping around.
      private def add_scaled(col : Arrow::ColumnArray, factor : Int64, dst : Pointer(Int64), len : Int32) : Nil
        {% begin %}
          case col
          {% for int in %w[Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64] %}
            when Arrow::{{int.id}}Array
              src = col.values_ptr
              len.times { |i| dst[i] = dst[i] &+ src[i].to_i64! &* factor }
          {% end %}
          else
            raise UnsupportedError.new("Expected integer array, got #{col.class}")
          end
        {% end %}
      ensure
        Arrow.keep_alive(col)
      end

      private def decode_datetimeparts(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
        row_indices : Array(UInt32)? = nil,
        sel : Arrow::SelectionVector? = nil,
      ) : Arrow::ColumnArray
        days_pt = PType::U8
        secs_pt = PType::U8
        subs_pt = PType::U8
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then days_pt = PType.from_value(r.read_varint.to_u8)
          when 2 then secs_pt = PType.from_value(r.read_varint.to_u8)
          when 3 then subs_pt = PType.from_value(r.read_varint.to_u8)
          else        r.skip(w)
          end
        end

        with_children do |owned|
          owned << (days = decode_child_rows(children[0], DType.primitive(days_pt, dtype.nullable?), len, registry, all_buffers, pool, row_indices, sel))
          owned << (secs = decode_child_rows(children[1], DType.primitive(secs_pt, false), len, registry, all_buffers, pool, row_indices, sel))
          owned << (subs = decode_child_rows(children[2], DType.primitive(subs_pt, false), len, registry, all_buffers, pool, row_indices, sel))
          unit_code = dtype.ext_metadata.size >= 1 ? dtype.ext_metadata[0] : 0_u8
          divisor = case unit_code
                    when 0_u8 then 1_000_000_000_i64 # ns
                    when 1_u8 then 1_000_000_i64     # us
                    when 2_u8 then 1_000_i64         # ms
                    else           1_i64             # s
                    end

          # Wraps like the official decoder: the parts of a timestamp near Int64::MIN
          # overflow in the middle of the sum but not in the result.
          out_len = row_indices.try(&.size) || len
          buf = fill_buffer(Int64, out_len, pool) do |dst|
            dst.clear(out_len)
            add_scaled(days, 86_400_i64 &* divisor, dst, out_len)
            add_scaled(secs, divisor, dst, out_len)
            add_scaled(subs, 1_i64, dst, out_len)
          end
          val = days.validity.try(&.retain)
          Arrow::Int64Array.new(buf, out_len, val, dtype.to_data_type)
        end
      end

      private def decode_zigzag(
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        pt = dtype.storage_dtype.ptype.not_nil!
        raise UnsupportedError.new("Unsupported vortex.zigzag PType #{pt}") unless pt.signed_int?
        u_pt = case pt
               when .i8?  then PType::U8
               when .i16? then PType::U16
               when .i32? then PType::U32
               else            PType::U64
               end
        enc = decode_node(children[0], DType.primitive(u_pt, dtype.nullable?), len, registry, all_buffers, pool)
        begin
          dt = dtype.to_data_type
          case pt
          when .i8?
            buf = Arrow::AlignedBuffer.allocate(len, pool: pool, zero: false)
            dst = buf.as_ptr(Int8)
            len.times do |i|
              u = read_u64_at(enc, i)
              dst[i] = (((u >> 1).to_i64!) ^ (-(u & 1_u64).to_i64!)).to_i8!
            end
            Arrow::Int8Array.new(buf, len, enc.validity.try(&.retain), dt)
          when .i16?
            buf = Arrow::AlignedBuffer.allocate(len.to_i64 * 2, pool: pool, zero: false)
            dst = buf.as_ptr(Int16)
            len.times do |i|
              u = read_u64_at(enc, i)
              dst[i] = (((u >> 1).to_i64!) ^ (-(u & 1_u64).to_i64!)).to_i16!
            end
            Arrow::Int16Array.new(buf, len, enc.validity.try(&.retain), dt)
          when .i32?
            buf = Arrow::AlignedBuffer.allocate(len.to_i64 * 4, pool: pool, zero: false)
            dst = buf.as_ptr(Int32)
            len.times do |i|
              u = read_u64_at(enc, i)
              dst[i] = (((u >> 1).to_i64!) ^ (-(u & 1_u64).to_i64!)).to_i32!
            end
            Arrow::Int32Array.new(buf, len, enc.validity.try(&.retain), dt)
          else
            buf = Arrow::AlignedBuffer.allocate(len.to_i64 * 8, pool: pool, zero: false)
            dst = buf.as_ptr(Int64)
            len.times do |i|
              u = read_u64_at(enc, i)
              dst[i] = ((u >> 1).to_i64!) ^ (-(u & 1_u64).to_i64!)
            end
            Arrow::Int64Array.new(buf, len, enc.validity.try(&.retain), dt)
          end
        ensure
          enc.release
        end
      end

      # -----------------------------------------------------------------------
      # FastLanes Encodings: bitpacked, for, delta
      # -----------------------------------------------------------------------
      private def decode_fl_bitpacked(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        bit_width = 0
        offset = 0
        patches : PatchesMeta? = nil
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then bit_width = r.read_varint.to_i32
          when 2 then offset = r.read_varint.to_i32
          when 3 then patches = PatchesMeta.from_proto(r.read_bytes)
          else        r.skip(w)
          end
        end

        val_child : ArrayNode? = if p = patches
          has_co = !p.chunk_offsets_ptype.nil?
          children[has_co ? 3 : 2]?
        else
          children[0]?
        end
        pt = dtype.storage_dtype.ptype.not_nil!
        packed = node_bufs[0]? || Bytes.empty
        validity = decode_validity_child(val_child, len, registry, all_buffers, pool)
        arr = unpack_fl_into_array(pt, dtype.to_data_type, packed, bit_width, offset, len, validity, pool)

        if p = patches
          arr = decode_and_apply_patches(arr, children, 0, p, dtype, len, registry, all_buffers, pool, preserve_validity: true, chunked: true)
        end
        arr
      end

      private def decode_fl_bitpacked_slice(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        full_len : Int32,
        start_row : Int32,
        out_len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray?
        bit_width = 0
        offset = 0
        patches : PatchesMeta? = nil
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then bit_width = r.read_varint.to_i32
          when 2 then offset = r.read_varint.to_i32
          when 3 then patches = PatchesMeta.from_proto(r.read_bytes)
          else        r.skip(w)
          end
        end
        return nil if patches && patches.len > 0_u64
        eff_off = offset + start_row

        pt = dtype.storage_dtype.ptype.not_nil!
        val_child = patches ? children[patches.chunk_offsets_ptype ? 3 : 2]? : children[0]?
        full_val = decode_validity_child(val_child, full_len, registry, all_buffers, pool)
        validity = if v = full_val
                     sv = v.slice(start_row, out_len)
                     v.release
                     sv
                   else
                     nil
                   end
        packed = node_bufs[0]? || Bytes.empty
        unpack_fl_into_array(pt, dtype.to_data_type, packed, bit_width, eff_off, out_len, validity, pool)
      end

      # Sparse O(row_indices.size) FastLanes bitpacked decoder using exact O(1)
      # single-element unpacking (zero full-chunk unpacking!).
      private def decode_fl_bitpacked_rows(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        full_len : Int32,
        row_indices : Array(UInt32),
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray?
        bit_width = 0
        offset = 0
        patches : PatchesMeta? = nil
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then bit_width = r.read_varint.to_i32
          when 2 then offset = r.read_varint.to_i32
          when 3 then patches = PatchesMeta.from_proto(r.read_bytes)
          else        r.skip(w)
          end
        end

        pt = dtype.storage_dtype.ptype.not_nil!
        return nil unless pt.integer?
        val_child = patches ? children[patches.chunk_offsets_ptype ? 3 : 2]? : children[0]?
        full_val = decode_validity_child(val_child, full_len, registry, all_buffers, pool)
        validity = if fv = full_val
                     begin
                       extract_validity_rows(fv, row_indices, pool)
                     ensure
                       fv.release
                     end
                   else
                     nil
                   end
        dt = dtype.to_data_type
        packed = node_bufs[0]? || Bytes.empty
        arr = begin
          case pt
          when .u8?  then unpack_fl_rows_prim(UInt8, UInt8, dt, packed, bit_width, offset, row_indices, validity, pool)
          when .i8?  then unpack_fl_rows_prim(Int8, UInt8, dt, packed, bit_width, offset, row_indices, validity, pool)
          when .u16? then unpack_fl_rows_prim(UInt16, UInt16, dt, packed, bit_width, offset, row_indices, validity, pool)
          when .i16? then unpack_fl_rows_prim(Int16, UInt16, dt, packed, bit_width, offset, row_indices, validity, pool)
          when .u32? then unpack_fl_rows_prim(UInt32, UInt32, dt, packed, bit_width, offset, row_indices, validity, pool)
          when .i32? then unpack_fl_rows_prim(Int32, UInt32, dt, packed, bit_width, offset, row_indices, validity, pool)
          when .u64? then unpack_fl_rows_prim(UInt64, UInt64, dt, packed, bit_width, offset, row_indices, validity, pool)
          when .i64? then unpack_fl_rows_prim(Int64, UInt64, dt, packed, bit_width, offset, row_indices, validity, pool)
          else            nil
          end
        rescue ex
          validity.try(&.release)
          raise ex
        end
        return arr unless arr && patches
        decode_and_apply_patches(arr, children, 0, patches, dtype, full_len, registry, all_buffers, pool, preserve_validity: true, chunked: true, picks: row_indices)
      end

      private def unpack_fl_rows_prim(
        t : T.class,
        ut : UT.class,
        dt : Arrow::DataType,
        packed : Bytes,
        bit_width : Int32,
        offset : Int32,
        row_indices : Array(UInt32),
        validity : Arrow::ValidityBitmap?,
        pool : Arrow::MemoryPool,
      ) : Arrow::PrimitiveArray(T) forall T, UT
        out_len = row_indices.size
        buf = fill_buffer(UT, out_len, pool, zero: bit_width == 0) do |out_ptr|
          if out_len > 0 && bit_width > 0
            FastLanes.check_packed(packed, offset + row_indices.max.to_i32, bit_width, UT)
            p_ptr = packed.to_unsafe
            idx_ptr = row_indices.to_unsafe
            out_len.times do |i|
              out_ptr[i] = FastLanes.unpack_element(p_ptr, offset + idx_ptr[i].to_i32, bit_width, UT)
            end
          end
        end
        Arrow::PrimitiveArray(T).new(buf, out_len, validity, dt)
      end

      # Unpacks FastLanes bitpacked directly into an off-GC `AlignedBuffer` for any
      # starting element `offset` (including arbitrary sub-ranges across chunks!).
      private def unpack_fl_into_array(
        pt : PType,
        dt : Arrow::DataType,
        packed : Bytes,
        bit_width : Int32,
        offset : Int32,
        len : Int32,
        validity : Arrow::ValidityBitmap?,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        case pt
        when .u8?  then unpack_fl_prim(UInt8, UInt8, dt, packed, bit_width, offset, len, validity, pool)
        when .i8?  then unpack_fl_prim(Int8, UInt8, dt, packed, bit_width, offset, len, validity, pool)
        when .u16? then unpack_fl_prim(UInt16, UInt16, dt, packed, bit_width, offset, len, validity, pool)
        when .i16? then unpack_fl_prim(Int16, UInt16, dt, packed, bit_width, offset, len, validity, pool)
        when .u32? then unpack_fl_prim(UInt32, UInt32, dt, packed, bit_width, offset, len, validity, pool)
        when .i32? then unpack_fl_prim(Int32, UInt32, dt, packed, bit_width, offset, len, validity, pool)
        when .u64? then unpack_fl_prim(UInt64, UInt64, dt, packed, bit_width, offset, len, validity, pool)
        when .i64? then unpack_fl_prim(Int64, UInt64, dt, packed, bit_width, offset, len, validity, pool)
        else            raise UnsupportedError.new("FastLanes bitpacked unsupported PType #{pt}")
        end
      rescue ex
        validity.try(&.release)
        raise ex
      end

      private def unpack_fl_prim(
        t : T.class,
        ut : UT.class,
        dt : Arrow::DataType,
        packed : Bytes,
        bit_width : Int32,
        offset : Int32,
        len : Int32,
        validity : Arrow::ValidityBitmap?,
        pool : Arrow::MemoryPool,
      ) : Arrow::PrimitiveArray(T) forall T, UT
        FastLanes.check_packed(packed, offset + len - 1, bit_width, UT) if len > 0
        buf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: bit_width == 0)
        if len > 0 && bit_width > 0
          out_ptr = buf.as_ptr(UT)
          chunk_bytes = 128 * bit_width
          first_chunk = offset >> 10
          first_in_chunk = offset & 1023
          last_chunk = (offset + len - 1) >> 10
          chunk_tmp = uninitialized StaticArray(UT, 1024)
          tmp_slice = Slice.new(chunk_tmp.to_unsafe, FastLanes::CHUNK)

          written = 0
          c = first_chunk
          while c <= last_chunk
            c_start = c == first_chunk ? first_in_chunk : 0
            take = Math.min(FastLanes::CHUNK - c_start, len - written)
            if c_start == 0 && take == FastLanes::CHUNK
              FastLanes.unpack_chunk(packed, c * chunk_bytes, bit_width, UT, Slice.new(out_ptr + written, FastLanes::CHUNK))
            else
              FastLanes.unpack_chunk(packed, c * chunk_bytes, bit_width, UT, tmp_slice)
              Arrow::AlignedLibC.memcpy((out_ptr + written).as(Void*), (chunk_tmp.to_unsafe + c_start).as(Void*), (take * sizeof(UT)).to_u64)
            end
            written += take
            break if written >= len
            c += 1
          end
        end
        Arrow::PrimitiveArray(T).new(buf, len, validity, dt)
      end

      # Fused FastLanes FoR + BitPacked slice decoder (single pass, single AlignedBuffer!).
      private def try_unpack_fl_for_fused(
        bp_node : ArrayNode,
        ref_sc : VortexScalar,
        dtype : DType,
        full_len : Int32,
        start_row : Int32,
        out_len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray?
        return nil unless registry.resolve(bp_node.encoding_idx) == ENC_FL_BITPACKED
        bit_width = 0
        offset = 0
        patches : PatchesMeta? = nil
        r = Proto::Reader.new(bp_node.metadata)
        r.each_field do |f, w|
          case f
          when 1 then bit_width = r.read_varint.to_i32
          when 2 then offset = r.read_varint.to_i32
          when 3 then patches = PatchesMeta.from_proto(r.read_bytes)
          else        r.skip(w)
          end
        end
        return nil if patches && patches.len > 0_u64
        eff_off = offset + start_row

        pt = dtype.storage_dtype.ptype
        return nil unless pt && pt.integer?
        dt = dtype.to_data_type
        packed = bp_node.buffers.empty? ? Bytes.empty : all_buffers[bp_node.buffers[0].to_i32]
        val_child = patches ? bp_node.children[patches.chunk_offsets_ptype ? 3 : 2]? : bp_node.children[0]?
        full_val = decode_validity_child(val_child, full_len, registry, all_buffers, pool)
        validity = if v = full_val
                     if start_row == 0 && out_len == full_len
                       v
                     else
                       sv = v.slice(start_row, out_len)
                       v.release
                       sv
                     end
                   else
                     nil
                   end

        begin
          case pt
          when .u8?  then unpack_fl_for_prim(UInt8, UInt8, dt, packed, bit_width, eff_off, out_len, ref_sc.as_u64.to_u8!, validity, pool)
          when .i8?  then unpack_fl_for_prim(Int8, UInt8, dt, packed, bit_width, eff_off, out_len, ref_sc.as_i64.to_u8!, validity, pool)
          when .u16? then unpack_fl_for_prim(UInt16, UInt16, dt, packed, bit_width, eff_off, out_len, ref_sc.as_u64.to_u16!, validity, pool)
          when .i16? then unpack_fl_for_prim(Int16, UInt16, dt, packed, bit_width, eff_off, out_len, ref_sc.as_i64.to_u16!, validity, pool)
          when .u32? then unpack_fl_for_prim(UInt32, UInt32, dt, packed, bit_width, eff_off, out_len, ref_sc.as_u64.to_u32!, validity, pool)
          when .i32? then unpack_fl_for_prim(Int32, UInt32, dt, packed, bit_width, eff_off, out_len, ref_sc.as_i64.to_u32!, validity, pool)
          when .u64? then unpack_fl_for_prim(UInt64, UInt64, dt, packed, bit_width, eff_off, out_len, ref_sc.as_u64, validity, pool)
          when .i64? then unpack_fl_for_prim(Int64, UInt64, dt, packed, bit_width, eff_off, out_len, ref_sc.as_i64.to_u64!, validity, pool)
          else            nil
          end
        rescue ex
          validity.try(&.release)
          raise ex
        end
      end

      private def unpack_fl_for_prim(
        t : T.class,
        ut : UT.class,
        dt : Arrow::DataType,
        packed : Bytes,
        bit_width : Int32,
        offset : Int32,
        len : Int32,
        ref_val : UT,
        validity : Arrow::ValidityBitmap?,
        pool : Arrow::MemoryPool,
      ) : Arrow::PrimitiveArray(T) forall T, UT
        FastLanes.check_packed(packed, offset + len - 1, bit_width, UT) if len > 0
        buf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
        if len > 0
          out_ptr = buf.as_ptr(UT)
          if bit_width == 0
            len.times { |i| out_ptr[i] = ref_val }
          else
            chunk_bytes = 128 * bit_width
            first_chunk = offset >> 10
            first_in_chunk = offset & 1023
            last_chunk = (offset + len - 1) >> 10
            chunk_tmp = uninitialized StaticArray(UT, 1024)
            tmp_slice = Slice.new(chunk_tmp.to_unsafe, FastLanes::CHUNK)

            written = 0
            c = first_chunk
            while c <= last_chunk
              c_start = c == first_chunk ? first_in_chunk : 0
              take = Math.min(FastLanes::CHUNK - c_start, len - written)
              if c_start == 0 && take == FastLanes::CHUNK
                FastLanes.unpack_chunk_for(packed, c * chunk_bytes, bit_width, ref_val, UT, Slice.new(out_ptr + written, FastLanes::CHUNK))
              else
                FastLanes.unpack_chunk_for(packed, c * chunk_bytes, bit_width, ref_val, UT, tmp_slice)
                Arrow::AlignedLibC.memcpy((out_ptr + written).as(Void*), (chunk_tmp.to_unsafe + c_start).as(Void*), (take * sizeof(UT)).to_u64)
              end
              written += take
              break if written >= len
              c += 1
            end
          end
        end
        Arrow::PrimitiveArray(T).new(buf, len, validity, dt)
      end

      private def decode_fl_for_slice(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        full_len : Int32,
        start_row : Int32,
        out_len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray?
        ref_sc = VortexScalar.from_proto(meta)
        if fused = try_unpack_fl_for_fused(children[0], ref_sc, dtype, full_len, start_row, out_len, registry, all_buffers, pool)
          return fused
        end
        enc = try_decode_node_slice(children[0], dtype, full_len, start_row, out_len, registry, all_buffers, pool)
        return nil unless enc
        add_for_inplace_or_copy(enc, ref_sc, dtype, pool)
      end

      private def decode_fl_for_rows(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        full_len : Int32,
        row_indices : Array(UInt32),
        sel : Arrow::SelectionVector?,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray?
        ref_sc = VortexScalar.from_proto(meta)
        enc = try_decode_node_rows(children[0], dtype, full_len, row_indices, sel, registry, all_buffers, pool)
        return nil unless enc
        add_for_inplace_or_copy(enc, ref_sc, dtype, pool)
      end

      private def decode_fl_for(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        ref_sc = VortexScalar.from_proto(meta)
        if fused = try_unpack_fl_for_fused(children[0], ref_sc, dtype, len, 0, len, registry, all_buffers, pool)
          return fused
        end
        enc = decode_node(children[0], dtype, len, registry, all_buffers, pool)
        add_for_inplace_or_copy(enc, ref_sc, dtype, pool)
      end

      # Mutates `enc` in-place (zero extra AlignedBuffer allocation/copy!) and transfers ownership.
      private def add_for_inplace_or_copy(
        enc : Arrow::ColumnArray,
        ref_sc : VortexScalar,
        dtype : DType,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        pt = dtype.storage_dtype.ptype.not_nil!
        case pt
        when .i8?  then add_for_inplace(enc.as(Arrow::Int8Array), ref_sc.as_i64.to_i8!)
        when .i16? then add_for_inplace(enc.as(Arrow::Int16Array), ref_sc.as_i64.to_i16!)
        when .i32? then add_for_inplace(enc.as(Arrow::Int32Array), ref_sc.as_i64.to_i32!)
        when .i64? then add_for_inplace(enc.as(Arrow::Int64Array), ref_sc.as_i64)
        when .u8?  then add_for_inplace(enc.as(Arrow::UInt8Array), ref_sc.as_u64.to_u8!)
        when .u16? then add_for_inplace(enc.as(Arrow::UInt16Array), ref_sc.as_u64.to_u16!)
        when .u32? then add_for_inplace(enc.as(Arrow::UInt32Array), ref_sc.as_u64.to_u32!)
        when .u64? then add_for_inplace(enc.as(Arrow::UInt64Array), ref_sc.as_u64)
        else            raise UnsupportedError.new("Unsupported FastLanes FoR PType #{pt}")
        end
      rescue ex
        enc.release
        raise ex
      end

      private def add_for_inplace(enc : Arrow::PrimitiveArray(T), ref_val : T) : Arrow::PrimitiveArray(T) forall T
        return enc if ref_val == T.zero
        ptr = enc.values_ptr
        len = enc.length
        len.times { |i| ptr[i] = ptr[i] &+ ref_val }
        enc
      end

      private def decode_fl_delta_slice(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        full_len : Int32,
        start_row : Int32,
        out_len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray?
        return nil if dtype.nullable?
        deltas_len = 0
        offset = 0
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then deltas_len = r.read_varint.to_i32
          when 2 then offset = r.read_varint.to_i32
          else        r.skip(w)
          end
        end

        pt = dtype.storage_dtype.ptype.not_nil!
        t_bits = pt.byte_width * 8
        lanes = FastLanes::CHUNK // t_bits
        full_chunks = deltas_len // FastLanes::CHUNK
        eff_start = offset + start_row
        needed_end = eff_start + out_len
        return nil if offset >= FastLanes::CHUNK || needed_end > full_chunks * FastLanes::CHUNK

        bases_len = full_chunks * lanes + (deltas_len % FastLanes::CHUNK > 0 ? 1 : 0)
        first_chunk = eff_start >> 10
        last_chunk = (needed_end - 1) >> 10
        chunk_count = last_chunk - first_chunk + 1
        req_bases_start = first_chunk * lanes
        req_bases_len = chunk_count * lanes
        req_deltas_start = first_chunk * FastLanes::CHUNK
        req_deltas_len = chunk_count * FastLanes::CHUNK

        base_dt = dtype.with_nullability(false)
        bases_col = if req_bases_start > 0 || req_bases_len < bases_len
                      try_decode_node_slice(children[0], base_dt, bases_len, req_bases_start, req_bases_len, registry, all_buffers, pool) ||
                        return nil
                    else
                      decode_node(children[0], base_dt, bases_len, registry, all_buffers, pool)
                    end
        deltas_col = begin
          if req_deltas_start > 0 || req_deltas_len < deltas_len
            try_decode_node_slice(children[1], dtype, deltas_len, req_deltas_start, req_deltas_len, registry, all_buffers, pool) ||
            begin
              bases_col.release
              return nil
            end
          else
            decode_node(children[1], dtype, deltas_len, registry, all_buffers, pool)
          end
        rescue ex
          bases_col.release
          raise ex
        end
        begin
          return nil if deltas_col.validity
          dt = dtype.to_data_type
          build_undelta_array(pt, dt, bases_col, deltas_col, req_deltas_len, eff_start - req_deltas_start, out_len, nil, pool)
        ensure
          bases_col.release
          deltas_col.release
        end
      end

      # Fused BitUnpack (+ optional FoR) + Undelta + Untranspose for `fastlanes.delta`,
      # avoiding allocating & writing a multi-MB intermediate `deltas` AlignedBuffer!
      private def try_decode_fl_delta_fused(
        pt : PType,
        dt : Arrow::DataType,
        bases_col : Arrow::ColumnArray,
        deltas_node : ArrayNode,
        deltas_len : Int32,
        offset : Int32,
        out_len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray?
        return nil if deltas_len % FastLanes::CHUNK != 0
        d_enc = registry.resolve(deltas_node.encoding_idx)
        bp_node : ArrayNode
        has_for = false
        ref_sc = VortexScalar.null

        if d_enc == ENC_FL_BITPACKED
          bp_node = deltas_node
        elsif d_enc == ENC_FL_FOR && !deltas_node.children.empty? &&
              registry.resolve(deltas_node.children[0].encoding_idx) == ENC_FL_BITPACKED
          has_for = true
          ref_sc = VortexScalar.from_proto(deltas_node.metadata)
          bp_node = deltas_node.children[0]
        else
          return nil
        end

        bit_width = 0
        bp_offset = 0
        patches : PatchesMeta? = nil
        r = Proto::Reader.new(bp_node.metadata)
        r.each_field do |f, w|
          case f
          when 1 then bit_width = r.read_varint.to_i32
          when 2 then bp_offset = r.read_varint.to_i32
          when 3 then patches = PatchesMeta.from_proto(r.read_bytes)
          else        r.skip(w)
          end
        end
        return nil if bp_offset != 0 || (patches && patches.len > 0_u64)

        packed = bp_node.buffers.empty? ? Bytes.empty : all_buffers[bp_node.buffers[0].to_i32]
        val_child = patches ? bp_node.children[patches.chunk_offsets_ptype ? 3 : 2]? : bp_node.children[0]?
        dv = decode_validity_child(val_child, deltas_len, registry, all_buffers, pool)
        validity = if dv_bmp = dv
                     begin
                       FastLanes.untranspose_bits(dv_bmp, deltas_len, offset, out_len, pool)
                     ensure
                       dv_bmp.release
                     end
                   else
                     nil
                   end

        begin
          case pt
          when .u8?
            ref = has_for ? ref_sc.as_u64.to_u8! : 0_u8
            Arrow::UInt8Array.new(undelta_fused_to_aligned_buffer(UInt8, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .i8?
            ref = has_for ? ref_sc.as_i64.to_u8! : 0_u8
            Arrow::Int8Array.new(undelta_fused_to_aligned_buffer(UInt8, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .u16?
            ref = has_for ? ref_sc.as_u64.to_u16! : 0_u16
            Arrow::UInt16Array.new(undelta_fused_to_aligned_buffer(UInt16, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .i16?
            ref = has_for ? ref_sc.as_i64.to_u16! : 0_u16
            Arrow::Int16Array.new(undelta_fused_to_aligned_buffer(UInt16, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .u32?
            ref = has_for ? ref_sc.as_u64.to_u32! : 0_u32
            Arrow::UInt32Array.new(undelta_fused_to_aligned_buffer(UInt32, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .i32?
            ref = has_for ? ref_sc.as_i64.to_u32! : 0_u32
            Arrow::Int32Array.new(undelta_fused_to_aligned_buffer(UInt32, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .u64?
            ref = has_for ? ref_sc.as_u64 : 0_u64
            Arrow::UInt64Array.new(undelta_fused_to_aligned_buffer(UInt64, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .i64?
            ref = has_for ? ref_sc.as_i64.to_u64! : 0_u64
            Arrow::Int64Array.new(undelta_fused_to_aligned_buffer(UInt64, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          else
            validity.try(&.release)
            nil
          end
        rescue ex
          validity.try(&.release)
          raise ex
        end
      end

      private def undelta_fused_to_aligned_buffer(
        t : T.class,
        bases_col : Arrow::ColumnArray,
        packed : Bytes,
        bit_width : Int32,
        ref_val : T,
        has_for : Bool,
        deltas_len : Int32,
        offset : Int32,
        out_len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::AlignedBuffer forall T
        FastLanes.check_packed(packed, offset + out_len - 1, bit_width, T) if out_len > 0
        b_slice = Slice.new(raw_prim_ptr(bases_col).as(Pointer(T)), bases_col.length)
        buf = Arrow::AlignedBuffer.allocate(out_len.to_i64 * sizeof(T), pool: pool, zero: false)
        return buf if out_len == 0
        out_ptr = buf.as_ptr(T)
        lanes = FastLanes::CHUNK // (sizeof(T) * 8)
        chunk_bytes = 128 * bit_width
        first_chunk = offset >> 10
        first_in_chunk = offset & 1023
        last_chunk = (offset + out_len - 1) >> 10
        chunk_tmp = uninitialized StaticArray(T, 1024)
        tmp_slice = Slice.new(chunk_tmp.to_unsafe, FastLanes::CHUNK)

        written = 0
        c = first_chunk
        while c <= last_chunk
          c_start = c == first_chunk ? first_in_chunk : 0
          take = Math.min(FastLanes::CHUNK - c_start, out_len - written)
          if c_start == 0 && take == FastLanes::CHUNK
            FastLanes.unpack_and_undelta_chunk(b_slice, c * lanes, packed, c * chunk_bytes, bit_width, ref_val, has_for, T, Slice.new(out_ptr + written, FastLanes::CHUNK))
          else
            FastLanes.unpack_and_undelta_chunk(b_slice, c * lanes, packed, c * chunk_bytes, bit_width, ref_val, has_for, T, tmp_slice)
            Arrow::AlignedLibC.memcpy((out_ptr + written).as(Void*), (chunk_tmp.to_unsafe + c_start).as(Void*), (take * sizeof(T)).to_u64)
          end
          written += take
          break if written >= out_len
          c += 1
        end
        buf
      end

      private def decode_fl_delta(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        deltas_len = 0
        offset = 0
        has_validity = false
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then deltas_len = r.read_varint.to_i32
          when 2 then offset = r.read_varint.to_i32
          when 3 then has_validity = r.read_bool
          else        r.skip(w)
          end
        end

        if offset >= FastLanes::CHUNK || offset.to_i64 + len > deltas_len
          raise Error.new("fastlanes.delta holds #{deltas_len} deltas, needs [#{offset}, +#{len})")
        end
        if has_validity
          # Vortex >= 0.78 stores nulls in a third child next to dense bases and deltas;
          # earlier versions keep them in the deltas child, bit-transposed.
          dense_meta = Proto::Writer.new
          dense_meta.write_u64(1, deltas_len.to_u64)
          dense_meta.write_u32(2, offset.to_u32)
          return decode_masked([ArrayNode.new(registry.intern(ENC_FL_DELTA), dense_meta.to_slice, children: children[0, 2]), children[2]],
            dtype, len, registry, all_buffers, pool)
        end

        pt = dtype.storage_dtype.ptype.not_nil!
        t_bits = pt.byte_width * 8
        lanes = FastLanes::CHUNK // t_bits
        bases_len = (deltas_len // FastLanes::CHUNK) * lanes + (deltas_len % FastLanes::CHUNK > 0 ? 1 : 0)

        bases_col = decode_node(children[0], dtype.with_nullability(false), bases_len, registry, all_buffers, pool)
        begin
          if fused = try_decode_fl_delta_fused(pt, dtype.to_data_type, bases_col, children[1], deltas_len, offset, len, registry, all_buffers, pool)
            return fused
          end
          deltas_col = decode_node(children[1], dtype, deltas_len, registry, all_buffers, pool)
          begin
            validity = if dv = deltas_col.validity
                         FastLanes.untranspose_bits(dv, deltas_len, offset, len, pool)
                       else
                         nil
                       end
            build_undelta_array(pt, dtype.to_data_type, bases_col, deltas_col, deltas_len, offset, len, validity, pool)
          ensure
            deltas_col.release
          end
        ensure
          bases_col.release
        end
      end

      private def build_undelta_array(
        pt : PType,
        dt : Arrow::DataType,
        bases_col : Arrow::ColumnArray,
        deltas_col : Arrow::ColumnArray,
        deltas_len : Int32,
        offset : Int32,
        out_len : Int32,
        validity : Arrow::ValidityBitmap?,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        begin
          case pt
          when .u8?  then Arrow::UInt8Array.new(undelta_to_aligned_buffer(UInt8, bases_col, deltas_col, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .i8?  then Arrow::Int8Array.new(undelta_to_aligned_buffer(UInt8, bases_col, deltas_col, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .u16? then Arrow::UInt16Array.new(undelta_to_aligned_buffer(UInt16, bases_col, deltas_col, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .i16? then Arrow::Int16Array.new(undelta_to_aligned_buffer(UInt16, bases_col, deltas_col, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .u32? then Arrow::UInt32Array.new(undelta_to_aligned_buffer(UInt32, bases_col, deltas_col, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .i32? then Arrow::Int32Array.new(undelta_to_aligned_buffer(UInt32, bases_col, deltas_col, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .u64? then Arrow::UInt64Array.new(undelta_to_aligned_buffer(UInt64, bases_col, deltas_col, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .i64? then Arrow::Int64Array.new(undelta_to_aligned_buffer(UInt64, bases_col, deltas_col, deltas_len, offset, out_len, pool), out_len, validity, dt)
          else            raise UnsupportedError.new("Unsupported FastLanes delta PType #{pt}")
          end
        rescue ex
          validity.try(&.release)
          raise ex
        end
      end

      private def undelta_to_aligned_buffer(
        t : T.class,
        bases_col : Arrow::ColumnArray,
        deltas_col : Arrow::ColumnArray,
        deltas_len : Int32,
        offset : Int32,
        out_len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::AlignedBuffer forall T
        buf = Arrow::AlignedBuffer.allocate(out_len.to_i64 * sizeof(T), pool: pool, zero: false)
        return buf if out_len == 0
        out_ptr = buf.as_ptr(T)
        b_slice = Slice.new(raw_prim_ptr(bases_col).as(Pointer(T)), bases_col.length)
        d_slice = Slice.new(raw_prim_ptr(deltas_col).as(Pointer(T)), deltas_len)
        lanes = FastLanes::CHUNK // (sizeof(T) * 8)
        nchunks = deltas_len // FastLanes::CHUNK
        needed_chunks = Math.min(nchunks, (offset + out_len + FastLanes::CHUNK - 1) // FastLanes::CHUNK)
        chunk_tmp = uninitialized StaticArray(T, 1024)
        tmp_slice = Slice.new(chunk_tmp.to_unsafe, FastLanes::CHUNK)

        written = 0
        needed_chunks.times do |c|
          c_start = c == 0 ? offset : 0
          take = Math.min(FastLanes::CHUNK - c_start, out_len - written)
          if c_start == 0 && take == FastLanes::CHUNK
            # Write directly into destination AlignedBuffer (zero temp copy, zero GC!)
            FastLanes.undelta_chunk(b_slice, c * lanes, d_slice, c * FastLanes::CHUNK, T, Slice.new(out_ptr + written, FastLanes::CHUNK))
          else
            FastLanes.undelta_chunk(b_slice, c * lanes, d_slice, c * FastLanes::CHUNK, T, tmp_slice)
            Arrow::AlignedLibC.memcpy((out_ptr + written).as(Void*), (chunk_tmp.to_unsafe + c_start).as(Void*), (take * sizeof(T)).to_u64)
          end
          written += take
          break if written >= out_len
        end
        # Handle optional trailing partial chunk if any
        if written < out_len && deltas_len % FastLanes::CHUNK > 0
          base_i = nchunks * FastLanes::CHUNK
          prev = b_slice[nchunks * lanes]
          (deltas_len - base_i).times do |k|
            prev = d_slice[base_i + k] &+ prev
            pos = base_i + k - offset
            if pos >= 0 && pos < out_len
              out_ptr[pos] = prev
            end
          end
        end
        buf
      end

      # Decodes Vortex 0.76 `fastlanes.rle` (`RLEArray` / `RLEMetadata`).
      # Children: [0] values, [1] indices (per-chunk local offsets into values),
      # [2] values_idx_offsets (per-1024-element chunk base offset into values),
      # [3]? optional validity bitmap.
      private def decode_fl_rle(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        return build_empty_array(dtype, pool) if len == 0

        values_len = 0
        indices_len = 0
        indices_ptype = PType::U8
        offsets_len = 0
        offsets_ptype = PType::U8
        offset = 0

        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then values_len = r.read_varint.to_i32
          when 2 then indices_len = r.read_varint.to_i32
          when 3 then indices_ptype = PType.from_value(r.read_varint.to_u8)
          when 4 then offsets_len = r.read_varint.to_i32
          when 5 then offsets_ptype = PType.from_value(r.read_varint.to_u8)
          when 6 then offset = r.read_varint.to_i32
          else        r.skip(w)
          end
        end

        raise Error.new("fastlanes.rle requires at least 3 children (values, indices, values_idx_offsets)") if children.size < 3

        if offset.to_i64 + len > indices_len || (offset + len - 1) // FastLanes::CHUNK >= offsets_len
          raise Error.new("fastlanes.rle holds #{indices_len} indices in #{offsets_len} chunks, needs [#{offset}, +#{len})")
        end

        owned = [] of Arrow::ColumnArray
        validity : Arrow::ValidityBitmap? = nil
        begin
          owned << (values_col = decode_node(children[0], dtype.with_nullability(false), values_len, registry, all_buffers, pool))
          owned << (indices_col = decode_node(children[1], DType.primitive(indices_ptype, dtype.nullable?), indices_len, registry, all_buffers, pool))
          owned << (offsets_col = decode_node(children[2], DType.primitive(offsets_ptype, false), offsets_len, registry, all_buffers, pool))
          validity = if children.size >= 4
                       decode_validity_child(children[3], len, registry, all_buffers, pool)
                     elsif iv = indices_col.validity
                       iv.slice(offset, len)
                     else
                       nil
                     end

          pt = dtype.storage_dtype.ptype || raise UnsupportedError.new("fastlanes.rle requires primitive dtype, got #{dtype.tag}")
          dt = dtype.to_data_type
          case pt
          when .i8?  then decode_fl_rle_prim(Int8, values_col.as(Arrow::Int8Array), indices_col, offsets_col, offset, len, dt, validity, pool)
          when .i16? then decode_fl_rle_prim(Int16, values_col.as(Arrow::Int16Array), indices_col, offsets_col, offset, len, dt, validity, pool)
          when .i32? then decode_fl_rle_prim(Int32, values_col.as(Arrow::Int32Array), indices_col, offsets_col, offset, len, dt, validity, pool)
          when .i64? then decode_fl_rle_prim(Int64, values_col.as(Arrow::Int64Array), indices_col, offsets_col, offset, len, dt, validity, pool)
          when .u8?  then decode_fl_rle_prim(UInt8, values_col.as(Arrow::UInt8Array), indices_col, offsets_col, offset, len, dt, validity, pool)
          when .u16? then decode_fl_rle_prim(UInt16, values_col.as(Arrow::UInt16Array), indices_col, offsets_col, offset, len, dt, validity, pool)
          when .u32? then decode_fl_rle_prim(UInt32, values_col.as(Arrow::UInt32Array), indices_col, offsets_col, offset, len, dt, validity, pool)
          when .u64? then decode_fl_rle_prim(UInt64, values_col.as(Arrow::UInt64Array), indices_col, offsets_col, offset, len, dt, validity, pool)
          when .f16? then decode_fl_rle_prim(Arrow::Float16, values_col.as(Arrow::Float16Array), indices_col, offsets_col, offset, len, dt, validity, pool)
          when .f32? then decode_fl_rle_prim(Float32, values_col.as(Arrow::Float32Array), indices_col, offsets_col, offset, len, dt, validity, pool)
          when .f64? then decode_fl_rle_prim(Float64, values_col.as(Arrow::Float64Array), indices_col, offsets_col, offset, len, dt, validity, pool)
          else
            raise UnsupportedError.new("Unsupported fastlanes.rle PType #{pt}")
          end
        rescue ex
          validity.try(&.release)
          raise ex
        ensure
          owned.each(&.release)
        end
      end

      private def decode_fl_rle_prim(
        t : T.class,
        values_col : Arrow::PrimitiveArray(T),
        indices_col : Arrow::ColumnArray,
        offsets_col : Arrow::ColumnArray,
        offset : Int32,
        len : Int32,
        dt : Arrow::DataType,
        validity : Arrow::ValidityBitmap?,
        pool : Arrow::MemoryPool,
      ) : Arrow::PrimitiveArray(T) forall T
        buf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: true)
        begin
          dst = buf.as_ptr(T)
          vals = values_col.values_ptr
          vals_len = values_col.length
          # Slicing drops leading values but keeps the parent's absolute offsets.
          first_base = read_u64_at(offsets_col, 0)

          len.times do |i|
            next if validity && validity.null?(i)
            pos = offset + i
            chunk_idx = pos // FastLanes::CHUNK
            val_base = read_u64_at(offsets_col, chunk_idx) - first_base
            local_idx = read_u64_at(indices_col, pos)
            val_idx = (val_base + local_idx).to_i32
            raise Error.new("fastlanes.rle value index #{val_idx} out of bounds (#{vals_len})") if val_idx < 0 || val_idx >= vals_len
            dst[i] = vals[val_idx]
          end

          Arrow::PrimitiveArray(T).new(buf, len, validity, dt)
        rescue ex
          buf.release
          raise ex
        end
      ensure
        Arrow.keep_alive(values_col)
      end

      # -----------------------------------------------------------------------
      # Compressed Encodings: Zstd, ZstdBuffers, FSST, ALP, ALPRD, Pco
      # -----------------------------------------------------------------------
      private def decode_zstd(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        dict_size = 0
        frame_sizes = [] of Int32
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1
            dict_size = r.read_varint.to_i32
          when 2
            fbytes = r.read_bytes
            fr = Proto::Reader.new(fbytes)
            usz = 0
            fr.each_field do |ff, fw|
              if ff == 1
                usz = fr.read_varint.to_i32
              else
                fr.skip(fw)
              end
            end
            frame_sizes << usz
          else
            r.skip(w)
          end
        end

        dict : Bytes? = dict_size > 0 ? node_bufs[0] : nil
        frames = dict_size > 0 ? node_bufs[1..] : node_bufs
        raise Error.new("vortex.zstd has #{frames.size} frames but #{frame_sizes.size} frame sizes") if frames.size != frame_sizes.size
        frames.each_with_index { |f, i| ZstdCodec.check_ratio(f, frame_sizes[i]) }
        total_uncomp = frame_sizes.sum
        validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)

        stor = dtype.storage_dtype
        # Zero-copy fast path: non-null primitive Zstd -> decompress directly into final AlignedBuffer!
        if !stor.tag.utf8? && !stor.tag.binary? && validity.nil?
          pt = stor.ptype.not_nil!
          expected_bytes = len.to_i64 * pt.byte_width.to_i64
          if total_uncomp.to_i64 == expected_bytes
            buf = Arrow::AlignedBuffer.allocate(expected_bytes, pool: pool, zero: false)
            begin
              ZstdCodec.with_dctx do |dctx|
                ddict = dict ? ::Zstd::DDict.new(dict) : nil
                begin
                  off = 0
                  frames.each_with_index do |fbuf, fi|
                    off += decompress_zstd_frame(fbuf, buf.data_ptr + off, frame_sizes[fi], dctx, ddict)
                  end
                ensure
                  ddict.try(&.close)
                end
              end
              return primitive_from_buffer(pt, dtype.to_data_type, buf, len, nil)
            rescue ex
              buf.release
              raise ex
            end
          end
        end

        raw_buf = begin
          Arrow::AlignedBuffer.allocate(Math.max(1_i64, total_uncomp.to_i64), pool: pool, zero: false)
        rescue ex
          validity.try(&.release)
          raise ex
        end
        owned_validity = validity
        begin
          off = 0
          ZstdCodec.with_dctx do |dctx|
            ddict = dict ? ::Zstd::DDict.new(dict) : nil
            begin
              frames.each_with_index do |fbuf, fi|
                off += decompress_zstd_frame(fbuf, raw_buf.data_ptr + off, frame_sizes[fi], dctx, ddict)
              end
            ensure
              ddict.try(&.close)
            end
          end
          raw = off > 0 ? Bytes.new(raw_buf.data_ptr, off) : Bytes.empty

          if stor.tag.utf8? || stor.tag.binary?
            builder = Arrow::Utf8ViewArrayBuilder.new(len, pool: pool)
            begin
              pos = 0
              len.times do |i|
                if validity && validity.null?(i)
                  builder.append_null
                else
                  slen = IO::ByteFormat::LittleEndian.decode(UInt32, raw[pos, 4]).to_i32
                  pos += 4
                  builder.append_bytes(slen > 0 ? raw[pos, slen] : Bytes.empty)
                  pos += slen
                end
              end
              rewrap_binary_if_needed(builder.finish, dtype)
            rescue ex
              builder.release
              raise ex
            end
          else
            pt = stor.ptype.not_nil!
            owned_validity = nil
            scatter_valid_prim(pt, dtype.to_data_type, raw, len, validity, pool)
          end
        ensure
          owned_validity.try(&.release)
          raw_buf.release
        end
      ensure
        Arrow.keep_alive(buf)
      end

      private def decompress_zstd_frame(frame : Bytes, dst : Pointer(UInt8), size : Int32, dctx : ::LibZstd::DCtx, ddict : ::Zstd::DDict?) : Int32
        n = ZstdCodec.decompress_into(frame, dst, size, dctx, ddict)
        raise Error.new("vortex.zstd frame decompressed to #{n} bytes, expected #{size}") if n != size
        n
      end

      private def decode_zstd_buffers(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        inner_enc = ""
        inner_meta = Bytes.empty
        uncomp_sizes = [] of Int32
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then inner_enc = r.read_string
          when 2 then inner_meta = r.read_bytes
          when 3
            if w == 2
              sub = Proto::Reader.new(r.read_bytes)
              until sub.eof?
                uncomp_sizes << sub.read_varint.to_i32
              end
            else
              uncomp_sizes << r.read_varint.to_i32
            end
          else
            r.skip(w)
          end
        end

        raise Error.new("vortex.zstd_buffers has #{uncomp_sizes.size} sizes for #{node_bufs.size} buffers") if uncomp_sizes.size != node_bufs.size
        node_bufs.each_with_index { |buffer, i| ZstdCodec.check_ratio(buffer, uncomp_sizes[i]) }
        # These buffers are garbage collected, but count for the limit of the pool.
        total = uncomp_sizes.sum(0_i64, &.to_i64)
        pool.reserve(total)
        begin
          decomp_bufs = Array(Bytes).new(node_bufs.size) do |i|
            raw = ZstdCodec.decompress(node_bufs[i], uncomp_sizes[i], nil)
            raise Error.new("vortex.zstd_buffers buffer #{i} decompressed to #{raw.size} bytes, expected #{uncomp_sizes[i]}") if raw.size != uncomp_sizes[i]
            raw
          end
          decode_by_id(inner_enc, inner_meta, children, decomp_bufs, dtype, len, registry, all_buffers, pool)
        ensure
          pool.unreserve(total)
        end
      end

      # Helper: copies any integer ColumnArray into a flat Int32 buffer (or returns raw Int32/UInt32 pointer)
      # so hot decode loops avoid 3x per-row virtual `read_int_at` dispatches.
      private def extract_i32_values(arr : Arrow::ColumnArray, count : Int32) : Array(Int32)
        out = Array(Int32).new(count)
        case arr
        when Arrow::UInt8Array
          p = arr.values_ptr
          count.times { |i| out << p[i].to_i32 }
        when Arrow::UInt16Array
          p = arr.values_ptr
          count.times { |i| out << p[i].to_i32 }
        when Arrow::UInt32Array
          p = arr.values_ptr
          count.times { |i| out << p[i].to_i32 }
        when Arrow::Int32Array
          p = arr.values_ptr
          count.times { |i| out << p[i] }
        when Arrow::Int64Array
          p = arr.values_ptr
          count.times { |i| out << p[i].to_i32 }
        when Arrow::UInt64Array
          p = arr.values_ptr
          count.times { |i| out << p[i].to_i32 }
        else
          count.times { |i| out << read_int_at(arr, i).to_i32 }
        end
        out
      ensure
        Arrow.keep_alive(arr)
      end

      # O(1) single-element offset lookup for `vortex.primitive`, `fastlanes.bitpacked`,
      # or `fastlanes.for[fastlanes.bitpacked]` (no patches). Used by bulk & parallel
      # FSST decoding to locate slice boundaries without decoding full offset arrays.
      private def try_unpack_single_offset(
        node : ArrayNode,
        dtype : DType,
        idx : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
      ) : Int32?
        enc_id = registry.resolve(node.encoding_idx)
        pt = dtype.storage_dtype.ptype
        return nil unless pt

        if enc_id == ENC_FL_FOR && !node.children.empty?
          ref_sc = VortexScalar.from_proto(node.metadata)
          inner = try_unpack_single_offset(node.children[0], dtype, idx, registry, all_buffers)
          return nil unless inner
          ref_i = pt.signed_int? ? ref_sc.as_i64.to_i32 : ref_sc.as_u64.to_i32
          return inner &+ ref_i
        elsif enc_id == ENC_FL_BITPACKED
          bit_width = 0
          offset = 0
          patches : PatchesMeta? = nil
          r = Proto::Reader.new(node.metadata)
          r.each_field do |f, w|
            case f
            when 1 then bit_width = r.read_varint.to_i32
            when 2 then offset = r.read_varint.to_i32
            when 3 then patches = PatchesMeta.from_proto(r.read_bytes)
            else        r.skip(w)
            end
          end
          return nil if patches && patches.len > 0_u64
          return 0 if bit_width == 0
          packed = node.buffers.empty? ? Bytes.empty : all_buffers[node.buffers[0].to_i32]
          ri = offset + idx
          case pt
          when .u8?, .i8?   then FastLanes.unpack_checked(packed, ri, bit_width, UInt8).to_i32
          when .u16?, .i16? then FastLanes.unpack_checked(packed, ri, bit_width, UInt16).to_i32
          when .u32?, .i32? then FastLanes.unpack_checked(packed, ri, bit_width, UInt32).to_i32
          when .u64?, .i64? then FastLanes.unpack_checked(packed, ri, bit_width, UInt64).to_i32
          else                   nil
          end
        elsif enc_id == ENC_PRIMITIVE
          raw = node.buffers.empty? ? Bytes.empty : all_buffers[node.buffers[0].to_i32]
          require_bytes(raw, (idx.to_i64 + 1) * pt.byte_width, "primitive")
          rp = raw.to_unsafe
          case pt
          when .u8?         then rp[idx].to_i32
          when .u16?        then rp.as(Pointer(UInt16))[idx].to_i32
          when .u32?, .i32? then rp.as(Pointer(UInt32))[idx].to_i32
          when .u64?, .i64? then rp.as(Pointer(UInt64))[idx].to_i32
          else                   nil
          end
        elsif enc_id == ENC_FL_DELTA && node.children.size >= 2 && (pt.u32? || pt.i32? || pt.u64? || pt.i64?)
          deltas_len = 0
          d_off = 0
          r = Proto::Reader.new(node.metadata)
          r.each_field do |f, w|
            case f
            when 1 then deltas_len = r.read_varint.to_i32
            when 2 then d_off = r.read_varint.to_i32
            else        r.skip(w)
            end
          end
          eff = d_off + idx
          full_chunks = deltas_len // FastLanes::CHUNK
          return nil if eff < 0 || eff >= full_chunks * FastLanes::CHUNK

          chunk = eff >> 10
          k = eff & 1023
          fl = FastLanes::FL_ORDER.to_unsafe
          if pt.u32? || pt.i32?
            row = k & 31
            lane = (((k >> 5) & 1) << 4) | (k >> 6)
            base_v = try_unpack_single_offset(node.children[0], dtype, chunk * 32 + lane, registry, all_buffers)
            return nil unless base_v
            d_node = node.children[1]
            d_enc = registry.resolve(d_node.encoding_idx)
            d_for_ref = 0_u32
            if d_enc == ENC_FL_FOR && !d_node.children.empty?
              ref_sc = VortexScalar.from_proto(d_node.metadata)
              d_for_ref = pt.signed_int? ? ref_sc.as_i64.to_u32! : ref_sc.as_u64.to_u32!
              d_node = d_node.children[0]
              d_enc = registry.resolve(d_node.encoding_idx)
            end
            # Fast single-lane sum over 1..32 deltas (no full-array decode!)
            if d_enc == ENC_FL_BITPACKED
              bw = 0
              bp_off = 0
              d_patches : PatchesMeta? = nil
              dr = Proto::Reader.new(d_node.metadata)
              dr.each_field do |f, w|
                case f
                when 1 then bw = dr.read_varint.to_i32
                when 2 then bp_off = dr.read_varint.to_i32
                when 3 then d_patches = PatchesMeta.from_proto(dr.read_bytes)
                else        dr.skip(w)
                end
              end
              return nil if bp_off != 0 || (d_patches && d_patches.len > 0_u64)
              if bw == 0
                return (base_v.to_u32! &+ d_for_ref &* (row + 1).to_u32).to_i32!
              end
              packed = d_node.buffers.empty? ? Bytes.empty : all_buffers[d_node.buffers[0].to_i32]
              chunk_base = chunk * FastLanes::CHUNK
              FastLanes.check_packed(packed, chunk_base, bw, UInt32)
              p_ptr = packed.to_unsafe
              acc = base_v.to_u32!
              rr = 0
              while rr <= row
                rb = (fl[rr >> 3] << 4) + ((rr & 7) << 7)
                acc &+= FastLanes.unpack_element(p_ptr, chunk_base + rb + lane, bw, UInt32) &+ d_for_ref
                rr += 1
              end
              return acc.to_i32!
            elsif d_enc == ENC_PRIMITIVE
              raw = d_node.buffers.empty? ? Bytes.empty : all_buffers[d_node.buffers[0].to_i32]
              chunk_base = chunk * FastLanes::CHUNK
              require_bytes(raw, (chunk_base.to_i64 + FastLanes::CHUNK) * 4, "primitive")
              p32 = raw.to_unsafe.as(Pointer(UInt32))
              acc = base_v.to_u32!
              rr = 0
              while rr <= row
                rb = (fl[rr >> 3] << 4) + ((rr & 7) << 7)
                acc &+= p32[chunk_base + rb + lane] &+ d_for_ref
                rr += 1
              end
              return acc.to_i32!
            end
          else # u64 / i64
            row = k & 63
            lane = k >> 6
            base_v = try_unpack_single_offset(node.children[0], dtype, chunk * 16 + lane, registry, all_buffers)
            return nil unless base_v
            d_node = node.children[1]
            d_enc = registry.resolve(d_node.encoding_idx)
            d_for_ref64 = 0_u64
            if d_enc == ENC_FL_FOR && !d_node.children.empty?
              ref_sc = VortexScalar.from_proto(d_node.metadata)
              d_for_ref64 = pt.signed_int? ? ref_sc.as_i64.to_u64! : ref_sc.as_u64
              d_node = d_node.children[0]
              d_enc = registry.resolve(d_node.encoding_idx)
            end
            if d_enc == ENC_FL_BITPACKED
              bw = 0
              bp_off = 0
              d_patches = nil
              dr = Proto::Reader.new(d_node.metadata)
              dr.each_field do |f, w|
                case f
                when 1 then bw = dr.read_varint.to_i32
                when 2 then bp_off = dr.read_varint.to_i32
                when 3 then d_patches = PatchesMeta.from_proto(dr.read_bytes)
                else        dr.skip(w)
                end
              end
              return nil if bp_off != 0 || (d_patches && d_patches.len > 0_u64)
              if bw == 0
                return (base_v.to_u64! &+ d_for_ref64 &* (row + 1).to_u64).to_i32!
              end
              packed = d_node.buffers.empty? ? Bytes.empty : all_buffers[d_node.buffers[0].to_i32]
              chunk_base = chunk * FastLanes::CHUNK
              FastLanes.check_packed(packed, chunk_base, bw, UInt64)
              p_ptr = packed.to_unsafe
              acc64 = base_v.to_u64!
              rr = 0
              while rr <= row
                rb = (fl[rr >> 3] << 4) + ((rr & 7) << 7)
                acc64 &+= FastLanes.unpack_element(p_ptr, chunk_base + rb + lane, bw, UInt64) &+ d_for_ref64
                rr += 1
              end
              return acc64.to_i32!
            end
          end
          nil
        else
          nil
        end
      rescue OverflowError
        nil # the full decoder wraps around where the parts of an offset are out of range
      ensure
        Arrow.keep_alive(packed)
      end

      # Direct typed FSST view builder avoiding `UInt8 -> Int32` widening copies!
      private def build_fsst_views_typed(
        vptr : Pointer(Arrow::StringView),
        data_ptr : Pointer(UInt8),
        buf_idx : Int32,
        row_start : Int32,
        count : Int32,
        ul_ptr : Pointer(U),
        min_ulen : Int32,
        validity : Arrow::ValidityBitmap?,
      ) : Nil forall U
        off = 0
        if validity.nil?
          if min_ulen > Arrow::StringView::INLINE_MAX_LEN
            i = 0
            while i < count
              ul = ul_ptr[row_start + i].to_i32
              vptr[row_start + i] = Arrow::StringView.make_outline(data_ptr + off, ul, buf_idx, off)
              off += ul
              i += 1
            end
          else
            i = 0
            while i < count
              ul = ul_ptr[row_start + i].to_i32
              if ul > Arrow::StringView::INLINE_MAX_LEN
                vptr[row_start + i] = Arrow::StringView.make_outline(data_ptr + off, ul, buf_idx, off)
              elsif ul > 0
                vptr[row_start + i] = Arrow::StringView.make_inline(data_ptr + off, ul)
              else
                vptr[row_start + i] = Arrow::StringView.new
              end
              off += ul
              i += 1
            end
          end
        else
          i = 0
          while i < count
            r = row_start + i
            ul = ul_ptr[r].to_i32
            if validity.null?(r) || ul <= 0
              vptr[r] = Arrow::StringView.new
            elsif ul <= Arrow::StringView::INLINE_MAX_LEN
              vptr[r] = Arrow::StringView.make_inline(data_ptr + off, ul)
            else
              vptr[r] = Arrow::StringView.make_outline(data_ptr + off, ul, buf_idx, off)
            end
            off += ul if ul > 0
            i += 1
          end
        end
      end

      @[AlwaysInline]
      private def build_fsst_views_dispatch(
        vptr : Pointer(Arrow::StringView),
        data_ptr : Pointer(UInt8),
        buf_idx : Int32,
        row_start : Int32,
        count : Int32,
        ulens : Arrow::ColumnArray?,
        up : Pointer(Int32),
        const_ulen : Int32?,
        min_ulen : Int32,
        validity : Arrow::ValidityBitmap?,
      ) : Nil
        if !const_ulen.nil? || !up.null?
          build_fsst_views_slice(vptr, data_ptr, buf_idx, row_start, count, up, const_ulen, min_ulen, validity)
          return
        end
        case u = ulens
        when Arrow::UInt8Array
          build_fsst_views_typed(vptr, data_ptr, buf_idx, row_start, count, u.values_ptr, min_ulen, validity)
        when Arrow::UInt16Array
          build_fsst_views_typed(vptr, data_ptr, buf_idx, row_start, count, u.values_ptr, min_ulen, validity)
        when Arrow::UInt32Array
          build_fsst_views_typed(vptr, data_ptr, buf_idx, row_start, count, u.values_ptr, min_ulen, validity)
        when Arrow::Int32Array
          build_fsst_views_typed(vptr, data_ptr, buf_idx, row_start, count, u.values_ptr, min_ulen, validity)
        else
          build_fsst_views_slice(vptr, data_ptr, buf_idx, row_start, count, up, const_ulen, min_ulen, validity)
        end
      ensure
        Arrow.keep_alive(ulens)
      end

      @[AlwaysInline]
      private def build_fsst_views_slice(
        vptr : Pointer(Arrow::StringView),
        data_ptr : Pointer(UInt8),
        buf_idx : Int32,
        row_start : Int32,
        count : Int32,
        up : Pointer(Int32),
        const_ulen : Int32?,
        min_ulen : Int32,
        validity : Arrow::ValidityBitmap?,
      ) : Nil
        off = 0
        if validity.nil?
          if cul = const_ulen
            if cul > Arrow::StringView::INLINE_MAX_LEN
              i = 0
              while i < count
                vptr[row_start + i] = Arrow::StringView.make_outline(data_ptr + off, cul, buf_idx, off)
                off += cul
                i += 1
              end
            elsif cul > 0
              i = 0
              while i < count
                vptr[row_start + i] = Arrow::StringView.make_inline(data_ptr + off, cul)
                off += cul
                i += 1
              end
            else
              i = 0
              while i < count
                vptr[row_start + i] = Arrow::StringView.new
                i += 1
              end
            end
          elsif min_ulen > Arrow::StringView::INLINE_MAX_LEN
            # Branchless hot path: all strings are out-of-line (> 12 bytes)
            i = 0
            while i < count
              ul = up[row_start + i]
              vptr[row_start + i] = Arrow::StringView.make_outline(data_ptr + off, ul, buf_idx, off)
              off += ul
              i += 1
            end
          else
            i = 0
            while i < count
              ul = up[row_start + i]
              if ul > Arrow::StringView::INLINE_MAX_LEN
                vptr[row_start + i] = Arrow::StringView.make_outline(data_ptr + off, ul, buf_idx, off)
              elsif ul > 0
                vptr[row_start + i] = Arrow::StringView.make_inline(data_ptr + off, ul)
              else
                vptr[row_start + i] = Arrow::StringView.new
              end
              off += ul
              i += 1
            end
          end
        else
          i = 0
          while i < count
            r = row_start + i
            ul = const_ulen || up[r]
            if validity.null?(r) || ul <= 0
              vptr[r] = Arrow::StringView.new
            elsif ul <= Arrow::StringView::INLINE_MAX_LEN
              vptr[r] = Arrow::StringView.make_inline(data_ptr + off, ul)
            else
              vptr[r] = Arrow::StringView.make_outline(data_ptr + off, ul, buf_idx, off)
            end
            off += ul if ul > 0
            i += 1
          end
        end
      end

      # Decodes the `out_len + 1` compressed-code offsets for rows starting at `start_row`.
      private def decode_fsst_offsets(
        node : ArrayNode,
        dtype : DType,
        len : Int32,
        start_row : Int32,
        out_len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        if start_row > 0 || out_len < len
          if part = try_decode_node_slice(node, dtype, len + 1, start_row, out_len + 1, registry, all_buffers, pool)
            return part
          end
        end
        full = decode_node(node, dtype, len + 1, registry, all_buffers, pool)
        return full if start_row == 0 && out_len == len
        begin
          full.slice(start_row, out_len + 1)
        ensure
          full.release
        end
      end

      # Raises if `size` compressed bytes, each of which stands for at most 8, cannot make `length`.
      @[AlwaysInline]
      private def check_fsst_ratio(size : Int32, length : Int32) : Nil
        raise Error.new("Vortex FSST string of #{size} bytes cannot hold #{length} bytes") if length > size.to_i64 * 8
      end

      private def check_fsst_length(actual : Int32, expected : Int32) : Nil
        raise Error.new("Vortex FSST string decompressed to #{actual} bytes, expected #{expected}") if actual != expected
      end

      private def decode_fsst(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
        max_rows : Int32? = nil,
        fsst_cache_key : UInt64? = nil,
        start_row : Int32 = 0,
        slice_len : Int32? = nil,
        execution_context : Fiber::ExecutionContext? = nil,
      ) : Arrow::ColumnArray
        out_len = if sl = slice_len
                    Math.min(sl, Math.max(0, len - start_row))
                  elsif mr = max_rows
                    Math.min(mr, Math.max(0, len - start_row))
                  else
                    Math.max(0, len - start_row)
                  end
        uncomp_pt = PType::U8
        offsets_pt = PType::U8
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then uncomp_pt = PType.from_value(r.read_varint.to_u8)
          when 2 then offsets_pt = PType.from_value(r.read_varint.to_u8)
          else        r.skip(w)
          end
        end

        symbols = node_bufs[0]
        sym_lens_bytes = node_bufs[1]
        require_bytes(symbols, sym_lens_bytes.size.to_i64 * 8, "FSST symbol")
        fsst_table = Fsst.cached_decode_table(symbols, sym_lens_bytes, fsst_cache_key)
        sym_u64_ptr = fsst_table.sym_u64_ptr
        sym_lens_ptr = fsst_table.sym_lens_ptr

        if node_bufs.size >= 3
          # Current 3-buffer format — bulk zero-copy FSST decode directly into Utf8ViewArray!
          comp_codes = node_bufs[2]
          comp_ptr = comp_codes.to_unsafe
          comp_size = comp_codes.size
          ulens_dt = DType.primitive(uncomp_pt, false)
          coffs_dt = DType.primitive(offsets_pt, false)
          is_sub = start_row > 0 || out_len < len
          const_ulen = try_constant_i32(children[0], ulens_dt, registry, all_buffers)

          ulens : Arrow::ColumnArray? = nil
          coffs : Arrow::ColumnArray? = nil
          validity : Arrow::ValidityBitmap? = nil
          ulen_buf : Arrow::AlignedBuffer? = nil
          coff_buf : Arrow::AlignedBuffer? = nil
          views_buf : Arrow::AlignedBuffer? = nil
          data_bufs = [] of Arrow::AlignedBuffer
          begin
            if out_len == 0
              return Arrow::ColumnArray.empty(dtype.to_data_type, pool)
            end

            up = Pointer(Int32).null
            if const_ulen.nil?
              u = if is_sub
                    if su = try_decode_node_slice(children[0], ulens_dt, len, start_row, out_len, registry, all_buffers, pool)
                      su
                    else
                      fu = decode_node(children[0], ulens_dt, len, registry, all_buffers, pool)
                      begin
                        fu.slice(start_row, out_len)
                      ensure
                        fu.release
                      end
                    end
                  else
                    decode_node(children[0], ulens_dt, len, registry, all_buffers, pool)
                  end
              ulens = u
              unless u.is_a?(Arrow::UInt8Array) || u.is_a?(Arrow::UInt16Array) || u.is_a?(Arrow::UInt32Array) || u.is_a?(Arrow::Int32Array)
                up, ulen_buf = borrow_i32_values(u, out_len, pool)
              end
            end

            full_val = decode_validity_child(children[2]?, len, registry, all_buffers, pool)
            validity = if fv = full_val
                         if is_sub
                           sv = fv.slice(start_row, out_len)
                           fv.release
                           sv
                         else
                           fv
                         end
                       else
                         nil
                       end

            # Compute total uncompressed bytes & min string length directly over native ulens type
            # (zero UInt8/UInt16 -> Int32 widening buffer allocation!)
            total_uncomp = 0_i64
            min_ulen = Int32::MAX
            if cul = const_ulen
              total_uncomp = out_len.to_i64 * Math.max(0, cul).to_i64
              min_ulen = cul
            elsif up.null?
              case u = ulens
              when Arrow::UInt8Array
                p8 = u.values_ptr
                i = 0
                while i < out_len
                  ul = p8[i].to_i32
                  total_uncomp += ul.to_i64
                  min_ulen = ul if ul < min_ulen
                  i += 1
                end
              when Arrow::UInt16Array
                p16 = u.values_ptr
                i = 0
                while i < out_len
                  ul = p16[i].to_i32
                  total_uncomp += ul.to_i64
                  min_ulen = ul if ul < min_ulen
                  i += 1
                end
              when Arrow::UInt32Array
                p32 = u.values_ptr
                i = 0
                while i < out_len
                  ul = p32[i].to_i32
                  total_uncomp += ul.to_i64 if ul > 0
                  min_ulen = ul if ul < min_ulen
                  i += 1
                end
              when Arrow::Int32Array
                pi32 = u.values_ptr
                i = 0
                while i < out_len
                  ul = pi32[i]
                  total_uncomp += ul.to_i64 if ul > 0
                  min_ulen = ul if ul < min_ulen
                  i += 1
                end
              end
            else
              i = 0
              while i < out_len
                ul = up[i]
                total_uncomp += ul.to_i64 if ul > 0
                min_ulen = ul if ul < min_ulen
                i += 1
              end
            end

            raise Error.new("Negative Vortex FSST string length #{min_ulen}") if min_ulen < 0

            # Parallel bulk FSST fast path when execution_context is available on large chunks
            {% if flag?(:execution_context) %}
              if execution_context && out_len >= 16_384 && total_uncomp > 0_i64 && total_uncomp <= (Int32::MAX.to_i64 - 1024_i64)
                workers = Math.min(System.cpu_count.to_i32, Math.min(16, Math.max(2, out_len // 4_096)))
                base_rows = out_len // workers
                rem_rows = out_len % workers

                # Resolve the (workers + 1) compressed boundary offsets (O(1) for bitpacked/for/delta/primitive!)
                part_starts = Array(Int32).new(workers + 1)
                acc_r = 0
                (workers + 1).times do |w|
                  part_starts << acc_r
                  if w < workers
                    acc_r += base_rows + (w < rem_rows ? 1 : 0)
                  end
                end

                comp_bounds = Array(Int32).new(workers + 1)
                bounds_ok = true
                (workers + 1).times do |w|
                  if off_v = try_unpack_single_offset(children[1], coffs_dt, start_row + part_starts[w], registry, all_buffers)
                    comp_bounds << off_v
                  else
                    bounds_ok = false
                    break
                  end
                end

                unless bounds_ok
                  c = decode_fsst_offsets(children[1], coffs_dt, len, start_row, out_len, registry, all_buffers, pool)
                  coffs = c
                  cp, coff_buf = borrow_i32_values(c, out_len + 1, pool)
                  comp_bounds.clear
                  (workers + 1).times { |w| comp_bounds << cp[part_starts[w]] }
                  bounds_ok = true
                end

                if bounds_ok && comp_bounds[0] >= 0 && comp_bounds[workers] <= comp_size
                  # Compute per-worker uncompressed byte totals
                  part_uncomp = Array(Int32).new(workers, 0)
                  workers.times do |w|
                    rs = part_starts[w]
                    re = part_starts[w + 1]
                    if cul = const_ulen
                      part_uncomp[w] = (re - rs) * Math.max(0, cul)
                    elsif up.null?
                      pu = 0
                      case u = ulens
                      when Arrow::UInt8Array
                        p8 = u.values_ptr
                        i = rs; while i < re
                          pu += p8[i].to_i32; i += 1
                        end
                      when Arrow::UInt16Array
                        p16 = u.values_ptr
                        i = rs; while i < re
                          pu += p16[i].to_i32; i += 1
                        end
                      when Arrow::UInt32Array
                        p32 = u.values_ptr
                        i = rs; while i < re
                          ul = p32[i].to_i32; pu += ul if ul > 0; i += 1
                        end
                      when Arrow::Int32Array
                        pi32 = u.values_ptr
                        i = rs; while i < re
                          ul = pi32[i]; pu += ul if ul > 0; i += 1
                        end
                      end
                      part_uncomp[w] = pu
                    else
                      pu = 0
                      i = rs
                      while i < re
                        ul = up[i]
                        pu += ul if ul > 0
                        i += 1
                      end
                      part_uncomp[w] = pu
                    end
                  end

                  vb = Arrow::AlignedBuffer.allocate(out_len.to_i64 * 16_i64, pool: pool, zero: false)
                  views_buf = vb
                  vptr = vb.as_ptr(Arrow::StringView)

                  # Each worker owns its own race-free AlignedBuffer (+64B SWAR tail padding)!
                  workers.times do |w|
                    data_bufs << Arrow::AlignedBuffer.allocate(part_uncomp[w].to_i64 + 64_i64, pool: pool, zero: false)
                  end

                  wg = WaitGroup.new(workers)
                  mismatch = Atomic(Bool).new(false)
                  ulens_ref = ulens
                  val_ref = validity
                  workers.times do |w|
                    rs = part_starts[w]
                    rc = part_starts[w + 1] - rs
                    cs0 = comp_bounds[w]
                    cs1 = comp_bounds[w + 1]
                    pu = part_uncomp[w]
                    dptr = data_bufs[w].data_ptr
                    execution_context.spawn do
                      begin
                        if cs0 < 0 || cs1 < cs0 || cs1 > comp_size
                          mismatch.set(true)
                        elsif pu > 0
                          actual = Fsst.decompress_bulk_padded64(sym_u64_ptr, sym_lens_ptr, comp_ptr + cs0, cs1 - cs0, dptr, pu)
                          if actual != pu
                            mismatch.set(true)
                          else
                            build_fsst_views_dispatch(vptr, dptr, w, rs, rc, ulens_ref, up, const_ulen, min_ulen, val_ref)
                          end
                        else
                          build_fsst_views_dispatch(vptr, dptr, w, rs, rc, ulens_ref, up, const_ulen, min_ulen, val_ref)
                        end
                      ensure
                        wg.done
                      end
                    end
                  end
                  if pctx = execution_context.as?(Fiber::ExecutionContext::Parallel)
                    pctx.scale_up(to: workers)
                  end
                  wg.wait

                  unless mismatch.get
                    views_buf = nil
                    out_bufs = data_bufs
                    data_bufs = [] of Arrow::AlignedBuffer
                    out_validity = validity
                    validity = nil
                    return rewrap_binary_if_needed(Arrow::Utf8ViewArray.new(vb, out_bufs, out_len, out_validity), dtype)
                  end
                  # Fall through to exact per-row decode if any slice had non-standard layout
                  data_bufs.each(&.release)
                  data_bufs.clear
                  views_buf.try(&.release)
                  views_buf = nil
                end
              end
            {% end %}

            # Single-threaded bulk FSST fast path (zero per-row decompress call overhead,
            # skips decoding `coffs` completely when full segment or O(1) boundary lookup!)
            if total_uncomp > 0_i64 && total_uncomp <= (Int32::MAX.to_i64 - 64_i64)
              bulk_s0 = try_unpack_single_offset(children[1], coffs_dt, start_row, registry, all_buffers)
              bulk_s1 = try_unpack_single_offset(children[1], coffs_dt, start_row + out_len, registry, all_buffers)
              if bulk_s0.nil? || bulk_s1.nil?
                # The codes of a sliced array may start and end anywhere in the buffer.
                unless c = coffs
                  coffs = c = decode_fsst_offsets(children[1], coffs_dt, len, start_row, out_len, registry, all_buffers, pool)
                end
                bulk_s0 = read_int_at(c, 0).to_i32
                bulk_s1 = read_int_at(c, out_len).to_i32
              end

              if (s0 = bulk_s0) && (s1 = bulk_s1) && s0 >= 0 && s1 >= s0 && s1 <= comp_size
                total_i32 = total_uncomp.to_i32
                db = Arrow::AlignedBuffer.allocate(total_uncomp + 64_i64, pool: pool, zero: false)
                data_bufs << db
                dptr = db.data_ptr
                actual_total = Fsst.decompress_bulk_padded64(sym_u64_ptr, sym_lens_ptr, comp_ptr + s0, s1 - s0, dptr, total_i32)
                if actual_total == total_i32
                  vb = Arrow::AlignedBuffer.allocate(out_len.to_i64 * 16_i64, pool: pool, zero: false)
                  views_buf = vb
                  vptr = vb.as_ptr(Arrow::StringView)
                  build_fsst_views_dispatch(vptr, dptr, 0, 0, out_len, ulens, up, const_ulen, min_ulen, validity)
                  views_buf = nil
                  out_bufs = data_bufs
                  data_bufs = [] of Arrow::AlignedBuffer
                  out_validity = validity
                  validity = nil
                  return rewrap_binary_if_needed(Arrow::Utf8ViewArray.new(vb, out_bufs, out_len, out_validity), dtype)
                end
                # Mismatch (e.g. sliced segment with non-zero base offset): fall through to exact per-row path
                data_bufs.each(&.release)
                data_bufs.clear
              end
            end

            # Ensure `up` is populated if we fell back to the exact per-row path
            if const_ulen.nil? && up.null?
              up, ulen_buf = borrow_i32_values(ulens.not_nil!, out_len, pool)
            end

            # Exact per-row fallback path (handles all-empty strings, >2GiB, or non-contiguous codes)
            cp_fallback = Pointer(Int32).null
            if coffs.nil?
              c = decode_fsst_offsets(children[1], coffs_dt, len, start_row, out_len, registry, all_buffers, pool)
              coffs = c
              cp_fallback, coff_buf = borrow_i32_values(c, out_len + 1, pool)
            else
              coff_buf.try(&.release)
              coff_buf = nil
              cp_fallback, coff_buf = borrow_i32_values(coffs.not_nil!, out_len + 1, pool)
            end

            val_fb = validity
            total_outline = if val_fb.nil? && !const_ulen.nil?
                              const_ulen > Arrow::StringView::INLINE_MAX_LEN ? out_len.to_i64 * const_ulen.to_i64 : 0_i64
                            else
                              acc = 0_i64
                              i = 0
                              while i < out_len
                                unless val_fb && val_fb.null?(i)
                                  ul = const_ulen || up[i]
                                  acc += ul.to_i64 if ul > Arrow::StringView::INLINE_MAX_LEN
                                end
                                i += 1
                              end
                              acc
                            end

            vb = Arrow::AlignedBuffer.allocate(out_len.to_i64 * 16_i64, pool: pool, zero: false)
            views_buf = vb
            vptr = vb.as_ptr(Arrow::StringView)

            data_ptr = Pointer(UInt8).null
            if total_outline > 0_i64
              db = Arrow::AlignedBuffer.allocate(total_outline + 64_i64, pool: pool, zero: false)
              data_ptr = db.data_ptr
              data_bufs << db
            end

            data_off = 0_i64
            inline_scratch = StaticArray(UInt8, 24).new(0_u8)
            inline_ptr = inline_scratch.to_unsafe
            i = 0
            while i < out_len
              if val_fb && val_fb.null?(i)
                vptr[i] = Arrow::StringView.new
              else
                ul = const_ulen || up[i]
                if ul <= 0
                  vptr[i] = Arrow::StringView.new
                else
                  s = cp_fallback[i]
                  e = cp_fallback[i + 1]
                  if s < 0 || e < s || e > comp_size
                    raise Error.new("Vortex FSST compressed offsets [#{s}, #{e}) out of bounds for size #{comp_size}")
                  end
                  if ul <= Arrow::StringView::INLINE_MAX_LEN
                    actual = Fsst.decompress_into_padded(sym_u64_ptr, sym_lens_ptr, comp_ptr + s, e - s, inline_ptr, ul)
                    check_fsst_length(actual, ul)
                    vptr[i] = Arrow::StringView.make_inline(inline_ptr, actual)
                  else
                    dst = data_ptr + data_off
                    actual = Fsst.decompress_bulk_padded64(sym_u64_ptr, sym_lens_ptr, comp_ptr + s, e - s, dst, ul)
                    check_fsst_length(actual, ul)
                    if actual <= Arrow::StringView::INLINE_MAX_LEN
                      vptr[i] = Arrow::StringView.make_inline(dst, actual)
                    else
                      vptr[i] = Arrow::StringView.make_outline(dst, actual, 0, data_off.to_i32)
                      data_off += actual.to_i64
                    end
                  end
                end
              end
              i += 1
            end

            views_buf = nil
            out_bufs = data_bufs
            data_bufs = [] of Arrow::AlignedBuffer
            out_validity = validity
            validity = nil
            rewrap_binary_if_needed(Arrow::Utf8ViewArray.new(vb, out_bufs, out_len, out_validity), dtype)
          rescue ex
            data_bufs.each(&.release)
            views_buf.try(&.release)
            validity.try(&.release)
            raise ex
          ensure
            coff_buf.try(&.release)
            ulen_buf.try(&.release)
            ulens.try(&.release)
            coffs.try(&.release)
          end
        else
          # Legacy 2-buffer format: children[0] = VarBin(Binary), children[1] = uncompressed_lengths
          codes_arr = decode_node(children[0], DType.binary(dtype.nullable?), len, registry, all_buffers, pool).as(Arrow::BinaryViewArray)
          ulens = begin
            decode_node(children[1], DType.primitive(uncomp_pt, false), len, registry, all_buffers, pool)
          rescue ex
            codes_arr.release
            raise ex
          end
          builder = views_builder(out_len, pool, codes_arr, ulens)
          scratch = Bytes.new(256)
          begin
            ulen_vals = extract_i32_values(ulens, len)
            up = ulen_vals.to_unsafe
            out_len.times do |k|
              i = start_row + k
              if codes_arr.null?(i)
                builder.append_null
              else
                ul = up[i]
                if ul <= 0
                  builder.append_bytes(Bytes.empty)
                else
                  raw = codes_arr.raw_bytes(i)
                  check_fsst_ratio(raw.size, ul)
                  scratch = Bytes.new(ul + 8) if scratch.size < ul + 8
                  actual = Fsst.decompress_into_padded(sym_u64_ptr, sym_lens_ptr, raw.to_unsafe, raw.size, scratch.to_unsafe, ul)
                  check_fsst_length(actual, ul)
                  builder.append_bytes(scratch[0, actual])
                end
              end
            end
            rewrap_binary_if_needed(builder.finish, dtype)
          rescue ex
            builder.release
            raise ex
          ensure
            codes_arr.release
            ulens.release
          end
        end
      ensure
        Arrow.keep_alive(su, db, ulen_vals)
      end

      # Unpacks `{start_offset, end_offset}` pairs for sparse `row_indices` directly
      # from an unpatched `fastlanes.bitpacked` or `vortex.primitive` offsets child
      # in O(row_indices.size) without unpacking the full 8K/64K offsets array!
      private def try_unpack_offset_pairs(
        node : ArrayNode,
        dtype : DType,
        row_indices : Array(UInt32),
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        dst_pairs : Pointer(Int32),
      ) : Bool
        enc_id = registry.resolve(node.encoding_idx)
        pt = dtype.storage_dtype.ptype
        return false unless pt
        idx_ptr = row_indices.to_unsafe
        out_len = row_indices.size
        max_row = row_indices.max.to_i32

        if enc_id == ENC_FL_BITPACKED
          bit_width = 0
          offset = 0
          patches : PatchesMeta? = nil
          r = Proto::Reader.new(node.metadata)
          r.each_field do |f, w|
            case f
            when 1 then bit_width = r.read_varint.to_i32
            when 2 then offset = r.read_varint.to_i32
            when 3 then patches = PatchesMeta.from_proto(r.read_bytes)
            else        r.skip(w)
            end
          end
          return false if patches && patches.len > 0_u64
          packed = node.buffers.empty? ? Bytes.empty : all_buffers[node.buffers[0].to_i32]
          p_ptr = packed.to_unsafe
          last = offset + max_row + 1
          case pt
          when .u8?, .i8?   then FastLanes.check_packed(packed, last, bit_width, UInt8)
          when .u16?, .i16? then FastLanes.check_packed(packed, last, bit_width, UInt16)
          when .u32?, .i32? then FastLanes.check_packed(packed, last, bit_width, UInt32)
          when .u64?, .i64? then FastLanes.check_packed(packed, last, bit_width, UInt64)
          end
          case pt
          when .u8?, .i8?
            out_len.times do |i|
              ri = offset + idx_ptr[i].to_i32
              dst_pairs[i * 2] = FastLanes.unpack_element(p_ptr, ri, bit_width, UInt8).to_i32
              dst_pairs[i * 2 + 1] = FastLanes.unpack_element(p_ptr, ri + 1, bit_width, UInt8).to_i32
            end
          when .u16?, .i16?
            out_len.times do |i|
              ri = offset + idx_ptr[i].to_i32
              dst_pairs[i * 2] = FastLanes.unpack_element(p_ptr, ri, bit_width, UInt16).to_i32
              dst_pairs[i * 2 + 1] = FastLanes.unpack_element(p_ptr, ri + 1, bit_width, UInt16).to_i32
            end
          when .u32?, .i32?
            out_len.times do |i|
              ri = offset + idx_ptr[i].to_i32
              dst_pairs[i * 2] = FastLanes.unpack_element(p_ptr, ri, bit_width, UInt32).to_i32
              dst_pairs[i * 2 + 1] = FastLanes.unpack_element(p_ptr, ri + 1, bit_width, UInt32).to_i32
            end
          when .u64?, .i64?
            out_len.times do |i|
              ri = offset + idx_ptr[i].to_i32
              dst_pairs[i * 2] = FastLanes.unpack_element(p_ptr, ri, bit_width, UInt64).to_i32
              dst_pairs[i * 2 + 1] = FastLanes.unpack_element(p_ptr, ri + 1, bit_width, UInt64).to_i32
            end
          else
            return false
          end
          return true
        elsif enc_id == ENC_PRIMITIVE
          raw = node.buffers.empty? ? Bytes.empty : all_buffers[node.buffers[0].to_i32]
          require_bytes(raw, (max_row.to_i64 + 2) * pt.byte_width, "primitive")
          rp = raw.to_unsafe
          case pt
          when .u8?
            out_len.times do |i|
              ri = idx_ptr[i].to_i32
              dst_pairs[i * 2] = rp[ri].to_i32
              dst_pairs[i * 2 + 1] = rp[ri + 1].to_i32
            end
          when .u16?
            p16 = rp.as(Pointer(UInt16))
            out_len.times do |i|
              ri = idx_ptr[i].to_i32
              dst_pairs[i * 2] = p16[ri].to_i32
              dst_pairs[i * 2 + 1] = p16[ri + 1].to_i32
            end
          when .u32?, .i32?
            p32 = rp.as(Pointer(UInt32))
            out_len.times do |i|
              ri = idx_ptr[i].to_i32
              dst_pairs[i * 2] = p32[ri].to_i32
              dst_pairs[i * 2 + 1] = p32[ri + 1].to_i32
            end
          when .u64?, .i64?
            p64 = rp.as(Pointer(UInt64))
            out_len.times do |i|
              ri = idx_ptr[i].to_i32
              dst_pairs[i * 2] = p64[ri].to_i32
              dst_pairs[i * 2 + 1] = p64[ri + 1].to_i32
            end
          else
            return false
          end
          return true
        end
        false
      ensure
        Arrow.keep_alive(packed)
      end

      # Selective sparse-row FSST decoder: decompresses ONLY `row_indices` (e.g. 4 rows
      # out of 65,536) directly into a compact `Utf8ViewArray` without decompressing
      # unreferenced strings OR unpacking full offset arrays.
      private def decode_fsst_rows(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
        row_indices : Array(UInt32),
        fsst_cache_key : UInt64? = nil,
      ) : Arrow::ColumnArray
        out_len = row_indices.size
        uncomp_pt = PType::U8
        offsets_pt = PType::U8
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then uncomp_pt = PType.from_value(r.read_varint.to_u8)
          when 2 then offsets_pt = PType.from_value(r.read_varint.to_u8)
          else        r.skip(w)
          end
        end

        symbols = node_bufs[0]
        sym_lens_bytes = node_bufs[1]
        require_bytes(symbols, sym_lens_bytes.size.to_i64 * 8, "FSST symbol")
        fsst_table = Fsst.cached_decode_table(symbols, sym_lens_bytes, fsst_cache_key)
        sym_u64_ptr = fsst_table.sym_u64_ptr
        sym_lens_ptr = fsst_table.sym_lens_ptr

        comp_codes = node_bufs[2]
        comp_ptr = comp_codes.to_unsafe
        comp_size = comp_codes.size

        ulens_dt = DType.primitive(uncomp_pt, false)
        coffs_dt = DType.primitive(offsets_pt, false)
        const_ulen = try_constant_i32(children[0], ulens_dt, registry, all_buffers)

        ulens : Arrow::ColumnArray? = nil
        coffs : Arrow::ColumnArray? = nil
        validity : Arrow::ValidityBitmap? = nil
        ulen_buf : Arrow::AlignedBuffer? = nil
        coff_buf : Arrow::AlignedBuffer? = nil
        pair_buf : Arrow::AlignedBuffer? = nil
        views_buf : Arrow::AlignedBuffer? = nil
        data_buf : Arrow::AlignedBuffer? = nil
        val_builder : Arrow::ValidityBitmapBuilder? = nil
        begin
          # Fast O(out_len) offset pair unpacking when coffs is BitPacked/Primitive
          use_pairs = false
          pair_ptr = Pointer(Int32).null
          if out_len <= (len // 4)
            pb = Arrow::AlignedBuffer.allocate(out_len.to_i64 * 8_i64, pool: pool, zero: false)
            pair_buf = pb
            pair_ptr = pb.as_ptr(Int32)
            use_pairs = try_unpack_offset_pairs(children[1], coffs_dt, row_indices, registry, all_buffers, pair_ptr)
          end

          up = Pointer(Int32).null
          up_indexed_by_oi = false
          if const_ulen.nil?
            if fast_u = try_decode_node_rows(children[0], ulens_dt, len, row_indices, nil, registry, all_buffers, pool)
              ulens = fast_u
              up, ulen_buf = borrow_i32_values(fast_u, out_len, pool)
              up_indexed_by_oi = true
            else
              max_idx = 0
              row_indices.each { |ri| v = ri.to_i32; max_idx = v if v > max_idx }
              u = try_decode_node_slice(children[0], ulens_dt, len, 0, max_idx + 1, registry, all_buffers, pool) ||
                  decode_node(children[0], ulens_dt, len, registry, all_buffers, pool)
              ulens = u
              up, ulen_buf = borrow_i32_values(u, max_idx + 1, pool)
            end
          end

          cp = Pointer(Int32).null
          unless use_pairs
            max_idx = 0
            row_indices.each { |ri| v = ri.to_i32; max_idx = v if v > max_idx }
            c = try_decode_node_slice(children[1], coffs_dt, len + 1, 0, max_idx + 2, registry, all_buffers, pool) ||
                decode_node(children[1], coffs_dt, len + 1, registry, all_buffers, pool)
            coffs = c
            cp, coff_buf = borrow_i32_values(c, max_idx + 2, pool)
          end

          validity = decode_validity_child(children[2]?, len, registry, all_buffers, pool)

          total_outline = 0_i64
          has_nulls = false
          if validity.nil? && !const_ulen.nil?
            total_outline = const_ulen > Arrow::StringView::INLINE_MAX_LEN ? out_len.to_i64 * const_ulen.to_i64 : 0_i64
          else
            row_indices.each_with_index do |idx_u32, oi|
              ri = idx_u32.to_i32
              if validity && validity.null?(ri)
                has_nulls = true
              else
                ul = const_ulen || (up_indexed_by_oi ? up[oi] : up[ri])
                total_outline += ul.to_i64 if ul > Arrow::StringView::INLINE_MAX_LEN
              end
            end
          end

          vb = Arrow::AlignedBuffer.allocate(out_len.to_i64 * 16_i64, pool: pool, zero: false)
          views_buf = vb
          vptr = vb.as_ptr(Arrow::StringView)

          data_bufs = [] of Arrow::AlignedBuffer
          data_ptr = Pointer(UInt8).null
          if total_outline > 0_i64
            db = Arrow::AlignedBuffer.allocate(total_outline + 8_i64, pool: pool, zero: false)
            data_buf = db
            data_ptr = db.data_ptr
            data_bufs << db
          end

          vb_out = has_nulls ? Arrow::ValidityBitmapBuilder.new(out_len, pool: pool) : nil
          val_builder = vb_out

          inline_scratch = StaticArray(UInt8, 24).new(0_u8)
          inline_ptr = inline_scratch.to_unsafe
          data_off = 0_i64

          if validity.nil? && (cul = const_ulen) && cul > Arrow::StringView::INLINE_MAX_LEN
            oi = 0
            idx_ptr = row_indices.to_unsafe
            while oi < out_len
              if use_pairs
                s = pair_ptr[oi * 2]
                e = pair_ptr[oi * 2 + 1]
              else
                ri = idx_ptr[oi].to_i32
                s = cp[ri]
                e = cp[ri + 1]
              end
              if s < 0 || e < s || e > comp_size
                raise Error.new("Vortex FSST compressed offsets [#{s}, #{e}) out of bounds for size #{comp_size}")
              end
              dst = data_ptr + data_off
              actual = Fsst.decompress_into_padded(sym_u64_ptr, sym_lens_ptr, comp_ptr + s, e - s, dst, cul)
              check_fsst_length(actual, cul)
              if actual <= Arrow::StringView::INLINE_MAX_LEN
                vptr[oi] = Arrow::StringView.make_inline(dst, actual)
              else
                vptr[oi] = Arrow::StringView.make_outline(dst, actual, 0, data_off.to_i32)
                data_off += actual.to_i64
              end
              oi += 1
            end
          else
            row_indices.each_with_index do |idx_u32, oi|
              ri = idx_u32.to_i32
              if validity && validity.null?(ri)
                vptr[oi] = Arrow::StringView.new
                vb_out.try(&.append(false))
              else
                vb_out.try(&.append(true))
                ul = const_ulen || (up_indexed_by_oi ? up[oi] : up[ri])
                if ul <= 0
                  vptr[oi] = Arrow::StringView.new
                else
                  if use_pairs
                    s = pair_ptr[oi * 2]
                    e = pair_ptr[oi * 2 + 1]
                  else
                    s = cp[ri]
                    e = cp[ri + 1]
                  end
                  if s < 0 || e < s || e > comp_size
                    raise Error.new("Vortex FSST compressed offsets [#{s}, #{e}) out of bounds for size #{comp_size}")
                  end
                  if ul <= Arrow::StringView::INLINE_MAX_LEN
                    actual = Fsst.decompress_into_padded(sym_u64_ptr, sym_lens_ptr, comp_ptr + s, e - s, inline_ptr, ul)
                    check_fsst_length(actual, ul)
                    vptr[oi] = Arrow::StringView.make_inline(inline_ptr, actual)
                  else
                    dst = data_ptr + data_off
                    actual = Fsst.decompress_into_padded(sym_u64_ptr, sym_lens_ptr, comp_ptr + s, e - s, dst, ul)
                    check_fsst_length(actual, ul)
                    if actual <= Arrow::StringView::INLINE_MAX_LEN
                      vptr[oi] = Arrow::StringView.make_inline(dst, actual)
                    else
                      vptr[oi] = Arrow::StringView.make_outline(dst, actual, 0, data_off.to_i32)
                      data_off += actual.to_i64
                    end
                  end
                end
              end
            end
          end

          out_val = vb_out ? vb_out.finish : nil
          val_builder = nil
          views_buf = nil
          data_buf = nil
          rewrap_binary_if_needed(Arrow::Utf8ViewArray.new(vb, data_bufs, out_len, out_val), dtype)
        rescue ex
          val_builder.try(&.release)
          data_buf.try(&.release)
          views_buf.try(&.release)
          raise ex
        ensure
          pair_buf.try(&.release)
          coff_buf.try(&.release)
          ulen_buf.try(&.release)
          validity.try(&.release)
          ulens.try(&.release)
          coffs.try(&.release)
        end
      ensure
        Arrow.keep_alive(pb, db)
      end

      private def try_constant_i32(
        node : ArrayNode,
        dtype : DType,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
      ) : Int32?
        return nil unless registry.resolve(node.encoding_idx) == ENC_CONSTANT
        return nil if node.buffers.empty?
        sc = VortexScalar.from_proto(all_buffers[node.buffers[0].to_i32])
        return nil if sc.null?
        pt = dtype.storage_dtype.ptype
        return nil unless pt
        case pt
        when .u8?, .u16?, .u32?, .u64?
          v = sc.as_u64
          v <= Int32::MAX.to_u64 ? v.to_i32 : nil
        when .i8?, .i16?, .i32?, .i64?
          v = sc.as_i64
          (v >= Int32::MIN.to_i64 && v <= Int32::MAX.to_i64) ? v.to_i32 : nil
        else
          nil
        end
      end

      private def borrow_i32_values(
        arr : Arrow::ColumnArray,
        count : Int32,
        pool : Arrow::MemoryPool,
      ) : {Pointer(Int32), Arrow::AlignedBuffer?}
        case arr
        when Arrow::Int32Array
          {arr.values_ptr, nil}
        when Arrow::UInt32Array
          {arr.values_ptr.as(Pointer(Int32)), nil}
        else
          buf = Arrow::AlignedBuffer.allocate(count.to_i64 * 4_i64, pool: pool, zero: false)
          begin
            p = buf.as_ptr(Int32)
            fill_i32_values(arr, p, count)
            {p, buf}
          rescue ex
            buf.release
            raise ex
          end
        end
      ensure
        Arrow.keep_alive(buf)
      end

      private def fill_i32_values(arr : Arrow::ColumnArray, dst : Pointer(Int32), count : Int32) : Nil
        case arr
        when Arrow::UInt8Array
          p = arr.values_ptr
          count.times { |i| dst[i] = p[i].to_i32 }
        when Arrow::UInt16Array
          p = arr.values_ptr
          count.times { |i| dst[i] = p[i].to_i32 }
        when Arrow::UInt32Array
          p = arr.values_ptr
          count.times { |i| dst[i] = p[i].to_i32 }
        when Arrow::Int32Array
          Arrow::AlignedLibC.memcpy(dst.as(Void*), arr.values_ptr.as(Void*), count.to_u64 * 4) if count > 0
        when Arrow::Int64Array
          p = arr.values_ptr
          count.times { |i| dst[i] = p[i].to_i32 }
        when Arrow::UInt64Array
          p = arr.values_ptr
          count.times { |i| dst[i] = p[i].to_i32 }
        else
          count.times { |i| dst[i] = read_int_at(arr, i).to_i32 }
        end
      ensure
        Arrow.keep_alive(arr)
      end

      # Fused L1-cache-resident ALP + FoR + BitPacked slice decoder:
      # unpacks each 1024-element FastLanes chunk into a stack StaticArray, applies FoR
      # and ALP float scaling straight into the single destination Float64/Float32 buffer
      # (zero intermediate integer AlignedBuffer allocation!).
      private def try_decode_alp_fused(
        child : ArrayNode,
        exp_e : Int32,
        exp_f : Int32,
        pt : PType,
        full_len : Int32,
        start_row : Int32,
        out_len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray?
        child_id = registry.resolve(child.encoding_idx)
        ref_i64 = 0_i64
        bp_node : ArrayNode? = nil
        if child_id == ENC_FL_FOR && !child.children.empty?
          if registry.resolve(child.children[0].encoding_idx) == ENC_FL_BITPACKED
            ref_i64 = VortexScalar.from_proto(child.metadata).as_i64
            bp_node = child.children[0]
          end
        elsif child_id == ENC_FL_BITPACKED
          bp_node = child
        end
        return nil unless bp = bp_node

        bit_width = 0
        offset = 0
        patches : PatchesMeta? = nil
        r = Proto::Reader.new(bp.metadata)
        r.each_field do |f, w|
          case f
          when 1 then bit_width = r.read_varint.to_i32
          when 2 then offset = r.read_varint.to_i32
          when 3 then patches = PatchesMeta.from_proto(r.read_bytes)
          else        r.skip(w)
          end
        end
        return nil if patches && patches.len > 0_u64
        eff_off = offset + start_row

        packed = bp.buffers.empty? ? Bytes.empty : all_buffers[bp.buffers[0].to_i32]
        val_child = patches ? bp.children[patches.chunk_offsets_ptype ? 3 : 2]? : bp.children[0]?
        full_val = decode_validity_child(val_child, full_len, registry, all_buffers, pool)
        validity = if v = full_val
                     if start_row == 0 && out_len == full_len
                       v
                     else
                       sv = v.slice(start_row, out_len)
                       v.release
                       sv
                     end
                   else
                     nil
                   end

        begin
          raise Error.new("Vortex ALP exponents (#{exp_e}, #{exp_f}) out of range") unless Alp.valid_exponents?(exp_e, exp_f, pt)
          if out_len > 0
            last = eff_off + out_len - 1
            pt.f32? ? FastLanes.check_packed(packed, last, bit_width, UInt32) : FastLanes.check_packed(packed, last, bit_width, UInt64)
          end
          if pt.f32?
            buf = Arrow::AlignedBuffer.allocate(out_len.to_i64 * 4_i64, pool: pool, zero: false)
            dst = buf.as_ptr(Float32)
            f10 = Alp::F10_F32[exp_f]
            if10 = Alp::IF10_F32[exp_e]
            ref_u32 = ref_i64.to_i32.to_u32!
            if out_len > 0
              if bit_width == 0
                fv = exp_f == 0 ? (ref_i64.to_i32.to_f32 * if10) : ((ref_i64.to_i32.to_f32 * f10) * if10)
                out_len.times { |i| dst[i] = fv }
              else
                chunk_bytes = 128 * bit_width
                first_chunk = eff_off >> 10
                first_in_chunk = eff_off & 1023
                last_chunk = (eff_off + out_len - 1) >> 10
                chunk_tmp = uninitialized StaticArray(UInt32, 1024)
                tmp_slice = Slice.new(chunk_tmp.to_unsafe, FastLanes::CHUNK)
                i32_tmp = chunk_tmp.to_unsafe.as(Pointer(Int32))
                written = 0
                c = first_chunk
                while c <= last_chunk
                  FastLanes.unpack_chunk_for(packed, c * chunk_bytes, bit_width, ref_u32, UInt32, tmp_slice)
                  c_start = c == first_chunk ? first_in_chunk : 0
                  take = Math.min(FastLanes::CHUNK - c_start, out_len - written)
                  d_out = dst + written
                  s_in = i32_tmp + c_start
                  if exp_f == 0
                    if take == FastLanes::CHUNK
                      1024.times { |k| d_out[k] = s_in[k].to_f32 * if10 }
                    else
                      take.times { |k| d_out[k] = s_in[k].to_f32 * if10 }
                    end
                  else
                    if take == FastLanes::CHUNK
                      1024.times { |k| d_out[k] = (s_in[k].to_f32 * f10) * if10 }
                    else
                      take.times { |k| d_out[k] = (s_in[k].to_f32 * f10) * if10 }
                    end
                  end
                  written += take
                  break if written >= out_len
                  c += 1
                end
              end
            end
            Arrow::Float32Array.new(buf, out_len, validity, Arrow::DataType.float32)
          else
            buf = Arrow::AlignedBuffer.allocate(out_len.to_i64 * 8_i64, pool: pool, zero: false)
            dst = buf.as_ptr(Float64)
            f10 = Alp::F10_F64[exp_f]
            if10 = Alp::IF10_F64[exp_e]
            ref_u64 = ref_i64.to_u64!
            if out_len > 0
              if bit_width == 0
                fv = exp_f == 0 ? (ref_i64.to_f64 * if10) : ((ref_i64.to_f64 * f10) * if10)
                out_len.times { |i| dst[i] = fv }
              else
                chunk_bytes = 128 * bit_width
                first_chunk = eff_off >> 10
                first_in_chunk = eff_off & 1023
                last_chunk = (eff_off + out_len - 1) >> 10
                chunk_tmp64 = uninitialized StaticArray(UInt64, 1024)
                tmp_slice64 = Slice.new(chunk_tmp64.to_unsafe, FastLanes::CHUNK)
                i64_tmp = chunk_tmp64.to_unsafe.as(Pointer(Int64))
                written = 0
                c = first_chunk
                while c <= last_chunk
                  FastLanes.unpack_chunk_for(packed, c * chunk_bytes, bit_width, ref_u64, UInt64, tmp_slice64)
                  c_start = c == first_chunk ? first_in_chunk : 0
                  take = Math.min(FastLanes::CHUNK - c_start, out_len - written)
                  d_out = dst + written
                  s_in = i64_tmp + c_start
                  if exp_f == 0
                    if take == FastLanes::CHUNK
                      1024.times { |k| d_out[k] = s_in[k].to_f64 * if10 }
                    else
                      take.times { |k| d_out[k] = s_in[k].to_f64 * if10 }
                    end
                  else
                    if take == FastLanes::CHUNK
                      1024.times { |k| d_out[k] = (s_in[k].to_f64 * f10) * if10 }
                    else
                      take.times { |k| d_out[k] = (s_in[k].to_f64 * f10) * if10 }
                    end
                  end
                  written += take
                  break if written >= out_len
                  c += 1
                end
              end
            end
            Arrow::Float64Array.new(buf, out_len, validity, Arrow::DataType.float64)
          end
        rescue ex
          validity.try(&.release)
          raise ex
        end
      end

      private def decode_alp_slice(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        full_len : Int32,
        start_row : Int32,
        out_len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray?
        exp_e = 0
        exp_f = 0
        patches : PatchesMeta? = nil
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then exp_e = r.read_varint.to_i32
          when 2 then exp_f = r.read_varint.to_i32
          when 3 then patches = PatchesMeta.from_proto(r.read_bytes)
          else        r.skip(w)
          end
        end
        return nil if patches && patches.len > 0_u64

        pt = dtype.storage_dtype.ptype.not_nil!
        if fused = try_decode_alp_fused(children[0], exp_e, exp_f, pt, full_len, start_row, out_len, registry, all_buffers, pool)
          return fused
        end

        enc_pt = pt.f32? ? PType::I32 : PType::I64
        enc = try_decode_node_slice(children[0], DType.primitive(enc_pt, dtype.nullable?), full_len, start_row, out_len, registry, all_buffers, pool)
        return nil unless enc
        scale_alp_ints(enc, pt, exp_e, exp_f, out_len, pool)
      end

      private def decode_alp_rows(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        full_len : Int32,
        row_indices : Array(UInt32),
        sel : Arrow::SelectionVector?,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray?
        exp_e = 0
        exp_f = 0
        patches : PatchesMeta? = nil
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then exp_e = r.read_varint.to_i32
          when 2 then exp_f = r.read_varint.to_i32
          when 3 then patches = PatchesMeta.from_proto(r.read_bytes)
          else        r.skip(w)
          end
        end
        return nil if patches && patches.len > 0_u64

        pt = dtype.storage_dtype.ptype.not_nil!
        enc_pt = pt.f32? ? PType::I32 : PType::I64
        enc = try_decode_node_rows(children[0], DType.primitive(enc_pt, dtype.nullable?), full_len, row_indices, sel, registry, all_buffers, pool)
        return nil unless enc
        scale_alp_ints(enc, pt, exp_e, exp_f, row_indices.size, pool)
      end

      private def scale_alp_ints(
        enc : Arrow::ColumnArray,
        pt : PType,
        exp_e : Int32,
        exp_f : Int32,
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        begin
          raise Error.new("Vortex ALP exponents (#{exp_e}, #{exp_f}) out of range") unless Alp.valid_exponents?(exp_e, exp_f, pt)
          if pt.f32?
            e32 = enc.as(Arrow::Int32Array).values_ptr
            buf = Arrow::AlignedBuffer.allocate(len.to_i64 * 4_i64, pool: pool, zero: false)
            dst = buf.as_ptr(Float32)
            f10 = Alp::F10_F32[exp_f]
            if10 = Alp::IF10_F32[exp_e]
            if exp_f == 0
              len.times { |i| dst[i] = e32[i].to_f32 * if10 }
            else
              len.times { |i| dst[i] = (e32[i].to_f32 * f10) * if10 }
            end
            Arrow::Float32Array.new(buf, len, enc.validity.try(&.retain), Arrow::DataType.float32)
          else
            e64 = enc.as(Arrow::Int64Array).values_ptr
            buf = Arrow::AlignedBuffer.allocate(len.to_i64 * 8_i64, pool: pool, zero: false)
            dst = buf.as_ptr(Float64)
            f10 = Alp::F10_F64[exp_f]
            if10 = Alp::IF10_F64[exp_e]
            if exp_f == 0
              len.times { |i| dst[i] = e64[i].to_f64 * if10 }
            else
              len.times { |i| dst[i] = (e64[i].to_f64 * f10) * if10 }
            end
            Arrow::Float64Array.new(buf, len, enc.validity.try(&.retain), Arrow::DataType.float64)
          end
        ensure
          enc.release
        end
      end

      private def decode_alp(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        exp_e = 0
        exp_f = 0
        patches : PatchesMeta? = nil
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then exp_e = r.read_varint.to_i32
          when 2 then exp_f = r.read_varint.to_i32
          when 3 then patches = PatchesMeta.from_proto(r.read_bytes)
          else        r.skip(w)
          end
        end

        pt = dtype.storage_dtype.ptype.not_nil!
        arr = if fused = try_decode_alp_fused(children[0], exp_e, exp_f, pt, len, 0, len, registry, all_buffers, pool)
                fused
              else
                enc_pt = pt.f32? ? PType::I32 : PType::I64
                enc = decode_node(children[0], DType.primitive(enc_pt, dtype.nullable?), len, registry, all_buffers, pool)
                scale_alp_ints(enc, pt, exp_e, exp_f, len, pool)
              end

        if p = patches
          arr = decode_and_apply_patches(arr, children, 1, p, dtype, len, registry, all_buffers, pool, preserve_validity: true)
        end
        arr
      end

      private def decode_alprd(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
        row_indices : Array(UInt32)? = nil,
        sel : Arrow::SelectionVector? = nil,
      ) : Arrow::ColumnArray
        right_bw = 0
        dict_len = 0
        dict = [] of UInt16
        left_pt = PType::U8
        patches : PatchesMeta? = nil

        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then right_bw = r.read_varint.to_i32
          when 2 then dict_len = r.read_varint.to_i32
          when 3
            if w == 2
              sub = Proto::Reader.new(r.read_bytes)
              until sub.eof?
                dict << sub.read_varint.to_u16!
              end
            else
              dict << r.read_varint.to_u16!
            end
          when 4 then left_pt = PType.from_value(r.read_varint.to_u8)
          when 5 then patches = PatchesMeta.from_proto(r.read_bytes)
          else        r.skip(w)
          end
        end

        pt = dtype.storage_dtype.ptype.not_nil!
        right_pt = pt.f32? ? PType::U32 : PType::U64
        raise UnsupportedError.new("Unsupported vortex.alprd PType #{pt}") unless pt.f32? || pt.f64?
        raise Error.new("vortex.alprd right bit width #{right_bw} out of range") unless 0 <= right_bw < pt.byte_width * 8
        with_children do |owned|
          owned << (left_col = decode_child_rows(children[0], DType.primitive(left_pt, dtype.nullable?), len, registry, all_buffers, pool, row_indices, sel))
          owned << (right_col = decode_child_rows(children[1], DType.primitive(right_pt, false), len, registry, all_buffers, pool, row_indices, sel))
          out_len = row_indices.try(&.size) || len
          left_bits = Array(UInt16).new(out_len) do |i|
            code = read_u64_at(left_col, i)
            next dict[code] if code < dict.size
            # Null slots hold arbitrary codes; anything else is corrupt.
            left_col.null?(i) ? 0_u16 : raise Error.new("vortex.alprd code #{code} out of bounds for #{dict.size} entries")
          end

          if p = patches
            if p.len > 0_u64
              owned << (p_idxs = decode_node(children[2], DType.primitive(p.indices_ptype, false), p.len.to_i32, registry, all_buffers, pool))
              owned << (p_vals = decode_node(children[3], DType.primitive(left_pt, false), p.len.to_i32, registry, all_buffers, pool))
              if row_indices
                row_indices.each_with_index do |row, i|
                  k = (0...p.len.to_i32).bsearch { |j| read_u64_at(p_idxs, j) - p.offset >= row }
                  left_bits[i] = read_u64_at(p_vals, k).to_u16! if k && read_u64_at(p_idxs, k) - p.offset == row
                end
              else
                p.len.to_i32.times do |k|
                  left_bits[read_u64_at(p_idxs, k) - p.offset] = read_u64_at(p_vals, k).to_u16!
                end
              end
            end
          end

          if pt.f32?
            rptr = right_col.as(Arrow::UInt32Array).values_ptr
            buf = Arrow::AlignedBuffer.allocate(out_len.to_i64 * 4, pool: pool, zero: false)
            dst = buf.as_ptr(UInt32)
            out_len.times { |i| dst[i] = (left_bits[i].to_u32 << right_bw) | rptr[i] }
            Arrow::Float32Array.new(buf, out_len, left_col.validity.try(&.retain), Arrow::DataType.float32)
          else
            rptr = right_col.as(Arrow::UInt64Array).values_ptr
            buf = Arrow::AlignedBuffer.allocate(out_len.to_i64 * 8, pool: pool, zero: false)
            dst = buf.as_ptr(UInt64)
            out_len.times { |i| dst[i] = (left_bits[i].to_u64 << right_bw) | rptr[i] }
            Arrow::Float64Array.new(buf, out_len, left_col.validity.try(&.retain), Arrow::DataType.float64)
          end
        end
      end

      private def decode_pco(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        header = Bytes.empty
        chunk_page_counts = [] of UInt32
        page_n_values = [] of UInt32
        total_valid = 0

        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1
            header = r.read_bytes
          when 2
            cbytes = r.read_bytes
            cr = Proto::Reader.new(cbytes)
            pcount = 0_u32
            cr.each_field do |cf, cw|
              if cf == 1
                pbytes = cr.read_bytes
                pr = Proto::Reader.new(pbytes)
                nv = 0_u32
                pr.each_field do |pf, pw|
                  if pf == 1
                    nv = pr.read_varint.to_u32
                  else
                    pr.skip(pw)
                  end
                end
                page_n_values << nv
                total_valid += nv.to_i32
                pcount += 1_u32
              else
                cr.skip(cw)
              end
            end
            chunk_page_counts << pcount
          else
            r.skip(w)
          end
        end

        n_chunks = chunk_page_counts.size
        if node_bufs.size != n_chunks + page_n_values.size
          raise Error.new("vortex.pco has #{node_bufs.size} buffers for #{n_chunks} chunks and #{page_n_values.size} pages")
        end
        chunk_metas = node_bufs[0, n_chunks]
        pages = node_bufs[n_chunks..]
        pt = dtype.storage_dtype.ptype.not_nil!
        validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)
        begin
          expected = validity.try(&.valid_count) || len
          raise Error.new("vortex.pco pages hold #{total_valid} values, expected #{expected}") if total_valid != expected
          if validity.nil?
            buf = fill_buffer(UInt8, len, pool, width: pt.byte_width) do |dst|
              PcoCodec.decompress_into(pt, header, chunk_metas, chunk_page_counts, pages, page_n_values, total_valid, dst)
            end
            return primitive_from_buffer(pt, dtype.to_data_type, buf, len, nil)
          end
          values = fill_buffer(UInt8, total_valid, pool, width: pt.byte_width) do |dst|
            PcoCodec.decompress_into(pt, header, chunk_metas, chunk_page_counts, pages, page_n_values, total_valid, dst)
          end
        rescue ex
          validity.try(&.release)
          raise ex
        end
        begin
          scatter_valid_prim(pt, dtype.to_data_type, values.to_slice, len, validity, pool)
        ensure
          values.release
        end
      end

      # -----------------------------------------------------------------------
      # Shared Helpers
      # -----------------------------------------------------------------------
      private def rewrap_binary_if_needed(arr : Arrow::Utf8ViewArray, dtype : DType) : Arrow::ColumnArray
        return arr unless dtype.storage_dtype.tag.binary?
        bin = Arrow::BinaryViewArray.new(arr.views.retain, arr.data_buffers.map(&.retain), arr.length, arr.validity.try(&.retain))
        arr.release
        bin
      end

      # Spreads `values`, one of `width` bytes per valid row, over the rows of a `ptype` array.
      # Takes ownership of `validity`.
      private def scatter_valid_prim(ptype : PType, dt : Arrow::DataType, values : Bytes, len : Int32, validity : Arrow::ValidityBitmap?, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        return build_primitive_from_raw(ptype, dt, values, len, validity, pool) if validity.nil?
        begin
          width = ptype.byte_width
          require_bytes(values, validity.valid_count.to_i64 * width, "compressed values")
          buffer = fill_buffer(UInt8, len, pool, zero: true, width: width) do |dst|
            next if values.empty?
            src = values.to_unsafe
            case width
            when 1 then validity.scatter_dense_from(dst, src, len, 0_u8)
            when 2 then validity.scatter_dense_from(dst.as(Pointer(UInt16)), src.as(Pointer(UInt16)), len, 0_u16)
            when 4 then validity.scatter_dense_from(dst.as(Pointer(UInt32)), src.as(Pointer(UInt32)), len, 0_u32)
            else        validity.scatter_dense_from(dst.as(Pointer(UInt64)), src.as(Pointer(UInt64)), len, 0_u64)
            end
          end
        rescue ex
          validity.release
          raise ex
        end
        primitive_from_buffer(ptype, dt, buffer, len, validity)
      end

      private def resolve_patches(
        p_idxs : Arrow::ColumnArray,
        offset : UInt64,
        len : Int32,
        chunk_offsets : Arrow::ColumnArray?,
        offset_within_chunk : UInt64?,
      ) : Array({Int32, Int32})
        n_patches = p_idxs.length
        # Resolve effective `{patch_k, target_idx}` pairs honoring `chunk_offsets` and `offset_within_chunk`.
        # In Vortex 0.76:
        # - Without chunk_offsets: target_idx = p_idxs[k] - offset
        # - With chunk_offsets: chunk_offsets[c] indexes into patch_indices/values per 1024-elem chunk,
        #   with `base_co = chunk_offsets[0] + offset_within_chunk.unwrap_or(0)` giving each chunk's
        #   slice in `p_idxs`/`p_vals`. Indices in `p_idxs` are either global (>= offset) or chunk-local
        #   (0..1023 within chunk `c`, shifted by `c * 1024 - offset_within_chunk`).
        resolved_pairs = Array({Int32, Int32}).new(n_patches)
        if (co = chunk_offsets) && co.length > 0
          num_co = co.length
          co0 = read_u64_at(co, 0)
          owc = offset_within_chunk || 0_u64
          co_base = co0 + owc

          num_co.times do |c|
            raw_start = read_u64_at(co, c)
            p_start = c == 0 ? 0 : (raw_start >= co_base ? (raw_start - co_base).to_i32 : 0)
            p_end = if c + 1 < num_co
                      raw_next = read_u64_at(co, c + 1)
                      raw_next >= co_base ? (raw_next - co_base).to_i32 : 0
                    else
                      n_patches
                    end
            p_start = Math.min(Math.max(p_start, 0), n_patches)
            p_end = Math.min(Math.max(p_end, p_start), n_patches)

            (p_start...p_end).each do |k|
              raw_idx = read_u64_at(p_idxs, k)
              tidx = if offset == 0_u64 && owc > 0_u64 && raw_idx < FastLanes::CHUNK.to_u64
                       # Chunk-local index mode with non-zero offset_within_chunk
                       global_in_chunks = c.to_i64 * FastLanes::CHUNK.to_i64 + raw_idx.to_i64
                       (global_in_chunks - owc.to_i64).to_i32
                     elsif c > 0 && raw_idx < FastLanes::CHUNK.to_u64 && raw_idx < (c.to_u64 * FastLanes::CHUNK.to_u64) && offset == 0_u64
                       # Chunk-local index mode across multiple chunks
                       global_in_chunks = c.to_i64 * FastLanes::CHUNK.to_i64 + raw_idx.to_i64
                       (global_in_chunks - owc.to_i64).to_i32
                     else
                       (raw_idx - offset).to_i32
                     end
              raise Error.new("Vortex patch index #{tidx} out of bounds for #{len} rows") unless 0 <= tidx < len
              resolved_pairs << {k, tidx}
            end
          end
        else
          n_patches.times do |k|
            raw_idx = read_u64_at(p_idxs, k)
            tidx = (raw_idx - offset).to_i32
            raise Error.new("Vortex patch index #{tidx} out of bounds for #{len} rows") unless tidx < len
            resolved_pairs << {k, tidx}
          end
        end

        resolved_pairs
      end

      # Overwrites `base` (owned) with `p_vals` at the resolved `{patch, row}` pairs.
      private def apply_patches(
        base : Arrow::ColumnArray,
        p_vals : Arrow::ColumnArray,
        resolved_pairs : Array({Int32, Int32}),
        len : Int32,
        pool : Arrow::MemoryPool,
        preserve_validity : Bool = false,
      ) : Arrow::ColumnArray
        return base if resolved_pairs.empty?
        with_children do |owned|
          owned << base
          case base
          when Arrow::Utf8ViewArray
            patch_views(base, p_vals.as(Arrow::Utf8ViewArray), resolved_pairs, len, pool)
          when Arrow::BinaryViewArray
            patch_views(base, p_vals.as(Arrow::BinaryViewArray), resolved_pairs, len, pool)
          when Arrow::BooleanArray
            patches = p_vals.as(Arrow::BooleanArray)
            values = patch_bits(base.values, resolved_pairs, len, pool) { |k| patches.raw_value(k) }
            begin
              validity = patched_validity(base, p_vals, resolved_pairs, len, pool)
            rescue ex
              values.release
              raise ex
            end
            Arrow::BooleanArray.new(values, validity, len)
          when Arrow::ListArray, Arrow::StructArray, Arrow::MapArray, Arrow::FixedSizeListArray, Arrow::FixedSizeBinaryArray, Arrow::UnionArray
            # Row i comes from `base` unless a patch redirects it to the appended values.
            rows = Array(UInt32).new(len, &.to_u32)
            resolved_pairs.each { |(k, tidx)| rows[tidx] = (len + k).to_u32 }
            sel = Arrow::SelectionVector.from_indices(rows, pool: pool)
            begin
              owned << (both = Arrow::Kernels.concat_arrays([base, p_vals] of Arrow::ColumnArray, pool))
              Arrow::Kernels.take(both, sel, pool)
            ensure
              sel.release
            end
          else
            # Primitives (or decimals) are patched in place.
            dst = raw_prim_ptr(base)
            src = raw_prim_ptr(p_vals)
            case prim_byte_width(base)
            when  1 then patch_values(dst, src, p_vals, resolved_pairs)
            when  2 then patch_values(dst.as(Pointer(UInt16)), src.as(Pointer(UInt16)), p_vals, resolved_pairs)
            when  4 then patch_values(dst.as(Pointer(UInt32)), src.as(Pointer(UInt32)), p_vals, resolved_pairs)
            when  8 then patch_values(dst.as(Pointer(UInt64)), src.as(Pointer(UInt64)), p_vals, resolved_pairs)
            when 16 then patch_values(dst.as(Pointer(UInt128)), src.as(Pointer(UInt128)), p_vals, resolved_pairs)
            else         patch_values(dst.as(Pointer(Arrow::Int256)), src.as(Pointer(Arrow::Int256)), p_vals, resolved_pairs)
            end
            validity = patched_validity(base, p_vals, resolved_pairs, len, pool) unless preserve_validity
            attach_validity(base.retain, validity, pool)
          end
        end
      end

      private def patch_values(dst : Pointer(X), src : Pointer(X), p_vals : Arrow::ColumnArray, pairs : Array({Int32, Int32})) : Nil forall X
        if p_vals.null_count == 0
          pairs.each { |(k, tidx)| dst[tidx] = src[k] }
        else
          pairs.each { |(k, tidx)| dst[tidx] = src[k] unless p_vals.null?(k) }
        end
      end

      # Redirects the views of patched rows to the patches' string data, copying none of it.
      private def patch_views(base : A, patches : A, pairs : Array({Int32, Int32}), len : Int32, pool : Arrow::MemoryPool) : A forall A
        views = fill_buffer(Arrow::StringView, len, pool) do |dst|
          base.views_ptr.copy_to(dst, len)
          shift = base.data_buffers.size
          pairs.each do |(k, tidx)|
            next if patches.null?(k)
            view = patches.views_ptr[k]
            view.word_a += shift unless view.inline?
            dst[tidx] = view
          end
        end
        begin
          validity = patched_validity(base, patches, pairs, len, pool)
        rescue ex
          views.release
          raise ex
        end
        A.new(views, base.data_buffers.map(&.retain) + patches.data_buffers.map(&.retain), len, validity)
      ensure
        Arrow.keep_alive(base, patches)
      end

      # The validity of `base` with that of the patches put in place, or `nil` if neither has nulls.
      private def patched_validity(
        base : Arrow::ColumnArray,
        p_vals : Arrow::ColumnArray,
        pairs : Array({Int32, Int32}),
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::ValidityBitmap?
        return nil if base.null_count == 0 && p_vals.null_count == 0
        validity = patch_bits(base.validity, pairs, len, pool) { |k| !p_vals.null?(k) }
        return validity if base.null_count > 0 || !validity.all_valid?
        validity.release
        nil
      end

      # Copies the first `len` bits of `source`, or as many set ones, and replaces the patched
      # ones by what the block returns for the patch.
      private def patch_bits(
        source : Arrow::ValidityBitmap?,
        pairs : Array({Int32, Int32}),
        len : Int32,
        pool : Arrow::MemoryPool,
        & : Int32 -> Bool
      ) : Arrow::ValidityBitmap
        words = Arrow::ValidityBitmap.words_for_bits(len)
        buffer = fill_buffer(UInt64, words, pool) do |dst|
          if source
            ptr = source.buffer.data_ptr
            size = source.buffer.byte_length
            words.times { |w| dst[w] = Arrow::ValidityBitmap.read_word_at(ptr, size, source.bit_offset.to_i64 + w.to_i64 * 64) }
          else
            words.times { |w| dst[w] = UInt64::MAX }
          end
          pairs.each do |(k, tidx)|
            bit = 1_u64.unsafe_shl(tidx & 63)
            if yield k
              dst[tidx >> 6] |= bit
            else
              dst[tidx >> 6] &= ~bit
            end
          end
          # Bits past the end are zero.
          dst[words - 1] &= UInt64::MAX.unsafe_shr(-len & 63) if words > 0
        end
        Arrow::ValidityBitmap.new(buffer, 0, len)
      ensure
        Arrow.keep_alive(source)
      end

      # The rows valid in both `arr` and `val`. Takes ownership of `val`, and of `arr` if it raises.
      private def combine_validity(arr : Arrow::ColumnArray, val : Arrow::ValidityBitmap, pool : Arrow::MemoryPool) : Arrow::ValidityBitmap?
        Arrow::ValidityBitmap.combine(arr.validity, val, pool)
      rescue ex
        arr.release
        raise ex
      ensure
        val.release
      end

      # Takes ownership of `arr` and `val`, also if it raises.
      private def attach_validity(arr : Arrow::ColumnArray, val : Arrow::ValidityBitmap?, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        return arr if val.nil?
        case arr
        when Arrow::Int8Array       then r = Arrow::Int8Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::Int16Array      then r = Arrow::Int16Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::Int32Array      then r = Arrow::Int32Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::Int64Array      then r = Arrow::Int64Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::UInt8Array      then r = Arrow::UInt8Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::UInt16Array     then r = Arrow::UInt16Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::UInt32Array     then r = Arrow::UInt32Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::UInt64Array     then r = Arrow::UInt64Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::Float32Array    then r = Arrow::Float32Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::Float64Array    then r = Arrow::Float64Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::Float16Array    then r = Arrow::Float16Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::Int256Array     then r = Arrow::Int256Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::Decimal128Array then r = Arrow::Decimal128Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::BinaryViewArray
          comb = combine_validity(arr, val, pool)
          r = Arrow::BinaryViewArray.new(arr.views.retain, arr.data_buffers.map(&.retain), arr.length, comb)
          arr.release
          r
        when Arrow::BooleanArray         then r = Arrow::BooleanArray.new(arr.values.retain, val, arr.length); arr.release; r
        when Arrow::ListArray            then r = Arrow::ListArray.new(arr.offsets.retain, arr.values.retain, arr.length, val, arr.offset, arr.data_type); arr.release; r
        when Arrow::MapArray             then r = Arrow::MapArray.new(arr.offsets.retain, arr.entries.retain, arr.length, val, arr.offset, arr.data_type); arr.release; r
        when Arrow::FixedSizeBinaryArray then r = Arrow::FixedSizeBinaryArray.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::FixedSizeListArray   then r = Arrow::FixedSizeListArray.new(arr.values.retain, arr.list_size, arr.length, val, arr.data_type); arr.release; r
        when Arrow::UnionArray           then null_union_rows(arr, val, pool)
        when Arrow::StructArray          then r = Arrow::StructArray.new(arr.field_names.dup, arr.children.map(&.retain), arr.length, val, arr.data_type); arr.release; r
        when Arrow::Utf8ViewArray
          comb = combine_validity(arr, val, pool)
          r = Arrow::Utf8ViewArray.new(arr.views.retain, arr.data_buffers.map(&.retain), arr.length, comb)
          arr.release
          r
        when Arrow::DictionaryArray
          keys = arr.keys.retain
          values = arr.values.retain
          begin
            r = Arrow::DictionaryArray.new(keys, values, val, arr.data_type)
          rescue ex
            keys.release
            values.release
            val.release
            arr.release
            raise ex
          end
          arr.release
          r
        when Arrow::NullColumnArray
          val.release
          arr
        else
          val.release
          arr.release
          raise UnsupportedError.new("Cannot mark rows of a #{arr.class} as null")
        end
      end

      # Relabels `arr` (owned), which only differs from `dt` in names or nullability.
      private def relabel(arr : Arrow::ColumnArray, dt : Arrow::DataType) : Arrow::ColumnArray
        return arr if arr.data_type == dt
        begin
          arr.with_data_type(dt)
        ensure
          arr.release
        end
      end

      private def rewrap_data_type(arr : Arrow::ColumnArray, dt : Arrow::DataType) : Arrow::ColumnArray
        return arr if arr.data_type == dt
        case arr
        when Arrow::Int64Array
          r = Arrow::Int64Array.new(arr.values.retain, arr.length, arr.validity.try(&.retain), dt)
          arr.release
          r
        when Arrow::Int32Array
          r = Arrow::Int32Array.new(arr.values.retain, arr.length, arr.validity.try(&.retain), dt)
          arr.release
          r
        when Arrow::FixedSizeListArray
          bytes = arr.values
          return arr unless dt.fixed_size_binary? && bytes.is_a?(Arrow::UInt8Array)
          r = Arrow::FixedSizeBinaryArray.new(bytes.values.retain, arr.length, arr.validity.try(&.retain), dt)
          arr.release
          r
        else
          arr
        end
      end

      # Allocates an empty (0-length) `Arrow::ColumnArray` matching `dtype` from `pool`.
      def build_empty_array(dtype : DType, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        Arrow::ColumnArray.empty(dtype.to_data_type, pool)
      end

      private def prim_byte_width(col : Arrow::ColumnArray) : Int32
        case col
        when Arrow::Int8Array, Arrow::UInt8Array                        then 1
        when Arrow::Int16Array, Arrow::UInt16Array, Arrow::Float16Array then 2
        when Arrow::Int32Array, Arrow::UInt32Array, Arrow::Float32Array then 4
        when Arrow::Int64Array, Arrow::UInt64Array, Arrow::Float64Array then 8
        when Arrow::Decimal128Array                                     then 16
        when Arrow::Int256Array                                         then 32
        else                                                                 raise UnsupportedError.new("Cannot patch #{col.class}")
        end
      end

      private def raw_prim_ptr(col : Arrow::ColumnArray) : Pointer(UInt8)
        case col
        when Arrow::Int8Array       then col.values_ptr.as(Pointer(UInt8))
        when Arrow::Int16Array      then col.values_ptr.as(Pointer(UInt8))
        when Arrow::Int32Array      then col.values_ptr.as(Pointer(UInt8))
        when Arrow::Int64Array      then col.values_ptr.as(Pointer(UInt8))
        when Arrow::UInt8Array      then col.values_ptr.as(Pointer(UInt8))
        when Arrow::UInt16Array     then col.values_ptr.as(Pointer(UInt8))
        when Arrow::UInt32Array     then col.values_ptr.as(Pointer(UInt8))
        when Arrow::UInt64Array     then col.values_ptr.as(Pointer(UInt8))
        when Arrow::Float32Array    then col.values_ptr.as(Pointer(UInt8))
        when Arrow::Float64Array    then col.values_ptr.as(Pointer(UInt8))
        when Arrow::Decimal128Array then col.values_ptr.as(Pointer(UInt8))
        when Arrow::Float16Array    then col.values_ptr.as(Pointer(UInt8))
        when Arrow::Int256Array     then col.values_ptr.as(Pointer(UInt8))
        else                             raise UnsupportedError.new("Not a primitive array: #{col.class}")
        end
      end

      private def read_int_at(col : Arrow::ColumnArray, i : Int32) : Int64
        case col
        when Arrow::Int8Array   then col.values_ptr[i].to_i64
        when Arrow::Int16Array  then col.values_ptr[i].to_i64
        when Arrow::Int32Array  then col.values_ptr[i].to_i64
        when Arrow::Int64Array  then col.values_ptr[i]
        when Arrow::UInt8Array  then col.values_ptr[i].to_i64
        when Arrow::UInt16Array then col.values_ptr[i].to_i64
        when Arrow::UInt32Array then col.values_ptr[i].to_i64
        when Arrow::UInt64Array then col.values_ptr[i].to_i64!
        else                         raise UnsupportedError.new("Expected integer array, got #{col.class}")
        end
      end

      private def read_u64_at(col : Arrow::ColumnArray, i : Int32) : UInt64
        case col
        when Arrow::UInt8Array  then col.values_ptr[i].to_u64
        when Arrow::UInt16Array then col.values_ptr[i].to_u64
        when Arrow::UInt32Array then col.values_ptr[i].to_u64
        when Arrow::UInt64Array then col.values_ptr[i]
        when Arrow::Int8Array   then col.values_ptr[i].to_u64!
        when Arrow::Int16Array  then col.values_ptr[i].to_u64!
        when Arrow::Int32Array  then col.values_ptr[i].to_u64!
        when Arrow::Int64Array  then col.values_ptr[i].to_u64!
        else                         raise UnsupportedError.new("Expected integer array, got #{col.class}")
        end
      end

      # Returns row `i` as a scalar, or `nil` for arrays whose rows are not written as one.
      private def extract_scalar(col : Arrow::ColumnArray, i : Int32, dtype : DType) : VortexScalar?
        return VortexScalar.null if col.null?(i)
        if dtype.storage_dtype.tag.decimal? && col.is_a?(Arrow::Int32Array | Arrow::Int64Array)
          return VortexScalar.from_bytes(encode_i128_le(read_int_at(col, i).to_i128))
        end
        case col
        when Arrow::Int256Array          then VortexScalar.from_bytes(encode_i256_le(col.values_ptr[i]))
        when Arrow::Float16Array         then VortexScalar.new(VortexScalar::Kind::F16, u64_val: col.values_ptr[i].bits.to_u64)
        when Arrow::FixedSizeBinaryArray then dtype.uuid? ? nil : VortexScalar.from_bytes(copy_slice(col.raw_bytes(i)))
        when Arrow::BooleanArray         then VortexScalar.from_bool(col.raw_value(i))
        when Arrow::Utf8ViewArray        then dtype.storage_dtype.tag.binary? ? VortexScalar.from_bytes(copy_slice(col.raw_bytes(i))) : VortexScalar.from_string(String.new(col.raw_bytes(i)))
        when Arrow::BinaryViewArray      then VortexScalar.from_bytes(copy_slice(col.raw_bytes(i)))
        when Arrow::Decimal128Array      then VortexScalar.from_bytes(encode_i128_le(col.values_ptr[i]))
        when Arrow::Int8Array            then VortexScalar.from_i64(col.values_ptr[i].to_i64)
        when Arrow::Int16Array           then VortexScalar.from_i64(col.values_ptr[i].to_i64)
        when Arrow::Int32Array           then VortexScalar.from_i64(col.values_ptr[i].to_i64)
        when Arrow::Int64Array           then VortexScalar.from_i64(col.values_ptr[i])
        when Arrow::UInt8Array           then VortexScalar.from_u64(col.values_ptr[i].to_u64)
        when Arrow::UInt16Array          then VortexScalar.from_u64(col.values_ptr[i].to_u64)
        when Arrow::UInt32Array          then VortexScalar.from_u64(col.values_ptr[i].to_u64)
        when Arrow::UInt64Array          then VortexScalar.from_u64(col.values_ptr[i])
        when Arrow::Float32Array         then VortexScalar.from_f32(col.values_ptr[i])
        when Arrow::Float64Array         then VortexScalar.from_f64(col.values_ptr[i])
        else                                  nil
        end
      ensure
        Arrow.keep_alive(col)
      end

      private def add_buffer(buffers : Array(BufferEntry), data : Bytes, align_exp : UInt8) : UInt16
        idx = buffers.size.to_u16
        buffers << BufferEntry.new(data, align_exp)
        idx
      end

      private def add_owned_buffer(
        buffers : Array(BufferEntry),
        data : Bytes,
        align_exp : UInt8,
        owned : Arrow::AlignedBuffer,
      ) : UInt16
        idx = buffers.size.to_u16
        buffers << BufferEntry.new(data, align_exp, owned_buffer: owned)
        idx
      end

      # :nodoc:
      # The largest alignment (as a power of two) among the buffers that hold values of `dtype`.
      def buffer_alignment(dtype : DType) : UInt8
        own = dtype.tag.fixed_size_binary? ? fixed_binary_alignment(dtype.fixed_list_size) : 4_u8
        children = [dtype.ext_storage, dtype.element_dtype].compact.concat(dtype.field_dtypes)
        children.reduce(own) { |most, child| Math.max(most, buffer_alignment(child)) }
      end

      # Readers require values whose size is a power of two to be aligned to it, up to 256 bytes.
      private def fixed_binary_alignment(byte_width : Int32 | UInt32) : UInt8
        return 0_u8 unless byte_width > 0 && byte_width.popcount == 1
        Math.min(byte_width.trailing_zeros_count, 8).to_u8
      end

      private def align_exp_for(byte_width : Int32) : UInt8
        case byte_width
        when 1 then 0_u8
        when 2 then 1_u8
        when 4 then 2_u8
        when 8 then 3_u8
        else        4_u8
        end
      end

      @[AlwaysInline]
      private def unsigned_delta(v : T, min_v : T) : UInt64 forall T
        {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
          v.to_i64.to_u64! &- min_v.to_i64.to_u64!
        {% else %}
          v.to_u64 &- min_v.to_u64
        {% end %}
      end

      @[AlwaysInline]
      private def cast_unsigned(v : UInt64, ut : UT.class) : UT forall UT
        {% if UT == UInt8 %}
          v.to_u8!
        {% elsif UT == UInt16 %}
          v.to_u16!
        {% elsif UT == UInt32 %}
          v.to_u32!
        {% else %}
          v
        {% end %}
      end

      @[AlwaysInline]
      private def bit_width_u64(v : UInt64) : Int32
        return 0 if v == 0_u64
        64 - v.leading_zeros_count.to_i32
      end

      private def copy_slice(src : Bytes) : Bytes
        return Bytes.empty if src.empty?
        Bytes.new(src.size).tap { |dst| src.copy_to(dst) }
      end
    end
  end
end

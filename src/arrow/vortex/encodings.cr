require "arrow-array"
require "arrow-select"
require "arrow-ipc"
require "./dtype"
require "./proto"
require "./native"
require "./fastlanes"

module Arrow
  module Vortex
    # Official Vortex 0.76.0 array encoding Wire IDs (`Footer.array_specs`).
    ENC_CONSTANT        = "vortex.constant"
    ENC_PRIMITIVE       = "vortex.primitive"
    ENC_BOOL            = "vortex.bool"
    ENC_BYTEBOOL        = "vortex.bytebool"
    ENC_NULL            = "vortex.null"
    ENC_VARBINVIEW      = "vortex.varbinview"
    ENC_VARBIN          = "vortex.varbin"
    ENC_STRUCT          = "vortex.struct"
    ENC_LIST            = "vortex.list"
    ENC_LISTVIEW        = "vortex.listview"
    ENC_FIXED_SIZE_LIST = "vortex.fixed_size_list"
    ENC_EXT             = "vortex.ext"
    ENC_MASKED          = "vortex.masked"
    ENC_CHUNKED         = "vortex.chunked"
    ENC_RUNEND          = "vortex.runend"
    ENC_DICT            = "vortex.dict"
    ENC_SEQUENCE        = "vortex.sequence"
    ENC_SPARSE          = "vortex.sparse"
    ENC_DATETIMEPARTS   = "vortex.datetimeparts"
    ENC_ZIGZAG          = "vortex.zigzag"
    ENC_FL_BITPACKED    = "fastlanes.bitpacked"
    ENC_FL_FOR          = "fastlanes.for"
    ENC_FL_DELTA        = "fastlanes.delta"
    ENC_FL_RLE          = "fastlanes.rle"
    ENC_ZSTD            = "vortex.zstd"
    ENC_ZSTD_BUFFERS    = "vortex.zstd_buffers"
    ENC_FSST            = "vortex.fsst"
    ENC_ALP             = "vortex.alp"
    ENC_ALPRD           = "vortex.alprd"
    ENC_PCO             = "vortex.pco"
    ENC_DECIMAL         = "vortex.decimal"

    enum CompressionStrategy : UInt8
      # BtrBlocks-style adaptive cascading compressor (Constant -> RunEnd -> Dict -> FOR+BitPacked / Zstd -> Canonical).
      Auto = 0
      # Always emit canonical encodings (Primitive / Bool / VarBinView / List / Struct / Ext).
      Canonical = 1
      # Aggressive cascading compression (lower cardinality / run-length thresholds + Zstd).
      Compact = 2
    end

    # Registry interning encoding string IDs into compact `UInt16` indices for `Footer.array_specs`.
    class EncodingRegistry
      getter ids : Array(String)
      @index : Hash(String, UInt16)

      def initialize(initial : Array(String) = [] of String)
        @ids = initial.dup
        @index = Hash(String, UInt16).new
        @ids.each_with_index { |id, i| @index[id] = i.to_u16 }
      end

      def intern(id : String) : UInt16
        if idx = @index[id]?
          return idx
        end
        idx = @ids.size.to_u16
        @ids << id
        @index[id] = idx
        idx
      end

      def resolve(idx : UInt16) : String
        @ids[idx.to_i]? || raise Error.new("Unknown Vortex array encoding index: #{idx}")
      end
    end

    # Buffer descriptor entry matching `array.fbs::Buffer` (8-byte inline FlatBuffers struct).
    # Optionally owns an off-GC `AlignedBuffer` released after the segment is serialized.
    struct BufferEntry
      getter data : Bytes
      getter alignment_exponent : UInt8
      getter owned_buffer : Arrow::AlignedBuffer?

      def initialize(
        @data : Bytes,
        @alignment_exponent : UInt8 = 0_u8,
        @owned_buffer : Arrow::AlignedBuffer? = nil,
      )
      end

      def release : Nil
        @owned_buffer.try(&.release)
      end
    end

    # FlatBuffers-serializable Vortex 0.76 `ArrayNode` (`array.fbs::ArrayNode`).
    class ArrayNode
      getter encoding_idx : UInt16
      getter metadata : Bytes
      getter children : Array(ArrayNode)
      getter buffers : Array(UInt16)

      def initialize(
        @encoding_idx : UInt16,
        @metadata : Bytes = Bytes.empty,
        @children : Array(ArrayNode) = [] of ArrayNode,
        @buffers : Array(UInt16) = [] of UInt16,
      )
      end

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

      def self.read_fb(t : FB::Table) : ArrayNode
        enc_idx = t.get_u16(0)
        meta = t.get_byte_vector(1) || Bytes.empty
        children = t.get_table_vector(2).map { |ct| read_fb(ct) }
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
    end

    # Official Vortex 0.76 `SerializedArray` segment codec:
    # `[aligned buffers...][table Array FlatBuffer][u32 LE fb_length]`
    # Also supports reading external `array_encoding_tree` from `FlatLayoutMetadata`.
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
        root = ArrayNode.read_fb(root_tbl)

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
    module Codec
      extend self

      MAX_CASCADE_DEPTH = 3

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
          return decode_fsst(root.metadata, root.children, node_bufs, dtype, row_count, registry, buffers, pool, fsst_cache_key: fsst_cache_key, execution_context: execution_context)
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

        case enc_id
        when ENC_CONSTANT
          decode_constant(node_bufs, dtype, row_indices.size, pool)
        when ENC_NULL
          decode_null(dtype, row_indices.size, pool)
        when ENC_EXT
          inner = try_decode_node_rows(node.children[0], dtype.storage_dtype, row_count, row_indices, sel, registry, all_buffers, pool, preserve_dictionary: preserve_dictionary, fsst_cache_key: fsst_cache_key)
          inner ? rewrap_data_type(inner, dtype.to_data_type) : nil
        when ENC_SEQUENCE
          decode_sequence_rows(node.metadata, dtype, row_indices, pool)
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
        else
          nil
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

        case enc_id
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
      ) : ArrayNode
        len = col.length

        # Extension types wrap storage in `vortex.ext`
        if dtype.tag.extension?
          storage_dt = dtype.storage_dtype
          inner = encode_node(col, storage_dt, registry, buffers, strategy, depth, pool, execution_context, allow_owned_buffers: allow_owned_buffers)
          return ArrayNode.new(registry.intern(ENC_EXT), children: [inner])
        end

        # ConstantArray fast path
        if col.is_a?(Arrow::ConstantArray)
          return encode_constant_scalar(extract_scalar(col.value, 0, dtype), registry, buffers)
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
            vals_node = encode_node(col.values, dtype, registry, buffers, strategy, depth + 1, pool)
            mw = Proto::Writer.new
            mw.write_u32(1, col.values.length.to_u32)
            mw.write_u32(2, PType::U32.value.to_u32)
            mw.write_bool(3, !codes_val.nil?)
            return ArrayNode.new(registry.intern(ENC_DICT), mw.to_slice, children: [codes_node, vals_node])
          ensure
            codes_col.release
          end
        end

        # 1. Constant / All-null check
        if !strategy.canonical? && len > 0
          if node = try_encode_constant(col, dtype, registry, buffers)
            return node
          end
        end

        # 2. Dispatch by column class
        case col
        when Arrow::ListArray
          encode_list(col, dtype, registry, buffers, strategy, depth, pool)
        when Arrow::StructArray
          encode_struct(col, dtype, registry, buffers, strategy, depth, pool)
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
        when Arrow::Int8Array
          encode_int_cascade(col, Int8, UInt8, PType::I8, dtype, registry, buffers, strategy, depth, pool)
        when Arrow::Int16Array
          encode_int_cascade(col, Int16, UInt16, PType::I16, dtype, registry, buffers, strategy, depth, pool)
        when Arrow::Int32Array
          encode_int_cascade(col, Int32, UInt32, PType::I32, dtype, registry, buffers, strategy, depth, pool)
        when Arrow::Int64Array
          encode_int_cascade(col, Int64, UInt64, PType::I64, dtype, registry, buffers, strategy, depth, pool)
        when Arrow::UInt8Array
          encode_int_cascade(col, UInt8, UInt8, PType::U8, dtype, registry, buffers, strategy, depth, pool)
        when Arrow::UInt16Array
          encode_int_cascade(col, UInt16, UInt16, PType::U16, dtype, registry, buffers, strategy, depth, pool)
        when Arrow::UInt32Array
          encode_int_cascade(col, UInt32, UInt32, PType::U32, dtype, registry, buffers, strategy, depth, pool)
        when Arrow::UInt64Array
          encode_int_cascade(col, UInt64, UInt64, PType::U64, dtype, registry, buffers, strategy, depth, pool)
        when Arrow::Float32Array
          encode_float_cascade(col, Float32, PType::F32, dtype, registry, buffers, strategy, depth, pool)
        when Arrow::Float64Array
          encode_float_cascade(col, Float64, PType::F64, dtype, registry, buffers, strategy, depth, pool)
        else
          raise UnsupportedError.new("Vortex encoder does not support #{col.class}")
        end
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
          ncol = Arrow::UInt8Array.new(nbuf, len, codes_val)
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
          ncol = Arrow::UInt16Array.new(nbuf, len, codes_val)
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
          ncol = Arrow::UInt32Array.new(codes_buf.retain, len, codes_val)
          begin
            ndt = DType.primitive(PType::U32, nullable: has_nulls)
            node = encode_dict_codes_u32(ncol, unique_count, ndt, registry, buffers, strategy, pool)
            return {PType::U32, node}
          ensure
            ncol.release
          end
        end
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
        return nil if len < 2
        if col.null_count == len
          return encode_constant_scalar(VortexScalar.null, registry, buffers)
        end
        return nil if col.null_count > 0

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
      end

      private def all_same_prim?(col : Arrow::PrimitiveArray(T)) : Bool forall T
        ptr = col.values_ptr
        first = ptr[0]
        if first.is_a?(Float32) || first.is_a?(Float64)
          return false if first.nan?
        end
        (1...col.length).each { |i| return false unless bits_eq?(ptr[i], first) }
        true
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
        node = encode_fl_delta(col, t, ut, ptype, dtype, registry, buffers, strategy, depth, pool)
        encoded_bytes = 0
        (saved_bufs...buffers.size).each { |bi| encoded_bytes += buffers[bi].data.size }
        raw_bytes = len * sizeof(T)
        if encoded_bytes >= raw_bytes
          buffers.truncate(0, saved_bufs)
          return nil
        end
        node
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

        padded_val = if cv = col.validity
                       words = Arrow::ValidityBitmap.words_for_bits(padded_len)
                       vbuf = Arrow::AlignedBuffer.allocate(words * 8, pool: pool, zero: true)
                       vptr = vbuf.data_ptr
                       padded_len.times do |i|
                         if i >= len || cv.valid?(i)
                           vptr[i >> 3] |= (1_u8 << (i & 7))
                         end
                       end
                       Arrow::ValidityBitmap.new(vbuf, 0, padded_len)
                     else
                       nil
                     end

        vals_col = Arrow::PrimitiveArray(T).from_values(vals_arr, pool: pool, data_type: col.data_type)
        idx_buf = Arrow::AlignedBuffer.allocate(padded_len * sizeof(UInt16), pool: pool, zero: false)
        indices_arr.to_unsafe.copy_to(idx_buf.as_ptr(UInt16), padded_len)
        idx_col = Arrow::UInt16Array.new(idx_buf, padded_len, padded_val, Arrow::DataType.uint16)
        off_col = Arrow::UInt32Array.from_values(offsets_arr, pool: pool)
        begin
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
        ensure
          vals_col.release
          idx_col.release
          off_col.release
        end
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
        encoded_bytes = 0_i64
        (saved_bufs...buffers.size).each { |bi| encoded_bytes += buffers[bi].data.size.to_i64 }

        threshold = strategy.compact? ? (raw_vbv_bytes * 90 // 100) : (raw_vbv_bytes * 80 // 100)
        if encoded_bytes >= threshold
          (saved_bufs...buffers.size).each { |bi| buffers[bi].release }
          buffers.truncate(0, saved_bufs)
          return nil
        end
        node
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

        ends_col = Arrow::UInt32Array.from_values(ends_arr, pool: pool)
        vals_col = Arrow::BooleanArray.from_values(vals_arr, pool: pool)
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
      end

      private struct DictUtf8Slot
        property hash : UInt64
        property code_plus_1 : UInt32
        property slen : Int32

        def initialize(@hash : UInt64 = 0_u64, @code_plus_1 : UInt32 = 0_u32, @slen : Int32 = 0)
        end
      end

      private struct DictPrimSlot
        property key : UInt64
        property code_plus_1 : UInt32
        property _pad : UInt32

        def initialize(@key : UInt64 = 0_u64, @code_plus_1 : UInt32 = 0_u32, @_pad : UInt32 = 0_u32)
        end
      end

      private FIB_HASH_MULT = 11400714819323198485_u64
      private WY_S0         =   0xa0761d6478bd642f_u64
      private WY_S1         =   0xe7037ed1a0b428db_u64
      private WY_S2         =   0x8ebc6af09c88c6e3_u64

      @[AlwaysInline]
      private def wymix(a : UInt64, b : UInt64) : UInt64
        r = a.to_u128 &* b.to_u128
        (r & 0xFFFF_FFFF_FFFF_FFFF_u128).to_u64 ^ (r >> 64).to_u64
      end

      @[AlwaysInline]
      private def fast_hash_bytes(ptr : Pointer(UInt8), n : Int32) : UInt64
        h = if n == 0
              wymix(WY_S0, WY_S1)
            elsif n <= 3
              a = (ptr[0].to_u64 << 16) | (ptr[n >> 1].to_u64 << 8) | ptr[n - 1].to_u64
              wymix(a ^ WY_S0, WY_S1 ^ n.to_u64)
            elsif n <= 8
              a = ptr.as(UInt32*).value.to_u64
              b = (ptr + n - 4).as(UInt32*).value.to_u64
              wymix(a ^ WY_S0, b ^ WY_S1 ^ n.to_u64)
            elsif n <= 16
              a = ptr.as(UInt64*).value
              b = (ptr + n - 8).as(UInt64*).value
              wymix(a ^ WY_S0, b ^ WY_S1 ^ n.to_u64)
            else
              seed = WY_S0 ^ n.to_u64
              i = 0
              while i + 16 < n
                a = (ptr + i).as(UInt64*).value
                b = (ptr + i + 8).as(UInt64*).value
                seed = wymix(a ^ WY_S1, b ^ seed)
                i += 16
              end
              a = (ptr + n - 16).as(UInt64*).value
              b = (ptr + n - 8).as(UInt64*).value
              wymix(a ^ WY_S2, b ^ seed)
            end
        h = wymix(h ^ n.to_u64, WY_S2)
        h == 0_u64 ? 1_u64 : h
      end

      @[AlwaysInline]
      private def bytes_equal_fast?(a : Pointer(UInt8), b : Pointer(UInt8), len : Int32) : Bool
        if len == 0
          true
        elsif len <= 3
          a[0] == b[0] && a[len >> 1] == b[len >> 1] && a[len - 1] == b[len - 1]
        elsif len <= 8
          a.as(UInt32*).value == b.as(UInt32*).value &&
            (a + len - 4).as(UInt32*).value == (b + len - 4).as(UInt32*).value
        elsif len <= 16
          a.as(UInt64*).value == b.as(UInt64*).value &&
            (a + len - 8).as(UInt64*).value == (b + len - 8).as(UInt64*).value
        else
          i = 0
          while i + 8 <= len
            return false unless (a + i).as(UInt64*).value == (b + i).as(UInt64*).value
            i += 8
          end
          (a + len - 8).as(UInt64*).value == (b + len - 8).as(UInt64*).value
        end
      end

      @[AlwaysInline]
      private def hash_bytes_probe(s : Bytes) : UInt64
        fast_hash_bytes(s.to_unsafe, s.size)
      end

      @[AlwaysInline]
      private def prim_key_bits(v : T) : UInt64 forall T
        {% if T == Int8 %}
          v.to_u8!.to_u64
        {% elsif T == Int16 %}
          v.to_u16!.to_u64
        {% elsif T == Int32 %}
          v.to_u32!.to_u64
        {% elsif T == Int64 %}
          v.to_u64!
        {% elsif T == UInt8 %}
          v.to_u64
        {% elsif T == UInt16 %}
          v.to_u64
        {% elsif T == UInt32 %}
          v.to_u64
        {% elsif T == UInt64 %}
          v
        {% elsif T == Float32 %}
          v.unsafe_as(UInt32).to_u64
        {% elsif T == Float64 %}
          v.unsafe_as(UInt64)
        {% else %}
          {% raise "Unsupported primitive dict key type: #{T}" %}
        {% end %}
      end

      @[AlwaysInline]
      private def next_pow2_log2(min_cap : Int32) : Int32
        log2 = 4 # minimum 16 slots
        while (1 << log2) < min_cap
          log2 += 1
        end
        log2
      end

      @[AlwaysInline]
      private def high_cardinality_utf8_probe?(col : Arrow::Utf8ViewArray, max_pct : Int32) : Bool
        len = col.length
        return false if len < 128
        # Stack-only 1024-slot open-addressed hash set over a 512-row sample:
        # bails out in microseconds with ZERO heap allocations on unique columns (trace_id, span_id, body).
        probe_slots = StaticArray(UInt64, 1024).new(0_u64)
        pptr = probe_slots.to_unsafe
        sample_n = Math.min(len, 512)
        step = Math.max(1, len // sample_n)
        non_null = 0
        distinct = 0
        idx = 0
        while idx < len && non_null < sample_n
          unless col.null?(idx)
            non_null += 1
            h = hash_bytes_probe(col.raw_bytes(idx))
            slot = (h & 1023_u64).to_i32
            loop do
              cur = pptr[slot]
              if cur == 0_u64
                pptr[slot] = h
                distinct += 1
                break
              elsif cur == h
                break
              end
              slot = (slot + 1) & 1023
            end
          end
          idx += step
        end
        non_null >= 64 && distinct * 100 > non_null * max_pct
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
        max_pct = strategy.compact? ? 75 : 50
        max_unique = strategy.compact? ? (len * 3 // 4) : (len // 2)
        return nil if max_unique < 2
        return nil if high_cardinality_utf8_probe?(col, max_pct)

        # Off-GC open-addressed flat hash table backed by `pool` AlignedBuffers:
        # zero GC `Hash` allocations, zero `Bytes` bucket wrappers, reusing
        # `col`'s immutable `StringView` & outline pointers directly.
        init_log2 = next_pow2_log2(Math.min(max_unique * 2, 256))
        cap = 1 << init_log2
        mask = cap - 1
        grow_at = (cap * 7) // 10
        uviews_cap = Math.max(16, Math.min(max_unique, 256))

        has_nulls = col.null_count > 0
        codes_buf : Arrow::AlignedBuffer? = Arrow::AlignedBuffer.allocate(len.to_i64 * 4_i64, pool: pool, zero: has_nulls)
        slots_buf : Arrow::AlignedBuffer? = nil
        uviews_buf : Arrow::AlignedBuffer? = nil
        codes_col : Arrow::UInt32Array? = nil
        vals_col : Arrow::Utf8ViewArray? = nil

        begin
          slots_buf = Arrow::AlignedBuffer.allocate(cap.to_i64 * sizeof(DictUtf8Slot), pool: pool, zero: true)
          uviews_buf = Arrow::AlignedBuffer.allocate(uviews_cap.to_i64 * sizeof(Arrow::StringView), pool: pool, zero: false)

          codes_ptr = codes_buf.not_nil!.as_ptr(UInt32)
          slots_ptr = slots_buf.not_nil!.as_ptr(DictUtf8Slot)
          uviews_ptr = uviews_buf.not_nil!.as_ptr(Arrow::StringView)

          views_ptr = col.views_ptr
          data_bufs = col.data_buffers
          data_bufs_ptr = data_bufs.to_unsafe
          validity = has_nulls ? col.validity : nil

          unique_count = 0
          aborted = false

          i = 0
          while i < len
            if validity && !validity.valid?(i)
              i += 1
              next
            end

            v_ptr = views_ptr + i
            slen = v_ptr.value.length
            h = if slen <= Arrow::StringView::INLINE_MAX_LEN
                  # Inline 16-byte StringView: hash both UInt64 words directly in 2 ops!
                  w0 = v_ptr.as(Pointer(UInt64))[0]
                  w1 = v_ptr.as(Pointer(UInt64))[1]
                  hh = (w0 ^ (w1 &* 0x9e3779b97f4a7c15_u64)) &* 0xbf58476d1ce4e5b9_u64
                  hh ^ (hh >> 31)
                else
                  sptr_o = data_bufs_ptr[v_ptr.value.buffer_index].data_ptr + v_ptr.value.buffer_offset
                  fast_hash_bytes(sptr_o, slen)
                end

            slot = (h & mask.to_u64).to_i32
            loop do
              entry = slots_ptr[slot]
              cp1 = entry.code_plus_1
              if cp1 == 0_u32
                if unique_count >= max_unique
                  aborted = true
                  break
                end

                if unique_count >= grow_at
                  new_cap = cap << 1
                  new_mask = new_cap - 1
                  new_slots_buf = Arrow::AlignedBuffer.allocate(new_cap.to_i64 * sizeof(DictUtf8Slot), pool: pool, zero: true)
                  new_slots_ptr = new_slots_buf.as_ptr(DictUtf8Slot)
                  old_i = 0
                  while old_i < cap
                    oe = slots_ptr[old_i]
                    if oe.code_plus_1 != 0_u32
                      ns = (oe.hash & new_mask.to_u64).to_i32
                      while new_slots_ptr[ns].code_plus_1 != 0_u32
                        ns = (ns + 1) & new_mask
                      end
                      new_slots_ptr[ns] = oe
                    end
                    old_i += 1
                  end
                  slots_buf.not_nil!.release
                  slots_buf = new_slots_buf
                  slots_ptr = new_slots_ptr
                  cap = new_cap
                  mask = new_mask
                  grow_at = (cap * 7) // 10

                  slot = (h & mask.to_u64).to_i32
                  while slots_ptr[slot].code_plus_1 != 0_u32
                    slot = (slot + 1) & mask
                  end
                end

                if unique_count >= uviews_cap
                  new_ucap = Math.min(max_unique, uviews_cap << 1)
                  new_uviews_buf = Arrow::AlignedBuffer.allocate(new_ucap.to_i64 * sizeof(Arrow::StringView), pool: pool, zero: false)
                  Arrow::AlignedLibC.memcpy(new_uviews_buf.data_ptr.as(Void*), uviews_ptr.as(Void*), (unique_count.to_i64 * sizeof(Arrow::StringView)).to_u64)
                  uviews_buf.not_nil!.release
                  uviews_buf = new_uviews_buf
                  uviews_ptr = new_uviews_buf.as_ptr(Arrow::StringView)
                  uviews_cap = new_ucap
                end

                code = unique_count.to_u32
                slots_ptr[slot] = DictUtf8Slot.new(h, code + 1_u32, slen)
                uviews_ptr[unique_count] = v_ptr.value
                unique_count += 1
                codes_ptr[i] = code
                break
              elsif entry.hash == h && entry.slen == slen
                code = cp1 - 1_u32
                ev_ptr = uviews_ptr + code
                matched = if slen == 0
                            true
                          elsif slen <= Arrow::StringView::INLINE_MAX_LEN
                            v_ptr.as(Pointer(UInt64))[0] == ev_ptr.as(Pointer(UInt64))[0] &&
                              v_ptr.as(Pointer(UInt64))[1] == ev_ptr.as(Pointer(UInt64))[1]
                          else
                            ev_ptr.value.prefix == v_ptr.value.prefix &&
                              begin
                                sptr_o = data_bufs_ptr[v_ptr.value.buffer_index].data_ptr + v_ptr.value.buffer_offset
                                eptr = data_bufs_ptr[ev_ptr.value.buffer_index].data_ptr + ev_ptr.value.buffer_offset
                                bytes_equal_fast?(sptr_o, eptr, slen)
                              end
                          end
                if matched
                  codes_ptr[i] = code
                  break
                end
              end
              slot = (slot + 1) & mask
            end

            break if aborted
            i += 1
          end

          slots_buf.try(&.release)
          slots_buf = nil

          if aborted || unique_count == 0
            return nil
          end

          vb = Arrow::Utf8ViewArrayBuilder.new(unique_count, pool: pool)
          begin
            c = 0
            while c < unique_count
              uv_ptr = uviews_ptr + c
              ulen = uv_ptr.value.length
              uptr = if ulen <= Arrow::StringView::INLINE_MAX_LEN
                       uv_ptr.as(Pointer(UInt8)) + 4
                     else
                       data_bufs_ptr[uv_ptr.value.buffer_index].data_ptr + uv_ptr.value.buffer_offset
                     end
              vb.append_bytes(Bytes.new(uptr, ulen))
              c += 1
            end
            vals_col = vb.finish
          rescue ex
            vb.release if vals_col.nil?
            raise ex
          end

          uviews_buf.try(&.release)
          uviews_buf = nil

          codes_val = has_nulls ? col.validity.try(&.retain) : nil
          codes_pt, codes_node = encode_dict_codes_narrow(
            codes_buf.not_nil!,
            len,
            unique_count,
            codes_val,
            registry,
            buffers,
            strategy,
            pool,
          )
          vals_node = encode_node(vals_col.not_nil!, dtype.with_nullability(false), registry, buffers, strategy, depth + 1, pool)
          mw = Proto::Writer.new
          mw.write_u32(1, unique_count.to_u32)
          mw.write_u32(2, codes_pt.value.to_u32)
          mw.write_bool(3, has_nulls)
          mw.write_bool(4, true)
          ArrayNode.new(registry.intern(ENC_DICT), mw.to_slice, children: [codes_node, vals_node])
        ensure
          slots_buf.try(&.release)
          uviews_buf.try(&.release)
          codes_buf.try(&.release)
          codes_col.try(&.release)
          vals_col.try(&.release)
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
        max_pct = strategy.compact? ? 50 : 25
        max_unique = strategy.compact? ? (len // 2) : (len // 4)
        return nil if max_unique < 2

        ptr = col.values_ptr
        if len >= 128
          probe_slots = StaticArray(UInt64, 1024).new(0_u64)
          pptr = probe_slots.to_unsafe
          sample_n = Math.min(len, 512)
          step = Math.max(1, len // sample_n)
          sampled = 0
          distinct = 0
          idx = 0
          while idx < len && sampled < sample_n
            v = ptr[idx]
            {% if T == Float32 || T == Float64 %}
              return nil if v.nan?
            {% end %}
            sampled += 1
            k = prim_key_bits(v)
            h = k &* FIB_HASH_MULT
            slot = (h >> 54).to_i32
            h = 1_u64 if h == 0_u64
            loop do
              cur = pptr[slot]
              if cur == 0_u64
                pptr[slot] = h
                distinct += 1
                break
              elsif cur == h
                break
              end
              slot = (slot + 1) & 1023
            end
            idx += step
          end
          return nil if sampled >= 64 && distinct * 100 > sampled * max_pct
        end

        # Off-GC open-addressed flat hash table keyed by UInt64 bit pattern with
        # Fibonacci multiply-shift hashing (`(k &* FIB_HASH_MULT) >> shift`).
        log2_cap = next_pow2_log2(Math.min(max_unique * 2, 256))
        cap = 1 << log2_cap
        mask = cap - 1
        shift = 64 - log2_cap
        grow_at = (cap * 7) // 10
        vals_cap = Math.max(16, Math.min(max_unique, 256))

        codes_buf : Arrow::AlignedBuffer? = Arrow::AlignedBuffer.allocate(len.to_i64 * 4_i64, pool: pool, zero: false)
        slots_buf : Arrow::AlignedBuffer? = nil
        vals_buf : Arrow::AlignedBuffer? = nil
        codes_col : Arrow::UInt32Array? = nil
        vals_col : Arrow::PrimitiveArray(T)? = nil

        begin
          slots_buf = Arrow::AlignedBuffer.allocate(cap.to_i64 * sizeof(DictPrimSlot), pool: pool, zero: true)
          vals_buf = Arrow::AlignedBuffer.allocate(vals_cap.to_i64 * sizeof(T), pool: pool, zero: false)

          codes_ptr = codes_buf.not_nil!.as_ptr(UInt32)
          slots_ptr = slots_buf.not_nil!.as_ptr(DictPrimSlot)
          vals_ptr = vals_buf.not_nil!.as_ptr(T)

          unique_count = 0
          aborted = false

          i = 0
          while i < len
            v = ptr[i]
            {% if T == Float32 || T == Float64 %}
              if v.nan?
                aborted = true
                break
              end
            {% end %}

            k = prim_key_bits(v)
            slot = ((k &* FIB_HASH_MULT) >> shift).to_i32
            loop do
              entry = slots_ptr[slot]
              cp1 = entry.code_plus_1
              if cp1 == 0_u32
                if unique_count >= max_unique
                  aborted = true
                  break
                end

                if unique_count >= grow_at
                  new_log2 = log2_cap + 1
                  new_cap = 1 << new_log2
                  new_mask = new_cap - 1
                  new_shift = 64 - new_log2
                  new_slots_buf = Arrow::AlignedBuffer.allocate(new_cap.to_i64 * sizeof(DictPrimSlot), pool: pool, zero: true)
                  new_slots_ptr = new_slots_buf.as_ptr(DictPrimSlot)
                  old_i = 0
                  while old_i < cap
                    oe = slots_ptr[old_i]
                    if oe.code_plus_1 != 0_u32
                      ns = ((oe.key &* FIB_HASH_MULT) >> new_shift).to_i32
                      while new_slots_ptr[ns].code_plus_1 != 0_u32
                        ns = (ns + 1) & new_mask
                      end
                      new_slots_ptr[ns] = oe
                    end
                    old_i += 1
                  end
                  slots_buf.not_nil!.release
                  slots_buf = new_slots_buf
                  slots_ptr = new_slots_ptr
                  log2_cap = new_log2
                  cap = new_cap
                  mask = new_mask
                  shift = new_shift
                  grow_at = (cap * 7) // 10

                  slot = ((k &* FIB_HASH_MULT) >> shift).to_i32
                  while slots_ptr[slot].code_plus_1 != 0_u32
                    slot = (slot + 1) & mask
                  end
                end

                if unique_count >= vals_cap
                  new_vcap = Math.min(max_unique, vals_cap << 1)
                  new_vals_buf = Arrow::AlignedBuffer.allocate(new_vcap.to_i64 * sizeof(T), pool: pool, zero: false)
                  Arrow::AlignedLibC.memcpy(new_vals_buf.data_ptr.as(Void*), vals_ptr.as(Void*), (unique_count.to_i64 * sizeof(T)).to_u64)
                  vals_buf.not_nil!.release
                  vals_buf = new_vals_buf
                  vals_ptr = new_vals_buf.as_ptr(T)
                  vals_cap = new_vcap
                end

                code = unique_count.to_u32
                slots_ptr[slot] = DictPrimSlot.new(k, code + 1_u32)
                vals_ptr[unique_count] = v
                unique_count += 1
                codes_ptr[i] = code
                break
              elsif entry.key == k
                codes_ptr[i] = cp1 - 1_u32
                break
              end
              slot = (slot + 1) & mask
            end

            break if aborted
            i += 1
          end

          slots_buf.try(&.release)
          slots_buf = nil

          if aborted || unique_count == 0
            return nil
          end

          owned_vals = vals_buf.not_nil!
          vals_buf = nil
          vals_col = Arrow::PrimitiveArray(T).new(owned_vals, unique_count, nil, col.data_type)

          codes_pt, codes_node = encode_dict_codes_narrow(
            codes_buf.not_nil!,
            len,
            unique_count,
            nil,
            registry,
            buffers,
            strategy,
            pool,
          )
          vals_node = encode_node(vals_col, dtype.with_nullability(false), registry, buffers, strategy, depth + 1, pool)
          mw = Proto::Writer.new
          mw.write_u32(1, unique_count.to_u32)
          mw.write_u32(2, codes_pt.value.to_u32)
          mw.write_bool(3, false)
          mw.write_bool(4, true)
          ArrayNode.new(registry.intern(ENC_DICT), mw.to_slice, children: [codes_node, vals_node])
        ensure
          slots_buf.try(&.release)
          vals_buf.try(&.release)
          codes_buf.try(&.release)
          codes_col.try(&.release)
          vals_col.try(&.release)
        end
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
        col : Arrow::Utf8ViewArray,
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
      end

      private def encode_list(
        col : Arrow::ListArray,
        dtype : DType,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy,
        depth : Int32,
        pool : Arrow::MemoryPool,
      ) : ArrayNode
        len = col.length
        base_off = col.offsets_ptr[0]
        norm_offs = Array(Int32).new(len + 1) { |i| col.offsets_ptr[i] - base_off }
        end_off = norm_offs.last
        sliced_vals = col.values.slice(base_off, end_off)
        offs_col = Arrow::Int32Array.from_values(norm_offs, pool: pool)
        begin
          elem_dt = dtype.element_dtype || DType.primitive(PType::I64, true)
          elems_node = encode_node(sliced_vals, elem_dt, registry, buffers, strategy, depth + 1, pool)
          offs_node = encode_node(offs_col, DType.primitive(PType::I32, false), registry, buffers, strategy, depth + 1, pool)
          children = [elems_node, offs_node]
          if vc = encode_validity_child(col, registry, buffers)
            children << vc
          end
          mw = Proto::Writer.new
          mw.write_u64(1, end_off.to_u64)
          mw.write_u32(2, PType::I32.value.to_u32)
          ArrayNode.new(registry.intern(ENC_LIST), mw.to_slice, children: children)
        ensure
          offs_col.release
          sliced_vals.release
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
      ) : ArrayNode
        # Vortex 0.76 `vortex.struct`: validity child is FIRST when present!
        children = [] of ArrayNode
        if vc = encode_validity_child(col, registry, buffers)
          children << vc
        end
        col.children.each_with_index do |c, i|
          children << encode_node(c, dtype.field_dtypes[i], registry, buffers, strategy, depth + 1, pool)
        end
        ArrayNode.new(registry.intern(ENC_STRUCT), children: children)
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
        enc_id = registry.resolve(node.encoding_idx)
        decode_by_id(enc_id, node.metadata, node.children, node.buffers.map { |bi| buffers[bi.to_i32] }, dtype, len, registry, buffers, pool)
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
        else
          raise UnsupportedError.new("Unsupported Vortex 0.76 array encoding: #{enc_id}")
        end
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
          # Check if all true -> nil (no validity bitmap needed)
          all_valid = true
          len.times do |i|
            unless bool_arr.raw_value(i)
              all_valid = false
              break
            end
          end
          return nil if all_valid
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
        validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)
        raw = node_bufs[0]? || Bytes.empty
        stor = dtype.storage_dtype
        if stor.tag.decimal?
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
          return build_decimal_f64_from_raw(val_type, stor.decimal_scale, raw, len, validity, pool)
        end
        ptype = stor.ptype || raise Error.new("Primitive encoding requires Primitive DType, got #{dtype.tag}")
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
        full_val = decode_validity_child(children[0]?, full_len, registry, all_buffers, pool)
        validity = if v = full_val
                     sv = v.slice(start_row, slice_len)
                     v.release
                     sv
                   else
                     nil
                   end
        bw = ptype.byte_width
        byte_start = start_row * bw
        sub_raw = byte_start < raw.size ? raw[byte_start, Math.min(slice_len * bw, raw.size - byte_start)] : Bytes.empty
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
        return nil unless ptype && !ptype.f16?
        raw = node_bufs[0]? || Bytes.empty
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
        buf = Arrow::AlignedBuffer.allocate(out_len.to_i64 * sizeof(T), pool: pool, zero: false)
        dst = buf.as_ptr(T)
        src = raw.to_unsafe.as(Pointer(T))
        idx_ptr = row_indices.to_unsafe
        out_len.times { |i| dst[i] = src[idx_ptr[i].to_i32] }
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

      # Decodes `vortex.decimal` (`DecimalArray` / `DecimalMetadata`) into `Float64Array`
      # scaled by `10^-decimal_scale`. Supports all Vortex `DecimalType` widths (I8..I256).
      private def decode_decimal(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::Float64Array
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
        stor = dtype.storage_dtype
        build_decimal_f64_from_raw(values_type, stor.decimal_scale, raw, len, validity, pool)
      end

      private def build_decimal_f64_from_raw(
        values_type : UInt8,
        scale : Int8,
        raw : Bytes,
        len : Int32,
        validity : Arrow::ValidityBitmap?,
        pool : Arrow::MemoryPool,
      ) : Arrow::Float64Array
        scale_div = 10.0_f64 ** scale.to_i32
        buf = Arrow::AlignedBuffer.allocate(len * 8, pool: pool, zero: true)
        begin
          dst = buf.as_ptr(Float64)
          len.times do |i|
            next if validity && validity.null?(i)
            unscaled = case values_type
                       when 0_u8 # I8
                         i < raw.size ? raw[i].to_i8!.to_f64 : 0.0_f64
                       when 1_u8 # I16
                         (i * 2 + 2 <= raw.size) ? IO::ByteFormat::LittleEndian.decode(Int16, raw[i * 2, 2]).to_f64 : 0.0_f64
                       when 2_u8 # I32
                         (i * 4 + 4 <= raw.size) ? IO::ByteFormat::LittleEndian.decode(Int32, raw[i * 4, 4]).to_f64 : 0.0_f64
                       when 3_u8 # I64
                         (i * 8 + 8 <= raw.size) ? IO::ByteFormat::LittleEndian.decode(Int64, raw[i * 8, 8]).to_f64 : 0.0_f64
                       when 4_u8 # I128 (two's complement little-endian)
                         (i * 16 + 16 <= raw.size) ? decode_signed_le_f64(raw[i * 16, 16]) : 0.0_f64
                       when 5_u8 # I256 (two's complement little-endian)
                         (i * 32 + 32 <= raw.size) ? decode_signed_le_f64(raw[i * 32, 32]) : 0.0_f64
                       else
                         raise UnsupportedError.new("Unsupported Vortex DecimalType: #{values_type}")
                       end
            dst[i] = unscaled / scale_div
          end
          Arrow::Float64Array.new(buf, len, validity, Arrow::DataType.float64)
        rescue ex
          buf.release
          validity.try(&.release)
          raise ex
        end
      end

      private def decode_signed_le_f64(slice : Bytes) : Float64
        return 0.0_f64 if slice.empty?
        neg = (slice.last & 0x80_u8) != 0_u8
        if !neg
          acc = 0.0_f64
          base = 1.0_f64
          slice.each do |b|
            acc += b.to_f64 * base
            base *= 256.0_f64
          end
          acc
        else
          # Two's complement negation: -(~x + 1)
          acc = 0.0_f64
          base = 1.0_f64
          carry = 1_u32
          slice.each do |b|
            inv = (~b).to_u32 + carry
            acc += (inv & 0xFF_u32).to_f64 * base
            carry = inv >> 8
            base *= 256.0_f64
          end
          -acc
        end
      end

      private def build_primitive_from_raw(
        ptype : PType,
        dt : Arrow::DataType,
        raw : Bytes,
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
          when .f16?
            buf = Arrow::AlignedBuffer.allocate(len * 4, pool: pool, zero: false)
            dst = buf.as_ptr(Float32)
            len.times do |i|
              bits = IO::ByteFormat::LittleEndian.decode(UInt16, raw[i * 2, 2])
              dst[i] = f16_to_f32(bits)
            end
            Arrow::Float32Array.new(buf, len, validity, Arrow::DataType.float32)
          else
            raise UnsupportedError.new("Unsupported Vortex PType: #{ptype}")
          end
        rescue ex
          validity.try(&.release)
          raise ex
        end
      end

      private def copy_prim_buf(
        t : T.class,
        dt : Arrow::DataType,
        raw : Bytes,
        len : Int32,
        validity : Arrow::ValidityBitmap?,
        pool : Arrow::MemoryPool,
      ) : Arrow::PrimitiveArray(T) forall T
        byte_len = len * sizeof(T)
        buf = Arrow::AlignedBuffer.allocate(byte_len, pool: pool, zero: true)
        take = Math.min(byte_len, raw.size)
        raw[0, take].copy_to(buf.to_slice[0, take]) if take > 0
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

        if sc.null?
          vb = Arrow::ValidityBitmapBuilder.new(len, pool: pool)
          len.times { vb.append(false) }
          validity = vb.finish
          return build_all_null_array(stor, dt, len, validity, pool)
        end

        case stor.tag
        when .null?
          vb = Arrow::ValidityBitmapBuilder.new(len, pool: pool)
          len.times { vb.append(false) }
          build_all_null_array(stor, dt, len, vb.finish, pool)
        when .bool?
          Arrow::BooleanArray.from_values(Array(Bool).new(len, sc.bool_val), pool: pool)
        when .utf8?, .binary?
          raw = sc.kind.bytes? ? sc.bytes_val : sc.str_val.to_slice
          builder = Arrow::Utf8ViewArrayBuilder.new(len, pool: pool)
          begin
            len.times { builder.append_bytes(raw) }
            builder.finish
          rescue ex
            builder.release
            raise ex
          end
        when .primitive?
          pt = stor.ptype.not_nil!
          case pt
          when .u8?  then fill_prim_const(UInt8, dt, len, sc.u64_val.to_u8!, pool)
          when .u16? then fill_prim_const(UInt16, dt, len, sc.u64_val.to_u16!, pool)
          when .u32? then fill_prim_const(UInt32, dt, len, sc.u64_val.to_u32!, pool)
          when .u64? then fill_prim_const(UInt64, dt, len, sc.u64_val, pool)
          when .i8?  then fill_prim_const(Int8, dt, len, sc.i64_val.to_i8!, pool)
          when .i16? then fill_prim_const(Int16, dt, len, sc.i64_val.to_i16!, pool)
          when .i32? then fill_prim_const(Int32, dt, len, sc.i64_val.to_i32!, pool)
          when .i64? then fill_prim_const(Int64, dt, len, sc.i64_val, pool)
          when .f32? then fill_prim_const(Float32, dt, len, sc.f32_val, pool)
          when .f64? then fill_prim_const(Float64, dt, len, sc.f64_val, pool)
          when .f16? then fill_prim_const(Float32, Arrow::DataType.float32, len, f16_to_f32(sc.u64_val.to_u16!), pool)
          else            raise UnsupportedError.new("Unsupported constant PType #{pt}")
          end
        when .decimal?
          scale_div = 10.0_f64 ** stor.decimal_scale.to_i32
          unscaled = case sc.kind
                     when .bytes?   then decode_signed_le_f64(sc.bytes_val)
                     when .int64?   then sc.i64_val.to_f64
                     when .u_int64? then sc.u64_val.to_f64
                     when .float64? then sc.f64_val * scale_div
                     else                0.0_f64
                     end
          fill_prim_const(Float64, Arrow::DataType.float64, len, unscaled / scale_div, pool)
        when .list?, .fixed_size_list?
          elem_dt = stor.element_dtype || DType.primitive(PType::I64, true)
          el_count = sc.list_val.size
          lb = Arrow::ListArrayBuilder.new(len, pool: pool)
          sub_arrays = [] of Arrow::ColumnArray
          begin
            len.times { lb.append_list(el_count) }
            if el_count == 0
              vals = build_empty_array(elem_dt, pool)
              lb.finish(vals, dt)
            else
              # Build one slice of `el_count` items repeated `len` times
              parts = [] of Arrow::ColumnArray
              begin
                sc.list_val.each do |el_sc|
                  parts << decode_constant_from_scalar(el_sc, elem_dt, 1, pool)
                end
                one_row = Arrow::Kernels.concat_arrays(parts, pool)
                parts.each(&.release)
                parts.clear
                repeated = Array(Arrow::ColumnArray).new(len) { one_row }
                vals = Arrow::Kernels.concat_arrays(repeated, pool)
                one_row.release
                lb.finish(vals, dt)
              rescue ex
                parts.each(&.release)
                raise ex
              end
            end
          rescue ex
            lb.release
            raise ex
          end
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
        buf = Arrow::AlignedBuffer.allocate(len * sizeof(T), pool: pool, zero: false)
        ptr = buf.as_ptr(T)
        len.times { |i| ptr[i] = val }
        Arrow::PrimitiveArray(T).new(buf, len, nil, dt)
      end

      private def build_all_null_array(stor : DType, dt : Arrow::DataType, len : Int32, validity : Arrow::ValidityBitmap?, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        case stor.tag
        when .bool?
          words = Arrow::ValidityBitmap.words_for_bits(len)
          vbuf = Arrow::AlignedBuffer.allocate(words * 8, pool: pool, zero: true)
          Arrow::BooleanArray.new(Arrow::ValidityBitmap.new(vbuf, 0, len), validity, len)
        when .utf8?, .binary?, .null?
          builder = Arrow::Utf8ViewArrayBuilder.new(len, pool: pool)
          begin
            len.times { builder.append_null }
            validity.try(&.release)
            builder.finish
          rescue ex
            validity.try(&.release)
            builder.release
            raise ex
          end
        when .primitive?
          build_primitive_from_raw(stor.ptype.not_nil!, dt, Bytes.empty, len, validity, pool)
        when .decimal?
          build_primitive_from_raw(PType::F64, Arrow::DataType.float64, Bytes.empty, len, validity, pool)
        when .list?, .fixed_size_list?
          elem_dt = stor.element_dtype || DType.primitive(PType::I64, true)
          obuf = Arrow::AlignedBuffer.allocate((len + 1) * 4, pool: pool, zero: true)
          vals = build_empty_array(elem_dt, pool)
          Arrow::ListArray.new(obuf, vals, len, validity, 0, dt)
        when .struct?
          decoded = [] of Arrow::ColumnArray
          begin
            stor.field_dtypes.each do |fdt|
              decoded << decode_constant_from_scalar(VortexScalar.null, fdt, len, pool)
            end
            Arrow::StructArray.new(stor.field_names.dup, decoded, len, validity, dt)
          rescue ex
            decoded.each(&.release)
            validity.try(&.release)
            raise ex
          end
        else
          validity.try(&.release)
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
        words = Arrow::ValidityBitmap.words_for_bits(len)
        vbuf = Arrow::AlignedBuffer.allocate(words * 8, pool: pool, zero: true)
        if bit_offset == 0
          take = Math.min((len + 7) // 8, raw.size)
          raw[0, take].copy_to(vbuf.to_slice[0, take]) if take > 0
        else
          dst = vbuf.data_ptr
          len.times do |i|
            src_bit = i + bit_offset
            if ((raw[src_bit >> 3] >> (src_bit & 7)) & 1_u8) != 0_u8
              dst[i >> 3] |= (1_u8 << (i & 7))
            end
          end
        end
        Arrow::BooleanArray.new(Arrow::ValidityBitmap.new(vbuf, 0, len), validity, len)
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
        validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)
        raw = node_bufs[0]? || Bytes.empty
        words = Arrow::ValidityBitmap.words_for_bits(len)
        vbuf = Arrow::AlignedBuffer.allocate(words * 8, pool: pool, zero: true)
        dst = vbuf.data_ptr
        len.times do |i|
          if i < raw.size && raw[i] != 0_u8
            dst[i >> 3] |= (1_u8 << (i & 7))
          end
        end
        Arrow::BooleanArray.new(Arrow::ValidityBitmap.new(vbuf, 0, len), validity, len)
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
      ) : Arrow::Utf8ViewArray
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

        builder = Arrow::Utf8ViewArrayBuilder.new(out_len, pool: pool)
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
          builder.finish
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
      ) : Arrow::Utf8ViewArray
        validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)
        views = node_bufs.last? || Bytes.empty
        data_bufs = node_bufs.size > 1 ? node_bufs[0...-1] : [] of Bytes

        builder = Arrow::Utf8ViewArrayBuilder.new(row_indices.size, pool: pool)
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
          builder.finish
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
      ) : Arrow::Utf8ViewArray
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
        validity = decode_validity_child(children[1]?, len, registry, all_buffers, pool)
        data = node_bufs[0]? || Bytes.empty
        builder = Arrow::Utf8ViewArrayBuilder.new(len, pool: pool)
        begin
          len.times do |i|
            if validity && validity.null?(i)
              builder.append_null
            else
              s = read_int_at(offs_col, i).to_i32
              e = read_int_at(offs_col, i + 1).to_i32
              builder.append_bytes(e > s ? data[s, e - s] : Bytes.empty)
            end
          end
          validity.try(&.release)
          builder.finish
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
        elems = decode_node(children[0], elem_dt, elements_len, registry, all_buffers, pool)
        offs_raw = decode_node(children[1], DType.primitive(offset_ptype, false), len + 1, registry, all_buffers, pool)
        validity = decode_validity_child(children[2]?, len, registry, all_buffers, pool)

        begin
          off_buf = Arrow::AlignedBuffer.allocate((len + 1) * 4, pool: pool, zero: false)
          dst = off_buf.as_ptr(Int32)
          (len + 1).times { |i| dst[i] = read_int_at(offs_raw, i).to_i32 }
          offs_raw.release
          Arrow::ListArray.new(off_buf, elems, len, validity, 0, dtype.to_data_type)
        rescue ex
          elems.release
          offs_raw.release
          validity.try(&.release)
          raise ex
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
        elems = decode_node(children[0], elem_dt, elements_len, registry, all_buffers, pool)
        offs = decode_node(children[1], DType.primitive(offset_ptype, false), len, registry, all_buffers, pool)
        sizes = decode_node(children[2], DType.primitive(size_ptype, false), len, registry, all_buffers, pool)
        validity = decode_validity_child(children[3]?, len, registry, all_buffers, pool)

        # Materialize contiguous ListArray via SelectionVector gather into `elems`
        gather_idxs = [] of UInt32
        lb = Arrow::ListArrayBuilder.new(len, pool: pool)
        begin
          len.times do |i|
            if validity && validity.null?(i)
              lb.append_null
            else
              o = read_int_at(offs, i).to_i32
              sz = read_int_at(sizes, i).to_i32
              sz.times { |k| gather_idxs << (o + k).to_u32 }
              lb.append_list(sz)
            end
          end
          flat_vals = if gather_idxs.empty?
                        build_empty_array(elem_dt, pool)
                      else
                        sel = Arrow::SelectionVector.from_indices(gather_idxs, pool: pool)
                        begin
                          Arrow::Kernels.take(elems, sel, pool)
                        ensure
                          sel.release
                        end
                      end
          lb.finish(flat_vals, dtype.to_data_type)
        rescue ex
          lb.release
          raise ex
        ensure
          elems.release
          offs.release
          sizes.release
          validity.try(&.release)
        end
      end

      private def decode_fixed_size_list(
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
      ) : Arrow::ListArray
        list_sz = dtype.fixed_list_size.to_i32
        elem_dt = dtype.element_dtype || DType.primitive(PType::I64, true)
        elems = decode_node(children[0], elem_dt, len * list_sz, registry, all_buffers, pool)
        validity = decode_validity_child(children[1]?, len, registry, all_buffers, pool)
        off_buf = Arrow::AlignedBuffer.allocate((len + 1) * 4, pool: pool, zero: false)
        dst = off_buf.as_ptr(Int32)
        (len + 1).times { |i| dst[i] = i * list_sz }
        Arrow::ListArray.new(off_buf, elems, len, validity, 0, dtype.to_data_type)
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
        mask_val = decode_validity_child(children[1]?, len, registry, all_buffers, pool)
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
        if children.size >= 2
          nchunks = children.size - 1
          offs = decode_node(children[0], DType.primitive(PType::U64, false), nchunks + 1, registry, all_buffers, pool)
          parts = [] of Arrow::ColumnArray
          begin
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
            gather_dict(taken_codes, vals, dtype.to_data_type, row_indices.size, pool)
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
            gather_dict(codes, vals, dtype.to_data_type, out_len, pool)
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

        if !vals_has_null
          out_validity : Arrow::ValidityBitmap? = nil
          if codes_has_null
            if cv = codes.validity
              out_validity = len < codes.length ? cv.slice(0, len) : cv.retain
            end
          end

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
            return Arrow::DictionaryArray.new(keys_arr.not_nil!, vals.retain, out_validity)
          rescue ex
            keys_arr.try(&.release)
            out_validity.try(&.release)
            raise ex
          end
        end

        # Dictionary values themselves contain nulls: combine codes + vals nullability
        # into a single output validity bitmap and zero out null keys.
        kbuf = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(Int32), pool: pool, zero: false)
        vb = Arrow::ValidityBitmapBuilder.new(len, pool: pool)
        begin
          kptr = kbuf.as_ptr(Int32)
          fill_i32_values(codes, kptr, len) if len > 0
          i = 0
          while i < len
            if (codes_has_null && codes.null?(i)) || vals.null?(kptr[i])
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

      def gather_dict(
        codes : Arrow::ColumnArray,
        vals : Arrow::ColumnArray,
        dt : Arrow::DataType,
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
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
        else
          # General gather via SelectionVector + combined validity
          sel_buf = Arrow::AlignedBuffer.allocate(len * sizeof(UInt32), pool)
          sel_ptr = sel_buf.as_ptr(UInt32)
          fill_u32_codes(codes, sel_ptr, len)
          sel = Arrow::SelectionVector.new(sel_buf, len)
          taken = begin
            Arrow::Kernels.take(vals, sel, pool)
          ensure
            sel.release
          end
          return taken unless codes.null_count > 0

          vb = Arrow::ValidityBitmapBuilder.new(len, pool: pool)
          len.times do |i|
            valid = !codes.null?(i) && !taken.null?(i)
            vb.append(valid)
          end
          comb = vb.finish
          attach_validity(taken, comb, pool)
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

        out_views = Arrow::AlignedBuffer.allocate(out_len.to_i64 * sizeof(Arrow::StringView), pool: pool, zero: false)
        begin
          out128 = out_views.data_ptr.as(Pointer(UInt128))
          val128 = vals_raw.views_ptr.as(Pointer(UInt128))
          packed = codes_node.buffers.empty? ? Bytes.empty : all_buffers[codes_node.buffers[0].to_i32]
          eff_off = offset + start_row

          if out_len > 0
            if bit_width == 0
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
        # Zero-copy Arrow Utf8View gather: copy 16-byte StringView structs directly via UInt128
        # and retain `vals.data_buffers` (0 bytes of string data copied!).
        out_views = Arrow::AlignedBuffer.allocate(len.to_i64 * sizeof(Arrow::StringView), pool: pool, zero: false)
        out_ptr = out_views.as_ptr(Arrow::StringView)
        v_views = vals.views_ptr
        codes_no_null = codes.null_count == 0
        vals_no_null = vals.null_count == 0

        begin
          if codes_no_null && vals_no_null
            out128 = out_views.data_ptr.as(Pointer(UInt128))
            val128 = v_views.as(Pointer(UInt128))
            case codes
            when Arrow::UInt8Array
              cptr = codes.values_ptr
              i = 0
              while i + 4 <= len
                out128[i] = val128[cptr[i].to_i32]
                out128[i + 1] = val128[cptr[i + 1].to_i32]
                out128[i + 2] = val128[cptr[i + 2].to_i32]
                out128[i + 3] = val128[cptr[i + 3].to_i32]
                i += 4
              end
              while i < len
                out128[i] = val128[cptr[i].to_i32]
                i += 1
              end
            when Arrow::UInt16Array
              cptr = codes.values_ptr
              i = 0
              while i + 4 <= len
                out128[i] = val128[cptr[i].to_i32]
                out128[i + 1] = val128[cptr[i + 1].to_i32]
                out128[i + 2] = val128[cptr[i + 2].to_i32]
                out128[i + 3] = val128[cptr[i + 3].to_i32]
                i += 4
              end
              while i < len
                out128[i] = val128[cptr[i].to_i32]
                i += 1
              end
            when Arrow::UInt32Array
              cptr = codes.values_ptr
              i = 0
              while i + 4 <= len
                out128[i] = val128[cptr[i].to_i32]
                out128[i + 1] = val128[cptr[i + 1].to_i32]
                out128[i + 2] = val128[cptr[i + 2].to_i32]
                out128[i + 3] = val128[cptr[i + 3].to_i32]
                i += 4
              end
              while i < len
                out128[i] = val128[cptr[i].to_i32]
                i += 1
              end
            when Arrow::UInt64Array
              cptr = codes.values_ptr
              len.times { |i| out128[i] = val128[cptr[i].to_i32] }
            else
              len.times { |i| out128[i] = val128[read_int_at(codes, i).to_i32] }
            end
            return Arrow::Utf8ViewArray.new(out_views, vals.data_buffers.map(&.retain), len, nil)
          end

          vb = Arrow::ValidityBitmapBuilder.new(len, pool: pool)
          begin
            len.times do |i|
              if !codes_no_null && codes.null?(i)
                out_ptr[i] = Arrow::StringView.new
                vb.append(false)
              else
                idx = read_int_at(codes, i).to_i32
                if !vals_no_null && vals.null?(idx)
                  out_ptr[i] = Arrow::StringView.new
                  vb.append(false)
                else
                  out_ptr[i] = v_views[idx]
                  vb.append(true)
                end
              end
            end
            Arrow::Utf8ViewArray.new(out_views, vals.data_buffers.map(&.retain), len, vb.finish)
          rescue ex
            vb.release
            raise ex
          end
        rescue ex
          out_views.release
          raise ex
        end
      end

      private def gather_dict_prim(
        codes : Arrow::ColumnArray,
        vals : Arrow::PrimitiveArray(T),
        t : T.class,
        dt : Arrow::DataType,
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::PrimitiveArray(T) forall T
        out_buf = Arrow::AlignedBuffer.allocate(len * sizeof(T), pool)
        out_ptr = out_buf.as_ptr(T)
        vptr = vals.values_ptr
        has_nulls = codes.null_count > 0 || vals.null_count > 0

        begin
          if !has_nulls
            case codes
            when Arrow::UInt8Array
              cptr = codes.values_ptr
              len.times { |i| out_ptr[i] = vptr[cptr[i].to_i32] }
            when Arrow::UInt16Array
              cptr = codes.values_ptr
              len.times { |i| out_ptr[i] = vptr[cptr[i].to_i32] }
            when Arrow::UInt32Array
              cptr = codes.values_ptr
              len.times { |i| out_ptr[i] = vptr[cptr[i].to_i32] }
            when Arrow::UInt64Array
              cptr = codes.values_ptr
              len.times { |i| out_ptr[i] = vptr[cptr[i].to_i32] }
            when Arrow::Int32Array
              cptr = codes.values_ptr
              len.times { |i| out_ptr[i] = vptr[cptr[i]] }
            else
              len.times { |i| out_ptr[i] = vptr[read_int_at(codes, i).to_i32] }
            end
            return Arrow::PrimitiveArray(T).new(out_buf, len, nil, dt)
          end

          vb = Arrow::ValidityBitmapBuilder.new(len, pool: pool)
          begin
            len.times do |i|
              if codes.null?(i)
                out_ptr[i] = T.zero
                vb.append(false)
              else
                idx = read_int_at(codes, i).to_i32
                if vals.null?(idx)
                  out_ptr[i] = T.zero
                  vb.append(false)
                else
                  out_ptr[i] = vptr[idx]
                  vb.append(true)
                end
              end
            end
            Arrow::PrimitiveArray(T).new(out_buf, len, vb.finish, dt)
          rescue ex
            vb.release
            raise ex
          end
        rescue ex
          out_buf.release
          raise ex
        end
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
        ends = decode_node(children[0], DType.primitive(ends_ptype, false), num_runs, registry, all_buffers, pool)
        vals = decode_node(children[1], dtype, num_runs, registry, all_buffers, pool)
        begin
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
          sel_buf = Arrow::AlignedBuffer.allocate(len * sizeof(UInt32), pool: pool, zero: true)
          sel_ptr = sel_buf.as_ptr(UInt32)
          pos = 0
          num_runs.times do |r_idx|
            end_pos = read_int_at(ends, r_idx) - offset
            stop = Math.min(Math.max(end_pos, 0_i64).to_i32, len)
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
        ensure
          ends.release
          vals.release
        end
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
        out_buf = Arrow::AlignedBuffer.allocate(len * sizeof(T), pool: pool, zero: false)
        out_ptr = out_buf.as_ptr(T)
        vptr = vals.values_ptr
        pos = 0
        case ends
        when Arrow::UInt32Array
          eptr = ends.values_ptr
          num_runs.times do |r_idx|
            end_pos = eptr[r_idx].to_i64 - offset
            stop = Math.min(Math.max(end_pos, 0_i64).to_i32, len)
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
            end_pos = eptr[r_idx].to_i64 - offset
            stop = Math.min(Math.max(end_pos, 0_i64).to_i32, len)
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
            end_pos = eptr[r_idx].to_i64! - offset
            stop = Math.min(Math.max(end_pos, 0_i64).to_i32, len)
            v = vptr[r_idx]
            while pos < stop
              out_ptr[pos] = v
              pos += 1
            end
            break if pos >= len
          end
        else
          num_runs.times do |r_idx|
            end_pos = read_int_at(ends, r_idx) - offset
            stop = Math.min(Math.max(end_pos, 0_i64).to_i32, len)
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
      end

      private def expand_runend_utf8(
        ends : Arrow::ColumnArray,
        vals : Arrow::Utf8ViewArray,
        num_runs : Int32,
        offset : Int64,
        len : Int32,
        pool : Arrow::MemoryPool,
      ) : Arrow::Utf8ViewArray
        out_views = Arrow::AlignedBuffer.allocate(len * sizeof(Arrow::StringView), pool: pool, zero: false)
        out_ptr = out_views.as_ptr(Arrow::StringView)
        v_views = vals.views_ptr
        pos = 0
        num_runs.times do |r_idx|
          end_pos = read_int_at(ends, r_idx) - offset
          stop = Math.min(Math.max(end_pos, 0_i64).to_i32, len)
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
        dt = dtype.to_data_type
        if pt.signed_int?
          m = mult_sc.i64_val
          b = base_sc.i64_val &+ (start_row.to_i64 &* m)
          case pt
          when .i8?  then fill_seq_signed(Int8, dt, len, b, m, pool)
          when .i16? then fill_seq_signed(Int16, dt, len, b, m, pool)
          when .i32? then fill_seq_signed(Int32, dt, len, b, m, pool)
          else            fill_seq_signed(Int64, dt, len, b, m, pool)
          end
        else
          m = mult_sc.u64_val
          b = base_sc.u64_val &+ (start_row.to_u64 &* m)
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
        dt = dtype.to_data_type
        if pt.signed_int?
          b = base_sc.i64_val
          m = mult_sc.i64_val
          case pt
          when .i8?  then fill_seq_rows_signed(Int8, dt, row_indices, b, m, pool)
          when .i16? then fill_seq_rows_signed(Int16, dt, row_indices, b, m, pool)
          when .i32? then fill_seq_rows_signed(Int32, dt, row_indices, b, m, pool)
          else            fill_seq_rows_signed(Int64, dt, row_indices, b, m, pool)
          end
        else
          b = base_sc.u64_val
          m = mult_sc.u64_val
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
        buf = Arrow::AlignedBuffer.allocate(len * sizeof(T), pool: pool, zero: false)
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
        buf = Arrow::AlignedBuffer.allocate(len * sizeof(T), pool: pool, zero: false)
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
        base = decode_constant_from_scalar(fill_sc, dtype, len, pool)
        p = patches || return base
        return base if p.len == 0_u64

        p_idxs = decode_node(children[0], DType.primitive(p.indices_ptype, false), p.len.to_i32, registry, all_buffers, pool)
        p_vals = decode_node(children[1], dtype, p.len.to_i32, registry, all_buffers, pool)
        begin
          apply_patches(base, p_idxs, p_vals, p.offset, len, dtype, pool)
        ensure
          p_idxs.release
          p_vals.release
        end
      end

      private def decode_datetimeparts(
        meta : Bytes,
        children : Array(ArrayNode),
        dtype : DType,
        len : Int32,
        registry : EncodingRegistry,
        all_buffers : Array(Bytes),
        pool : Arrow::MemoryPool,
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

        days = decode_node(children[0], DType.primitive(days_pt, dtype.nullable?), len, registry, all_buffers, pool)
        secs = decode_node(children[1], DType.primitive(secs_pt, false), len, registry, all_buffers, pool)
        subs = decode_node(children[2], DType.primitive(subs_pt, false), len, registry, all_buffers, pool)
        begin
          unit_code = dtype.ext_metadata.size >= 1 ? dtype.ext_metadata[0] : 0_u8
          divisor = case unit_code
                    when 0_u8 then 1_000_000_000_i64 # ns
                    when 1_u8 then 1_000_000_i64     # us
                    when 2_u8 then 1_000_i64         # ms
                    else           1_i64             # s
                    end

          buf = Arrow::AlignedBuffer.allocate(len * 8, pool: pool, zero: false)
          dst = buf.as_ptr(Int64)
          len.times do |i|
            if days.null?(i)
              dst[i] = 0_i64
            else
              d = read_int_at(days, i)
              s = read_int_at(secs, i)
              sub = read_int_at(subs, i)
              dst[i] = d * 86_400_i64 * divisor + s * divisor + sub
            end
          end
          val = days.validity.try(&.retain)
          Arrow::Int64Array.new(buf, len, val, dtype.to_data_type)
        ensure
          days.release
          secs.release
          subs.release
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
        u_pt = case pt
               when .i8?  then PType::U8
               when .i16? then PType::U16
               when .i32? then PType::U32
               else            PType::U64
               end
        enc = decode_node(children[0], DType.primitive(u_pt, dtype.nullable?), len, registry, all_buffers, pool)
        begin
          val = enc.validity.try(&.retain)
          dt = dtype.to_data_type
          case pt
          when .i8?
            buf = Arrow::AlignedBuffer.allocate(len, pool: pool, zero: false)
            dst = buf.as_ptr(Int8)
            len.times do |i|
              u = read_u64_at(enc, i)
              dst[i] = (((u >> 1).to_i64!) ^ (-(u & 1_u64).to_i64!)).to_i8!
            end
            Arrow::Int8Array.new(buf, len, val, dt)
          when .i16?
            buf = Arrow::AlignedBuffer.allocate(len * 2, pool: pool, zero: false)
            dst = buf.as_ptr(Int16)
            len.times do |i|
              u = read_u64_at(enc, i)
              dst[i] = (((u >> 1).to_i64!) ^ (-(u & 1_u64).to_i64!)).to_i16!
            end
            Arrow::Int16Array.new(buf, len, val, dt)
          when .i32?
            buf = Arrow::AlignedBuffer.allocate(len * 4, pool: pool, zero: false)
            dst = buf.as_ptr(Int32)
            len.times do |i|
              u = read_u64_at(enc, i)
              dst[i] = (((u >> 1).to_i64!) ^ (-(u & 1_u64).to_i64!)).to_i32!
            end
            Arrow::Int32Array.new(buf, len, val, dt)
          else
            buf = Arrow::AlignedBuffer.allocate(len * 8, pool: pool, zero: false)
            dst = buf.as_ptr(Int64)
            len.times do |i|
              u = read_u64_at(enc, i)
              dst[i] = ((u >> 1).to_i64!) ^ (-(u & 1_u64).to_i64!)
            end
            Arrow::Int64Array.new(buf, len, val, dt)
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
        validity = decode_validity_child(val_child, len, registry, all_buffers, pool)

        pt = dtype.storage_dtype.ptype.not_nil!
        packed = node_bufs[0]? || Bytes.empty
        arr = unpack_fl_into_array(pt, dtype.to_data_type, packed, bit_width, offset, len, validity, pool)

        if p = patches
          if p.len > 0_u64
            p_idxs = decode_node(children[0], DType.primitive(p.indices_ptype, false), p.len.to_i32, registry, all_buffers, pool)
            p_vals = decode_node(children[1], dtype, p.len.to_i32, registry, all_buffers, pool)
            chunk_offs : Arrow::ColumnArray? = nil
            if (co_pt = p.chunk_offsets_ptype) && (co_len = p.chunk_offsets_len) && co_len > 0_u64 && children.size >= 3
              chunk_offs = decode_node(children[2], DType.primitive(co_pt, false), co_len.to_i32, registry, all_buffers, pool)
            end
            begin
              arr = apply_patches(
                arr,
                p_idxs,
                p_vals,
                p.offset,
                len,
                dtype,
                pool,
                preserve_validity: true,
                chunk_offsets: chunk_offs,
                offset_within_chunk: p.offset_within_chunk,
              )
            ensure
              p_idxs.release
              p_vals.release
              chunk_offs.try(&.release)
            end
          end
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

        val_child = patches ? children[patches.chunk_offsets_ptype ? 3 : 2]? : children[0]?
        full_val = decode_validity_child(val_child, full_len, registry, all_buffers, pool)
        validity = if v = full_val
                     sv = v.slice(start_row, out_len)
                     v.release
                     sv
                   else
                     nil
                   end
        pt = dtype.storage_dtype.ptype.not_nil!
        packed = node_bufs[0]? || Bytes.empty
        unpack_fl_into_array(pt, dtype.to_data_type, packed, bit_width, offset + start_row, out_len, validity, pool)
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
        return nil if patches && patches.len > 0_u64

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
        pt = dtype.storage_dtype.ptype.not_nil!
        dt = dtype.to_data_type
        packed = node_bufs[0]? || Bytes.empty
        begin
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
        buf = Arrow::AlignedBuffer.allocate(out_len.to_i64 * sizeof(T), pool: pool, zero: bit_width == 0)
        if out_len > 0 && bit_width > 0
          out_ptr = buf.as_ptr(UT)
          p_ptr = packed.to_unsafe
          idx_ptr = row_indices.to_unsafe
          out_len.times do |i|
            out_ptr[i] = FastLanes.unpack_element(p_ptr, offset + idx_ptr[i].to_i32, bit_width, UT)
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

        pt = dtype.storage_dtype.ptype.not_nil!
        dt = dtype.to_data_type
        packed = bp_node.buffers.empty? ? Bytes.empty : all_buffers[bp_node.buffers[0].to_i32]
        eff_off = offset + start_row
        begin
          case pt
          when .u8?  then unpack_fl_for_prim(UInt8, UInt8, dt, packed, bit_width, eff_off, out_len, ref_sc.u64_val.to_u8!, validity, pool)
          when .i8?  then unpack_fl_for_prim(Int8, UInt8, dt, packed, bit_width, eff_off, out_len, ref_sc.i64_val.to_u8!, validity, pool)
          when .u16? then unpack_fl_for_prim(UInt16, UInt16, dt, packed, bit_width, eff_off, out_len, ref_sc.u64_val.to_u16!, validity, pool)
          when .i16? then unpack_fl_for_prim(Int16, UInt16, dt, packed, bit_width, eff_off, out_len, ref_sc.i64_val.to_u16!, validity, pool)
          when .u32? then unpack_fl_for_prim(UInt32, UInt32, dt, packed, bit_width, eff_off, out_len, ref_sc.u64_val.to_u32!, validity, pool)
          when .i32? then unpack_fl_for_prim(Int32, UInt32, dt, packed, bit_width, eff_off, out_len, ref_sc.i64_val.to_u32!, validity, pool)
          when .u64? then unpack_fl_for_prim(UInt64, UInt64, dt, packed, bit_width, eff_off, out_len, ref_sc.u64_val, validity, pool)
          when .i64? then unpack_fl_for_prim(Int64, UInt64, dt, packed, bit_width, eff_off, out_len, ref_sc.i64_val.to_u64!, validity, pool)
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
        when .i8?  then add_for_inplace(enc.as(Arrow::Int8Array), ref_sc.i64_val.to_i8!)
        when .i16? then add_for_inplace(enc.as(Arrow::Int16Array), ref_sc.i64_val.to_i16!)
        when .i32? then add_for_inplace(enc.as(Arrow::Int32Array), ref_sc.i64_val.to_i32!)
        when .i64? then add_for_inplace(enc.as(Arrow::Int64Array), ref_sc.i64_val)
        when .u8?  then add_for_inplace(enc.as(Arrow::UInt8Array), ref_sc.u64_val.to_u8!)
        when .u16? then add_for_inplace(enc.as(Arrow::UInt16Array), ref_sc.u64_val.to_u16!)
        when .u32? then add_for_inplace(enc.as(Arrow::UInt32Array), ref_sc.u64_val.to_u32!)
        when .u64? then add_for_inplace(enc.as(Arrow::UInt64Array), ref_sc.u64_val)
        else
          enc.release
          raise UnsupportedError.new("Unsupported FastLanes FoR PType #{pt}")
        end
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
        return nil if needed_end > full_chunks * FastLanes::CHUNK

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

        packed = bp_node.buffers.empty? ? Bytes.empty : all_buffers[bp_node.buffers[0].to_i32]
        begin
          case pt
          when .u8?
            ref = has_for ? ref_sc.u64_val.to_u8! : 0_u8
            Arrow::UInt8Array.new(undelta_fused_to_aligned_buffer(UInt8, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .i8?
            ref = has_for ? ref_sc.i64_val.to_u8! : 0_u8
            Arrow::Int8Array.new(undelta_fused_to_aligned_buffer(UInt8, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .u16?
            ref = has_for ? ref_sc.u64_val.to_u16! : 0_u16
            Arrow::UInt16Array.new(undelta_fused_to_aligned_buffer(UInt16, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .i16?
            ref = has_for ? ref_sc.i64_val.to_u16! : 0_u16
            Arrow::Int16Array.new(undelta_fused_to_aligned_buffer(UInt16, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .u32?
            ref = has_for ? ref_sc.u64_val.to_u32! : 0_u32
            Arrow::UInt32Array.new(undelta_fused_to_aligned_buffer(UInt32, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .i32?
            ref = has_for ? ref_sc.i64_val.to_u32! : 0_u32
            Arrow::Int32Array.new(undelta_fused_to_aligned_buffer(UInt32, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .u64?
            ref = has_for ? ref_sc.u64_val : 0_u64
            Arrow::UInt64Array.new(undelta_fused_to_aligned_buffer(UInt64, bases_col, packed, bit_width, ref, has_for, deltas_len, offset, out_len, pool), out_len, validity, dt)
          when .i64?
            ref = has_for ? ref_sc.i64_val.to_u64! : 0_u64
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
        buf = Arrow::AlignedBuffer.allocate(out_len.to_i64 * sizeof(T), pool: pool, zero: false)
        return buf if out_len == 0
        out_ptr = buf.as_ptr(T)
        b_slice = Slice.new(raw_prim_ptr(bases_col).as(Pointer(T)), bases_col.length)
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
        indices_ptype = PType::U16
        offsets_len = 0
        offsets_ptype = PType::U32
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

        values_col = decode_node(children[0], dtype.with_nullability(false), values_len, registry, all_buffers, pool)
        indices_col = decode_node(children[1], DType.primitive(indices_ptype, dtype.nullable?), indices_len, registry, all_buffers, pool)
        offsets_col = decode_node(children[2], DType.primitive(offsets_ptype, false), offsets_len, registry, all_buffers, pool)

        validity : Arrow::ValidityBitmap? = nil
        begin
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
          when .f32? then decode_fl_rle_prim(Float32, values_col.as(Arrow::Float32Array), indices_col, offsets_col, offset, len, dt, validity, pool)
          when .f64? then decode_fl_rle_prim(Float64, values_col.as(Arrow::Float64Array), indices_col, offsets_col, offset, len, dt, validity, pool)
          else
            raise UnsupportedError.new("Unsupported fastlanes.rle PType #{pt}")
          end
        rescue ex
          validity.try(&.release)
          raise ex
        ensure
          values_col.release
          indices_col.release
          offsets_col.release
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
        buf = Arrow::AlignedBuffer.allocate(len * sizeof(T), pool: pool, zero: true)
        begin
          dst = buf.as_ptr(T)
          vals = values_col.values_ptr
          vals_len = values_col.length
          offsets_len = offsets_col.length

          len.times do |i|
            next if validity && validity.null?(i)
            pos = offset + i
            chunk_idx = pos // FastLanes::CHUNK
            val_base = chunk_idx < offsets_len ? read_u64_at(offsets_col, chunk_idx) : 0_u64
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

        validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)
        dict : Bytes? = dict_size > 0 ? node_bufs[0] : nil
        frames = dict_size > 0 ? node_bufs[1..] : node_bufs
        total_uncomp = frame_sizes.sum

        stor = dtype.storage_dtype
        # Zero-copy fast path: non-null primitive Zstd -> decompress directly into final AlignedBuffer!
        if !stor.tag.utf8? && !stor.tag.binary? && validity.nil?
          pt = stor.ptype.not_nil!
          expected_bytes = len.to_i64 * pt.byte_width.to_i64
          if total_uncomp.to_i64 == expected_bytes
            buf = Arrow::AlignedBuffer.allocate(expected_bytes, pool: pool, zero: false)
            begin
              ZstdCodec.with_dctx do |dctx|
                ddict : LibZstd::DDict? = nil
                begin
                  if d = dict
                    dd = LibZstd.create_ddict(d.to_unsafe.as(Void*), d.size.to_u64)
                    raise Error.new("Failed to create ZSTD_DDict") if dd.null?
                    ddict = dd
                  end
                  off = 0
                  frames.each_with_index do |fbuf, fi|
                    usz = frame_sizes[fi]? || 0
                    next if usz == 0
                    n = ZstdCodec.decompress_into(fbuf, buf.data_ptr + off, usz, dctx, ddict)
                    off += n
                  end
                ensure
                  if dd = ddict
                    LibZstd.free_ddict(dd)
                  end
                end
              end
              dt = dtype.to_data_type
              return case pt
              when .u8?  then Arrow::UInt8Array.new(buf, len, nil, dt)
              when .u16? then Arrow::UInt16Array.new(buf, len, nil, dt)
              when .u32? then Arrow::UInt32Array.new(buf, len, nil, dt)
              when .u64? then Arrow::UInt64Array.new(buf, len, nil, dt)
              when .i8?  then Arrow::Int8Array.new(buf, len, nil, dt)
              when .i16? then Arrow::Int16Array.new(buf, len, nil, dt)
              when .i32? then Arrow::Int32Array.new(buf, len, nil, dt)
              when .i64? then Arrow::Int64Array.new(buf, len, nil, dt)
              when .f32? then Arrow::Float32Array.new(buf, len, nil, dt)
              when .f64? then Arrow::Float64Array.new(buf, len, nil, dt)
              else
                buf.release
                raise UnsupportedError.new("Unsupported Zstd primitive PType #{pt}")
              end
            rescue ex
              buf.release
              raise ex
            end
          end
        end

        raw_buf = Arrow::AlignedBuffer.allocate(Math.max(1_i64, total_uncomp.to_i64), pool: pool, zero: false)
        begin
          off = 0
          ZstdCodec.with_dctx do |dctx|
            ddict : LibZstd::DDict? = nil
            begin
              if d = dict
                dd = LibZstd.create_ddict(d.to_unsafe.as(Void*), d.size.to_u64)
                raise Error.new("Failed to create ZSTD_DDict") if dd.null?
                ddict = dd
              end
              frames.each_with_index do |fbuf, fi|
                usz = frame_sizes[fi]? || 0
                next if usz == 0
                n = ZstdCodec.decompress_into(fbuf, raw_buf.data_ptr + off, usz, dctx, ddict)
                off += n
              end
            ensure
              if dd = ddict
                LibZstd.free_ddict(dd)
              end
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
              validity.try(&.release)
              builder.finish
            rescue ex
              validity.try(&.release)
              builder.release
              raise ex
            end
          else
            pt = stor.ptype.not_nil!
            scattered = scatter_valid_prim(raw, pt.byte_width, len, validity)
            build_primitive_from_raw(pt, dtype.to_data_type, scattered, len, validity, pool)
          end
        ensure
          raw_buf.release
        end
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

        decomp_bufs = Array(Bytes).new(node_bufs.size) do |i|
          usz = uncomp_sizes[i]? || 0
          ZstdCodec.decompress(node_bufs[i], usz, nil)
        end
        decode_by_id(inner_enc, inner_meta, children, decomp_bufs, dtype, len, registry, all_buffers, pool)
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
          ref_i = pt.signed_int? ? ref_sc.i64_val.to_i32 : ref_sc.u64_val.to_i32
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
          p_ptr = packed.to_unsafe
          ri = offset + idx
          case pt
          when .u8?, .i8?   then FastLanes.unpack_element(p_ptr, ri, bit_width, UInt8).to_i32
          when .u16?, .i16? then FastLanes.unpack_element(p_ptr, ri, bit_width, UInt16).to_i32
          when .u32?, .i32? then FastLanes.unpack_element(p_ptr, ri, bit_width, UInt32).to_i32
          when .u64?, .i64? then FastLanes.unpack_element(p_ptr, ri, bit_width, UInt64).to_i32
          else                   nil
          end
        elsif enc_id == ENC_PRIMITIVE
          raw = node.buffers.empty? ? Bytes.empty : all_buffers[node.buffers[0].to_i32]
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
              d_for_ref = pt.signed_int? ? ref_sc.i64_val.to_u32! : ref_sc.u64_val.to_u32!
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
              p_ptr = packed.to_unsafe
              acc = base_v.to_u32!
              chunk_base = chunk * FastLanes::CHUNK
              rr = 0
              while rr <= row
                rb = (fl[rr >> 3] << 4) + ((rr & 7) << 7)
                acc &+= FastLanes.unpack_element(p_ptr, chunk_base + rb + lane, bw, UInt32) &+ d_for_ref
                rr += 1
              end
              return acc.to_i32!
            elsif d_enc == ENC_PRIMITIVE
              raw = d_node.buffers.empty? ? Bytes.empty : all_buffers[d_node.buffers[0].to_i32]
              p32 = raw.to_unsafe.as(Pointer(UInt32))
              acc = base_v.to_u32!
              chunk_base = chunk * FastLanes::CHUNK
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
              d_for_ref64 = pt.signed_int? ? ref_sc.i64_val.to_u64! : ref_sc.u64_val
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
              p_ptr = packed.to_unsafe
              acc64 = base_v.to_u64!
              chunk_base = chunk * FastLanes::CHUNK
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
      ) : Arrow::Utf8ViewArray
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
              vb0 = Arrow::AlignedBuffer.allocate(0_i64, pool: pool, zero: false)
              return Arrow::Utf8ViewArray.new(vb0, [] of Arrow::AlignedBuffer, 0, nil)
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
                  if !is_sub && w == 0
                    comp_bounds << 0
                  elsif !is_sub && w == workers
                    comp_bounds << comp_size
                  elsif off_v = try_unpack_single_offset(children[1], coffs_dt, start_row + part_starts[w], registry, all_buffers)
                    comp_bounds << off_v
                  else
                    bounds_ok = false
                    break
                  end
                end

                unless bounds_ok
                  c = if is_sub
                        if sc = try_decode_node_slice(children[1], coffs_dt, len + 1, start_row, out_len + 1, registry, all_buffers, pool)
                          sc
                        else
                          fc = decode_node(children[1], coffs_dt, len + 1, registry, all_buffers, pool)
                          begin
                            fc.slice(start_row, out_len + 1)
                          ensure
                            fc.release
                          end
                        end
                      else
                        decode_node(children[1], coffs_dt, len + 1, registry, all_buffers, pool)
                      end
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
                    return Arrow::Utf8ViewArray.new(vb, out_bufs, out_len, out_validity)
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
              if bulk_s0.nil? && !is_sub
                bulk_s0 = 0
                bulk_s1 = comp_size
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
                  return Arrow::Utf8ViewArray.new(vb, out_bufs, out_len, out_validity)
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
              c = if is_sub
                    if sc = try_decode_node_slice(children[1], coffs_dt, len + 1, start_row, out_len + 1, registry, all_buffers, pool)
                      sc
                    else
                      fc = decode_node(children[1], coffs_dt, len + 1, registry, all_buffers, pool)
                      begin
                        fc.slice(start_row, out_len + 1)
                      ensure
                        fc.release
                      end
                    end
                  else
                    decode_node(children[1], coffs_dt, len + 1, registry, all_buffers, pool)
                  end
              coffs = c
              cp_fallback, coff_buf = borrow_i32_values(c, out_len + 1, pool)
            else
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
                    vptr[i] = Arrow::StringView.make_inline(inline_ptr, actual)
                  else
                    dst = data_ptr + data_off
                    actual = Fsst.decompress_into_padded64(sym_u64_ptr, sym_lens_ptr, comp_ptr + s, e - s, dst, ul)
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
            Arrow::Utf8ViewArray.new(vb, out_bufs, out_len, out_validity)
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
          codes_arr = decode_node(children[0], DType.binary(dtype.nullable?), len, registry, all_buffers, pool).as(Arrow::Utf8ViewArray)
          ulens = decode_node(children[1], DType.primitive(uncomp_pt, false), len, registry, all_buffers, pool)
          builder = Arrow::Utf8ViewArrayBuilder.new(out_len, pool: pool)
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
                  scratch = Bytes.new(ul + 8) if scratch.size < ul + 8
                  raw = codes_arr.raw_bytes(i)
                  actual = Fsst.decompress_into_padded(sym_u64_ptr, sym_lens_ptr, raw.to_unsafe, raw.size, scratch.to_unsafe, ul)
                  builder.append_bytes(scratch[0, actual])
                end
              end
            end
            builder.finish
          rescue ex
            builder.release
            raise ex
          ensure
            codes_arr.release
            ulens.release
          end
        end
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
      ) : Arrow::Utf8ViewArray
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
                    vptr[oi] = Arrow::StringView.make_inline(inline_ptr, actual)
                  else
                    dst = data_ptr + data_off
                    actual = Fsst.decompress_into_padded(sym_u64_ptr, sym_lens_ptr, comp_ptr + s, e - s, dst, ul)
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
          Arrow::Utf8ViewArray.new(vb, data_bufs, out_len, out_val)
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
          v = sc.u64_val
          v <= Int32::MAX.to_u64 ? v.to_i32 : nil
        when .i8?, .i16?, .i32?, .i64?
          v = sc.i64_val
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
          Arrow::AlignedLibC.memcpy(dst.as(Void*), arr.values_ptr.as(Void*), (count * 4).to_u64) if count > 0
        when Arrow::Int64Array
          p = arr.values_ptr
          count.times { |i| dst[i] = p[i].to_i32 }
        when Arrow::UInt64Array
          p = arr.values_ptr
          count.times { |i| dst[i] = p[i].to_i32 }
        else
          count.times { |i| dst[i] = read_int_at(arr, i).to_i32 }
        end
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
            ref_i64 = VortexScalar.from_proto(child.metadata).i64_val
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

        packed = bp.buffers.empty? ? Bytes.empty : all_buffers[bp.buffers[0].to_i32]
        eff_off = offset + start_row
        begin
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
          val = enc.validity.try(&.retain)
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
            Arrow::Float32Array.new(buf, len, val, Arrow::DataType.float32)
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
            Arrow::Float64Array.new(buf, len, val, Arrow::DataType.float64)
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
          if p.len > 0_u64
            p_idxs = decode_node(children[1], DType.primitive(p.indices_ptype, false), p.len.to_i32, registry, all_buffers, pool)
            p_vals = decode_node(children[2], dtype, p.len.to_i32, registry, all_buffers, pool)
            begin
              arr = apply_patches(arr, p_idxs, p_vals, p.offset, len, dtype, pool, preserve_validity: true)
            ensure
              p_idxs.release
              p_vals.release
            end
          end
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
        left_col = decode_node(children[0], DType.primitive(left_pt, dtype.nullable?), len, registry, all_buffers, pool)
        right_col = decode_node(children[1], DType.primitive(right_pt, false), len, registry, all_buffers, pool)
        begin
          left_bits = Array(UInt16).new(len) do |i|
            code = read_u64_at(left_col, i).to_i32
            dict[code]? || 0_u16
          end

          if p = patches
            if p.len > 0_u64
              p_idxs = decode_node(children[2], DType.primitive(p.indices_ptype, false), p.len.to_i32, registry, all_buffers, pool)
              p_vals = decode_node(children[3], DType.primitive(left_pt, false), p.len.to_i32, registry, all_buffers, pool)
              begin
                p.len.to_i32.times do |k|
                  tidx = (read_u64_at(p_idxs, k) - p.offset).to_i32
                  left_bits[tidx] = read_u64_at(p_vals, k).to_u16! if 0 <= tidx < len
                end
              ensure
                p_idxs.release
                p_vals.release
              end
            end
          end

          val = left_col.validity.try(&.retain)
          if pt.f32?
            rptr = right_col.as(Arrow::UInt32Array).values_ptr
            buf = Arrow::AlignedBuffer.allocate(len * 4, pool: pool, zero: false)
            dst = buf.as_ptr(UInt32)
            len.times { |i| dst[i] = (left_bits[i].to_u32 << right_bw) | rptr[i] }
            Arrow::Float32Array.new(buf, len, val, Arrow::DataType.float32)
          else
            rptr = right_col.as(Arrow::UInt64Array).values_ptr
            buf = Arrow::AlignedBuffer.allocate(len * 8, pool: pool, zero: false)
            dst = buf.as_ptr(UInt64)
            len.times { |i| dst[i] = (left_bits[i].to_u64 << right_bw) | rptr[i] }
            Arrow::Float64Array.new(buf, len, val, Arrow::DataType.float64)
          end
        ensure
          left_col.release
          right_col.release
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

        validity = decode_validity_child(children[0]?, len, registry, all_buffers, pool)
        n_chunks = chunk_page_counts.size
        chunk_metas = node_bufs[0, n_chunks]
        pages = node_bufs[n_chunks..]

        pt = dtype.storage_dtype.ptype.not_nil!
        raw_valid = PcoCodec.decompress(pt, header, chunk_metas, chunk_page_counts, pages, page_n_values, total_valid)
        scattered = scatter_valid_prim(raw_valid, pt.byte_width, len, validity)
        build_primitive_from_raw(pt, dtype.to_data_type, scattered, len, validity, pool)
      end

      # -----------------------------------------------------------------------
      # Shared Helpers
      # -----------------------------------------------------------------------
      private def scatter_valid_prim(valid_bytes : Bytes, bw : Int32, len : Int32, validity : Arrow::ValidityBitmap?) : Bytes
        return valid_bytes if validity.nil?
        dst = Bytes.new(len * bw, 0_u8)
        k = 0
        len.times do |i|
          next if validity.null?(i)
          src_off = k * bw
          break if src_off + bw > valid_bytes.size
          valid_bytes[src_off, bw].copy_to(dst[i * bw, bw])
          k += 1
        end
        dst
      end

      private def apply_patches(
        base : Arrow::ColumnArray,
        p_idxs : Arrow::ColumnArray,
        p_vals : Arrow::ColumnArray,
        offset : UInt64,
        len : Int32,
        dtype : DType,
        pool : Arrow::MemoryPool,
        preserve_validity : Bool = false,
        chunk_offsets : Arrow::ColumnArray? = nil,
        offset_within_chunk : UInt64? = nil,
      ) : Arrow::ColumnArray
        n_patches = p_idxs.length
        return base if n_patches == 0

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
                       next if raw_idx < offset
                       (raw_idx - offset).to_i32
                     end
              resolved_pairs << {k, tidx} if 0 <= tidx < len
            end
          end
        else
          n_patches.times do |k|
            raw_idx = read_u64_at(p_idxs, k)
            next if raw_idx < offset
            tidx = (raw_idx - offset).to_i32
            resolved_pairs << {k, tidx} if 0 <= tidx < len
          end
        end

        return base if resolved_pairs.empty?

        case base
        when Arrow::Utf8ViewArray
          pv = p_vals.as(Arrow::Utf8ViewArray)
          pmap = Hash(Int32, Int32).new(initial_capacity: resolved_pairs.size)
          resolved_pairs.each { |(k, tidx)| pmap[tidx] = k }
          builder = Arrow::Utf8ViewArrayBuilder.new(len, pool: pool)
          begin
            len.times do |i|
              if pk = pmap[i]?
                if pv.null?(pk)
                  builder.append_null
                else
                  builder.append_bytes(pv.raw_bytes(pk))
                end
              elsif base.null?(i)
                builder.append_null
              else
                builder.append_bytes(base.raw_bytes(i))
              end
            end
            base.release
            builder.finish
          rescue ex
            base.release
            builder.release
            raise ex
          end
        when Arrow::BooleanArray
          pv = p_vals.as(Arrow::BooleanArray)
          vals = Array(Bool?).new(len) { |i| base.null?(i) ? nil : base.raw_value(i) }
          resolved_pairs.each do |(k, tidx)|
            vals[tidx] = pv.null?(k) ? nil : pv.raw_value(k)
          end
          base.release
          Arrow::BooleanArray.from_nullable(vals, pool: pool)
        else
          # Primitive (or Decimal decoded as Float64) in-place patch + optional validity update
          stor = dtype.storage_dtype
          bw = stor.tag.decimal? ? 8 : stor.ptype.not_nil!.byte_width
          dst_ptr = raw_prim_ptr(base)
          src_ptr = raw_prim_ptr(p_vals)
          resolved_pairs.each do |(k, tidx)|
            unless p_vals.null?(k)
              Slice.new(src_ptr + k * bw, bw).copy_to(Slice.new(dst_ptr + tidx * bw, bw))
            end
          end
          return base if preserve_validity

          # Rebuild validity when sparse fill_value was null or patches carry nulls
          vb = Arrow::ValidityBitmapBuilder.new(len, pool: pool)
          pmap = Hash(Int32, Int32).new(initial_capacity: resolved_pairs.size)
          resolved_pairs.each { |(k, tidx)| pmap[tidx] = k }
          len.times do |i|
            if pk = pmap[i]?
              vb.append(!p_vals.null?(pk))
            else
              vb.append(!base.null?(i))
            end
          end
          new_val = vb.finish
          attach_validity(base, new_val, pool)
        end
      end

      private def attach_validity(arr : Arrow::ColumnArray, val : Arrow::ValidityBitmap?, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        return arr if val.nil?
        case arr
        when Arrow::Int8Array    then r = Arrow::Int8Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::Int16Array   then r = Arrow::Int16Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::Int32Array   then r = Arrow::Int32Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::Int64Array   then r = Arrow::Int64Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::UInt8Array   then r = Arrow::UInt8Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::UInt16Array  then r = Arrow::UInt16Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::UInt32Array  then r = Arrow::UInt32Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::UInt64Array  then r = Arrow::UInt64Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::Float32Array then r = Arrow::Float32Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::Float64Array then r = Arrow::Float64Array.new(arr.values.retain, arr.length, val, arr.data_type); arr.release; r
        when Arrow::BooleanArray then r = Arrow::BooleanArray.new(arr.values.retain, val, arr.length); arr.release; r
        when Arrow::ListArray    then r = Arrow::ListArray.new(arr.offsets.retain, arr.values.retain, arr.length, val, arr.offset, arr.data_type); arr.release; r
        when Arrow::StructArray  then r = Arrow::StructArray.new(arr.field_names.dup, arr.children.map(&.retain), arr.length, val, arr.data_type); arr.release; r
        when Arrow::Utf8ViewArray
          builder = Arrow::Utf8ViewArrayBuilder.new(arr.length, pool: pool)
          begin
            arr.length.times do |i|
              if val.null?(i) || arr.null?(i)
                builder.append_null
              else
                builder.append_bytes(arr.raw_bytes(i))
              end
            end
            val.release
            arr.release
            builder.finish
          rescue ex
            val.release
            arr.release
            builder.release
            raise ex
          end
        else
          val.release
          arr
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
        else
          arr
        end
      end

      def build_empty_array(dtype : DType, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        stor = dtype.storage_dtype
        dt = dtype.to_data_type
        case stor.tag
        when .bool? then Arrow::BooleanArray.from_values([] of Bool, pool: pool)
        when .utf8?, .binary?, .null?
          Arrow::Utf8ViewArray.from_values([] of String, pool: pool)
        when .primitive?
          build_primitive_from_raw(stor.ptype.not_nil!, dt, Bytes.empty, 0, nil, pool)
        when .decimal?
          build_primitive_from_raw(PType::F64, Arrow::DataType.float64, Bytes.empty, 0, nil, pool)
        when .list?, .fixed_size_list?
          obuf = Arrow::AlignedBuffer.allocate(4, pool: pool, zero: true)
          vals = build_empty_array(stor.element_dtype || DType.primitive(PType::I64, true), pool)
          Arrow::ListArray.new(obuf, vals, 0, nil, 0, dt)
        when .struct?
          children = stor.field_dtypes.map { |fdt| build_empty_array(fdt, pool) }
          Arrow::StructArray.new(stor.field_names.dup, children, 0, nil, dt)
        else
          Arrow::Int64Array.from_values([] of Int64, pool: pool)
        end
      end

      private def raw_prim_ptr(col : Arrow::ColumnArray) : Pointer(UInt8)
        case col
        when Arrow::Int8Array    then col.values_ptr.as(Pointer(UInt8))
        when Arrow::Int16Array   then col.values_ptr.as(Pointer(UInt8))
        when Arrow::Int32Array   then col.values_ptr.as(Pointer(UInt8))
        when Arrow::Int64Array   then col.values_ptr.as(Pointer(UInt8))
        when Arrow::UInt8Array   then col.values_ptr.as(Pointer(UInt8))
        when Arrow::UInt16Array  then col.values_ptr.as(Pointer(UInt8))
        when Arrow::UInt32Array  then col.values_ptr.as(Pointer(UInt8))
        when Arrow::UInt64Array  then col.values_ptr.as(Pointer(UInt8))
        when Arrow::Float32Array then col.values_ptr.as(Pointer(UInt8))
        when Arrow::Float64Array then col.values_ptr.as(Pointer(UInt8))
        else                          raise UnsupportedError.new("Not a primitive array: #{col.class}")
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

      private def extract_scalar(col : Arrow::ColumnArray, i : Int32, dtype : DType) : VortexScalar
        return VortexScalar.null if col.null?(i)
        case col
        when Arrow::BooleanArray  then VortexScalar.from_bool(col.raw_value(i))
        when Arrow::Utf8ViewArray then dtype.storage_dtype.tag.binary? ? VortexScalar.from_bytes(copy_slice(col.raw_bytes(i))) : VortexScalar.from_string(String.new(col.raw_bytes(i)))
        when Arrow::Int8Array     then VortexScalar.from_i64(col.values_ptr[i].to_i64)
        when Arrow::Int16Array    then VortexScalar.from_i64(col.values_ptr[i].to_i64)
        when Arrow::Int32Array    then VortexScalar.from_i64(col.values_ptr[i].to_i64)
        when Arrow::Int64Array    then VortexScalar.from_i64(col.values_ptr[i])
        when Arrow::UInt8Array    then VortexScalar.from_u64(col.values_ptr[i].to_u64)
        when Arrow::UInt16Array   then VortexScalar.from_u64(col.values_ptr[i].to_u64)
        when Arrow::UInt32Array   then VortexScalar.from_u64(col.values_ptr[i].to_u64)
        when Arrow::UInt64Array   then VortexScalar.from_u64(col.values_ptr[i])
        when Arrow::Float32Array  then VortexScalar.from_f32(col.values_ptr[i])
        when Arrow::Float64Array  then VortexScalar.from_f64(col.values_ptr[i])
        else                           VortexScalar.null
        end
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

      private def f16_to_f32(bits : UInt16) : Float32
        sign = (bits.to_u32 >> 15) & 1_u32
        exp = (bits.to_u32 >> 10) & 0x1F_u32
        mant = bits.to_u32 & 0x3FF_u32
        f32_bits = if exp == 0_u32
                     if mant == 0_u32
                       sign << 31
                     else
                       e = -14
                       m = mant
                       while (m & 0x400_u32) == 0_u32
                         m <<= 1
                         e -= 1
                       end
                       m &= 0x3FF_u32
                       (sign << 31) | (((e + 127).to_u32) << 23) | (m << 13)
                     end
                   elsif exp == 31_u32
                     (sign << 31) | (0xFF_u32 << 23) | (mant << 13)
                   else
                     (sign << 31) | (((exp + 112_u32) & 0xFF_u32) << 23) | (mant << 13)
                   end
        f32_bits.unsafe_as(Float32)
      end

      private def copy_slice(src : Bytes) : Bytes
        return Bytes.empty if src.empty?
        Bytes.new(src.size).tap { |dst| src.copy_to(dst) }
      end
    end
  end
end

require "./encodings"
require "./onpair"
require "./pivco"
require "./variant"

module Arrow
  module Vortex
    # Wire ID for OnPair dictionary-compressed string arrays (`Footer.array_specs`).
    ENC_ONPAIR = "vortex.onpair"
    # Wire ID for integers and decimals stored in a narrower type (`Footer.array_specs`).
    ENC_WIDEN = "vortex.widen"
    # Wire ID for canonical fixed-width binary arrays (`Footer.array_specs`).
    ENC_FIXED_SIZE_BINARY = "vortex.fixed_size_binary"
    # Wire ID for canonical map arrays (`Footer.array_specs`).
    ENC_MAP = "vortex.map"
    # Wire ID for canonical union arrays (`Footer.array_specs`).
    ENC_UNION = "vortex.union"
    # Wire ID for canonical variant arrays (`Footer.array_specs`).
    ENC_VARIANT = "vortex.variant"
    # Wire ID for variants in the Parquet binary layout (`Footer.array_specs`).
    ENC_PARQUET_VARIANT = "vortex.parquet.variant"
    # Wire ID for decimals split into one signed and several unsigned parts (`Footer.array_specs`).
    ENC_DECIMAL_BYTE_PARTS_V2 = "vortex.decimal_byte_parts.v2"
    # Wire ID for bit-packed integers with one bit width per block (`Footer.array_specs`).
    ENC_FL_BITPACKED_V2 = "fastlanes.bitpacked.v2"
    # Wire ID for frame-of-reference integers with one reference per block (`Footer.array_specs`).
    ENC_FL_FOR_V2 = "fastlanes.for.v2"
    # Wire ID for boolean arrays with separately stored exceptions (`Footer.array_specs`).
    ENC_PATCHED_BOOL = "vortex.patched.bool"
    # Wire ID for integer arrays with separately stored exceptions (`Footer.array_specs`).
    ENC_PATCHED_INTEGER = "vortex.patched.integer"
    # Wire ID for floating-point arrays with separately stored exceptions (`Footer.array_specs`).
    ENC_PATCHED_FLOAT = "vortex.patched.float"
    # Wire ID for concatenated arithmetic sequences (`Footer.array_specs`).
    ENC_PIECEWISE_SEQUENCE = "vortex.piecewise-sequence"
    # Wire ID for numbers split into a bin id and an offset into the bin (`Footer.array_specs`).
    ENC_BINNED = "vortex.binned"
    # Wire ID for wavelet-tree compressed bytes and booleans (`Footer.array_specs`).
    ENC_PIVCO = "vortex.pivco"
    # Wire ID for Elias-Fano encoded sorted integers (`Footer.array_specs`).
    ENC_ELIAS_FANO = "vortex.elias_fano"
    # Wire ID for small integers stored as runs of one bits (`Footer.array_specs`).
    ENC_UNARY = "vortex.unary"

    module Codec
      # Everything a decoder needs besides the node itself.
      private record Source, registry : EncodingRegistry, buffers : Array(Bytes), pool : Arrow::MemoryPool do
        def decode(node : ArrayNode, dtype : DType, len : Int32) : Arrow::ColumnArray
          Codec.decode_node(node, dtype, len, registry, buffers, pool)
        end

        # Decodes the `count` rows of a child that start at `start`.
        def slice(node : ArrayNode, dtype : DType, len : Int32, start : Int32, count : Int32) : Arrow::ColumnArray
          return decode(node, dtype, len) if start == 0 && count == len
          raise Error.new("Vortex rows #{start}..#{start.to_i64 + count} exceed #{len}") if start < 0 || count < 0 || start.to_i64 + count > len
          if part = Codec.decode_node_slice(node, dtype, len, start, count, registry, buffers, pool)
            return part
          end
          full = decode(node, dtype, len)
          begin
            full.slice(start, count)
          ensure
            full.release
          end
        end

        # Decodes the rows `picks` of a child.
        def pick(node : ArrayNode, dtype : DType, len : Int32, picks : Array(UInt32)) : Arrow::ColumnArray
          raise Error.new("Vortex row #{picks.max} exceeds #{len}") if !picks.empty? && picks.max >= len
          selection = Arrow::SelectionVector.from_indices(picks, pool: pool)
          begin
            Codec.decode_node_rows(node, dtype, len, picks, selection, registry, buffers, pool)
          ensure
            selection.release
          end
        end
      end

      # :nodoc:
      def decode_node_slice(node : ArrayNode, dtype : DType, len : Int32, start : Int32, count : Int32, registry : EncodingRegistry, buffers : Array(Bytes), pool : Arrow::MemoryPool) : Arrow::ColumnArray?
        try_decode_node_slice(node, dtype, len, start, count, registry, buffers, pool)
      end

      # :nodoc:
      def decode_node_rows(node : ArrayNode, dtype : DType, len : Int32, picks : Array(UInt32), selection : Arrow::SelectionVector, registry : EncodingRegistry, buffers : Array(Bytes), pool : Arrow::MemoryPool) : Arrow::ColumnArray
        decode_child_rows(node, dtype, len, registry, buffers, pool, picks, selection)
      end

      # Decodes the encodings and logical types added to Vortex after 0.76.
      private def decode_extended(
        enc_id : String,
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        src : Source,
      ) : Arrow::ColumnArray
        case enc_id
        when ENC_ONPAIR                then decode_onpair(meta, children, node_bufs, dtype, len, src)
        when ENC_WIDEN                 then decode_widen(meta, children, dtype, len, src)
        when ENC_FIXED_SIZE_BINARY     then decode_fixed_size_binary(meta, children, node_bufs, dtype, len, src)
        when ENC_MAP                   then decode_map(children, dtype, len, src)
        when ENC_UNION                 then decode_union(children, dtype, len, src)
        when ENC_VARIANT               then decode_variant(meta, children, dtype, len, src)
        when ENC_PARQUET_VARIANT       then decode_parquet_variant(meta, children, dtype, len, src)
        when ENC_DECIMAL_BYTE_PARTS_V2 then decode_decimal_byte_parts_v2(meta, children, dtype, len, src)
        when ENC_FL_BITPACKED_V2       then decode_fl_bitpacked_v2(meta, children, node_bufs, dtype, len, src)
        when ENC_FL_FOR_V2             then decode_fl_for_v2(meta, children, dtype, len, src)
        when ENC_PATCHED_BOOL, ENC_PATCHED_INTEGER, ENC_PATCHED_FLOAT
          decode_patched(meta, children, dtype, len, src)
        when ENC_PIECEWISE_SEQUENCE then decode_piecewise_sequence(meta, children, dtype, len, src)
        when ENC_BINNED             then decode_binned(meta, children, node_bufs, dtype, len, src)
        when ENC_PIVCO              then decode_pivco(meta, children, node_bufs, dtype, len, src)
        when ENC_ELIAS_FANO         then decode_elias_fano(meta, children, dtype, len, src)
        when ENC_UNARY              then decode_unary(meta, node_bufs, dtype, len, src)
        else                             raise UnsupportedError.new("Unsupported Vortex array encoding: #{enc_id}")
        end
      end

      # Reads the varint fields of a metadata message, indexed by field number.
      private def meta_varints(meta : Bytes) : StaticArray(UInt64, 16)
        fields = StaticArray(UInt64, 16).new(0_u64)
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          if 0 < f < fields.size && w == ::Protobuf::WIRE_VARINT
            fields[f] = r.read_varint
          else
            r.skip(w)
          end
        end
        fields
      end

      private def ptype_of(value : UInt64) : PType
        PType.from_value?(value) || raise Error.new("Unknown Vortex primitive type #{value}")
      end

      private def primitive_ptype(dtype : DType, enc_id : String) : PType
        stor = dtype.storage_dtype
        ptype = stor.ptype if stor.tag.primitive?
        ptype || raise Error.new("#{enc_id} cannot hold #{dtype.tag}")
      end

      private def integer_ptype(dtype : DType, enc_id : String) : PType
        ptype = primitive_ptype(dtype, enc_id)
        raise Error.new("#{enc_id} cannot hold #{ptype}") unless ptype.integer?
        ptype
      end

      private def validity_of(child : ArrayNode?, len : Int32, src : Source) : Arrow::ValidityBitmap?
        decode_validity_child(child, len, src.registry, src.buffers, src.pool)
      end

      # Builds an array of the integer or float type `ptype` from the low bits of the yielded values.
      private def build_from_bits(
        ptype : PType,
        dt : Arrow::DataType,
        len : Int32,
        validity : Arrow::ValidityBitmap?,
        pool : Arrow::MemoryPool,
        & : Int32 -> UInt64
      ) : Arrow::ColumnArray
        buf = case ptype.byte_width
              when 1 then fill_buffer(UInt8, len, pool) { |dst| len.times { |i| dst[i] = (yield i).to_u8! } }
              when 2 then fill_buffer(UInt16, len, pool) { |dst| len.times { |i| dst[i] = (yield i).to_u16! } }
              when 4 then fill_buffer(UInt32, len, pool) { |dst| len.times { |i| dst[i] = (yield i).to_u32! } }
              else        fill_buffer(UInt64, len, pool) { |dst| len.times { |i| dst[i] = yield i } }
              end
        primitive_from_buffer(ptype, dt, buf, len, validity)
      rescue ex
        validity.try(&.release)
        raise ex
      end

      private def decode_widen(meta : Bytes, children : Array(ArrayNode), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        child_ptype : PType? = nil
        precision : UInt8? = nil
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then child_ptype = ptype_of(r.read_varint)
          when 2 then precision = r.read_varint.to_u8
          else        r.skip(w)
          end
        end
        stor = dtype.storage_dtype
        if stor.tag.decimal?
          narrow = precision || raise Error.new("vortex.widen below a decimal names no precision")
          raise Error.new("vortex.widen narrows precision #{narrow} to #{stor.decimal_precision}") if narrow > stor.decimal_precision
          with_children do |owned|
            owned << (child = src.decode(children[0], DType.decimal(narrow, stor.decimal_scale, dtype.nullable?), len))
            dt = dtype.to_data_type
            validity = child.validity.try(&.retain)
            case child
            when Arrow::Int256Array then Arrow::Int256Array.new(child.values.retain, len, validity, dt)
            when Arrow::Decimal128Array
              next build_decimals(dt, len, validity, src.pool) { |i| child.values_ptr[i] } if dt.kind.decimal256?
              Arrow::Decimal128Array.new(child.values.retain, len, validity, dt)
            else raise Error.new("vortex.widen of a #{child.class}")
            end
          end
        else
          ptype = integer_ptype(dtype, ENC_WIDEN)
          narrow = child_ptype || raise Error.new("vortex.widen names no child type")
          unless narrow.integer? && narrow.byte_width <= ptype.byte_width && (narrow.unsigned_int? || ptype.signed_int?)
            raise Error.new("vortex.widen cannot widen #{narrow} to #{ptype}")
          end
          with_children do |owned|
            owned << (child = src.decode(children[0], DType.primitive(narrow, dtype.nullable?), len))
            build_from_bits(ptype, dtype.to_data_type, len, child.validity.try(&.retain), src.pool) { |i| read_u64_at(child, i) }
          end
        end
      end

      private def decode_fixed_size_binary(meta : Bytes, children : Array(ArrayNode), node_bufs : Array(Bytes), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        raise Error.new("#{ENC_FIXED_SIZE_BINARY} cannot hold #{dtype.tag}") unless dtype.storage_dtype.tag.fixed_size_binary?
        dt = dtype.to_data_type
        width = dt.fixed_byte_width
        raw = node_bufs[0]? || Bytes.empty
        size = width.to_i64 * len
        require_bytes(raw, size, "fixed-size binary")
        validity = meta_varints(meta)[1] != 0 ? validity_of(children[0], len, src) : nil
        begin
          values = fill_buffer(UInt8, len, src.pool, width: width) { |dst| dst.copy_from(raw.to_unsafe, size) }
        rescue ex
          validity.try(&.release)
          raise ex
        end
        Arrow::FixedSizeBinaryArray.new(values, len, validity, dt)
      end

      private def map_list_dtype(dtype : DType) : DType
        stor = dtype.storage_dtype
        raise Error.new("#{ENC_MAP} cannot hold #{dtype.tag}") unless stor.tag.map?
        DType.list(stor.element_dtype.not_nil!, stor.nullable?)
      end

      # :nodoc:
      # Turns the `len + 1` list offsets `raw` into Int32 offsets that start at 0, and returns
      # the range of the `available` elements that they cover.
      def rebase_offsets(raw : Arrow::ColumnArray, len : Int32, available : Int64, pool : Arrow::MemoryPool) : {Int64, Int64, Arrow::AlignedBuffer}
        first = read_int_at(raw, 0)
        previous = first
        offsets = fill_buffer(Int32, len + 1, pool) do |dst|
          (len + 1).times do |i|
            offset = read_int_at(raw, i)
            raise Error.new("Vortex list offset #{offset} out of order or beyond #{available} elements") unless 0 <= previous <= offset <= available
            dst[i] = (offset - first).to_i32
            previous = offset
          end
        end
        {first, previous, offsets}
      end

      private def decode_map(children : Array(ArrayNode), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        map_from_list(src.decode(children[0], map_list_dtype(dtype), len), dtype)
      end

      # Turns `list` (owned), a list of `{key, value}` structs, into a map array.
      private def map_from_list(list : Arrow::ColumnArray, dtype : DType) : Arrow::MapArray
        rows = list.as(Arrow::ListArray)
        entries = rows.values.as(Arrow::StructArray)
        Arrow::MapArray.new(rows.offsets.retain, entries.retain, rows.length, rows.validity.try(&.retain), rows.offset, dtype.to_data_type)
      ensure
        list.release
      end

      private def decode_union(children : Array(ArrayNode), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        stor = dtype.storage_dtype
        raise Error.new("#{ENC_UNION} cannot hold #{dtype.tag}") unless stor.tag.union?
        # Readers ignore children that a later version of the format may add.
        count = stor.field_dtypes.size
        raise Error.new("Vortex union has #{children.size} children for #{count} variants") if children.size < count + 1
        with_children do |owned|
          owned << (tags = src.decode(children[0], DType.primitive(PType::U8, stor.nullable?), len))
          stor.field_dtypes.each_with_index { |type, i| owned << src.decode(children[i + 1], type, len) }
          ids = StaticArray(Int16, 256).new(-1_i16)
          arrow_ids = stor.arrow_type_ids
          stor.union_type_ids.each_with_index { |id, i| ids[id] = arrow_ids[i].to_i16 }
          type_ids = fill_buffer(Int8, len, src.pool) do |dst|
            source = tags.as(Arrow::UInt8Array).values_ptr
            len.times do |i|
              id = tags.null?(i) ? (arrow_ids[stor.null_variant]? || -1_i8).to_i16 : ids[source[i]]
              raise Error.new("Vortex union row #{i} has unknown type id #{source[i]}") if id < 0
              dst[i] = id.to_i8
            end
          end
          nulls = tags.validity.try(&.retain) if tags.null_count > 0
          build_union(stor, dtype, type_ids, owned[1..].map(&.retain.as(Arrow::ColumnArray)), len, nulls, src.pool)
        end
      end

      # Makes a sparse union of its `type_ids` and `children`, all owned, and turns the rows that
      # `validity` marks into nulls.
      private def build_union(stor : DType, dtype : DType, type_ids : Arrow::AlignedBuffer, children : Array(Arrow::ColumnArray), len : Int32, validity : Arrow::ValidityBitmap?, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        dt = dtype.to_data_type
        begin
          stor.arrow_variants.each_with_index { |type, i| children[i] = relabel(children[i], type.to_data_type) }
          union = Arrow::UnionArray.new(type_ids, children, len, dt)
        rescue ex
          type_ids.release
          children.each(&.release)
          validity.try(&.release)
          raise ex
        end
        attach_validity(union, validity, pool)
      end

      # Turns the rows of `union` that `validity` marks into nulls of its first nullable variant.
      # Takes ownership of both.
      private def null_union_rows(union : Arrow::UnionArray, validity : Arrow::ValidityBitmap, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        dt = union.data_type
        variant = (dt.child_fields || [] of Arrow::Field).index(&.nullable?)
        ids = dt.union_type_ids
        raise Error.new("Vortex union #{dt} has nulls, but no nullable variant") unless variant && ids
        len = union.length
        Arrow::Handles.collect do |handles|
          type_ids = handles.add(fill_buffer(Int8, len, pool) { |dst| len.times { |i| dst[i] = validity.valid?(i) ? union.type_ids_ptr[i] : ids[variant] } })
          children = union.children.map_with_index do |child, i|
            next handles.add(child.retain).as(Arrow::ColumnArray) if i != variant
            # The nulls of a nested union are those of its own variants already.
            own = child.is_a?(Arrow::UnionArray) ? nil : child.validity
            nulls = Arrow::ValidityBitmap.combine(own, validity, pool)
            handles.add(attach_validity(child.retain, nulls, pool)).as(Arrow::ColumnArray)
          end
          Arrow::UnionArray.new(type_ids, children, len, dt)
        end
      ensure
        union.release
        validity.release
      end

      # :nodoc:
      # The variants of `union`, one value per row, null where another variant is selected.
      def split_union(union : Arrow::UnionArray, pool : Arrow::MemoryPool) : Array(Arrow::ColumnArray)
        sparse = union.mode.sparse? ? union.retain : sparse_union(union, pool)
        columns = [] of Arrow::ColumnArray
        begin
          sparse.children.each_with_index do |child, k|
            # These have no nulls of their own to add to.
            if child.is_a?(Arrow::UnionArray) || child.is_a?(Arrow::RunEndEncodedArray) || child.is_a?(Arrow::NullColumnArray)
              columns << child.slice(0, union.length)
              next
            end
            rows = child.slice(0, union.length)
            begin
              selected = Array(Bool).new(union.length) { |i| rows.valid?(i) && union.child_index(i) == k }
              mask = Arrow::ValidityBitmap.from_bools(selected, pool: pool)
            rescue ex
              rows.release
              raise ex
            end
            columns << attach_validity(rows, mask, pool)
          end
          columns
        rescue ex
          columns.each(&.release)
          raise ex
        ensure
          sparse.release
        end
      end

      # Every row of a constant union holds the same value in the column of its variant.
      private def decode_constant_union(sc : VortexScalar, dtype : DType, len : Int32, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        stor = dtype.storage_dtype
        raise Error.new("Vortex union constant holds a #{sc.kind} scalar") unless sc.kind.union?
        variant = stor.union_type_ids.index(sc.u64_val) || raise Error.new("Vortex union constant has unknown type id #{sc.u64_val}")
        fill_union(stor, dtype, variant, len, pool) { |type| decode_constant_from_scalar(sc.list_val[0], type, len, pool) }
      end

      # A union of nulls, or of zeros if it cannot have nulls.
      private def unselected_union(dtype : DType, len : Int32, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        raise UnsupportedError.new("Arrow has no null for a union without variants") if dtype.field_dtypes.empty? && len > 0
        fill_union(dtype, dtype, dtype.null_variant, len, pool) do |type|
          decode_unselected(dtype.nullable? ? type.as_nullable : type, len, pool)
        end
      end

      # A union of `len` rows of `variant`, whose values the block returns.
      private def fill_union(stor : DType, dtype : DType, variant : Int32, len : Int32, pool : Arrow::MemoryPool, & : DType -> Arrow::ColumnArray) : Arrow::ColumnArray
        columns = [] of Arrow::ColumnArray
        begin
          stor.field_dtypes.each_with_index { |type, i| columns << (i == variant ? yield(type) : decode_unselected(type, len, pool)) }
          id = stor.arrow_type_ids[variant]? || 0_i8
          type_ids = fill_buffer(Int8, len, pool) { |dst| Slice.new(dst, len).fill(id) }
        rescue ex
          columns.each(&.release)
          raise ex
        end
        build_union(stor, dtype, type_ids, columns, len, nil, pool)
      end

      # The values of a union child that no row selects: nulls, or zeros where the child has none.
      private def decode_unselected(dtype : DType, len : Int32, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        return decode_constant_from_scalar(VortexScalar.null, dtype, len, pool) if dtype.nullable?
        stor = dtype.storage_dtype
        return rewrap_data_type(decode_unselected(stor, len, pool), dtype.to_data_type) if dtype.uuid?
        case
        when stor.tag.utf8? || stor.tag.binary?
          decode_constant_from_scalar(VortexScalar.from_bytes(Bytes.empty), dtype, len, pool)
        when stor.tag.struct?
          with_children do |owned|
            stor.field_dtypes.each { |field| owned << decode_unselected(field, len, pool) }
            Arrow::StructArray.new(stor.field_names.dup, owned.map(&.retain.as(Arrow::ColumnArray)), len, nil, dtype.to_data_type)
          end
        else
          build_all_null_array(stor, dtype.to_data_type, len, nil, pool)
        end
      end

      private def decode_decimal_byte_parts_v2(meta : Bytes, children : Array(ArrayNode), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        raise Error.new("#{ENC_DECIMAL_BYTE_PARTS_V2} cannot hold #{dtype.tag}") unless dtype.storage_dtype.tag.decimal?
        msp_ptype = PType::U8
        lower = [] of PType
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then msp_ptype = ptype_of(r.read_varint)
          when 2
            if w == ::Protobuf::WIRE_LEN
              packed = Proto::Reader.new(r.read_bytes)
              until packed.eof?
                lower << ptype_of(packed.read_varint)
              end
            else
              lower << ptype_of(r.read_varint)
            end
          else r.skip(w)
          end
        end
        raise Error.new("Vortex decimal has a #{msp_ptype} most significant part") unless msp_ptype.signed_int?
        unless 1 <= lower.size <= 3 && lower.all?(&.u64?)
          raise Error.new("Vortex decimal has unknown lower parts #{lower}")
        end
        with_children do |owned|
          owned << (msp = src.decode(children[0], DType.primitive(msp_ptype, dtype.nullable?), len))
          lower.size.times { |k| owned << src.decode(children[k + 1], DType.primitive(PType::U64, false), len) }
          build_decimals(dtype.to_data_type, len, msp.validity.try(&.retain), src.pool) do |i|
            value = Arrow::Int256.new(read_int_at(msp, i))
            lower.size.times do |k|
              part = owned[k + 1].as(Arrow::UInt64Array).values_ptr[i]
              value = Arrow::Int256.new((value.hi << 64) | (value.lo >> 64).to_i128!, (value.lo << 64) | part)
            end
            value
          end
        end
      end

      private def decode_fl_bitpacked_v2(meta : Bytes, children : Array(ArrayNode), node_bufs : Array(Bytes), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        fields = meta_varints(meta)
        offset = fields[1].to_i32
        raise Error.new("#{ENC_FL_BITPACKED_V2} offset #{offset} is beyond the first block") if offset >= FastLanes::CHUNK
        patches : PatchesMeta? = nil
        r = Proto::Reader.new(meta)
        r.each_field { |f, w| f == 3 ? (patches = PatchesMeta.from_proto(r.read_bytes)) : r.skip(w) }

        ptype = integer_ptype(dtype, ENC_FL_BITPACKED_V2)
        blocks = ((offset.to_i64 + len + FastLanes::CHUNK - 1) // FastLanes::CHUNK).to_i32
        packed = node_bufs[0]? || Bytes.empty
        with_children do |owned|
          owned << (bounds = src.decode(children[0], DType.primitive(ptype_of(fields[2]), false), blocks + 1))
          buf = case ptype.byte_width
                when 1 then unpack_fl_blocks(UInt8, packed, bounds, blocks, offset, len, src.pool)
                when 2 then unpack_fl_blocks(UInt16, packed, bounds, blocks, offset, len, src.pool)
                when 4 then unpack_fl_blocks(UInt32, packed, bounds, blocks, offset, len, src.pool)
                else        unpack_fl_blocks(UInt64, packed, bounds, blocks, offset, len, src.pool)
                end
          patch_children = (p = patches) ? (p.chunk_offsets_ptype ? 3 : 2) : 0
          validity = begin
            fields[4] != 0 ? validity_of(children[1 + patch_children], len, src) : nil
          rescue ex
            buf.release
            raise ex
          end
          arr = primitive_from_buffer(ptype, dtype.to_data_type, buf, len, validity)
          next arr unless p
          decode_and_apply_patches(arr, children, 1, p, dtype, len, src.registry, src.buffers, src.pool, preserve_validity: true, chunked: true)
        end
      end

      # Unpacks blocks of 1024 values whose byte boundaries are `bounds`; the span of a block
      # gives its bit width.
      private def unpack_fl_blocks(t : T.class, packed : Bytes, bounds : Arrow::ColumnArray, blocks : Int32, offset : Int32, len : Int32, pool : Arrow::MemoryPool) : Arrow::AlignedBuffer forall T
        fill_buffer(T, len, pool) do |dst|
          whole = uninitialized StaticArray(T, 1024)
          start = blocks == 0 ? 0 : read_int_at(bounds, 0).to_i32
          blocks.times do |b|
            stop = read_int_at(bounds, b + 1).to_i32
            unless 0 <= start <= stop <= packed.size && (stop - start) % 128 == 0 && stop - start <= sizeof(T) * 1024
              raise Error.new("Vortex bit-packed block spans bytes #{start}..#{stop} of #{packed.size}")
            end
            width = (stop - start) // 128
            from = Math.max(offset - b * FastLanes::CHUNK, 0)
            at = Math.max(b * FastLanes::CHUNK - offset, 0)
            take = Math.min(FastLanes::CHUNK - from, len - at)
            if width == 0
              Slice.new(dst + at, take).fill(T.zero)
            elsif take == FastLanes::CHUNK
              FastLanes.unpack_chunk(packed, start, width, T, Slice.new(dst + at, take))
            else
              FastLanes.unpack_chunk(packed, start, width, T, whole.to_slice)
              (dst + at).copy_from(whole.to_unsafe + from, take)
            end
            start = stop
          end
        end
      end

      private def decode_fl_for_v2(meta : Bytes, children : Array(ArrayNode), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        offset = meta_varints(meta)[1].to_i32
        raise Error.new("#{ENC_FL_FOR_V2} offset #{offset} is beyond the first block") if offset >= FastLanes::CHUNK
        ptype = integer_ptype(dtype, ENC_FL_FOR_V2)
        blocks = ((offset.to_i64 + len + FastLanes::CHUNK - 1) // FastLanes::CHUNK).to_i32
        with_children do |owned|
          owned << (deltas = src.decode(children[0], dtype, len))
          owned << (refs = src.decode(children[1], DType.primitive(ptype, false), blocks))
          case ptype.byte_width
          when 1 then add_block_references(UInt8, deltas, refs, offset, len)
          when 2 then add_block_references(UInt16, deltas, refs, offset, len)
          when 4 then add_block_references(UInt32, deltas, refs, offset, len)
          else        add_block_references(UInt64, deltas, refs, offset, len)
          end
          deltas.retain
        end
      end

      private def add_block_references(t : T.class, deltas : Arrow::ColumnArray, refs : Arrow::ColumnArray, offset : Int32, len : Int32) : Nil forall T
        values = raw_prim_ptr(deltas).as(Pointer(T))
        bases = raw_prim_ptr(refs).as(Pointer(T))
        i = 0
        while i < len
          block = (offset + i) // FastLanes::CHUNK
          stop = Math.min((block + 1) * FastLanes::CHUNK - offset, len)
          base = bases[block]
          while i < stop
            values[i] = values[i] &+ base
            i += 1
          end
        end
      end

      private def decode_patched(meta : Bytes, children : Array(ArrayNode), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        patches : PatchesMeta? = nil
        operation : UInt64? = nil
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then patches = PatchesMeta.from_proto(r.read_bytes)
          when 2 then operation = r.read_varint
          else        r.skip(w)
          end
        end
        raise Error.new("Vortex patched array has unknown operation #{operation.inspect}") if operation != 0
        p = patches || raise Error.new("Vortex patched array names no patches")
        count = p.len.to_i32
        first_block = p.offset // FastLanes::CHUNK
        shift = (p.offset % FastLanes::CHUNK).to_i32
        blocks = ((shift.to_i64 + len + FastLanes::CHUNK - 1) // FastLanes::CHUNK).to_i32
        if p.chunk_offsets_len != blocks || first_block.to_u64 > UInt64::MAX // FastLanes::CHUNK || (p.offset_within_chunk || 0) != 0
          raise Error.new("Vortex patches for #{len} rows have #{p.chunk_offsets_len} chunk offsets")
        end
        offsets_ptype = p.chunk_offsets_ptype || raise Error.new("Vortex patched array has no chunk offsets")

        base = src.decode(children[0], dtype, len)
        with_children do |owned|
          pairs = Array({Int32, Int32}).new(count)
          begin
            owned << (indices = src.decode(children[1], DType.primitive(p.indices_ptype, false), count))
            owned << (values = src.decode(children[2], dtype, count))
            owned << (offsets = src.decode(children[3], DType.primitive(offsets_ptype, false), blocks))
            previous = -1
            blocks.times do |b|
              from = read_int_at(offsets, b).to_i32
              to = b + 1 < blocks ? read_int_at(offsets, b + 1).to_i32 : count
              raise Error.new("Vortex patch chunk #{b} spans #{from}..#{to} of #{count}") if from < 0 || from > to || to > count || (b == 0 && from != 0)
              (from...to).each do |k|
                index = read_int_at(indices, k)
                row = b.to_i64 * FastLanes::CHUNK + index - shift
                unless 0 <= index < FastLanes::CHUNK && previous < row < len
                  raise Error.new("Vortex patch index #{row} out of order or beyond #{len} rows")
                end
                pairs << {k, row.to_i32}
                previous = row
              end
            end
          rescue ex
            base.release
            raise ex
          end
          apply_patches(base, values, pairs, len, src.pool)
        end
      end

      private def decode_piecewise_sequence(meta : Bytes, children : Array(ArrayNode), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        raise Error.new("#{ENC_PIECEWISE_SEQUENCE} cannot hold #{dtype.tag}") unless primitive_ptype(dtype, ENC_PIECEWISE_SEQUENCE).i64?
        count = meta_varints(meta)[1].to_i32
        i64 = DType.primitive(PType::I64, false)
        with_children do |owned|
          owned << (starts = src.decode(children[0], i64, count))
          owned << (lengths = src.decode(children[1], DType.primitive(PType::U64, false), count))
          owned << (steps = src.decode(children[2], i64, count))
          buf = fill_buffer(Int64, len, src.pool) do |dst|
            row = 0
            count.times do |k|
              size = read_u64_at(lengths, k)
              raise Error.new("Vortex sequence pieces hold more than #{len} values") if size > (len - row).to_u64
              value = read_int_at(starts, k)
              step = read_int_at(steps, k)
              size.times do
                dst[row] = value
                value = value &+ step
                row += 1
              end
            end
            raise Error.new("Vortex sequence pieces hold #{row} values, expected #{len}") if row != len
          end
          Arrow::Int64Array.new(buf, len, nil, dtype.to_data_type)
        end
      end

      private def decode_elias_fano(meta : Bytes, children : Array(ArrayNode), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        fields = meta_varints(meta)
        ptype = integer_ptype(dtype, ENC_ELIAS_FANO)
        lower_bits = fields[1].to_i32
        raise Error.new("Vortex Elias-Fano has #{lower_bits} lower bits in #{ptype}") if lower_bits >= ptype.byte_width * 8
        buckets = fields[2].to_i32
        with_children do |owned|
          owned << (upper = src.decode(children[0], DType.primitive(PType::U64, false), buckets))
          owned << (lower = src.decode(children[1], dtype, len))
          limit = 1_u64 << lower_bits
          bucket = -1
          left = 0_u64
          values = build_from_bits(ptype, dtype.to_data_type, len, lower.validity.try(&.retain), src.pool) do |i|
            while left == 0
              bucket += 1
              raise Error.new("Vortex Elias-Fano buckets hold #{i} values, expected #{len}") if bucket >= buckets
              left = read_u64_at(upper, bucket)
            end
            left -= 1
            low = read_u64_at(lower, i)
            raise Error.new("Vortex Elias-Fano low part #{low} exceeds #{lower_bits} bits") if low >= limit && !lower.null?(i)
            (bucket.to_u64 << lower_bits) | low
          end
          if left != 0 || ((bucket + 1)...buckets).any? { |b| read_u64_at(upper, b) != 0 }
            values.release
            raise Error.new("Vortex Elias-Fano buckets hold more than #{len} values")
          end
          values
        end
      end

      private def decode_unary(meta : Bytes, node_bufs : Array(Bytes), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        fields = meta_varints(meta)
        ptype = integer_ptype(dtype, ENC_UNARY)
        offset = fields[2]
        bits = fields[1] + len
        raw = node_bufs[0]? || Bytes.empty
        raise Error.new("Vortex unary bits start at #{offset}") if offset > 7
        raise Error.new("Vortex unary buffer of #{raw.size} bytes holds fewer than #{bits} bits") if bits + offset > raw.size.to_u64 * 8
        pos = offset
        stop = offset + bits
        values = build_from_bits(ptype, dtype.to_data_type, len, nil, src.pool) do
          first = pos
          while pos < stop && raw[pos >> 3].bit(pos & 7) == 1
            pos += 1
          end
          raise Error.new("Vortex unary value has no closing bit") if pos == stop
          pos += 1
          pos - 1 - first
        end
        return values if pos == stop
        values.release
        raise Error.new("Vortex unary bits hold more than #{len} values")
      end

      private def decode_pivco(meta : Bytes, children : Array(ArrayNode), node_bufs : Array(Bytes), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        fields = meta_varints(meta)
        raise UnsupportedError.new("Unknown Vortex pivco features #{fields[6]}") if fields[6] != 0
        tree = Bytes.empty
        r = Proto::Reader.new(meta)
        r.each_field { |f, w| f == 4 ? (tree = r.read_bytes) : r.skip(w) }
        stor = dtype.storage_dtype
        unless stor.tag.bool? || stor.ptype == PType::U8
          raise Error.new("#{ENC_PIVCO} cannot hold #{stor.ptype || stor.tag}")
        end
        buf = fill_buffer(UInt8, len, src.pool) do |dst|
          PivcoReader.new(tree).decode(node_bufs[0], node_bufs[1], node_bufs[2], fields[3].to_i32, fields[2].to_i32, fields[1].to_i32, len, dst)
        end
        begin
          validity = fields[5] != 0 ? validity_of(children[0], len, src) : nil
        rescue ex
          buf.release
          raise ex
        end
        return Arrow::UInt8Array.new(buf, len, validity, dtype.to_data_type) unless stor.tag.bool?
        begin
          Arrow::BooleanArray.new(bits_from_bytes(buf.to_slice[0, len], src.pool), validity, len)
        rescue ex
          validity.try(&.release)
          raise ex
        ensure
          buf.release
        end
      end

      # Packs one byte per value into a bitmap; every byte but 0 is true.
      private def bits_from_bytes(bytes : Bytes, pool : Arrow::MemoryPool) : Arrow::ValidityBitmap
        words = Arrow::ValidityBitmap.words_for_bits(bytes.size)
        bits = Arrow::AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
        dst = bits.data_ptr
        bytes.each_with_index { |byte, i| dst[i >> 3] |= 1_u8 << (i & 7) if byte != 0 }
        Arrow::ValidityBitmap.new(bits, 0, bytes.size)
      end

      private BINNED_LANES = 4

      private def decode_binned(meta : Bytes, children : Array(ArrayNode), node_bufs : Array(Bytes), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        fields = meta_varints(meta)
        offset = fields[1].to_i32
        block_size = fields[2].to_i32
        tz = fields[3].to_i32
        trailing = fields[9].to_i32
        ptype = primitive_ptype(dtype, ENC_BINNED)
        pow2 = fields[8] != 0
        lowers = [] of UInt64
        ebits = Bytes.empty
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 4
            if w == ::Protobuf::WIRE_LEN
              raw = r.read_bytes
              raise Error.new("Vortex binned table is truncated") if raw.size % 8 != 0
              (raw.size // 8).times { |i| lowers << IO::ByteFormat::LittleEndian.decode(UInt64, raw[i * 8, 8]) }
            else
              lowers << r.read_fixed64
            end
          when 5 then ebits = r.read_bytes
          else        r.skip(w)
          end
        end
        raise UnsupportedError.new("Unknown Vortex binned features #{fields[7]}") if fields[7] > 1
        unless 1 <= block_size <= 32_768 && offset < block_size
          raise Error.new("Vortex binned block size #{block_size} or offset #{offset} out of range")
        end
        max_tz = case ptype
                 when .f16? then 10
                 when .f32? then 23
                 when .f64? then 52
                 else            0
                 end
        raise Error.new("Vortex binned values drop #{tz} bits of #{ptype}") if tz > max_tz
        if pow2
          raise Error.new("Vortex binned power-of-two table does not fit #{ptype}") unless ptype.integer? && lowers.empty? && ebits.empty?
          lowers = Array(UInt64).new(65) { |b| b == 0 ? 0_u64 : 1_u64 << (b - 1) }
          ebits = Bytes.new(65) { |b| Math.max(b - 1, 0).to_u8 }
        elsif !(1 <= lowers.size <= 256) || lowers.size != ebits.size || ebits.any? { |e| e > 64 } || lowers.each_cons_pair.any? { |a, b| a >= b }
          raise Error.new("Vortex binned table is malformed")
        end

        id_count = (offset.to_i64 + len + trailing).to_i32
        with_children do |owned|
          owned << (ids = src.decode(children[0], DType.primitive(PType::U8, false), id_count))
          ordered = fill_buffer(UInt64, len, src.pool) do |dst|
            unpack_binned(ids.as(Arrow::UInt8Array).values_ptr, id_count, block_size, lowers.to_unsafe, ebits, node_bufs, offset, len, dst)
          end
          begin
            q = ordered.as_ptr(UInt64)
            validity = fields[6] != 0 ? validity_of(children[1], len, src) : nil
            width = ptype.byte_width * 8
            if ptype.float?
              mask = UInt64::MAX >> (64 - width + tz)
              top_bit = 1_u64 << (width - 1 - tz)
              build_from_bits(ptype, dtype.to_data_type, len, validity, src.pool) { |i| (q[i] ^ (q[i] & top_bit == 0 ? mask : top_bit)) << tz }
            else
              flip = ptype.signed_int? && !pow2 ? 1_u64 << (width - 1) : 0_u64
              build_from_bits(ptype, dtype.to_data_type, len, validity, src.pool) { |i| q[i] ^ flip }
            end
          ensure
            ordered.release
          end
        end
      end

      # Adds the residual of rows `[offset, offset + len)` to the lower bound of their bins.
      # Each block has four lanes of residuals; row `i` uses lane `i % 4`, except that the rows
      # after the last complete group of four continue lane 0.
      private def unpack_binned(
        ids : Pointer(UInt8),
        id_count : Int32,
        block_size : Int32,
        lowers : Pointer(UInt64),
        ebits : Bytes,
        node_bufs : Array(Bytes),
        offset : Int32,
        len : Int32,
        dst : Pointer(UInt64),
      ) : Nil
        return if len == 0
        check_index_range(ids, id_count, ebits.size)
        widths = ebits.to_unsafe
        lane_offsets = node_bufs[0]? || Bytes.empty
        # Writers leave the buffers out when no bin in use has residual bits.
        if lane_offsets.empty? && id_count.times.all? { |i| widths[ids[i]] == 0 }
          len.times { |i| dst[i] = lowers[ids[offset + i]] }
          return
        end
        bits = node_bufs[1]? || Bytes.empty
        blocks = (id_count.to_i64 + block_size - 1) // block_size
        require_bytes(lane_offsets, (blocks * BINNED_LANES + 1) * 4, "binned lane offset")
        (offset // block_size..(offset + len - 1) // block_size).each do |b|
          first = b * block_size
          rows = Math.min(block_size, id_count - first)
          block_ids = ids + first
          grouped = rows & ~3
          bounds = StaticArray(Int64, 5).new { |l| IO::ByteFormat::LittleEndian.decode(UInt32, lane_offsets[(b * BINNED_LANES + l) * 4, 4]).to_i64 }
          used = StaticArray(Int64, 4).new(0_i64)
          rows.times { |i| used[i < grouped ? i & 3 : 0] += widths[block_ids[i]] }
          BINNED_LANES.times do |l|
            if bounds[l] + (used[l] + 7) // 8 > bounds[l + 1] || bounds[l + 1] > bits.size - 16
              raise Error.new("Vortex binned lane #{l} of block #{b} is truncated")
            end
          end
          pos = StaticArray(Int64, 4).new { |l| bounds[l] * 8 }
          rows.times do |i|
            lane = i < grouped ? i & 3 : 0
            id = block_ids[i]
            width = widths[id]
            row = first + i - offset
            if 0 <= row < len
              dst[row] = lowers[id] &+ residual_bits(bits.to_unsafe, pos.unsafe_fetch(lane), width)
            end
            pos.unsafe_put(lane, pos.unsafe_fetch(lane) + width)
          end
        end
      end

      # Reads `width` bits at bit `pos`; nine bytes must be readable from there.
      @[AlwaysInline]
      private def residual_bits(bits : Pointer(UInt8), pos : Int64, width : UInt8) : UInt64
        return 0_u64 if width == 0
        at = bits + (pos >> 3)
        shift = pos & 7
        value = at.as(Pointer(UInt64)).value >> shift
        value |= at[8].to_u64 << (64 - shift) if shift + width > 64
        value & (UInt64::MAX >> (64 - width))
      end
    end
  end
end

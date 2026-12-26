module Arrow
  module Vortex
    # :nodoc:
    # One semi-structured value in the Parquet binary Variant encoding: a primitive kept as its
    # encoded bytes, an object, or an array. It only exists to merge the shredded columns of a
    # variant back into one value; variants without such columns are passed on as they are.
    class VariantNode
      MAX_DEPTH = 256

      NULL = VariantNode.new(Bytes[0])

      getter primitive : Bytes
      getter fields : Hash(String, VariantNode)?
      getter items : Array(VariantNode)?

      def initialize(@primitive : Bytes = Bytes.empty, @fields : Hash(String, VariantNode)? = nil, @items : Array(VariantNode)? = nil)
      end

      # Physical type ids of the primitives that shredded columns turn into.
      private enum Primitive : UInt8
        True          =  1
        False         =  2
        Int8          =  3
        Int16         =  4
        Int32         =  5
        Int64         =  6
        Double        =  7
        Decimal4      =  8
        Decimal8      =  9
        Decimal16     = 10
        Date          = 11
        TimestampTz   = 12
        Timestamp     = 13
        Float         = 14
        Binary        = 15
        String        = 16
        Time          = 17
        TimestampNsTz = 18
        TimestampNs   = 19
        Uuid          = 20
      end

      # -- Reading ------------------------------------------------------------

      # Parses the value `bytes`, whose field names are ids into `metadata`.
      def self.parse(metadata : Bytes, bytes : Bytes) : VariantNode
        Parser.new(metadata).parse(bytes)
      end

      private class Parser
        @names : Array(String)
        @depth = 0

        def initialize(metadata : Bytes)
          header = metadata[0]
          raise Error.new("Unknown Variant metadata version #{header & 0x0F}") if header & 0x0F != 1
          width = (header >> 6).to_i32 + 1
          count = uint(metadata, 1, width)
          text = 1 + (count + 2) * width
          raise Error.new("Variant metadata is truncated") if text > metadata.size
          @names = Array(String).new(count) do |i|
            from = uint(metadata, 1 + (i + 1) * width, width)
            to = uint(metadata, 1 + (i + 2) * width, width)
            String.new(metadata[text + from, to - from])
          end
          # Offsets may alias, so nested values could otherwise be visited exponentially often.
          @budget = 0
        end

        def parse(bytes : Bytes) : VariantNode
          @budget = bytes.size
          node(bytes)
        end

        private def uint(bytes : Bytes, at : Int32, width : Int32) : Int32
          value = 0_u32
          bytes[at, width].each_with_index { |byte, i| value |= byte.to_u32 << (i * 8) }
          value.to_i32
        end

        private def node(bytes : Bytes) : VariantNode
          raise Error.new("Variant is nested deeper than #{MAX_DEPTH}") if @depth >= MAX_DEPTH
          raise Error.new("Variant has more values than bytes") if @budget <= 0
          @budget -= 1
          header = bytes[0] >> 2
          case bytes[0] & 3
          when 0 then VariantNode.new(bytes[0, primitive_size(bytes, header)].dup)
          when 1 then VariantNode.new(bytes[0, 1 + header].dup)
          when 2 then object(bytes, header)
          else        array(bytes, header)
          end
        end

        private def primitive_size(bytes : Bytes, type : UInt8) : Int32
          case type
          when 0, 1, 2        then 1
          when 3              then 2
          when 4              then 3
          when 5, 11, 14      then 5
          when 6, 7           then 9
          when 8              then 6
          when 9              then 10
          when 10             then 18
          when 12, 13, 17..19 then 9
          when 15, 16         then 5 + uint(bytes, 1, 4)
          when 20             then 17
          else                     raise Error.new("Unknown Variant primitive type #{type}")
          end
        end

        private def nested(bytes : Bytes, count : Int32, offsets : Int32, width : Int32, & : Int32, VariantNode ->) : Nil
          values = offsets + (count + 1) * width
          raise Error.new("Variant is truncated") if values > bytes.size
          @depth += 1
          count.times { |i| yield i, node(bytes[(values + uint(bytes, offsets + i * width, width))..]) }
          @depth -= 1
        end

        private def object(bytes : Bytes, header : UInt8) : VariantNode
          width = (header & 3).to_i32 + 1
          id_width = (header >> 2 & 3).to_i32 + 1
          count_width = header.bit(4) == 1 ? 4 : 1
          count = uint(bytes, 1, count_width)
          ids = 1 + count_width
          raise Error.new("Variant is truncated") if count > bytes.size
          fields = Hash(String, VariantNode).new
          nested(bytes, count, ids + count * id_width, width) do |i, value|
            fields[@names[uint(bytes, ids + i * id_width, id_width)]] = value
          end
          VariantNode.new(fields: fields)
        end

        private def array(bytes : Bytes, header : UInt8) : VariantNode
          count_width = header.bit(2) == 1 ? 4 : 1
          count = uint(bytes, 1, count_width)
          raise Error.new("Variant is truncated") if count > bytes.size
          items = [] of VariantNode
          nested(bytes, count, 1 + count_width, (header & 3).to_i32 + 1) { |_, value| items << value }
          VariantNode.new(items: items)
        end
      end

      # -- Merging shredded columns ---------------------------------------------

      # Merges row `row` of a `value` / `typed_value` column pair as laid out by Parquet.
      # Returns `nil` where both are null, which means that the value is missing.
      def self.from_parquet(metadata : Bytes, value : Arrow::ColumnArray?, typed : Arrow::ColumnArray?, dtype : DType?, row : Int32) : VariantNode?
        rest = parse(metadata, value.as(Arrow::BinaryViewArray).raw_bytes(row)) if value && !value.null?(row)
        return rest unless typed && dtype && !typed.null?(row)
        case
        when dtype.tag.struct?
          object = typed.as(Arrow::StructArray)
          fields = Hash(String, VariantNode).new
          dtype.field_names.each_with_index do |name, i|
            if field = from_parquet_group(metadata, object.child(i), dtype.field_dtypes[i], row)
              fields[name] = field
            end
          end
          rest.try(&.fields).try(&.each { |name, field| fields[name] = field unless fields.has_key?(name) })
          new(fields: fields)
        when list?(dtype)
          element = dtype.element_dtype.not_nil!
          new(items: list_items(typed, row) { |values, i| from_parquet_group(metadata, values, element, i) })
        else
          from_scalar(typed, dtype, row)
        end
      ensure
        Arrow.keep_alive(value)
      end

      private def self.from_parquet_group(metadata : Bytes, group : Arrow::ColumnArray, dtype : DType, row : Int32) : VariantNode?
        raise Error.new("Shredded Variant field is a #{dtype.tag}, not a struct") unless group.is_a?(Arrow::StructArray)
        return nil if group.null?(row)
        value = dtype.field_names.index("value").try { |i| group.child(i) }
        typed = dtype.field_names.index("typed_value")
        from_parquet(metadata, value, typed.try { |i| group.child(i) }, typed.try { |i| dtype.field_dtypes[i] }, row)
      end

      # Merges row `row` of a typed column over `rest`, the value stored outside that column.
      def self.from_typed(rest : VariantNode?, column : Arrow::ColumnArray, dtype : DType, row : Int32) : VariantNode?
        return rest if column.null?(row)
        case
        when dtype.tag.variant?
          pair = column.as(Arrow::StructArray)
          value = pair.child(1)
          # The value is missing where a shredded column holds all of it.
          return rest if value.null?(row)
          parse(pair.child(0).as(Arrow::BinaryViewArray).raw_bytes(row), value.as(Arrow::BinaryViewArray).raw_bytes(row))
        when dtype.tag.struct?
          fields = rest.try(&.fields).try(&.dup) || Hash(String, VariantNode).new
          dtype.field_names.each_with_index do |name, i|
            if field = from_typed(fields[name]?, column.as(Arrow::StructArray).child(i), dtype.field_dtypes[i], row)
              fields[name] = field
            end
          end
          new(fields: fields)
        when list?(dtype)
          element = dtype.element_dtype.not_nil!
          known = rest.try(&.items)
          first = list_range(column, row)[1]
          new(items: list_items(column, row) { |values, i| from_typed(known.try(&.[i - first]?), values, element, i) })
        else
          from_scalar(column, dtype, row)
        end
      ensure
        Arrow.keep_alive(value)
      end

      # A fixed-size list of 16 bytes below the UUID extension is one value.
      private def self.list?(dtype : DType) : Bool
        !dtype.uuid? && (dtype.storage_dtype.tag.list? || dtype.storage_dtype.tag.fixed_size_list?)
      end

      private def self.list_items(column : Arrow::ColumnArray, row : Int32, &) : Array(VariantNode)
        values, from, to = list_range(column, row)
        (from...to).map { |i| (yield values, i) || NULL }
      end

      private def self.list_range(column : Arrow::ColumnArray, row : Int32) : {Arrow::ColumnArray, Int32, Int32}
        case column
        when Arrow::ListArray, Arrow::FixedSizeListArray
          from, to = column.value_range(row)
          {column.values, from, to}
        else
          raise Error.new("Variant list decoded to #{column.class}")
        end
      end

      private def self.from_scalar(column : Arrow::ColumnArray, dtype : DType, row : Int32) : VariantNode
        case column
        when Arrow::BooleanArray then plain(column.raw_value(row) ? Primitive::True : Primitive::False)
        when Arrow::Int8Array    then number(Primitive::Int8, column.values_ptr[row])
        when Arrow::Int16Array   then number(Primitive::Int16, column.values_ptr[row])
        when Arrow::Int32Array
          case dtype.ext_id
          when EXT_DATE then number(Primitive::Date, column.values_ptr[row])
          when EXT_TIME then number(Primitive::Time, micros(column.values_ptr[row].to_i64, dtype))
          else               number(Primitive::Int32, column.values_ptr[row])
          end
        when Arrow::Int64Array   then from_int64(column.values_ptr[row], dtype)
        when Arrow::UInt8Array   then number(Primitive::Int16, column.values_ptr[row].to_i16)
        when Arrow::UInt16Array  then number(Primitive::Int32, column.values_ptr[row].to_i32)
        when Arrow::UInt32Array  then number(Primitive::Int64, column.values_ptr[row].to_i64)
        when Arrow::UInt64Array  then decimal(column.values_ptr[row].to_i128, 20, 0)
        when Arrow::Float16Array then number(Primitive::Float, column.values_ptr[row].to_f32)
        when Arrow::Float32Array then number(Primitive::Float, column.values_ptr[row])
        when Arrow::Float64Array then number(Primitive::Double, column.values_ptr[row])
        when Arrow::Decimal128Array
          decimal(column.values_ptr[row], dtype.decimal_precision.to_i32, dtype.decimal_scale.to_i32)
        when Arrow::BinaryViewArray
          blob(Primitive::Binary, column.raw_bytes(row))
        when Arrow::FixedSizeBinaryArray
          bytes = column.raw_bytes(row)
          # Shredding stores UUIDs, and nothing else, as 16 fixed bytes.
          bytes.size == 16 ? prefixed(Primitive::Uuid.value << 2, bytes) : blob(Primitive::Binary, bytes)
        when Arrow::Utf8ViewArray
          text = column.raw_bytes(row)
          text.size < 64 ? prefixed(((text.size << 2) | 1).to_u8, text) : blob(Primitive::String, text)
        else
          raise UnsupportedError.new("Cannot turn #{column.class} into a Variant")
        end
      ensure
        Arrow.keep_alive(column)
      end

      private def self.from_int64(value : Int64, dtype : DType) : VariantNode
        case dtype.ext_id
        when EXT_TIMESTAMP
          with_zone = !dtype.to_data_type.timezone.nil?
          if time_unit(dtype).nanosecond?
            number(with_zone ? Primitive::TimestampNsTz : Primitive::TimestampNs, value)
          else
            number(with_zone ? Primitive::TimestampTz : Primitive::Timestamp, micros(value, dtype))
          end
        when EXT_TIME then number(Primitive::Time, micros(value, dtype))
        when EXT_DATE then number(Primitive::Date, (value // 86_400_000).to_i32)
        else               number(Primitive::Int64, value)
        end
      end

      private def self.time_unit(dtype : DType) : Arrow::TimeUnit
        DType.from_vortex_time_unit(dtype.ext_metadata[0]? || 0_u8)
      end

      private def self.micros(value : Int64, dtype : DType) : Int64
        case time_unit(dtype)
        in .second?      then value * 1_000_000
        in .millisecond? then value * 1_000
        in .microsecond? then value
        in .nanosecond?  then value // 1_000
        end
      end

      private def self.prefixed(header : UInt8, payload : Bytes) : VariantNode
        new(Bytes.new(payload.size + 1).tap do |bytes|
          bytes[0] = header
          payload.copy_to(bytes + 1)
        end)
      end

      private def self.plain(type : Primitive) : VariantNode
        new(Bytes[type.value << 2])
      end

      private def self.number(type : Primitive, value : T) : VariantNode forall T
        raw = Bytes.new(sizeof(T))
        IO::ByteFormat::LittleEndian.encode(value, raw)
        prefixed(type.value << 2, raw)
      end

      private def self.blob(type : Primitive, payload : Bytes) : VariantNode
        raw = Bytes.new(payload.size + 4)
        IO::ByteFormat::LittleEndian.encode(payload.size.to_u32, raw)
        payload.copy_to(raw + 4)
        prefixed(type.value << 2, raw)
      end

      private def self.decimal(value : Int128, precision : Int32, scale : Int32) : VariantNode
        raise UnsupportedError.new("Variant decimals cannot have scale #{scale}") unless 0 <= scale <= 38
        width, type = case precision
                      when ..9  then {4, Primitive::Decimal4}
                      when ..18 then {8, Primitive::Decimal8}
                      else           {16, Primitive::Decimal16}
                      end
        raw = Bytes.new(width + 1)
        raw[0] = scale.to_u8
        width.times { |i| raw[i + 1] = (value >> (i * 8)).to_u8! }
        prefixed(type.value << 2, raw)
      end

      # -- Writing --------------------------------------------------------------

      # Encodes this value, returning its metadata and value bytes.
      def encode : {Bytes, Bytes}
        names = Set(String).new
        collect_names(names)
        sorted = names.to_a.sort!
        ids = Hash(String, Int32).new
        sorted.each_with_index { |name, i| ids[name] = i }

        ends = [0]
        sorted.each { |name| ends << ends.last + name.bytesize }
        width = VariantNode.int_width(Math.max(ends.last, sorted.size))
        metadata = IO::Memory.new
        metadata.write_byte((0x11 | (width - 1) << 6).to_u8)
        VariantNode.write_uint(metadata, sorted.size, width)
        ends.each { |offset| VariantNode.write_uint(metadata, offset, width) }
        sorted.each { |name| metadata << name }
        {metadata.to_slice, encode_value(ids)}
      end

      protected def collect_names(names : Set(String)) : Nil
        @fields.try(&.each { |name, value| names << name; value.collect_names(names) })
        @items.try(&.each(&.collect_names(names)))
      end

      protected def encode_value(ids : Hash(String, Int32)) : Bytes
        io = IO::Memory.new
        if fields = @fields
          sorted = fields.to_a.sort_by!(&.[0])
          values = sorted.map { |_, value| value.encode_value(ids) }
          width = VariantNode.int_width(values.sum(&.size))
          id_width = VariantNode.int_width(sorted.last?.try { |name, _| ids[name] } || 0)
          large = values.size > UInt8::MAX
          io.write_byte((((large ? 1 : 0) << 6) | (id_width - 1) << 4 | (width - 1) << 2 | 2).to_u8)
          VariantNode.write_uint(io, values.size, large ? 4 : 1)
          sorted.each { |name, _| VariantNode.write_uint(io, ids[name], id_width) }
          VariantNode.write_values(io, values, width)
        elsif items = @items
          values = items.map(&.encode_value(ids))
          width = VariantNode.int_width(values.sum(&.size))
          large = values.size > UInt8::MAX
          io.write_byte((((large ? 1 : 0) << 4) | (width - 1) << 2 | 3).to_u8)
          VariantNode.write_uint(io, values.size, large ? 4 : 1)
          VariantNode.write_values(io, values, width)
        else
          return @primitive
        end
        io.to_slice
      end

      protected def self.write_values(io : IO, values : Array(Bytes), width : Int32) : Nil
        offset = 0
        write_uint(io, offset, width)
        values.each { |value| write_uint(io, offset += value.size, width) }
        values.each { |value| io.write(value) }
      end

      protected def self.int_width(value : Int32) : Int32
        case value
        when ..0xFF     then 1
        when ..0xFFFF   then 2
        when ..0xFFFFFF then 3
        else                 4
        end
      end

      protected def self.write_uint(io : IO, value : Int32, width : Int32) : Nil
        width.times { |i| io.write_byte((value >> (i * 8)).to_u8!) }
      end
    end

    module Codec
      private def decode_variant(meta : Bytes, children : Array(ArrayNode), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        raise Error.new("#{ENC_VARIANT} cannot hold #{dtype.tag}") unless dtype.storage_dtype.tag.variant?
        shredded_dtype : DType? = nil
        r = Proto::Reader.new(meta)
        r.each_field { |f, w| f == 1 ? (shredded_dtype = DType.from_proto(r.read_bytes)) : r.skip(w) }
        core = src.decode(children[0], dtype, len)
        typed_dtype = shredded_dtype
        return core unless typed_dtype
        with_children do |owned|
          owned << core
          owned << (typed = src.decode(children[1], typed_dtype, len))
          merge_variants(core, dtype, typed, typed_dtype, src.pool)
        end
      end

      # :nodoc:
      # Overlays the typed column `typed` on the variants `core`.
      def merge_variants(core : Arrow::ColumnArray, dtype : DType, typed : Arrow::ColumnArray, typed_dtype : DType, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        variant_dtype = dtype.storage_dtype
        build_variants(dtype, core.length, pool) do |i|
          next nil if core.null?(i)
          VariantNode.from_typed(VariantNode.from_typed(nil, core, variant_dtype, i), typed, typed_dtype, i) || VariantNode::NULL
        end
      end

      private def decode_parquet_variant(meta : Bytes, children : Array(ArrayNode), dtype : DType, len : Int32, src : Source) : Arrow::ColumnArray
        raise Error.new("#{ENC_PARQUET_VARIANT} cannot hold #{dtype.tag}") unless dtype.storage_dtype.tag.variant?
        has_value = false
        value_nullable = false
        typed_dtype : DType? = nil
        r = Proto::Reader.new(meta)
        r.each_field do |f, w|
          case f
          when 1 then has_value = r.read_bool
          when 2 then typed_dtype = DType.from_proto(r.read_bytes)
          when 3 then value_nullable = r.read_bool
          else        r.skip(w)
          end
        end
        columns = 1 + (has_value ? 1 : 0) + (typed_dtype ? 1 : 0)
        first = children.size - columns
        raise Error.new("Vortex variant has #{children.size} children for #{columns} columns") unless columns > 1 && 0 <= first <= 1

        with_children do |owned|
          owned << (metadata = src.decode(children[first], DType.binary(false), len))
          value = nil
          if has_value
            owned << (value = src.decode(children[first + 1], DType.binary(value_nullable), len))
          end
          typed = nil
          if type = typed_dtype
            owned << (typed = src.decode(children.last, type, len))
          end
          validity = first == 1 ? validity_of(children[0], len, src) : nil
          if value && typed.nil?
            begin
              next Arrow::StructArray.new(["metadata", "value"], [metadata.retain, value.retain] of Arrow::ColumnArray, len, validity, dtype.to_data_type)
            rescue ex
              validity.try(&.release)
              raise ex
            end
          end
          begin
            dictionaries = metadata.as(Arrow::BinaryViewArray)
            build_variants(dtype, len, src.pool) do |i|
              next nil if validity && validity.null?(i)
              VariantNode.from_parquet(dictionaries.raw_bytes(i), value, typed, typed_dtype, i) || VariantNode::NULL
            end
          ensure
            validity.try(&.release)
          end
        end
      end

      # A variant scalar carries its own type and value.
      private def decode_constant_variant(sc : VortexScalar, dtype : DType, len : Int32, pool : Arrow::MemoryPool) : Arrow::ColumnArray
        raise Error.new("Vortex variant constant holds a #{sc.kind} scalar") unless sc.kind.variant?
        type = DType.from_proto(sc.bytes_val)
        single = decode_constant_from_scalar(sc.list_val[0], type, 1, pool)
        begin
          node = VariantNode.from_typed(nil, single, type, 0) || VariantNode::NULL
        ensure
          single.release
        end
        build_variants(dtype, len, pool) { node }
      end

      # Builds the `{metadata, value}` struct of a variant column; `nil` makes a null row.
      private def build_variants(dtype : DType, len : Int32, pool : Arrow::MemoryPool, & : Int32 -> VariantNode?) : Arrow::ColumnArray
        metadata = value = rows = nil
        columns = [] of Arrow::ColumnArray
        begin
          metadata = Arrow::BinaryViewArrayBuilder.new(len, pool: pool)
          value = Arrow::BinaryViewArrayBuilder.new(len, pool: pool)
          rows = Arrow::ValidityBitmapBuilder.new(len, pool: pool)
          len.times do |i|
            if node = yield i
              dictionary, bytes = node.encode
              metadata.append_bytes(dictionary)
              value.append_bytes(bytes)
              rows.append(true)
            else
              metadata.append_null
              value.append_null
              rows.append(false)
            end
          end
          columns << metadata.finish
          columns << value.finish
          Arrow::StructArray.new(["metadata", "value"], columns, len, rows.finish, dtype.to_data_type)
        rescue ex
          columns.each(&.release)
          metadata.try(&.release)
          value.try(&.release)
          rows.try(&.release)
          raise ex
        end
      end
    end
  end
end

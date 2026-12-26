require "flatbuffers"

module Arrow
  module Vortex
    # :nodoc:
    alias FB = ::FlatBuffers

    # Vortex primitive type enum (`dtype.fbs::PType` and `dtype.proto::PType`).
    #
    # ```
    # pt = Arrow::Vortex::PType::I64
    # pt.byte_width   # => 8
    # pt.signed_int?  # => true
    # pt.to_data_type # => Arrow::DataType.int64
    # ```
    enum PType : UInt8
      U8  =  0
      U16 =  1
      U32 =  2
      U64 =  3
      I8  =  4
      I16 =  5
      I32 =  6
      I64 =  7
      F16 =  8
      F32 =  9
      F64 = 10

      # Returns the element width in bytes for this primitive type.
      def byte_width : Int32
        case self
        when .u8?, .i8?          then 1
        when .u16?, .i16?, .f16? then 2
        when .u32?, .i32?, .f32? then 4
        when .u64?, .i64?, .f64? then 8
        else                          8
        end
      end

      # Returns `true` if this primitive type is a signed integer (`I8`..`I64`).
      def signed_int? : Bool
        i8? || i16? || i32? || i64?
      end

      # Returns `true` if this primitive type is an unsigned integer (`U8`..`U64`).
      def unsigned_int? : Bool
        u8? || u16? || u32? || u64?
      end

      # Returns `true` if this primitive type is any signed or unsigned integer.
      def integer? : Bool
        signed_int? || unsigned_int?
      end

      # Returns `true` if this primitive type is an IEEE-754 float (`F16`, `F32`, or `F64`).
      def float? : Bool
        f16? || f32? || f64?
      end

      # Converts this primitive type to the corresponding `Arrow::DataType`.
      def to_data_type : Arrow::DataType
        case self
        when .u8?  then Arrow::DataType.uint8
        when .u16? then Arrow::DataType.uint16
        when .u32? then Arrow::DataType.uint32
        when .u64? then Arrow::DataType.uint64
        when .i8?  then Arrow::DataType.int8
        when .i16? then Arrow::DataType.int16
        when .i32? then Arrow::DataType.int32
        when .i64? then Arrow::DataType.int64
        when .f16? then Arrow::DataType.float16
        when .f32? then Arrow::DataType.float32
        when .f64? then Arrow::DataType.float64
        else            raise UnsupportedError.new("Unsupported Vortex PType: #{self}")
        end
      end
    end

    # Vortex logical `DType` union discriminant (`dtype.fbs::Type`).
    enum DTypeTag : UInt8
      None            =  0
      Null            =  1
      Bool            =  2
      Primitive       =  3
      Decimal         =  4
      Utf8            =  5
      Binary          =  6
      Struct          =  7
      List            =  8
      Extension       =  9
      FixedSizeList   = 10
      Variant         = 11
      Union           = 12
      Map             = 13
      FixedSizeBinary = 14
    end

    # Vortex temporal extension ID for timestamps (`vortex-dtype`).
    # Metadata encodes `[u8 time_unit][u16 LE tz_len][utf8 timezone]` where
    # time units are `0=ns, 1=µs, 2=ms, 3=s, 4=days`.
    EXT_TIMESTAMP = "vortex.timestamp"

    # Vortex temporal extension ID for calendar dates (`vortex-dtype`).
    EXT_DATE = "vortex.date"

    # Vortex temporal extension ID for time-of-day values (`vortex-dtype`).
    EXT_TIME = "vortex.time"

    # Vortex temporal extension ID for elapsed durations (`vortex-dtype`).
    EXT_DURATION = "vortex.duration"

    # Vortex extension ID for UUIDs, which are stored as lists of 16 bytes. The Arrow type is
    # `FixedSizeBinary(16)`, below a field with the metadata of the `arrow.uuid` extension.
    EXT_UUID = "vortex.uuid"

    # Field metadata by which Arrow marks a column as UUIDs.
    ARROW_UUID = {"ARROW:extension:name" => "arrow.uuid"}

    # Vortex logical data type (`dtype.fbs::DType`).
    #
    # ```
    # schema = Arrow::Schema.new([
    #   Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
    #   Arrow::Field.new("name", Arrow::DataType.utf8_view, nullable: true),
    # ])
    # dtype = Arrow::Vortex::DType.from_schema(schema)
    # fb = dtype.to_flatbuffer
    # roundtripped = Arrow::Vortex::DType.from_flatbuffer(fb)
    # roundtripped.to_schema.column_names # => ["id", "name"]
    # ```
    class DType
      # Discriminant identifying this `DType`'s logical kind.
      getter tag : DTypeTag
      # Returns `true` if values of this type may be null.
      getter? nullable : Bool
      # Primitive element type when `#tag` is `DTypeTag::Primitive`.
      getter ptype : PType?
      # Total decimal precision when `#tag` is `DTypeTag::Decimal`.
      getter decimal_precision : UInt8
      # Decimal scale (power of ten) when `#tag` is `DTypeTag::Decimal`.
      getter decimal_scale : Int8
      # Child field names when `#tag` is `DTypeTag::Struct` or `DTypeTag::Union`.
      getter field_names : Array(String)
      # Child field types when `#tag` is `DTypeTag::Struct` or `DTypeTag::Union`.
      getter field_dtypes : Array(DType)
      # Element type when `#tag` is `DTypeTag::List` or `DTypeTag::FixedSizeList`, and the
      # `{key, value}` entry struct when it is `DTypeTag::Map`.
      getter element_dtype : DType?
      # Element count per list (`DTypeTag::FixedSizeList`) or bytes per value (`DTypeTag::FixedSizeBinary`).
      getter fixed_list_size : UInt32
      # Extension type identifier when `#tag` is `DTypeTag::Extension`.
      getter ext_id : String?
      # Underlying physical storage type when `#tag` is `DTypeTag::Extension`.
      getter ext_storage : DType?
      # Extension-specific binary metadata payload when `#tag` is `DTypeTag::Extension`.
      getter ext_metadata : Bytes
      # Tag byte of each variant when `#tag` is `DTypeTag::Union`.
      getter union_type_ids : Bytes
      # Returns `true` if the keys of every map are sorted (`DTypeTag::Map`).
      getter? keys_sorted : Bool

      # Creates a `DType` directly from its constituent fields.
      # Prefer the typed factory constructors (`.primitive`, `.utf8`, `.struct`, etc.).
      def initialize(
        @tag : DTypeTag,
        @nullable : Bool = true,
        @ptype : PType? = nil,
        @decimal_precision : UInt8 = 0_u8,
        @decimal_scale : Int8 = 0_i8,
        @field_names : Array(String) = [] of String,
        @field_dtypes : Array(DType) = [] of DType,
        @element_dtype : DType? = nil,
        @fixed_list_size : UInt32 = 0_u32,
        @ext_id : String? = nil,
        @ext_storage : DType? = nil,
        @ext_metadata : Bytes = Bytes.empty,
        @union_type_ids : Bytes = Bytes.empty,
        @keys_sorted : Bool = false,
      )
      end

      # Returns the nullable `Null` logical type.
      def self.null : DType
        new(DTypeTag::Null, nullable: true)
      end

      # Returns a `Bool` logical type.
      def self.bool(nullable : Bool = true) : DType
        new(DTypeTag::Bool, nullable: nullable)
      end

      # Returns a `Primitive` logical type for `ptype`.
      def self.primitive(ptype : PType, nullable : Bool = true) : DType
        new(DTypeTag::Primitive, nullable: nullable, ptype: ptype)
      end

      # Returns a `Decimal` logical type with the given `precision` and `scale`.
      def self.decimal(precision : UInt8, scale : Int8, nullable : Bool = true) : DType
        new(DTypeTag::Decimal, nullable: nullable, decimal_precision: precision, decimal_scale: scale)
      end

      # Returns a `Utf8` string logical type.
      def self.utf8(nullable : Bool = true) : DType
        new(DTypeTag::Utf8, nullable: nullable)
      end

      # Returns a `Binary` byte-string logical type.
      def self.binary(nullable : Bool = true) : DType
        new(DTypeTag::Binary, nullable: nullable)
      end

      # Returns a `Struct` logical type with child field `names` and `dtypes`.
      def self.struct(names : Array(String), dtypes : Array(DType), nullable : Bool = false) : DType
        new(DTypeTag::Struct, nullable: nullable, field_names: names, field_dtypes: dtypes)
      end

      # Returns a variable-length `List` logical type containing `element_dtype`.
      def self.list(element_dtype : DType, nullable : Bool = true) : DType
        new(DTypeTag::List, nullable: nullable, element_dtype: element_dtype)
      end

      # Returns a `FixedSizeList` logical type containing `size` elements of `element_dtype`.
      def self.fixed_size_list(element_dtype : DType, size : UInt32, nullable : Bool = true) : DType
        new(DTypeTag::FixedSizeList, nullable: nullable, element_dtype: element_dtype, fixed_list_size: size)
      end

      # Returns a `Map` logical type from `key` (made non-nullable) to `value`.
      def self.map(key : DType, value : DType, keys_sorted : Bool = false, nullable : Bool = true) : DType
        entries = DType.struct(["key", "value"], [key.with_nullability(false), value], nullable: false)
        new(DTypeTag::Map, nullable: nullable, element_dtype: entries, keys_sorted: keys_sorted)
      end

      # Returns a `FixedSizeBinary` logical type of `size`-byte values.
      def self.fixed_size_binary(size : UInt32, nullable : Bool = true) : DType
        new(DTypeTag::FixedSizeBinary, nullable: nullable, fixed_list_size: size)
      end

      # Returns a semi-structured `Variant` logical type.
      def self.variant(nullable : Bool = true) : DType
        new(DTypeTag::Variant, nullable: nullable)
      end

      # Returns a `Union` logical type whose variant `i` is tagged `type_ids[i]`.
      def self.union(names : Array(String), dtypes : Array(DType), type_ids : Bytes, nullable : Bool = false) : DType
        unless names.size == dtypes.size == type_ids.size
          raise Error.new("Vortex union has #{names.size} names, #{dtypes.size} types and #{type_ids.size} type ids")
        end
        raise Error.new("Vortex union type ids are not unique") unless type_ids.to_a.uniq.size == type_ids.size
        new(DTypeTag::Union, nullable: nullable, field_names: names, field_dtypes: dtypes, union_type_ids: type_ids)
      end

      # Returns an `Extension` logical type identified by `id` backed by `storage` and optional `metadata`.
      def self.extension(id : String, storage : DType, metadata : Bytes = Bytes.empty) : DType
        new(DTypeTag::Extension, nullable: storage.nullable?, ext_id: id, ext_storage: storage, ext_metadata: metadata)
      end

      # Returns a nullable variant of this `DType` (or `self` if already nullable).
      def as_nullable : DType
        with_nullability(true)
      end

      # Returns a copy of this `DType` with its nullability flag set to `nullable`.
      def with_nullability(nullable : Bool) : DType
        return self if @nullable == nullable
        DType.new(
          @tag, nullable, @ptype, @decimal_precision, @decimal_scale,
          @field_names, @field_dtypes, @element_dtype, @fixed_list_size,
          @ext_id, @ext_storage.try(&.with_nullability(nullable)), @ext_metadata,
          @union_type_ids, @keys_sorted
        )
      end

      # Unwraps an `Extension` type to its physical storage `DType`, returning `self` for non-extensions.
      def storage_dtype : DType
        @tag.extension? ? (@ext_storage || self) : self
      end

      # Encodes an `Arrow::TimeUnit` as its Vortex temporal wire byte (`0=ns, 1=µs, 2=ms, 3=s`).
      def self.to_vortex_time_unit(unit : Arrow::TimeUnit) : UInt8
        case unit
        when .nanosecond?  then 0_u8
        when .microsecond? then 1_u8
        when .millisecond? then 2_u8
        when .second?      then 3_u8
        else                    0_u8
        end
      end

      # Decodes a Vortex temporal wire byte (`0=ns, 1=µs, 2=ms, 3=s`) into an `Arrow::TimeUnit`.
      def self.from_vortex_time_unit(code : UInt8) : Arrow::TimeUnit
        case code
        when 0_u8 then Arrow::TimeUnit::Nanosecond
        when 1_u8 then Arrow::TimeUnit::Microsecond
        when 2_u8 then Arrow::TimeUnit::Millisecond
        when 3_u8 then Arrow::TimeUnit::Second
        else           Arrow::TimeUnit::Nanosecond
        end
      end

      # Converts a `Arrow::Schema` to a root Vortex `Struct` DType.
      def self.from_schema(schema : Arrow::Schema) : DType
        names = Array(String).new(schema.size)
        dtypes = Array(DType).new(schema.size)
        schema.fields.each do |f|
          names << f.name
          dtypes << from_field(f)
        end
        DType.struct(names, dtypes, nullable: false)
      end

      # Converts an `Arrow::Field` to the Vortex `DType` of its column.
      def self.from_field(field : Arrow::Field) : DType
        type = field.data_type
        if type.fixed_size_binary? && type.fixed_size == 16 && field.metadata.try(&.["ARROW:extension:name"]?) == "arrow.uuid"
          return DType.extension(EXT_UUID, DType.fixed_size_list(DType.primitive(PType::U8, false), 16_u32, field.nullable?))
        end
        from_data_type(type, field.nullable?)
      end

      # Converts a `Arrow::DataType` to its Vortex `DType`.
      #
      # Vortex has one type for decimals of every width, one for lists whether or not they are
      # views, and none for how values are repeated, so dictionaries and run-end encoded
      # columns take the type of their values.
      def self.from_data_type(dt : Arrow::DataType, nullable : Bool = true) : DType
        case dt.kind
        when .null?        then DType.null
        when .boolean?     then DType.bool(nullable)
        when .int8?        then DType.primitive(PType::I8, nullable)
        when .int16?       then DType.primitive(PType::I16, nullable)
        when .int32?       then DType.primitive(PType::I32, nullable)
        when .int64?       then DType.primitive(PType::I64, nullable)
        when .uint8?       then DType.primitive(PType::U8, nullable)
        when .uint16?      then DType.primitive(PType::U16, nullable)
        when .uint32?      then DType.primitive(PType::U32, nullable)
        when .uint64?      then DType.primitive(PType::U64, nullable)
        when .float32?     then DType.primitive(PType::F32, nullable)
        when .float64?     then DType.primitive(PType::F64, nullable)
        when .utf8_view?   then DType.utf8(nullable)
        when .binary_view? then DType.binary(nullable)
        when .float16?     then DType.primitive(PType::F16, nullable)
        when .decimal32?, .decimal64?, .decimal128?, .decimal256?
          # Vortex wants at least as many digits as the scale; the values stay what they are.
          digits = Math.max(dt.decimal_precision.to_i32, dt.decimal_scale.to_i32)
          raise UnsupportedError.new("Vortex decimals have a scale of at most 76, not #{digits}") if digits > 76
          DType.decimal(digits.to_u8, dt.decimal_scale, nullable)
        when .fixed_size_binary? then DType.fixed_size_binary(dt.fixed_byte_width.to_u32, nullable)
        when .date32?
          DType.extension(EXT_DATE, DType.primitive(PType::I32, nullable), Bytes[4_u8])
        when .date64?
          DType.extension(EXT_DATE, DType.primitive(PType::I64, nullable), Bytes[2_u8])
        when .time32?
          unit = to_vortex_time_unit(dt.time_unit || Arrow::TimeUnit::Millisecond)
          DType.extension(EXT_TIME, DType.primitive(PType::I32, nullable), Bytes[unit])
        when .time64?
          unit = to_vortex_time_unit(dt.time_unit || Arrow::TimeUnit::Nanosecond)
          DType.extension(EXT_TIME, DType.primitive(PType::I64, nullable), Bytes[unit])
        when .timestamp?
          unit = to_vortex_time_unit(dt.time_unit || Arrow::TimeUnit::Nanosecond)
          tz = dt.timezone || ""
          meta = IO::Memory.new
          meta.write_byte(unit)
          meta.write_bytes(tz.bytesize.to_u16, IO::ByteFormat::LittleEndian)
          meta.write(tz.to_slice) unless tz.empty?
          DType.extension(EXT_TIMESTAMP, DType.primitive(PType::I64, nullable), meta.to_slice)
        when .duration?
          unit = to_vortex_time_unit(dt.time_unit || Arrow::TimeUnit::Nanosecond)
          DType.extension(EXT_DURATION, DType.primitive(PType::I64, nullable), Bytes[unit])
        when .list?, .list_view?
          DType.list(from_field(dt.child_field), nullable)
        when .fixed_size_list?
          DType.fixed_size_list(from_field(dt.child_field), dt.fixed_list_size.to_u32, nullable)
        when .struct?
          fields = dt.child_fields || [] of Arrow::Field
          DType.struct(fields.map(&.name), fields.map { |field| from_field(field) }, nullable)
        when .map?
          DType.map(from_field(dt.child_field(0)), from_field(dt.child_field(1)), dt.keys_sorted?, nullable)
        when .union?
          fields = dt.child_fields || [] of Arrow::Field
          ids = dt.union_type_ids || [] of Int8
          DType.union(fields.map(&.name), fields.map { |field| from_field(field) }, Bytes.new(ids.size) { |i| ids[i].to_u8 }, nullable)
        when .run_end_encoded?
          from_data_type(dt.run_value_type, nullable)
        when .dictionary?
          val_dt = dt.child_types.try(&.[1]?) || Arrow::DataType.utf8_view
          from_data_type(val_dt, nullable)
        else
          raise UnsupportedError.new("Unsupported DataType for Vortex DType: #{dt}")
        end
      end

      # :nodoc:
      # Whether a column of `actual` can be written as one of `declared` without changing its
      # values. Nullability may differ, as it is checked for each value, and decimals may have
      # fewer digits than declared.
      def self.same_values?(actual : Arrow::DataType, declared : Arrow::DataType) : Bool
        return true if actual == declared
        a, b = plain_type(actual), plain_type(declared)
        return true if a.null?
        if a.decimal? && b.decimal?
          return a.decimal_scale == b.decimal_scale && a.decimal_precision <= b.decimal_precision
        end
        same_kind = a.kind == b.kind || {a, b}.all? { |type| type.list? || type.list_view? }
        return false unless same_kind && a.time_unit == b.time_unit && a.fixed_size == b.fixed_size
        return false unless a.union_type_ids == b.union_type_ids
        own, other = a.child_fields || [] of Arrow::Field, b.child_fields || [] of Arrow::Field
        own.size == other.size && own.zip(other).all? do |mine, theirs|
          (mine.name == theirs.name || !(a.struct? || a.union?)) && same_values?(mine.data_type, theirs.data_type)
        end
      end

      # The type of the values of dictionaries and run-end encoded columns.
      private def self.plain_type(type : Arrow::DataType) : Arrow::DataType
        while type.dictionary? || type.run_end_encoded?
          type = type.dictionary? ? type.dict_value_type : type.run_value_type
        end
        type
      end

      # Converts a top-level Vortex `Struct` `DType` into an `Arrow::Schema`.
      def to_schema : Arrow::Schema
        raise Error.new("Expected top-level Vortex Struct DType, got #{@tag}") unless @tag.struct?
        fields = Array(Arrow::Field).new(@field_names.size) do |i|
          arrow_field(i)
        end
        Arrow::Schema.new(fields)
      end

      # Arrow field for struct field `i`; an `UnsupportedError` names the field.
      protected def arrow_field(i : Int32) : Arrow::Field
        @field_dtypes[i].to_field(@field_names[i])
      rescue ex : UnsupportedError
        raise UnsupportedError.new("Column #{@field_names[i].inspect}: #{ex.message}")
      end

      # Returns the Arrow field called `name` of a column of this type.
      def to_field(name : String) : Arrow::Field
        return Arrow::Field.new(name, to_data_type, nullable: @nullable, metadata: ARROW_UUID) if uuid?
        Arrow::Field.new(name, to_data_type, nullable: @nullable)
      end

      # :nodoc:
      # Whether this is `vortex.uuid`, in the storage that it is specified to have.
      def uuid? : Bool
        return false unless @ext_id == EXT_UUID && (storage = @ext_storage)
        storage.tag.fixed_size_list? && storage.fixed_list_size == 16 && storage.element_dtype.try(&.ptype) == PType::U8
      end

      # Returns `true` when `#to_data_type` has an Arrow type for this one.
      def arrow_type? : Bool
        to_data_type
        true
      rescue UnsupportedError
        false
      end

      # Converts this Vortex `DType` into its corresponding `Arrow::DataType`.
      #
      # Decimals of up to 38 digits are `Decimal128` and wider ones `Decimal256`. A `Variant`
      # is a struct of its two binary columns.
      def to_data_type : Arrow::DataType
        case @tag
        when .null?              then Arrow::DataType.null
        when .bool?              then Arrow::DataType.boolean
        when .utf8?              then Arrow::DataType.utf8_view
        when .binary?            then Arrow::DataType.binary_view
        when .fixed_size_binary? then Arrow::DataType.fixed_size_binary(arrow_fixed_size)
        when .primitive?         then @ptype.not_nil!.to_data_type
        when .decimal?
          raise Error.new("Vortex decimal has precision #{@decimal_precision}") unless 1 <= @decimal_precision <= 76
          Arrow::DataType.decimal(@decimal_precision, @decimal_scale)
        when .list?
          Arrow::DataType.list(@element_dtype.not_nil!.to_field("item"))
        when .fixed_size_list?
          Arrow::DataType.fixed_size_list(@element_dtype.not_nil!.to_field("item"), arrow_fixed_size)
        when .struct?
          Arrow::DataType.struct_type(Array(Arrow::Field).new(@field_names.size) { |i| @field_dtypes[i].to_field(@field_names[i]) })
        when .map?
          entries = @element_dtype.not_nil!
          Arrow::DataType.map(entries.field_dtypes[0].to_field("key"), entries.field_dtypes[1].to_field("value"), keys_sorted: @keys_sorted)
        when .variant?
          Arrow::DataType.struct_type(variant_fields.map { |name, type| type.to_field(name) })
        when .union?
          fields = arrow_variants.map_with_index { |type, i| type.to_field(@field_names[i]) }
          Arrow::DataType.union(fields, Arrow::UnionMode::Sparse, arrow_type_ids)
        when .extension?
          return Arrow::DataType.fixed_size_binary(16) if uuid?
          check_temporal_storage
          wide = @ext_storage.try(&.ptype) == PType::I64
          case @ext_id
          when EXT_DATE then wide ? Arrow::DataType.date64 : Arrow::DataType.date32
          when EXT_TIMESTAMP
            tz = if @ext_metadata.size >= 3
                   tz_len = IO::ByteFormat::LittleEndian.decode(UInt16, @ext_metadata[1, 2]).to_i32
                   tz_len > 0 && @ext_metadata.size >= 3 + tz_len ? String.new(@ext_metadata[3, tz_len]) : nil
                 else
                   nil
                 end
            Arrow::DataType.timestamp(temporal_unit, tz)
          when EXT_DURATION then Arrow::DataType.duration(temporal_unit)
          when EXT_TIME
            unit = temporal_unit
            if wide != (unit.microsecond? || unit.nanosecond?)
              raise Error.new("#{EXT_TIME} in #{unit}s cannot be stored as #{@ext_storage.try(&.ptype)}")
            end
            Arrow::DataType.time(unit)
          else
            (@ext_storage || DType.binary(nullable?)).to_data_type
          end
        else
          raise UnsupportedError.new("Unsupported Vortex DType tag: #{@tag}")
        end
      end

      # :nodoc:
      # The two columns that stand for a `Variant`, which is not an Arrow type of its own.
      def variant_fields : Array({String, DType})
        [{"metadata", DType.binary(@nullable)}, {"value", DType.binary(@nullable)}]
      end

      # Types of the children of the sparse Arrow union for a `Union`.
      #
      # Arrow unions have no nulls of their own. Null rows of a nullable union become nulls of
      # variant `#null_variant`, which is nullable here even if it is not in the file.
      def arrow_variants : Array(DType)
        return @field_dtypes unless @nullable && !@field_dtypes.empty?
        @field_dtypes.map_with_index { |type, i| i == null_variant ? type.as_nullable : type }
      end

      # Index of the variant that holds the null rows of a nullable `Union`: the first nullable
      # one, or else the first.
      def null_variant : Int32
        @field_dtypes.index(&.nullable?) || 0
      end

      # Type ids of the Arrow union for a `Union`: those in the file, or the positions of the
      # variants if Arrow, which only has ids up to 127, cannot represent them.
      def arrow_type_ids : Array(Int8)
        raise UnsupportedError.new("Vortex union has #{@field_dtypes.size} variants, Arrow allows 128") if @field_dtypes.size > 128
        return @union_type_ids.map(&.to_i8).to_a if @union_type_ids.all? { |id| id <= Int8::MAX }
        Array(Int8).new(@field_dtypes.size, &.to_i8)
      end

      # Arrow sizes are `Int32`.
      private def arrow_fixed_size : Int32
        return @fixed_list_size.to_i32 if @fixed_list_size <= Int32::MAX
        raise UnsupportedError.new("Vortex #{@tag} of size #{@fixed_list_size} exceeds #{Int32::MAX}")
      end

      private def temporal_unit : Arrow::TimeUnit
        code = @ext_metadata[0]? || 0_u8
        raise Error.new("#{@ext_id} has unknown time unit #{code}") if code > 3
        DType.from_vortex_time_unit(code)
      end

      # Temporal extensions are integers of a fixed width; other storage only occurs in corrupt files.
      private def check_temporal_storage : Nil
        ptype = @ext_storage.try { |st| st.ptype if st.tag.primitive? }
        valid = case @ext_id
                when EXT_TIMESTAMP, EXT_DURATION then ptype == PType::I64
                when EXT_DATE, EXT_TIME          then ptype == PType::I32 || ptype == PType::I64
                else                                  true
                end
        raise Error.new("#{@ext_id} cannot be stored as #{ptype || @ext_storage.try(&.tag)}") unless valid
      end

      # Serializes this `DType` into a FlatBuffer matching `dtype.fbs`.
      def to_flatbuffer : Bytes
        b = FB::Builder.new(256)
        b.finish(write_fb(b))
      end

      # :nodoc:
      def write_fb(b : FB::Builder) : UInt32
        payload_off = case @tag
                      when .null?
                        b.start_object(0)
                        b.end_object
                      when .bool?
                        b.start_object(1)
                        b.add_bool(0, @nullable)
                        b.end_object
                      when .primitive?
                        b.start_object(2)
                        b.add_u8(0, @ptype.not_nil!.value)
                        b.add_bool(1, @nullable)
                        b.end_object
                      when .decimal?
                        b.start_object(3)
                        b.add_u8(0, @decimal_precision)
                        b.add_i8(1, @decimal_scale)
                        b.add_bool(2, @nullable)
                        b.end_object
                      when .utf8?, .binary?, .variant?
                        b.start_object(1)
                        b.add_bool(0, @nullable)
                        b.end_object
                      when .fixed_size_binary?
                        b.start_object(2)
                        b.add_u32(0, @fixed_list_size)
                        b.add_bool(1, @nullable)
                        b.end_object
                      when .map?
                        entries = @element_dtype.not_nil!
                        key_off = entries.field_dtypes[0].write_fb(b)
                        val_off = entries.field_dtypes[1].write_fb(b)
                        b.start_object(4)
                        b.add_uoffset(0, key_off)
                        b.add_uoffset(1, val_off)
                        b.add_bool(2, @keys_sorted)
                        b.add_bool(3, @nullable)
                        b.end_object
                      when .union?
                        names_vec = b.create_offset_vector(@field_names.map { |n| b.create_string(n) })
                        dts_vec = b.create_offset_vector(@field_dtypes.map(&.write_fb(b)))
                        ids_vec = b.create_byte_vector(@union_type_ids)
                        b.start_object(4)
                        b.add_uoffset(0, names_vec)
                        b.add_uoffset(1, dts_vec)
                        b.add_uoffset(2, ids_vec)
                        b.add_bool(3, @nullable)
                        b.end_object
                      when .struct?
                        name_offs = @field_names.map { |n| b.create_string(n) }
                        names_vec = b.create_offset_vector(name_offs)
                        dt_offs = @field_dtypes.map { |d| d.write_fb(b) }
                        dts_vec = b.create_offset_vector(dt_offs)
                        b.start_object(3)
                        b.add_uoffset(0, names_vec)
                        b.add_uoffset(1, dts_vec)
                        b.add_bool(2, @nullable)
                        b.end_object
                      when .list?
                        elem_off = @element_dtype.not_nil!.write_fb(b)
                        b.start_object(2)
                        b.add_uoffset(0, elem_off)
                        b.add_bool(1, @nullable)
                        b.end_object
                      when .fixed_size_list?
                        elem_off = @element_dtype.not_nil!.write_fb(b)
                        b.start_object(3)
                        b.add_uoffset(0, elem_off)
                        b.add_u32(1, @fixed_list_size)
                        b.add_bool(2, @nullable)
                        b.end_object
                      when .extension?
                        id_off = b.create_string(@ext_id || "")
                        stor_off = @ext_storage.not_nil!.write_fb(b)
                        meta_off = @ext_metadata.empty? ? 0_u32 : b.create_byte_vector(@ext_metadata)
                        b.start_object(3)
                        b.add_uoffset(0, id_off)
                        b.add_uoffset(1, stor_off)
                        b.add_uoffset(2, meta_off) if meta_off != 0_u32
                        b.end_object
                      else
                        raise Error.new("Cannot serialize Vortex DType #{@tag}")
                      end

        b.start_object(2)
        b.add_u8(0, @tag.value)
        b.add_uoffset(1, payload_off)
        b.end_object
      end

      # Deserializes a `DType` from a `dtype.fbs` FlatBuffer byte slice.
      def self.from_flatbuffer(bytes : Bytes) : DType
        read_fb(FB::Table.root(bytes), TreeBudget.new(bytes))
      end

      # :nodoc:
      def self.read_fb(t : FB::Table, budget : TreeBudget) : DType
        budget.node { read_fb_node(t, budget) }
      end

      private def self.read_fb_node(t : FB::Table, budget : TreeBudget) : DType
        tag = DTypeTag.from_value(t.get_u8(0))
        payload = t.get_table(1) || raise Error.new("Missing Vortex DType union payload for #{tag}")
        case tag
        when .null?
          DType.null
        when .bool?
          DType.bool(payload.get_bool(0))
        when .primitive?
          ptype = PType.from_value(payload.get_u8(0))
          DType.primitive(ptype, payload.get_bool(1))
        when .decimal?
          DType.decimal(payload.get_u8(0), payload.get_i8(1), payload.get_bool(2))
        when .utf8?
          DType.utf8(payload.get_bool(0))
        when .binary?
          DType.binary(payload.get_bool(0))
        when .struct?
          names = payload.get_string_vector(0)
          dts = payload.get_table_vector(1).map { |st| read_fb(st, budget) }
          DType.struct(names, dts, payload.get_bool(2))
        when .list?
          elem_tbl = payload.get_table(0) || raise Error.new("Missing List element DType")
          DType.list(read_fb(elem_tbl, budget), payload.get_bool(1))
        when .fixed_size_list?
          elem_tbl = payload.get_table(0) || raise Error.new("Missing FixedSizeList element DType")
          DType.fixed_size_list(read_fb(elem_tbl, budget), payload.get_u32(1), payload.get_bool(2))
        when .extension?
          id = payload.get_string(0) || ""
          stor_tbl = payload.get_table(1) || raise Error.new("Missing Extension storage DType")
          meta = payload.get_byte_vector(2) || Bytes.empty
          meta_copy = meta.empty? ? Bytes.empty : Bytes.new(meta.size).tap { |dst| meta.copy_to(dst) }
          DType.extension(id, read_fb(stor_tbl, budget), meta_copy)
        when .variant?
          DType.variant(payload.get_bool(0))
        when .union?
          dts = payload.get_table_vector(1).map { |vt| read_fb(vt, budget) }
          ids = payload.get_byte_vector(2) || Bytes.empty
          DType.union(payload.get_string_vector(0), dts, ids.dup, payload.get_bool(3))
        when .map?
          key = payload.get_table(0) || raise Error.new("Missing Map key DType")
          val = payload.get_table(1) || raise Error.new("Missing Map value DType")
          DType.map(read_fb(key, budget), read_fb(val, budget), payload.get_bool(2), payload.get_bool(3))
        when .fixed_size_binary?
          DType.fixed_size_binary(payload.get_u32(0), payload.get_bool(1))
        else
          raise UnsupportedError.new("Unsupported Vortex DType tag: #{tag}")
        end
      end

      # Decodes a `vortex.dtype.DType` Protobuf message.
      def self.from_proto(bytes : Bytes) : DType
        read_proto(bytes, TreeBudget.new(bytes))
      rescue ex : ::Protobuf::Error
        raise Error.new(ex.message)
      end

      private def self.read_proto(bytes : Bytes, budget : TreeBudget) : DType
        budget.node do
          r = ::Protobuf::SliceReader.new(bytes)
          found : DType? = nil
          r.each_field do |field, wire|
            if wire == ::Protobuf::WIRE_LEN && (tag = DTypeTag.from_value?(field)) && !tag.none?
              found = read_proto_payload(tag, r.read_slice, budget)
            else
              r.skip_field(wire, field)
            end
          end
          found || raise Error.new("Vortex DType message holds no type")
        end
      end

      private def self.read_proto_payload(tag : DTypeTag, bytes : Bytes, budget : TreeBudget) : DType
        nums = StaticArray(UInt64, 5).new(0_u64)
        texts = [] of String
        dtypes = [] of DType
        ids = [] of UInt8
        meta = Bytes.empty
        # Field number of each message that holds its nullability.
        null_field = case tag
                     when .bool?, .utf8?, .binary?, .variant?      then 1
                     when .primitive?, .list?, .fixed_size_binary? then 2
                     when .decimal?, .struct?, .fixed_size_list?   then 3
                     when .union?, .map?                           then 4
                     else                                               0
                     end
        r = ::Protobuf::SliceReader.new(bytes)
        r.each_field do |field, wire|
          if wire == ::Protobuf::WIRE_VARINT && field < 5
            v = r.read_varint
            nums[field] = v
            ids << type_id(v) if tag.union? && field == 3
          elsif wire == ::Protobuf::WIRE_LEN
            part = r.read_slice
            case
            when field == 1 && (tag.struct? || tag.union? || tag.extension?) then texts << String.new(part)
            when tag.extension? && field == 3                                then meta = part.dup
            when tag.union? && field == 3
              packed = ::Protobuf::SliceReader.new(part)
              until packed.eof?
                ids << type_id(packed.read_varint)
              end
            else dtypes << read_proto(part, budget)
            end
          else
            r.skip_field(wire, field)
          end
        end
        nullable = nums[null_field] != 0
        case tag
        when .null?              then DType.null
        when .bool?              then DType.bool(nullable)
        when .primitive?         then DType.primitive(PType.from_value(nums[1]), nullable)
        when .decimal?           then DType.decimal(nums[1].to_u8, nums[2].to_i64!.to_i8, nullable)
        when .utf8?              then DType.utf8(nullable)
        when .binary?            then DType.binary(nullable)
        when .struct?            then DType.struct(texts, dtypes, nullable)
        when .list?              then DType.list(dtypes[0], nullable)
        when .fixed_size_list?   then DType.fixed_size_list(dtypes[0], nums[2].to_u32, nullable)
        when .extension?         then DType.extension(texts[0], dtypes[0], meta)
        when .variant?           then DType.variant(nullable)
        when .union?             then DType.union(texts, dtypes, Bytes.new(ids.size) { |i| ids[i] }, nullable)
        when .map?               then DType.map(dtypes[0], dtypes[1], nums[3] != 0, nullable)
        when .fixed_size_binary? then DType.fixed_size_binary(nums[1].to_u32, nullable)
        else                          raise UnsupportedError.new("Unsupported Vortex DType tag: #{tag}")
        end
      end

      private def self.type_id(value : UInt64) : UInt8
        raise Error.new("Vortex union type id #{value} does not fit a byte") if value > UInt8::MAX
        value.to_u8
      end
    end
  end
end

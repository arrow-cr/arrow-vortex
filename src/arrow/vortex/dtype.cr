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
        when .f16? then Arrow::DataType.float32
        when .f32? then Arrow::DataType.float32
        when .f64? then Arrow::DataType.float64
        else            raise UnsupportedError.new("Unsupported Vortex PType: #{self}")
        end
      end
    end

    # Vortex logical `DType` union discriminant (`dtype.fbs::Type`).
    enum DTypeTag : UInt8
      None          =  0
      Null          =  1
      Bool          =  2
      Primitive     =  3
      Decimal       =  4
      Utf8          =  5
      Binary        =  6
      Struct        =  7
      List          =  8
      Extension     =  9
      FixedSizeList = 10
      Variant       = 11
      Union         = 12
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
      # Child field names when `#tag` is `DTypeTag::Struct`.
      getter field_names : Array(String)
      # Child field types when `#tag` is `DTypeTag::Struct`.
      getter field_dtypes : Array(DType)
      # Element type when `#tag` is `DTypeTag::List` or `DTypeTag::FixedSizeList`.
      getter element_dtype : DType?
      # Fixed element count per list when `#tag` is `DTypeTag::FixedSizeList`.
      getter fixed_list_size : UInt32
      # Extension type identifier when `#tag` is `DTypeTag::Extension`.
      getter ext_id : String?
      # Underlying physical storage type when `#tag` is `DTypeTag::Extension`.
      getter ext_storage : DType?
      # Extension-specific binary metadata payload when `#tag` is `DTypeTag::Extension`.
      getter ext_metadata : Bytes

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

      # Returns an `Extension` logical type identified by `id` backed by `storage` and optional `metadata`.
      def self.extension(id : String, storage : DType, metadata : Bytes = Bytes.empty) : DType
        new(DTypeTag::Extension, nullable: storage.nullable?, ext_id: id, ext_storage: storage, ext_metadata: metadata)
      end

      # Returns a nullable variant of this `DType` (or `self` if already nullable).
      def as_nullable : DType
        return self if @nullable
        if @tag.extension? && (st = @ext_storage)
          return DType.extension(@ext_id || "", st.as_nullable, @ext_metadata)
        end
        DType.new(
          @tag,
          nullable: true,
          ptype: @ptype,
          decimal_precision: @decimal_precision,
          decimal_scale: @decimal_scale,
          field_names: @field_names,
          field_dtypes: @field_dtypes,
          element_dtype: @element_dtype,
          fixed_list_size: @fixed_list_size,
          ext_id: @ext_id,
          ext_storage: @ext_storage,
          ext_metadata: @ext_metadata,
        )
      end

      # Returns a copy of this `DType` with its nullability flag set to `nullable`.
      def with_nullability(nullable : Bool) : DType
        return self if @nullable == nullable
        DType.new(
          @tag, nullable, @ptype, @decimal_precision, @decimal_scale,
          @field_names, @field_dtypes, @element_dtype, @fixed_list_size,
          @ext_id, @ext_storage.try(&.with_nullability(nullable)), @ext_metadata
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
          dtypes << from_data_type(f.data_type, f.nullable?)
        end
        DType.struct(names, dtypes, nullable: false)
      end

      # Converts a `Arrow::DataType` to its Vortex `DType`.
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
        when .decimal128?  then DType.decimal(dt.decimal_precision, dt.decimal_scale, nullable)
        when .date32?
          DType.extension(EXT_DATE, DType.primitive(PType::I32, nullable), Bytes[4_u8])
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
        when .list?
          elem_dt = dt.child_types.try(&.first?) || Arrow::DataType.int64
          DType.list(from_data_type(elem_dt, true), nullable)
        when .struct?
          cnames = dt.child_names || [] of String
          ctypes = dt.child_types || [] of Arrow::DataType
          cdtypes = ctypes.map { |ct| from_data_type(ct, true) }
          DType.struct(cnames.dup, cdtypes, nullable)
        when .dictionary?
          val_dt = dt.child_types.try(&.[1]?) || Arrow::DataType.utf8_view
          from_data_type(val_dt, nullable)
        else
          raise UnsupportedError.new("Unsupported DataType for Vortex DType: #{dt}")
        end
      end

      # Converts a top-level Vortex `Struct` `DType` into an `Arrow::Schema`.
      def to_schema : Arrow::Schema
        raise Error.new("Expected top-level Vortex Struct DType, got #{@tag}") unless @tag.struct?
        fields = Array(Arrow::Field).new(@field_names.size) do |i|
          fd = @field_dtypes[i]
          Arrow::Field.new(@field_names[i], fd.to_data_type, nullable: fd.nullable?)
        end
        Arrow::Schema.new(fields)
      end

      # Converts this Vortex `DType` into its corresponding `Arrow::DataType`.
      def to_data_type : Arrow::DataType
        case @tag
        when .null?   then Arrow::DataType.null
        when .bool?   then Arrow::DataType.boolean
        when .utf8?   then Arrow::DataType.utf8_view
        when .binary? then Arrow::DataType.binary_view
        when .primitive?
          @ptype.not_nil!.to_data_type
        when .decimal?
          Arrow::DataType.decimal128(@decimal_precision, @decimal_scale)
        when .list?, .fixed_size_list?
          elem = @element_dtype || DType.primitive(PType::I64, true)
          Arrow::DataType.list(elem.to_data_type)
        when .struct?
          pairs = Array({String, Arrow::DataType}).new(@field_names.size) do |i|
            {@field_names[i], @field_dtypes[i].to_data_type}
          end
          Arrow::DataType.struct_type(pairs)
        when .extension?
          case @ext_id
          when EXT_DATE
            if @ext_storage.try(&.ptype) == PType::I64
              Arrow::DataType.int64
            else
              Arrow::DataType.date32
            end
          when EXT_TIMESTAMP
            unit = @ext_metadata.size >= 1 ? DType.from_vortex_time_unit(@ext_metadata[0]) : Arrow::TimeUnit::Nanosecond
            tz = if @ext_metadata.size >= 3
                   tz_len = IO::ByteFormat::LittleEndian.decode(UInt16, @ext_metadata[1, 2]).to_i32
                   tz_len > 0 && @ext_metadata.size >= 3 + tz_len ? String.new(@ext_metadata[3, tz_len]) : nil
                 else
                   nil
                 end
            Arrow::DataType.timestamp(unit, tz)
          when EXT_DURATION
            unit = @ext_metadata.size >= 1 ? DType.from_vortex_time_unit(@ext_metadata[0]) : Arrow::TimeUnit::Nanosecond
            Arrow::DataType.duration(unit)
          when EXT_TIME
            unit = @ext_metadata.size >= 1 ? DType.from_vortex_time_unit(@ext_metadata[0]) : Arrow::TimeUnit::Nanosecond
            stor = @ext_storage
            if stor && stor.tag.primitive? && stor.ptype == PType::I32
              Arrow::DataType.int32
            else
              Arrow::DataType.duration(unit)
            end
          else
            (@ext_storage || DType.binary(nullable?)).to_data_type
          end
        else
          raise UnsupportedError.new("Unsupported Vortex DType tag: #{@tag}")
        end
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
                      when .utf8?, .binary?, .variant?, .union?
                        b.start_object(1)
                        b.add_bool(0, @nullable)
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
        read_fb(FB::Table.root(bytes))
      end

      # :nodoc:
      def self.read_fb(t : FB::Table) : DType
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
          dts = payload.get_table_vector(1).map { |st| read_fb(st) }
          DType.struct(names, dts, payload.get_bool(2))
        when .list?
          elem_tbl = payload.get_table(0) || raise Error.new("Missing List element DType")
          DType.list(read_fb(elem_tbl), payload.get_bool(1))
        when .fixed_size_list?
          elem_tbl = payload.get_table(0) || raise Error.new("Missing FixedSizeList element DType")
          DType.fixed_size_list(read_fb(elem_tbl), payload.get_u32(1), payload.get_bool(2))
        when .extension?
          id = payload.get_string(0) || ""
          stor_tbl = payload.get_table(1) || raise Error.new("Missing Extension storage DType")
          meta = payload.get_byte_vector(2) || Bytes.empty
          meta_copy = meta.empty? ? Bytes.empty : Bytes.new(meta.size).tap { |dst| meta.copy_to(dst) }
          DType.extension(id, read_fb(stor_tbl), meta_copy)
        else
          raise UnsupportedError.new("Unsupported Vortex DType tag: #{tag}")
        end
      end
    end
  end
end

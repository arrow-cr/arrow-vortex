require "protobuf"
require "./dtype"

module Arrow
  module Vortex
    # :nodoc:
    module Proto
      @[AlwaysInline]
      def self.encode(& : ::Protobuf::FastWriterRef ->) : Bytes
        ::Protobuf.encode_fast { |w| yield w }
      rescue ex : ::Protobuf::Error
        raise Error.new(ex.message)
      end

      # Zero-copy Protobuf 3 wire reader over a `Bytes` slice with `Arrow::Vortex::Error` translation.
      struct Reader
        def initialize(bytes : Bytes)
          @r = ::Protobuf::SliceReader.new(bytes)
        end

        @[AlwaysInline]
        def eof? : Bool
          @r.eof?
        end

        @[AlwaysInline]
        def read_varint : UInt64
          @r.read_varint
        rescue ex : ::Protobuf::Error
          raise Error.new(ex.message)
        end

        @[AlwaysInline]
        def read_bool : Bool
          @r.read_bool
        rescue ex : ::Protobuf::Error
          raise Error.new(ex.message)
        end

        @[AlwaysInline]
        def read_sint64 : Int64
          @r.read_sint64
        rescue ex : ::Protobuf::Error
          raise Error.new(ex.message)
        end

        @[AlwaysInline]
        def read_fixed32 : UInt32
          @r.read_fixed32
        rescue ex : ::Protobuf::Error
          raise Error.new(ex.message)
        end

        @[AlwaysInline]
        def read_fixed64 : UInt64
          @r.read_fixed64
        rescue ex : ::Protobuf::Error
          raise Error.new(ex.message)
        end

        @[AlwaysInline]
        def read_f32 : Float32
          @r.read_float
        rescue ex : ::Protobuf::Error
          raise Error.new(ex.message)
        end

        @[AlwaysInline]
        def read_f64 : Float64
          @r.read_double
        rescue ex : ::Protobuf::Error
          raise Error.new(ex.message)
        end

        @[AlwaysInline]
        def read_bytes : Bytes
          @r.read_slice
        rescue ex : ::Protobuf::Error
          raise Error.new(ex.message)
        end

        @[AlwaysInline]
        def read_string : String
          @r.read_string
        rescue ex : ::Protobuf::Error
          raise Error.new(ex.message)
        end

        @[AlwaysInline]
        def next_tag : {Int32, Int32}?
          tag = @r.next_tag
          tag ? {tag[0], tag[1].to_i32} : nil
        rescue ex : ::Protobuf::Error
          raise Error.new(ex.message)
        end

        @[AlwaysInline]
        def skip(wire_type : Int32 | UInt8) : Nil
          @r.skip_field(wire_type.to_u8)
        rescue ex : ::Protobuf::Error
          raise Error.new(ex.message)
        end

        @[AlwaysInline]
        def each_field(&)
          while tag = next_tag
            yield tag[0], tag[1]
          end
        end
      end

      # Buffered Protobuf 3 wire writer delegating to `Protobuf::Writer`.
      class Writer
        @w = ::Protobuf::Writer.new

        def to_slice : Bytes
          @w.to_slice
        end

        def write_u64(field : Int32, v : UInt64) : Nil
          @w.write_uint64_field(field, v)
        end

        def write_u64_always(field : Int32, v : UInt64) : Nil
          @w.write_uint64_field(field, v, emit_default: true)
        end

        def write_u32(field : Int32, v : UInt32) : Nil
          @w.write_uint32_field(field, v)
        end

        def write_bool(field : Int32, v : Bool) : Nil
          @w.write_bool_field(field, v, emit_default: true)
        end

        def write_sint64(field : Int32, v : Int64) : Nil
          @w.write_sint64_field(field, v, emit_default: true)
        end

        def write_f32(field : Int32, v : Float32) : Nil
          @w.write_float_field(field, v, emit_default: true)
        end

        def write_f64(field : Int32, v : Float64) : Nil
          @w.write_double_field(field, v, emit_default: true)
        end

        def write_bytes(field : Int32, data : Bytes) : Nil
          @w.write_bytes_field(field, data, emit_empty: true)
        end

        def write_string(field : Int32, s : String) : Nil
          @w.write_string_field(field, s, emit_empty: true)
        end
      end
    end

    # Decoded `vortex.scalar.ScalarValue` (`vortex-proto-0.76.0/proto/scalar.proto`).
    #
    # ```
    # scalar = Arrow::Vortex::VortexScalar.from_i64(42_i64)
    # bytes = scalar.to_proto
    # decoded = Arrow::Vortex::VortexScalar.from_proto(bytes)
    # decoded.as_i64 # => 42_i64
    # ```
    struct VortexScalar
      # Deepest nesting of lists, variants and unions that `from_proto` reads.
      private MAX_DEPTH = 100

      # Discriminant identifying the active variant stored in a `VortexScalar`.
      enum Kind
        Null
        Bool
        Int64
        UInt64
        Float32
        Float64
        String
        Bytes
        List
        F16
        # `#bytes_val` holds the `DType` message and `#list_val` the single value.
        Variant
        # `#u64_val` holds the type id and `#list_val` the single value.
        Union
      end

      # Active variant discriminant.
      getter kind : Kind
      # Stored boolean value when `#kind` is `Kind::Bool`.
      getter bool_val : Bool = false
      # Stored signed 64-bit integer when `#kind` is `Kind::Int64`.
      getter i64_val : Int64 = 0_i64
      # Stored unsigned 64-bit integer (or raw `F16` bits) when `#kind` is `Kind::UInt64` or `Kind::F16`.
      getter u64_val : UInt64 = 0_u64
      # Stored 32-bit float when `#kind` is `Kind::Float32`.
      getter f32_val : Float32 = 0.0_f32
      # Stored 64-bit float when `#kind` is `Kind::Float64`.
      getter f64_val : Float64 = 0.0_f64
      # Stored UTF-8 string when `#kind` is `Kind::String`.
      getter str_val : String = ""
      # Stored binary payload when `#kind` is `Kind::Bytes`.
      getter bytes_val : Bytes = Bytes.empty
      # Stored nested scalar elements when `#kind` is `Kind::List`.
      getter list_val : Array(VortexScalar) = [] of VortexScalar

      # Creates a `VortexScalar` directly with the given `kind` and payload fields.
      # Prefer the typed constructors (`.from_i64`, `.from_string`, `.null`, etc.).
      def initialize(
        @kind : Kind,
        @bool_val : Bool = false,
        @i64_val : Int64 = 0_i64,
        @u64_val : UInt64 = 0_u64,
        @f32_val : Float32 = 0.0_f32,
        @f64_val : Float64 = 0.0_f64,
        @str_val : String = "",
        @bytes_val : Bytes = Bytes.empty,
        @list_val : Array(VortexScalar) = [] of VortexScalar,
      )
      end

      # Returns `true` if this scalar represents a SQL/Vortex null value.
      def null? : Bool
        @kind.null?
      end

      # Returns a null `VortexScalar`.
      def self.null : VortexScalar
        new(Kind::Null)
      end

      # Creates a boolean `VortexScalar`.
      def self.from_bool(v : Bool) : VortexScalar
        new(Kind::Bool, bool_val: v)
      end

      # Creates a signed 64-bit integer `VortexScalar`.
      def self.from_i64(v : Int64) : VortexScalar
        new(Kind::Int64, i64_val: v)
      end

      # Creates an unsigned 64-bit integer `VortexScalar`.
      def self.from_u64(v : UInt64) : VortexScalar
        new(Kind::UInt64, u64_val: v)
      end

      # Creates a 32-bit floating-point `VortexScalar`.
      def self.from_f32(v : Float32) : VortexScalar
        new(Kind::Float32, f32_val: v)
      end

      # Creates a 64-bit floating-point `VortexScalar`.
      def self.from_f64(v : Float64) : VortexScalar
        new(Kind::Float64, f64_val: v)
      end

      # Creates a UTF-8 string `VortexScalar`.
      def self.from_string(v : String) : VortexScalar
        new(Kind::String, str_val: v)
      end

      # Creates a binary `VortexScalar`.
      def self.from_bytes(v : Bytes) : VortexScalar
        new(Kind::Bytes, bytes_val: v)
      end

      # Alias for `.from_bool`.
      def self.bool(v : Bool) : VortexScalar
        from_bool(v)
      end

      # Alias for `.from_i64`.
      def self.int(v : Int64) : VortexScalar
        from_i64(v)
      end

      # Alias for `.from_u64`.
      def self.uint(v : UInt64) : VortexScalar
        from_u64(v)
      end

      # Alias for `.from_f32`.
      def self.f32(v : Float32) : VortexScalar
        from_f32(v)
      end

      # Alias for `.from_f64`.
      def self.f64(v : Float64) : VortexScalar
        from_f64(v)
      end

      # Alias for `.from_string`.
      def self.utf8(v : String) : VortexScalar
        from_string(v)
      end

      # Alias for `.from_bytes`.
      def self.bytes(v : Bytes) : VortexScalar
        from_bytes(v)
      end

      # Returns the boolean payload.
      def as_bool : Bool
        @bool_val
      end

      # Returns the integer payload as signed 64-bit, whichever signedness it was stored with.
      def as_i64 : Int64
        @kind.int64? ? @i64_val : @u64_val.to_i64!
      end

      # Returns the integer payload as unsigned 64-bit, whichever signedness it was stored with
      # (or raw `F16` bits).
      def as_u64 : UInt64
        @kind.int64? ? @i64_val.to_u64! : @u64_val
      end

      # Returns the 32-bit float payload.
      def as_f32 : Float32
        @f32_val
      end

      # Returns the 64-bit float payload.
      def as_f64 : Float64
        @f64_val
      end

      # Returns the binary payload (or UTF-8 byte slice when `#kind` is `Kind::String`).
      def as_bytes : Bytes
        @kind.bytes? ? @bytes_val : @str_val.to_slice
      end

      # Serializes this scalar as a `vortex.scalar.ScalarValue` Protobuf message.
      def to_proto : Bytes
        Proto.encode do |w|
          case @kind
          when .null?
            w.write_uint64_field(1, 0_u64, emit_default: true)
          when .bool?
            w.write_bool_field(2, @bool_val, emit_default: true)
          when .int64?
            w.write_sint64_field(3, @i64_val, emit_default: true)
          when .u_int64?
            w.write_uint64_field(4, @u64_val, emit_default: true)
          when .float32?
            w.write_float_field(5, @f32_val, emit_default: true)
          when .float64?
            w.write_double_field(6, @f64_val, emit_default: true)
          when .string?
            w.write_string_field(7, @str_val, emit_empty: true)
          when .bytes?
            w.write_bytes_field(8, @bytes_val, emit_empty: true)
          when .list?
            w.write_message(9) do |lw|
              @list_val.each { |el| lw.write_bytes_field(1, el.to_proto, emit_empty: true) }
            end
          when .f16?
            w.write_uint64_field(10, @u64_val, emit_default: true)
          when .variant?
            w.write_message(11) do |vw|
              vw.write_bytes_field(1, @bytes_val, emit_empty: true)
              vw.write_bytes_field(2, @list_val[0].to_proto, emit_empty: true)
            end
          when .union?
            w.write_message(12) do |uw|
              uw.write_uint64_field(1, @u64_val)
              uw.write_bytes_field(2, @list_val[0].to_proto, emit_empty: true)
            end
          end
        end
      end

      # Decodes a `VortexScalar` from a `vortex.scalar.ScalarValue` Protobuf byte slice.
      def self.from_proto(bytes : Bytes) : VortexScalar
        from_proto(bytes, 0)
      end

      private def self.from_proto(bytes : Bytes, depth : Int32) : VortexScalar
        raise Error.new("Vortex scalar is nested deeper than #{MAX_DEPTH}") if depth > MAX_DEPTH
        return VortexScalar.null if bytes.empty?
        r = ::Protobuf::SliceReader.new(bytes)
        r.each_field do |field, wire|
          case field
          when 1
            r.read_varint
            return VortexScalar.null
          when 2
            return VortexScalar.from_bool(r.read_bool)
          when 3
            return VortexScalar.from_i64(r.read_sint64)
          when 4
            return VortexScalar.from_u64(r.read_varint)
          when 5
            return VortexScalar.from_f32(r.read_float)
          when 6
            return VortexScalar.from_f64(r.read_double)
          when 7
            return VortexScalar.from_string(r.read_string)
          when 8
            return VortexScalar.from_bytes(r.read_bytes)
          when 9
            lr = r.read_sub_reader
            items = [] of VortexScalar
            lr.each_field do |lf, lw|
              if lf == 1 && lw == ::Protobuf::WIRE_LEN
                items << from_proto(lr.read_slice, depth + 1)
              else
                lr.skip_field(lw, lf)
              end
            end
            return VortexScalar.new(Kind::List, list_val: items)
          when 10
            return VortexScalar.new(Kind::F16, u64_val: r.read_varint)
          when 11, 12
            type_id = 0_u64
            dtype = Bytes.empty
            value = VortexScalar.null
            r.read_sub_reader.tap do |nested|
              nested.each_field do |nf, nw|
                case {nf, nw}
                when {1, ::Protobuf::WIRE_VARINT} then type_id = nested.read_varint
                when {1, ::Protobuf::WIRE_LEN}    then dtype = nested.read_slice
                when {2, ::Protobuf::WIRE_LEN}    then value = from_proto(nested.read_slice, depth + 1)
                else                                   nested.skip_field(nw, nf)
                end
              end
            end
            return VortexScalar.new(field == 11 ? Kind::Variant : Kind::Union, u64_val: type_id, bytes_val: dtype, list_val: [value])
          else
            r.skip_field(wire, field)
          end
        end
        VortexScalar.null
      rescue ex : ::Protobuf::Error
        raise Error.new(ex.message)
      end
    end

    # Shared `PatchesMetadata` (`vortex-array-0.76.0/src/patches.rs`) describing
    # sparse exception patches attached to encodings such as BitPacked and ALP.
    struct PatchesMeta
      # Number of patch entries.
      getter len : UInt64
      # Starting logical row offset applied to patch indices.
      getter offset : UInt64
      # Primitive integer type of the patch index child array.
      getter indices_ptype : PType
      # Optional number of chunk-offset entries for chunk-indexed patches.
      getter chunk_offsets_len : UInt64?
      # Optional primitive integer type of the chunk-offset child array.
      getter chunk_offsets_ptype : PType?
      # Optional starting row offset within the first patch chunk.
      getter offset_within_chunk : UInt64?

      # Creates a `PatchesMeta` descriptor.
      def initialize(
        @len : UInt64 = 0_u64,
        @offset : UInt64 = 0_u64,
        @indices_ptype : PType = PType::U8,
        @chunk_offsets_len : UInt64? = nil,
        @chunk_offsets_ptype : PType? = nil,
        @offset_within_chunk : UInt64? = nil,
      )
      end

      # Decodes a `PatchesMeta` from its Protobuf wire representation.
      def self.from_proto(bytes : Bytes) : PatchesMeta
        len = 0_u64
        offset = 0_u64
        iptype = PType::U8
        co_len : UInt64? = nil
        co_ptype : PType? = nil
        owc : UInt64? = nil
        r = ::Protobuf::SliceReader.new(bytes)
        r.each_field do |f, w|
          case f
          when 1 then len = r.read_varint
          when 2 then offset = r.read_varint
          when 3 then iptype = PType.from_value(r.read_varint.to_u8)
          when 4 then co_len = r.read_varint
          when 5 then co_ptype = PType.from_value(r.read_varint.to_u8)
          when 6 then owc = r.read_varint
          else        r.skip_field(w, f)
          end
        end
        new(len, offset, iptype, co_len, co_ptype, owc)
      rescue ex : ::Protobuf::Error
        raise Error.new(ex.message)
      end
    end
  end
end

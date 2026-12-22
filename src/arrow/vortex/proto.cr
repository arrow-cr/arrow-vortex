require "./dtype"

module Arrow
  module Vortex
    # Lightweight Protobuf 3 wire reader/writer for Vortex 0.76 encoding & layout metadata
    # and `vortex.scalar.ScalarValue`.
    module Proto
      struct Reader
        getter bytes : Bytes
        property pos : Int32

        def initialize(@bytes : Bytes, @pos : Int32 = 0)
        end

        def eof? : Bool
          @pos >= @bytes.size
        end

        def read_varint : UInt64
          res = 0_u64
          shift = 0
          loop do
            raise Error.new("Unexpected EOF in protobuf varint") if @pos >= @bytes.size
            b = @bytes[@pos]
            @pos += 1
            res |= ((b & 0x7F_u8).to_u64 << shift)
            break if (b & 0x80_u8) == 0_u8
            shift += 7
          end
          res
        end

        def read_bool : Bool
          read_varint != 0_u64
        end

        def read_sint64 : Int64
          u = read_varint
          ((u >> 1).to_i64!) ^ (-(u & 1_u64).to_i64!)
        end

        def read_fixed32 : UInt32
          raise Error.new("Unexpected EOF in protobuf fixed32") if @pos + 4 > @bytes.size
          v = IO::ByteFormat::LittleEndian.decode(UInt32, @bytes[@pos, 4])
          @pos += 4
          v
        end

        def read_fixed64 : UInt64
          raise Error.new("Unexpected EOF in protobuf fixed64") if @pos + 8 > @bytes.size
          v = IO::ByteFormat::LittleEndian.decode(UInt64, @bytes[@pos, 8])
          @pos += 8
          v
        end

        def read_f32 : Float32
          raise Error.new("Unexpected EOF in protobuf f32") if @pos + 4 > @bytes.size
          v = IO::ByteFormat::LittleEndian.decode(Float32, @bytes[@pos, 4])
          @pos += 4
          v
        end

        def read_f64 : Float64
          raise Error.new("Unexpected EOF in protobuf f64") if @pos + 8 > @bytes.size
          v = IO::ByteFormat::LittleEndian.decode(Float64, @bytes[@pos, 8])
          @pos += 8
          v
        end

        def read_bytes : Bytes
          len = read_varint.to_i32
          raise Error.new("Unexpected EOF in protobuf bytes (#{len})") if @pos + len > @bytes.size
          s = @bytes[@pos, len]
          @pos += len
          s
        end

        def read_string : String
          String.new(read_bytes)
        end

        # Reads next `{field_number, wire_type}`, or `nil` at EOF.
        def next_tag : {Int32, Int32}?
          return nil if eof?
          key = read_varint
          {(key >> 3).to_i32, (key & 0x07_u64).to_i32}
        end

        def skip(wire_type : Int32) : Nil
          case wire_type
          when 0 then read_varint
          when 1 then @pos += 8
          when 2 then read_bytes
          when 5 then @pos += 4
          else        raise Error.new("Unsupported protobuf wire type #{wire_type}")
          end
        end

        def each_field(&)
          while tag = next_tag
            yield tag[0], tag[1]
          end
        end
      end

      class Writer
        @io = IO::Memory.new

        def to_slice : Bytes
          @io.to_slice
        end

        def write_varint(v : UInt64) : Nil
          n = v
          loop do
            b = (n & 0x7F_u64).to_u8
            n >>= 7
            if n != 0_u64
              @io.write_byte(b | 0x80_u8)
            else
              @io.write_byte(b)
              break
            end
          end
        end

        def write_tag(field : Int32, wire_type : Int32) : Nil
          write_varint(((field.to_u64 << 3) | wire_type.to_u64))
        end

        def write_u64(field : Int32, v : UInt64) : Nil
          return if v == 0_u64
          write_tag(field, 0)
          write_varint(v)
        end

        def write_u64_always(field : Int32, v : UInt64) : Nil
          write_tag(field, 0)
          write_varint(v)
        end

        def write_u32(field : Int32, v : UInt32) : Nil
          return if v == 0_u32
          write_tag(field, 0)
          write_varint(v.to_u64)
        end

        def write_bool(field : Int32, v : Bool) : Nil
          write_tag(field, 0)
          write_varint(v ? 1_u64 : 0_u64)
        end

        def write_sint64(field : Int32, v : Int64) : Nil
          write_tag(field, 0)
          zz = ((v << 1) ^ (v >> 63)).to_u64!
          write_varint(zz)
        end

        def write_f32(field : Int32, v : Float32) : Nil
          write_tag(field, 5)
          @io.write_bytes(v, IO::ByteFormat::LittleEndian)
        end

        def write_f64(field : Int32, v : Float64) : Nil
          write_tag(field, 1)
          @io.write_bytes(v, IO::ByteFormat::LittleEndian)
        end

        def write_bytes(field : Int32, data : Bytes) : Nil
          write_tag(field, 2)
          write_varint(data.size.to_u64)
          @io.write(data) unless data.empty?
        end

        def write_string(field : Int32, s : String) : Nil
          write_bytes(field, s.to_slice)
        end
      end
    end

    # Decoded `vortex.scalar.ScalarValue` (`vortex-proto-0.76.0/proto/scalar.proto`).
    struct VortexScalar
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
      end

      getter kind : Kind
      getter bool_val : Bool = false
      getter i64_val : Int64 = 0_i64
      getter u64_val : UInt64 = 0_u64
      getter f32_val : Float32 = 0.0_f32
      getter f64_val : Float64 = 0.0_f64
      getter str_val : String = ""
      getter bytes_val : Bytes = Bytes.empty
      getter list_val : Array(VortexScalar) = [] of VortexScalar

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

      def null? : Bool
        @kind.null?
      end

      def self.null : VortexScalar
        new(Kind::Null)
      end

      def self.from_bool(v : Bool) : VortexScalar
        new(Kind::Bool, bool_val: v)
      end

      def self.from_i64(v : Int64) : VortexScalar
        new(Kind::Int64, i64_val: v)
      end

      def self.from_u64(v : UInt64) : VortexScalar
        new(Kind::UInt64, u64_val: v)
      end

      def self.from_f32(v : Float32) : VortexScalar
        new(Kind::Float32, f32_val: v)
      end

      def self.from_f64(v : Float64) : VortexScalar
        new(Kind::Float64, f64_val: v)
      end

      def self.from_string(v : String) : VortexScalar
        new(Kind::String, str_val: v)
      end

      def self.from_bytes(v : Bytes) : VortexScalar
        new(Kind::Bytes, bytes_val: v)
      end

      def self.bool(v : Bool) : VortexScalar
        from_bool(v)
      end

      def self.int(v : Int64) : VortexScalar
        from_i64(v)
      end

      def self.uint(v : UInt64) : VortexScalar
        from_u64(v)
      end

      def self.f32(v : Float32) : VortexScalar
        from_f32(v)
      end

      def self.f64(v : Float64) : VortexScalar
        from_f64(v)
      end

      def self.utf8(v : String) : VortexScalar
        from_string(v)
      end

      def self.bytes(v : Bytes) : VortexScalar
        from_bytes(v)
      end

      def as_bool : Bool
        @bool_val
      end

      def as_i64 : Int64
        @i64_val
      end

      def as_u64 : UInt64
        @u64_val
      end

      def as_f32 : Float32
        @f32_val
      end

      def as_f64 : Float64
        @f64_val
      end

      def as_bytes : Bytes
        @kind.bytes? ? @bytes_val : @str_val.to_slice
      end

      def to_proto : Bytes
        w = Proto::Writer.new
        case @kind
        when .null?
          w.write_u64_always(1, 0_u64)
        when .bool?
          w.write_bool(2, @bool_val)
        when .int64?
          w.write_sint64(3, @i64_val)
        when .u_int64?
          w.write_u64_always(4, @u64_val)
        when .float32?
          w.write_f32(5, @f32_val)
        when .float64?
          w.write_f64(6, @f64_val)
        when .string?
          w.write_string(7, @str_val)
        when .bytes?
          w.write_bytes(8, @bytes_val)
        when .list?
          lw = Proto::Writer.new
          @list_val.each { |el| lw.write_bytes(1, el.to_proto) }
          w.write_bytes(9, lw.to_slice)
        when .f16?
          w.write_u64_always(10, @u64_val)
        end
        w.to_slice
      end

      def self.from_proto(bytes : Bytes) : VortexScalar
        return VortexScalar.null if bytes.empty?
        r = Proto::Reader.new(bytes)
        r.each_field do |field, wire|
          case field
          when 1
            r.read_varint
            return VortexScalar.null
          when 2
            return VortexScalar.from_bool(r.read_varint != 0_u64)
          when 3
            return VortexScalar.from_i64(r.read_sint64)
          when 4
            return VortexScalar.from_u64(r.read_varint)
          when 5
            return VortexScalar.from_f32(r.read_f32)
          when 6
            return VortexScalar.from_f64(r.read_f64)
          when 7
            return VortexScalar.from_string(r.read_string)
          when 8
            raw = r.read_bytes
            copy = Bytes.new(raw.size).tap { |d| raw.copy_to(d) }
            return VortexScalar.from_bytes(copy)
          when 9
            lv = r.read_bytes
            items = [] of VortexScalar
            lr = Proto::Reader.new(lv)
            lr.each_field do |lf, lw|
              if lf == 1 && lw == 2
                items << from_proto(lr.read_bytes)
              else
                lr.skip(lw)
              end
            end
            return VortexScalar.new(Kind::List, list_val: items)
          when 10
            return VortexScalar.new(Kind::F16, u64_val: r.read_varint)
          else
            r.skip(wire)
          end
        end
        VortexScalar.null
      end
    end

    # Shared `PatchesMetadata` (`vortex-array-0.76.0/src/patches.rs`).
    struct PatchesMeta
      getter len : UInt64
      getter offset : UInt64
      getter indices_ptype : PType
      getter chunk_offsets_len : UInt64?
      getter chunk_offsets_ptype : PType?
      getter offset_within_chunk : UInt64?

      def initialize(
        @len : UInt64 = 0_u64,
        @offset : UInt64 = 0_u64,
        @indices_ptype : PType = PType::U8,
        @chunk_offsets_len : UInt64? = nil,
        @chunk_offsets_ptype : PType? = nil,
        @offset_within_chunk : UInt64? = nil,
      )
      end

      def self.from_proto(bytes : Bytes) : PatchesMeta
        len = 0_u64
        offset = 0_u64
        iptype = PType::U8
        co_len : UInt64? = nil
        co_ptype : PType? = nil
        owc : UInt64? = nil
        r = Proto::Reader.new(bytes)
        r.each_field do |f, w|
          case f
          when 1 then len = r.read_varint
          when 2 then offset = r.read_varint
          when 3 then iptype = PType.from_value(r.read_varint.to_u8)
          when 4 then co_len = r.read_varint
          when 5 then co_ptype = PType.from_value(r.read_varint.to_u8)
          when 6 then owc = r.read_varint
          else        r.skip(w)
          end
        end
        new(len, offset, iptype, co_len, co_ptype, owc)
      end
    end
  end
end

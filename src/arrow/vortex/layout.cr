require "sync"
require "arrow-ipc"
require "./proto"
require "./dtype"
require "./encodings"

module Arrow
  module Vortex
    # Official Vortex container magic bytes (`VTXF`) and EOF trailer constants.
    MAGIC          = "VTXF".to_slice
    FORMAT_VERSION = 1_u16
    EOF_SIZE       =     8 # u16 version + u16 postscript_length + 4-byte 'VTXF'

    # Built-in Vortex 0.76.0 layout Wire IDs registered in `Footer.layout_specs`.
    LAYOUT_FLAT    = "vortex.flat"
    LAYOUT_STRUCT  = "vortex.struct"
    LAYOUT_CHUNKED = "vortex.chunked"
    LAYOUT_DICT    = "vortex.dict"
    LAYOUT_ZONED   = "vortex.zoned"
    LAYOUT_STATS   = "vortex.stats"

    # Registry for custom transparent wrapper layout IDs whose first child (`children[0]`)
    # delegates directly to the underlying data layout.
    @@transparent_layouts = Set(String).new
    @@transparent_layouts_lock = Sync::RWLock.new

    def self.register_transparent_layout(id : String) : Nil
      @@transparent_layouts_lock.write { @@transparent_layouts << id }
    end

    def self.transparent_layout?(id : String) : Bool
      @@transparent_layouts_lock.read { @@transparent_layouts.includes?(id) }
    end

    # Official `vortex-array::Stat` bit indices used in `vortex.stats` metadata bitsets.
    enum StatKind : UInt8
      IsConstant              = 0
      IsSorted                = 1
      IsStrictSorted          = 2
      Max                     = 3
      Min                     = 4
      Sum                     = 5
      NullCount               = 6
      UncompressedSizeInBytes = 7
      NaNCount                = 8
    end

    # Fixed-size 16-byte FlatBuffers struct locating a physical byte range in a `.vortex` file.
    # Matches `footer.fbs::SegmentSpec`.
    struct SegmentSpec
      BYTE_SIZE = 16

      getter offset : UInt64
      getter length : UInt32
      getter alignment_exponent : UInt8
      getter compression : UInt8
      getter encryption : UInt16

      def initialize(
        @offset : UInt64,
        @length : UInt32,
        @alignment_exponent : UInt8 = 6_u8,
        @compression : UInt8 = 0_u8,
        @encryption : UInt16 = 0_u16,
      )
      end

      def alignment_bytes : Int32
        1 << @alignment_exponent.to_i32
      end

      def write_inline(b : FB::Builder) : UInt32
        b.prep(8, BYTE_SIZE)
        b.place_u16(@encryption)
        b.place_u8(@compression)
        b.place_u8(@alignment_exponent)
        b.place_u32(@length)
        b.place_u64(@offset)
        b.current_offset
      end

      def self.read_at(bytes : Bytes, pos : Int32) : SegmentSpec
        off = IO::ByteFormat::LittleEndian.decode(UInt64, bytes[pos, 8])
        len = IO::ByteFormat::LittleEndian.decode(UInt32, bytes[pos + 8, 4])
        align = bytes[pos + 12]
        comp = bytes[pos + 13]
        enc = IO::ByteFormat::LittleEndian.decode(UInt16, bytes[pos + 14, 2])
        new(off, len, align, comp, enc)
      end

      # Serializes as a `footer.fbs::PostscriptSegment` TABLE.
      def write_postscript_segment(b : FB::Builder) : UInt32
        # table PostscriptSegment { offset: uint64(0), length: uint32(1), alignment_exponent: uint8(2), _compression(3), _encryption(4) }
        b.start_object(5)
        b.add_u64(0, @offset)
        b.add_u32(1, @length)
        b.add_u8(2, @alignment_exponent)
        b.end_object
      end

      def self.read_postscript_segment(t : FB::Table) : SegmentSpec
        off = t.get_u64(0)
        len = t.get_u32(1)
        align = t.get_u8(2)
        comp = 0_u8
        if ct = t.get_table(3)
          comp = ct.get_u8(0)
        end
        enc = t.get_table(4).nil? ? 0_u16 : 1_u16
        new(off, len, align, comp, enc)
      end
    end

    # File-tail `Postscript` FlatBuffer (`footer.fbs::Postscript`).
    # Each field is a `PostscriptSegment` TABLE locating `dtype`, `layout`, optional `statistics`, and `footer`.
    class Postscript
      getter dtype : SegmentSpec?
      getter layout : SegmentSpec
      getter statistics : SegmentSpec?
      getter footer : SegmentSpec

      def initialize(
        @dtype : SegmentSpec?,
        @layout : SegmentSpec,
        @footer : SegmentSpec,
        @statistics : SegmentSpec? = nil,
      )
      end

      def to_flatbuffer : Bytes
        b = FB::Builder.new(256)
        dtype_off = @dtype.try(&.write_postscript_segment(b)) || 0_u32
        layout_off = @layout.write_postscript_segment(b)
        stats_off = @statistics.try(&.write_postscript_segment(b)) || 0_u32
        footer_off = @footer.write_postscript_segment(b)

        # table Postscript { dtype(0), layout(1), statistics(2), footer(3) }
        b.start_object(4)
        b.add_uoffset(0, dtype_off) if dtype_off != 0_u32
        b.add_uoffset(1, layout_off)
        b.add_uoffset(2, stats_off) if stats_off != 0_u32
        b.add_uoffset(3, footer_off)
        b.finish(b.end_object)
      end

      def self.from_flatbuffer(bytes : Bytes) : Postscript
        t = FB::Table.root(bytes)
        dtype = t.get_table(0).try { |st| SegmentSpec.read_postscript_segment(st) }
        layout_t = t.get_table(1) || raise Error.new("Missing Postscript.layout segment")
        stats = t.get_table(2).try { |st| SegmentSpec.read_postscript_segment(st) }
        footer_t = t.get_table(3) || raise Error.new("Missing Postscript.footer segment")

        new(
          dtype,
          SegmentSpec.read_postscript_segment(layout_t),
          SegmentSpec.read_postscript_segment(footer_t),
          stats,
        )
      end
    end

    # File `Footer` FlatBuffer (`footer.fbs::Footer`) holding the interned `ArraySpec`/`LayoutSpec`
    # dictionaries and the master `SegmentSpec` inline-struct table.
    class Footer
      getter array_specs : Array(String)
      getter layout_specs : Array(String)
      getter segment_specs : Array(SegmentSpec)
      getter compression_specs : Array(UInt8)
      getter encryption_specs_count : Int32

      def initialize(
        @array_specs : Array(String),
        @layout_specs : Array(String),
        @segment_specs : Array(SegmentSpec),
        @compression_specs : Array(UInt8) = [] of UInt8,
        @encryption_specs_count : Int32 = 0,
      )
      end

      def to_flatbuffer : Bytes
        b = FB::Builder.new(512)
        arr_offs = @array_specs.map do |s|
          so = b.create_string(s)
          b.start_object(1)
          b.add_uoffset(0, so)
          b.end_object
        end
        arr_vec = b.create_offset_vector(arr_offs)

        lay_offs = @layout_specs.map do |s|
          so = b.create_string(s)
          b.start_object(1)
          b.add_uoffset(0, so)
          b.end_object
        end
        lay_vec = b.create_offset_vector(lay_offs)

        b.start_vector(SegmentSpec::BYTE_SIZE, @segment_specs.size, 8)
        (@segment_specs.size - 1).downto(0) do |i|
          @segment_specs[i].write_inline(b)
        end
        seg_vec = b.end_vector(@segment_specs.size)

        # table Footer { array_specs(0), layout_specs(1), segment_specs(2), compression_specs(3), encryption_specs(4) }
        b.start_object(5)
        b.add_uoffset(0, arr_vec)
        b.add_uoffset(1, lay_vec)
        b.add_uoffset(2, seg_vec)
        b.finish(b.end_object)
      end

      def self.from_flatbuffer(bytes : Bytes) : Footer
        t = FB::Table.root(bytes)
        array_specs = t.get_table_vector(0).map { |st| st.get_string(0) || "" }
        layout_specs = t.get_table_vector(1).map { |st| st.get_string(0) || "" }
        segs = if info = t.vector_info(2)
                 dpos, len = info
                 Array(SegmentSpec).new(len) { |i| SegmentSpec.read_at(bytes, dpos + i * SegmentSpec::BYTE_SIZE) }
               else
                 [] of SegmentSpec
               end
        comp_specs = t.get_table_vector(3).map { |st| st.get_u8(0) }
        enc_count = t.get_table_vector(4).size
        new(array_specs, layout_specs, segs, comp_specs, enc_count)
      end
    end

    # Composable physical `Layout` tree node (`layout.fbs::Layout`).
    # Exact slot order: encoding(0), row_count(1), metadata(2), children(3), segments(4).
    class LayoutNode
      getter encoding_idx : UInt16
      getter row_count : UInt64
      getter metadata : Bytes
      getter children : Array(LayoutNode)
      getter segments : Array(UInt32)

      def initialize(
        @encoding_idx : UInt16,
        @row_count : UInt64,
        @children : Array(LayoutNode) = [] of LayoutNode,
        @segments : Array(UInt32) = [] of UInt32,
        @metadata : Bytes = Bytes.empty,
      )
      end

      def to_flatbuffer : Bytes
        b = FB::Builder.new(512)
        b.finish(write_fb(b))
      end

      def write_fb(b : FB::Builder) : UInt32
        meta_off = @metadata.empty? ? 0_u32 : b.create_byte_vector(@metadata)
        child_offs = @children.map { |c| c.write_fb(b) }
        children_vec = child_offs.empty? ? 0_u32 : b.create_offset_vector(child_offs)
        segs_vec = if @segments.empty?
                     0_u32
                   else
                     b.start_vector(4, @segments.size, 4)
                     (@segments.size - 1).downto(0) { |i| b.place_u32(@segments[i]) }
                     b.end_vector(@segments.size)
                   end

        # table Layout { encoding: u16 (0), row_count: u64 (1), metadata: [u8] (2), children: [Layout] (3), segments: [u32] (4) }
        b.start_object(5)
        b.add_u16(0, @encoding_idx)
        b.add_u64(1, @row_count)
        b.add_uoffset(2, meta_off) if meta_off != 0_u32
        b.add_uoffset(3, children_vec) if children_vec != 0_u32
        b.add_uoffset(4, segs_vec) if segs_vec != 0_u32
        b.end_object
      end

      def self.from_flatbuffer(bytes : Bytes) : LayoutNode
        read_fb(FB::Table.root(bytes))
      end

      def self.read_fb(t : FB::Table) : LayoutNode
        enc = t.get_u16(0)
        rc = t.get_u64(1)
        meta = t.get_byte_vector(2) || Bytes.empty
        meta_copy = meta.empty? ? Bytes.empty : Bytes.new(meta.size).tap { |dst| meta.copy_to(dst) }
        children = t.get_table_vector(3).map { |ct| read_fb(ct) }
        segments = if info = t.vector_info(4)
                     dpos, len = info
                     Array(UInt32).new(len) { |i| t.read_u32(dpos + i * 4) }
                   else
                     [] of UInt32
                   end
        new(enc, rc, children, segments, meta_copy)
      end
    end

    # Parsed metadata for `vortex.flat` (`FlatLayoutMetadata`).
    struct FlatLayoutMeta
      getter array_encoding_tree : Bytes?

      def initialize(@array_encoding_tree : Bytes? = nil)
      end

      def self.parse(bytes : Bytes) : FlatLayoutMeta
        return new(nil) if bytes.empty?
        r = Proto::Reader.new(bytes)
        tree : Bytes? = nil
        while tag = r.next_tag
          field, wire = tag
          case field
          when 1 then tree = r.read_bytes
          else        r.skip(wire)
          end
        end
        new(tree)
      end
    end

    # Parsed metadata for `vortex.dict` layout (`DictLayoutMetadata`).
    struct DictLayoutMeta
      getter codes_ptype : PType
      getter is_nullable_codes : Bool?
      getter all_values_referenced : Bool?

      def initialize(
        @codes_ptype : PType,
        @is_nullable_codes : Bool? = nil,
        @all_values_referenced : Bool? = nil,
      )
      end

      def self.parse(bytes : Bytes) : DictLayoutMeta
        r = Proto::Reader.new(bytes)
        cp = PType::U8
        nullable_codes : Bool? = nil
        all_ref : Bool? = nil
        while tag = r.next_tag
          field, wire = tag
          case field
          when 1 then cp = PType.from_value(r.read_varint.to_u8)
          when 2 then nullable_codes = r.read_bool
          when 3 then all_ref = r.read_bool
          else        r.skip(wire)
          end
        end
        new(cp, nullable_codes, all_ref)
      end
    end

    # Parsed metadata for `vortex.stats` (legacy zone map) and `vortex.zoned` (0.76 aggregate zone map).
    struct ZoneLayoutMeta
      getter zone_len : UInt32
      getter stats_dtype : DType?
      getter min_field : String?
      getter max_field : String?
      getter min_trunc_field : String?
      getter max_trunc_field : String?
      getter null_count_field : String?

      def initialize(
        @zone_len : UInt32,
        @stats_dtype : DType? = nil,
        @min_field : String? = nil,
        @max_field : String? = nil,
        @min_trunc_field : String? = nil,
        @max_trunc_field : String? = nil,
        @null_count_field : String? = nil,
      )
      end

      # Encodes spec-compliant Vortex 0.76 `vortex.zoned` metadata:
      # `[version = 1_u8][ZonedMetadata protobuf { zone_len(1), aggregate_specs[](2) }]`.
      def self.encode_zoned(zone_len : UInt32, aggregate_ids : Array(String)) : Bytes
        raise ArgumentError.new("vortex.zoned zone_len must be > 0, got #{zone_len}") if zone_len == 0_u32
        w = Proto::Writer.new
        w.write_u32(1, zone_len)
        aggregate_ids.each do |id|
          sw = Proto::Writer.new
          sw.write_string(1, id)
          w.write_bytes(2, sw.to_slice)
        end
        pb = w.to_slice
        result = Bytes.new(1 + pb.size)
        result[0] = 1_u8
        pb.copy_to(result[1, pb.size]) unless pb.empty?
        result
      end

      # Builds the `Struct` DType for `vortex.zoned` stats (`vortex.min`, `vortex.max`, `vortex.null_count`).
      def self.zoned_stats_dtype(col_dtype : DType, include_min_max : Bool = true) : DType
        names = [] of String
        dtypes = [] of DType
        if include_min_max && supports_min_max?(col_dtype)
          nd = col_dtype.as_nullable
          names << "vortex.min"
          dtypes << nd
          names << "vortex.max"
          dtypes << nd
        end
        names << "vortex.null_count"
        dtypes << DType.primitive(PType::U64, true)
        DType.struct(names, dtypes, nullable: false)
      end

      # Encodes `vortex.stats` metadata for `[Stat::Max, Stat::Min]`.
      def self.encode_legacy_min_max(zone_len : UInt32) : Bytes
        dst = Bytes.new(6, 0_u8)
        IO::ByteFormat::LittleEndian.encode(zone_len, dst[0, 4])
        # Stat::Max = bit 3, Stat::Min = bit 4 => (1 << 3) | (1 << 4) = 0x18; 2-byte bitset for 9 stats
        dst[4] = 0x18_u8
        dst[5] = 0x00_u8
        dst
      end

      def self.legacy_min_max_dtype(col_dtype : DType) : DType
        nd = col_dtype.as_nullable
        DType.struct(
          ["max", "max_is_truncated", "min", "min_is_truncated"],
          [nd, DType.bool(false), nd, DType.bool(false)],
          nullable: false,
        )
      end

      def self.supports_min_max?(dtype : DType) : Bool
        case dtype.tag
        when .primitive?, .bool?, .utf8?, .binary?
          true
        when .extension?
          supports_min_max?(dtype.storage_dtype)
        else
          false
        end
      end

      def self.parse_legacy_stats(bytes : Bytes, col_dtype : DType) : ZoneLayoutMeta?
        return nil if bytes.size < 4
        zone_len = IO::ByteFormat::LittleEndian.decode(UInt32, bytes[0, 4])
        bitset = bytes[4..]

        names = [] of String
        dtypes = [] of DType
        min_f : String? = nil
        max_f : String? = nil
        min_tf : String? = nil
        max_tf : String? = nil
        nc_f : String? = nil

        (0...9).each do |bit|
          byte_idx = bit >> 3
          break if byte_idx >= bitset.size
          next if (bitset[byte_idx] & (1_u8 << (bit & 7))) == 0
          stat = StatKind.from_value(bit.to_u8)
          st_dt = legacy_stat_dtype(col_dtype, stat)
          next unless st_dt
          case stat
          when .max?
            names << "max"
            dtypes << st_dt.as_nullable
            names << "max_is_truncated"
            dtypes << DType.bool(false)
            max_f = "max"
            max_tf = "max_is_truncated"
          when .min?
            names << "min"
            dtypes << st_dt.as_nullable
            names << "min_is_truncated"
            dtypes << DType.bool(false)
            min_f = "min"
            min_tf = "min_is_truncated"
          when .null_count?
            names << "null_count"
            dtypes << st_dt.as_nullable
            nc_f = "null_count"
          else
            names << legacy_stat_name(stat)
            dtypes << st_dt.as_nullable
          end
        end

        new(zone_len, DType.struct(names, dtypes, nullable: false), min_f, max_f, min_tf, max_tf, nc_f)
      end

      def self.parse_zoned(bytes : Bytes, col_dtype : DType) : ZoneLayoutMeta?
        return nil if bytes.size < 2 || bytes[0] != 1_u8
        r = Proto::Reader.new(bytes[1..])
        zone_len = 0_u32
        specs = [] of {String, Bytes}
        while tag = r.next_tag
          field, wire = tag
          case field
          when 1
            zone_len = r.read_varint.to_u32
          when 2
            sr = Proto::Reader.new(r.read_bytes)
            sid = ""
            sopts = Bytes.empty
            while stag = sr.next_tag
              sf, sw = stag
              case sf
              when 1 then sid = sr.read_string
              when 2 then sopts = sr.read_bytes
              else        sr.skip(sw)
              end
            end
            specs << {sid, sopts}
          else
            r.skip(wire)
          end
        end

        names = [] of String
        dtypes = [] of DType
        min_f : String? = nil
        max_f : String? = nil
        min_tf : String? = nil
        max_tf : String? = nil
        nc_f : String? = nil

        specs.each do |sid, _sopts|
          st_dt = aggregate_state_dtype(col_dtype, sid)
          next unless st_dt
          names << sid
          dtypes << st_dt.as_nullable
          case sid
          when "vortex.min"
            min_f = sid
          when "vortex.max"
            max_f = sid
          when "vortex.bounded_min"
            min_f ||= sid
          when "vortex.bounded_max"
            max_f ||= sid
          when "vortex.null_count"
            nc_f = sid
          end
        end

        new(zone_len, DType.struct(names, dtypes, nullable: false), min_f, max_f, min_tf, max_tf, nc_f)
      end

      private def self.legacy_stat_name(stat : StatKind) : String
        case stat
        when .is_constant?                then "is_constant"
        when .is_sorted?                  then "is_sorted"
        when .is_strict_sorted?           then "is_strict_sorted"
        when .max?                        then "max"
        when .min?                        then "min"
        when .sum?                        then "sum"
        when .null_count?                 then "null_count"
        when .uncompressed_size_in_bytes? then "uncompressed_size_in_bytes"
        when .na_n_count?                 then "nan_count"
        else                                   stat.to_s.downcase
        end
      end

      private def self.legacy_stat_dtype(col_dtype : DType, stat : StatKind) : DType?
        eff = col_dtype.tag.extension? ? col_dtype.storage_dtype : col_dtype
        case stat
        when .is_constant?, .is_sorted?, .is_strict_sorted?
          DType.bool(false)
        when .max?, .min?
          supports_min_max?(col_dtype) ? col_dtype : nil
        when .sum?
          case eff.tag
          when .bool? then DType.primitive(PType::U64, false)
          when .primitive?
            pt = eff.ptype.not_nil!
            if pt.signed_int?
              DType.primitive(PType::I64, false)
            elsif pt.unsigned_int?
              DType.primitive(PType::U64, false)
            else
              DType.primitive(PType::F64, false)
            end
          else
            nil
          end
        when .null_count?, .uncompressed_size_in_bytes?
          DType.primitive(PType::U64, false)
        when .na_n_count?
          (eff.tag.primitive? && eff.ptype.try(&.float?)) ? DType.primitive(PType::U64, false) : nil
        else
          nil
        end
      end

      private def self.aggregate_state_dtype(col_dtype : DType, id : String) : DType?
        eff = col_dtype.tag.extension? ? col_dtype.storage_dtype : col_dtype
        case id
        when "vortex.min", "vortex.max"
          supports_min_max?(col_dtype) ? col_dtype : nil
        when "vortex.bounded_min", "vortex.bounded_max"
          # BoundedMin/BoundedMax state is Struct { value: col_dtype.nullable, is_truncated: Bool(false) }
          if eff.tag.utf8? || eff.tag.binary?
            DType.struct(["value", "is_truncated"], [col_dtype.as_nullable, DType.bool(false)], nullable: false)
          elsif supports_min_max?(col_dtype)
            col_dtype
          else
            nil
          end
        when "vortex.is_constant", "vortex.is_sorted", "vortex.all_null", "vortex.all_non_null", "vortex.all_nan", "vortex.all_non_nan"
          DType.bool(false)
        when "vortex.null_count", "vortex.nan_count", "vortex.count", "vortex.uncompressed_size_in_bytes"
          DType.primitive(PType::U64, false)
        when "vortex.sum"
          legacy_stat_dtype(col_dtype, StatKind::Sum)
        else
          nil
        end
      end
    end

    # Computes min/max values for a column chunk to populate `vortex.stats` zone maps.
    module ZoneStatsBuilder
      extend self

      def build_stats_struct(
        chunks : Array(Arrow::ColumnArray),
        col_dtype : DType,
        pool : Arrow::MemoryPool,
      ) : Arrow::StructArray
        n = chunks.size
        min_col = build_extreme_column(chunks, col_dtype, is_max: false, pool: pool)
        max_col = build_extreme_column(chunks, col_dtype, is_max: true, pool: pool)
        false_vals = Array(Bool).new(n, false)
        max_trunc = Arrow::BooleanArray.from_values(false_vals, pool: pool)
        min_trunc = Arrow::BooleanArray.from_values(false_vals, pool: pool)

        stats_dt = ZoneLayoutMeta.legacy_min_max_dtype(col_dtype)
        Arrow::StructArray.new(
          stats_dt.field_names.dup,
          [max_col, max_trunc, min_col, min_trunc] of Arrow::ColumnArray,
          n,
          nil,
          stats_dt.to_data_type,
        )
      end

      private def build_extreme_column(
        chunks : Array(Arrow::ColumnArray),
        col_dtype : DType,
        is_max : Bool,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        dt = col_dtype.to_data_type
        case dt.kind
        when .int8?  then extreme_prim(chunks, Int8, dt, is_max, pool)
        when .int16? then extreme_prim(chunks, Int16, dt, is_max, pool)
        when .int32?, .date32?
          extreme_prim(chunks, Int32, dt, is_max, pool)
        when .int64?, .timestamp?, .duration?
          extreme_prim(chunks, Int64, dt, is_max, pool)
        when .uint8?   then extreme_prim(chunks, UInt8, dt, is_max, pool)
        when .uint16?  then extreme_prim(chunks, UInt16, dt, is_max, pool)
        when .uint32?  then extreme_prim(chunks, UInt32, dt, is_max, pool)
        when .uint64?  then extreme_prim(chunks, UInt64, dt, is_max, pool)
        when .float32? then extreme_prim(chunks, Float32, dt, is_max, pool)
        when .float64? then extreme_prim(chunks, Float64, dt, is_max, pool)
        when .boolean?
          vals = Array(Bool?).new(chunks.size)
          chunks.each do |c|
            ba = c.as(Arrow::BooleanArray)
            best : Bool? = nil
            ba.length.times do |i|
              next if ba.null?(i)
              v = ba.raw_value(i)
              if best.nil? || (is_max ? (v && !best) : (!v && best))
                best = v
              end
            end
            vals << best
          end
          Arrow::BooleanArray.from_nullable(vals, pool: pool)
        when .utf8_view?, .binary_view?
          vals = Array(String?).new(chunks.size)
          chunks.each do |c|
            ua = c.as(Arrow::Utf8ViewArray)
            best : Bytes? = nil
            ua.length.times do |i|
              next if ua.null?(i)
              s = ua.raw_bytes(i)
              if best.nil? || (is_max ? cmp_bytes(s, best) > 0 : cmp_bytes(s, best) < 0)
                best = s
              end
            end
            vals << best.try { |b| String.new(b) }
          end
          Arrow::Utf8ViewArray.from_nullable(vals, pool: pool)
        else
          raise UnsupportedError.new("Unsupported zone stats column type: #{dt}")
        end
      end

      private def extreme_prim(
        chunks : Array(Arrow::ColumnArray),
        type : T.class,
        dt : Arrow::DataType,
        is_max : Bool,
        pool : Arrow::MemoryPool,
      ) : Arrow::PrimitiveArray(T) forall T
        n = chunks.size
        buf = Arrow::AlignedBuffer.allocate(n * sizeof(T), pool: pool, zero: true)
        ptr = buf.as_ptr(T)
        valid_bits = Array(Bool).new(n, false)
        any_null = false

        chunks.each_with_index do |c, ci|
          pa = c.as(Arrow::PrimitiveArray(T))
          pptr = pa.values_ptr
          best : T? = nil
          pa.length.times do |i|
            next if pa.null?(i)
            v = pptr[i]
            if v.is_a?(Float32) || v.is_a?(Float64)
              next if v.nan?
            end
            if best.nil? || (is_max ? v > best : v < best)
              best = v
            end
          end
          if b = best
            ptr[ci] = b
            valid_bits[ci] = true
          else
            any_null = true
          end
        end

        val = any_null ? Arrow::ValidityBitmap.from_bools(valid_bits, pool: pool) : nil
        Arrow::PrimitiveArray(T).new(buf, n, val, dt)
      end

      private def cmp_bytes(a : Bytes, b : Bytes) : Int32
        lim = Math.min(a.size, b.size)
        lim.times do |i|
          d = a[i].to_i32 - b[i].to_i32
          return d if d != 0
        end
        a.size <=> b.size
      end
    end

    # Per-column decoded zone-map summary used by `ZonePruner` during scans.
    class ColumnZoneMap
      getter zone_len : Int64
      getter min_col : Arrow::ColumnArray?
      getter max_col : Arrow::ColumnArray?
      getter min_trunc : Arrow::BooleanArray?
      getter max_trunc : Arrow::BooleanArray?
      getter null_count_col : Arrow::ColumnArray?
      getter stats_struct : Arrow::StructArray
      getter zone_ranges : Array({Int64, Int64})?
      getter total_rows : Int64

      def initialize(
        @zone_len : Int64,
        @stats_struct : Arrow::StructArray,
        @min_col : Arrow::ColumnArray?,
        @max_col : Arrow::ColumnArray?,
        @min_trunc : Arrow::BooleanArray?,
        @max_trunc : Arrow::BooleanArray?,
        @zone_ranges : Array({Int64, Int64})? = nil,
        @null_count_col : Arrow::ColumnArray? = nil,
        @total_rows : Int64 = 0_i64,
      )
      end

      def num_zones : Int32
        @stats_struct.length
      end

      def null_count_at(zi : Int32) : UInt64?
        nc = @null_count_col
        return nil unless nc
        return nil if zi < 0 || zi >= nc.length || nc.null?(zi)
        case nc
        when Arrow::UInt64Array then nc.values_ptr[zi]
        when Arrow::Int64Array  then nc.values_ptr[zi].to_u64
        when Arrow::UInt32Array then nc.values_ptr[zi].to_u64
        when Arrow::Int32Array  then nc.values_ptr[zi].to_u64
        else                         nil
        end
      end

      def zone_row_count(zi : Int32) : Int64
        if ranges = @zone_ranges
          return 0_i64 if zi < 0 || zi >= ranges.size
          zs, ze = ranges[zi]
          return ze - zs
        end
        return 0_i64 if @zone_len <= 0 || zi < 0 || zi >= num_zones
        zs = zi.to_i64 * @zone_len
        ze = @total_rows > 0 ? Math.min(zs + @zone_len, @total_rows) : (zs + @zone_len)
        Math.max(ze - zs, 0_i64)
      end

      def to_cached : CachedZoneMap
        nz = num_zones
        mins = extract_cached_bounds(@min_col, nz)
        maxs = extract_cached_bounds(@max_col, nz)
        mt = if mtc = @min_trunc
               Array(Bool).new(nz) { |i| !mtc.null?(i) && mtc.raw_value(i) }
             else
               nil
             end
        xt = if xtc = @max_trunc
               Array(Bool).new(nz) { |i| !xtc.null?(i) && xtc.raw_value(i) }
             else
               nil
             end
        ncs = if @null_count_col
                Array(UInt64?).new(nz) { |i| null_count_at(i) }
              else
                nil
              end
        CachedZoneMap.new(@zone_len, nz, mins, maxs, mt, xt, @zone_ranges, ncs, @total_rows)
      end

      private def extract_cached_bounds(col : Arrow::ColumnArray?, nz : Int32) : Array(CachedZoneBound)?
        return nil unless col
        Array(CachedZoneBound).new(nz) do |i|
          if i >= col.length || col.null?(i)
            nil
          else
            case col
            when Arrow::Int8Array     then col.values_ptr[i].to_i64
            when Arrow::Int16Array    then col.values_ptr[i].to_i64
            when Arrow::Int32Array    then col.values_ptr[i].to_i64
            when Arrow::Int64Array    then col.values_ptr[i]
            when Arrow::UInt8Array    then col.values_ptr[i].to_u64
            when Arrow::UInt16Array   then col.values_ptr[i].to_u64
            when Arrow::UInt32Array   then col.values_ptr[i].to_u64
            when Arrow::UInt64Array   then col.values_ptr[i]
            when Arrow::Float32Array  then col.values_ptr[i].to_f64
            when Arrow::Float64Array  then col.values_ptr[i]
            when Arrow::Utf8ViewArray then String.new(col.raw_bytes(i))
            when Arrow::BooleanArray  then col.raw_value(i)
            else                           nil
            end
          end
        end
      end

      def release : Nil
        @stats_struct.release
      end
    end

    alias CachedZoneBound = Int64 | UInt64 | Float64 | String | Bool | Nil

    # Immutable, off-pool cached copy of a column's zone-map statistics stored
    # on `FileMetadata` so repeated filtered scans skip disk reads and Vortex
    # stats decoding without holding `Arrow::MemoryPool` buffers.
    class CachedZoneMap
      getter zone_len : Int64
      getter num_zones : Int32
      getter mins : Array(CachedZoneBound)?
      getter maxs : Array(CachedZoneBound)?
      getter min_trunc : Array(Bool)?
      getter max_trunc : Array(Bool)?
      getter zone_ranges : Array({Int64, Int64})?
      getter null_counts : Array(UInt64?)?
      getter total_rows : Int64

      def initialize(
        @zone_len : Int64,
        @num_zones : Int32,
        @mins : Array(CachedZoneBound)?,
        @maxs : Array(CachedZoneBound)?,
        @min_trunc : Array(Bool)?,
        @max_trunc : Array(Bool)?,
        @zone_ranges : Array({Int64, Int64})?,
        @null_counts : Array(UInt64?)?,
        @total_rows : Int64,
      )
      end

      def null_count_at(zi : Int32) : UInt64?
        ncs = @null_counts
        return nil unless ncs
        return nil if zi < 0 || zi >= ncs.size
        ncs[zi]
      end

      def zone_row_count(zi : Int32) : Int64
        if ranges = @zone_ranges
          return 0_i64 if zi < 0 || zi >= ranges.size
          zs, ze = ranges[zi]
          return ze - zs
        end
        return 0_i64 if @zone_len <= 0 || zi < 0 || zi >= @num_zones
        zs = zi.to_i64 * @zone_len
        ze = @total_rows > 0 ? Math.min(zs + @zone_len, @total_rows) : (zs + @zone_len)
        Math.max(ze - zs, 0_i64)
      end
    end

    enum PredicateOp : UInt8
      Eq
      Neq
      Lt
      Lte
      Gt
      Gte
    end

    alias PredicateValue = Bool | Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64 | Float32 | Float64 | String | Bytes

    # Standalone Arrow/Vortex zone-map pruning predicate supporting comparisons,
    # IN / NOT IN lists, IS NULL / IS NOT NULL, and AND / OR / NOT boolean
    # combinators with zero query-engine coupling.
    class ZonePredicate
      enum Kind : UInt8
        Compare
        InList
        IsNull
        And
        Or
        Not
        AlwaysFalse
      end

      getter kind : Kind
      getter column : String
      getter op : PredicateOp
      getter value : PredicateValue?
      getter values : Array(PredicateValue)?
      getter? negated : Bool
      getter left : ZonePredicate?
      getter right : ZonePredicate?

      def initialize(
        @kind : Kind,
        @column : String = "",
        @op : PredicateOp = PredicateOp::Eq,
        @value : PredicateValue? = nil,
        @values : Array(PredicateValue)? = nil,
        @negated : Bool = false,
        @left : ZonePredicate? = nil,
        @right : ZonePredicate? = nil,
      )
      end

      def self.eq(column : String, value : PredicateValue) : ZonePredicate
        new(Kind::Compare, column: column, op: PredicateOp::Eq, value: value)
      end

      def self.neq(column : String, value : PredicateValue) : ZonePredicate
        new(Kind::Compare, column: column, op: PredicateOp::Neq, value: value)
      end

      def self.lt(column : String, value : PredicateValue) : ZonePredicate
        new(Kind::Compare, column: column, op: PredicateOp::Lt, value: value)
      end

      def self.lte(column : String, value : PredicateValue) : ZonePredicate
        new(Kind::Compare, column: column, op: PredicateOp::Lte, value: value)
      end

      def self.gt(column : String, value : PredicateValue) : ZonePredicate
        new(Kind::Compare, column: column, op: PredicateOp::Gt, value: value)
      end

      def self.gte(column : String, value : PredicateValue) : ZonePredicate
        new(Kind::Compare, column: column, op: PredicateOp::Gte, value: value)
      end

      def self.in_list(column : String, values : Enumerable(PredicateValue), negated : Bool = false) : ZonePredicate
        list = Array(PredicateValue).new
        values.each { |v| list << v }
        new(Kind::InList, column: column, values: list, negated: negated)
      end

      def self.not_in_list(column : String, values : Enumerable(PredicateValue)) : ZonePredicate
        in_list(column, values, negated: true)
      end

      def self.is_null(column : String) : ZonePredicate
        new(Kind::IsNull, column: column, negated: false)
      end

      def self.is_not_null(column : String) : ZonePredicate
        new(Kind::IsNull, column: column, negated: true)
      end

      def self.and(left : ZonePredicate, right : ZonePredicate) : ZonePredicate
        new(Kind::And, left: left, right: right)
      end

      def self.or(left : ZonePredicate, right : ZonePredicate) : ZonePredicate
        new(Kind::Or, left: left, right: right)
      end

      def self.not(inner : ZonePredicate) : ZonePredicate
        new(Kind::Not, left: inner)
      end

      def self.always_false : ZonePredicate
        new(Kind::AlwaysFalse)
      end

      def collect_columns(schema : Arrow::Schema, out_set : Set(Int32)) : Nil
        case @kind
        when .compare?, .in_list?, .is_null?
          if ci = schema.index_of?(@column)
            out_set << ci
          end
        when .and?, .or?
          @left.try(&.collect_columns(schema, out_set))
          @right.try(&.collect_columns(schema, out_set))
        when .not?
          @left.try(&.collect_columns(schema, out_set))
        end
      end
    end

    # Evaluates `ZonePredicate`s against per-column `ColumnZoneMap` / `CachedZoneMap`
    # min/max/null_count statistics to prune row ranges that provably contain zero matching rows.
    # Supports `AND`, `OR`, `NOT`, `=`, `!=`, `<`, `<=`, `>`, `>=`, `IN`, `NOT IN`,
    # `IS NULL`, `IS NOT NULL`, and `AlwaysFalse`.
    module ZonePruner
      extend self

      def can_prune_range?(
        range_start : Int64,
        range_end : Int64,
        zone_maps : Hash(Int32, T),
        schema : Arrow::Schema,
        predicates : Array(ZonePredicate),
      ) : Bool forall T
        return false if predicates.empty? || range_end <= range_start
        predicates.any? { |p| prune_for_pred?(range_start, range_end, zone_maps, schema, p) }
      end

      private def prune_for_pred?(
        range_start : Int64,
        range_end : Int64,
        zone_maps : Hash(Int32, T),
        schema : Arrow::Schema,
        pred : ZonePredicate,
      ) : Bool forall T
        case pred.kind
        when .always_false?
          true
        when .not?
          inner = pred.left || return false
          prune_for_not_pred?(range_start, range_end, zone_maps, schema, inner)
        when .is_null?
          col_idx = schema.index_of?(pred.column) || return false
          zm = zone_maps[col_idx]? || return false
          all_overlapping_zones_pruned?(range_start, range_end, zm) do |zi|
            nc = zm.null_count_at(zi)
            if nc
              if pred.negated?
                # IS NOT NULL: prune if every row in zone is null
                rc = zm.zone_row_count(zi)
                rc > 0 && nc.to_i64 >= rc
              else
                # IS NULL: prune if zero nulls in zone
                nc == 0_u64
              end
            else
              false
            end
          end
        when .in_list?
          vals = pred.values
          if pred.negated?
            return false if vals.nil? || vals.empty?
            col_idx = schema.index_of?(pred.column) || return false
            zm = zone_maps[col_idx]? || return false
            dt = schema[col_idx].data_type
            all_overlapping_zones_pruned?(range_start, range_end, zm) do |zi|
              vals.any? { |v| zone_pruned?(zm, zi, dt, PredicateOp::Neq, v) }
            end
          else
            return true if vals.nil? || vals.empty?
            col_idx = schema.index_of?(pred.column) || return false
            zm = zone_maps[col_idx]? || return false
            dt = schema[col_idx].data_type
            all_overlapping_zones_pruned?(range_start, range_end, zm) do |zi|
              vals.all? { |v| zone_pruned?(zm, zi, dt, PredicateOp::Eq, v) }
            end
          end
        when .and?
          l = pred.left
          r = pred.right
          return false unless l && r
          prune_for_pred?(range_start, range_end, zone_maps, schema, l) ||
            prune_for_pred?(range_start, range_end, zone_maps, schema, r)
        when .or?
          l = pred.left
          r = pred.right
          return false unless l && r
          prune_for_pred?(range_start, range_end, zone_maps, schema, l) &&
            prune_for_pred?(range_start, range_end, zone_maps, schema, r)
        when .compare?
          val = pred.value
          return false if val.nil?
          col_idx = schema.index_of?(pred.column) || return false
          zm = zone_maps[col_idx]? || return false
          dt = schema[col_idx].data_type
          all_overlapping_zones_pruned?(range_start, range_end, zm) do |zi|
            zone_pruned?(zm, zi, dt, pred.op, val)
          end
        else
          false
        end
      end

      private def prune_for_not_pred?(
        range_start : Int64,
        range_end : Int64,
        zone_maps : Hash(Int32, T),
        schema : Arrow::Schema,
        inner : ZonePredicate,
      ) : Bool forall T
        case inner.kind
        when .not?
          inner_left = inner.left || return false
          prune_for_pred?(range_start, range_end, zone_maps, schema, inner_left)
        when .is_null?
          flipped = ZonePredicate.new(ZonePredicate::Kind::IsNull, column: inner.column, negated: !inner.negated?)
          prune_for_pred?(range_start, range_end, zone_maps, schema, flipped)
        when .in_list?
          flipped = ZonePredicate.new(ZonePredicate::Kind::InList, column: inner.column, values: inner.values, negated: !inner.negated?)
          prune_for_pred?(range_start, range_end, zone_maps, schema, flipped)
        when .and?
          l = inner.left
          r = inner.right
          return false unless l && r
          # NOT (a AND b) => (NOT a) OR (NOT b) -> prune iff BOTH (NOT a) and (NOT b) prune!
          prune_for_not_pred?(range_start, range_end, zone_maps, schema, l) &&
            prune_for_not_pred?(range_start, range_end, zone_maps, schema, r)
        when .or?
          l = inner.left
          r = inner.right
          return false unless l && r
          # NOT (a OR b) => (NOT a) AND (NOT b) -> prune if EITHER prunes!
          prune_for_not_pred?(range_start, range_end, zone_maps, schema, l) ||
            prune_for_not_pred?(range_start, range_end, zone_maps, schema, r)
        when .compare?
          neg_op = negate_op(inner.op)
          flipped = ZonePredicate.new(ZonePredicate::Kind::Compare, column: inner.column, op: neg_op, value: inner.value)
          prune_for_pred?(range_start, range_end, zone_maps, schema, flipped)
        else
          false
        end
      end

      private def all_overlapping_zones_pruned?(
        range_start : Int64,
        range_end : Int64,
        zm : ColumnZoneMap | CachedZoneMap,
        &block : Int32 -> Bool
      ) : Bool
        if ranges = zm.zone_ranges
          return false if ranges.empty? || ranges.size > zm.num_zones
          any_overlap = false
          ranges.each_with_index do |(zs, ze), zi|
            next if ze <= range_start || zs >= range_end
            any_overlap = true
            return false unless yield zi
          end
          return any_overlap
        end

        return false unless zm.zone_len > 0

        first_z = (range_start // zm.zone_len).to_i32
        last_z = ((range_end - 1) // zm.zone_len).to_i32
        return false if first_z < 0 || last_z >= zm.num_zones

        (first_z..last_z).all? { |zi| yield zi }
      end

      private def zone_pruned?(
        zm : ColumnZoneMap | CachedZoneMap,
        zi : Int32,
        dt : Arrow::DataType,
        op : PredicateOp,
        val : PredicateValue,
      ) : Bool
        # If every row in the zone is NULL, any SQL comparison (`=`, `!=`, `<`, `<=`, `>`, `>=`)
        # evaluates to NULL (falsy in WHERE) and can be pruned!
        if (nc = zm.null_count_at(zi)) && (rc = zm.zone_row_count(zi)) && rc > 0 && nc.to_i64 >= rc
          return true
        end

        cmp_min : Int32? = nil
        cmp_max : Int32? = nil

        if zm.is_a?(CachedZoneMap)
          mins = zm.mins
          maxs = zm.maxs
          return false unless mins && maxs
          min_v = mins[zi]?
          max_v = maxs[zi]?
          return false unless min_v && max_v
          if mt = zm.min_trunc
            return false if mt[zi]? == true
          end
          if xt = zm.max_trunc
            return false if xt[zi]? == true
          end
          cmp_min = compare_cached_bound(min_v, val)
          cmp_max = compare_cached_bound(max_v, val)
        else
          min_col = zm.min_col
          max_col = zm.max_col
          return false unless min_col && max_col
          return false if min_col.null?(zi) || max_col.null?(zi)
          if mt = zm.min_trunc
            return false if !mt.null?(zi) && mt.raw_value(zi)
          end
          if xt = zm.max_trunc
            return false if !xt.null?(zi) && xt.raw_value(zi)
          end
          cmp_min = compare_col_elem(min_col, zi, dt, val)
          cmp_max = compare_col_elem(max_col, zi, dt, val)
        end
        return false unless cmp_min && cmp_max

        case op
        when .eq?  then cmp_min > 0 || cmp_max < 0
        when .neq? then cmp_min == 0 && cmp_max == 0
        when .gt?  then cmp_max <= 0
        when .gte? then cmp_max < 0
        when .lt?  then cmp_min >= 0
        when .lte? then cmp_min > 0
        else            false
        end
      end

      private def compare_signed(bv : Int64, val : PredicateValue) : Int32?
        case val
        when Int8, Int16, Int32, Int64
          bv <=> val.to_i64
        when UInt8, UInt16, UInt32
          bv <=> val.to_i64
        when UInt64
          val > Int64::MAX.to_u64 ? -1 : (bv <=> val.to_i64)
        else
          nil
        end
      end

      private def compare_unsigned(bv : UInt64, val : PredicateValue) : Int32?
        case val
        when UInt8, UInt16, UInt32, UInt64
          bv <=> val.to_u64
        when Int8, Int16, Int32, Int64
          val < 0 ? 1 : (bv <=> val.to_u64)
        else
          nil
        end
      end

      private def compare_float(bv : Float64, val : PredicateValue) : Int32?
        case val
        when Float32, Float64
          fv = val.to_f64
          return nil if fv.nan? || bv.nan?
          bv <=> fv
        when Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64
          return nil if bv.nan?
          bv <=> val.to_f64
        else
          nil
        end
      end

      private def compare_bytes(a : Bytes, b : Bytes) : Int32
        lim = Math.min(a.size, b.size)
        lim.times do |i|
          d = a[i].to_i32 - b[i].to_i32
          return d if d != 0
        end
        a.size <=> b.size
      end

      private def compare_cached_bound(bound : CachedZoneBound, val : PredicateValue) : Int32?
        case bv = bound
        when Int64
          compare_signed(bv, val)
        when UInt64
          compare_unsigned(bv, val)
        when Float64
          compare_float(bv, val)
        when String
          case val
          when String then bv <=> val
          when Bytes  then compare_bytes(bv.to_slice, val)
          else             nil
          end
        when Bool
          val.is_a?(Bool) ? ((bv ? 1 : 0) <=> (val ? 1 : 0)) : nil
        else
          nil
        end
      end

      private def negate_op(op : PredicateOp) : PredicateOp
        case op
        when .eq?  then PredicateOp::Neq
        when .neq? then PredicateOp::Eq
        when .lt?  then PredicateOp::Gte
        when .lte? then PredicateOp::Gt
        when .gt?  then PredicateOp::Lte
        when .gte? then PredicateOp::Lt
        else            PredicateOp::Eq
        end
      end

      private def compare_col_elem(
        col : Arrow::ColumnArray,
        idx : Int32,
        dt : Arrow::DataType,
        val : PredicateValue,
      ) : Int32?
        case col
        when Arrow::Int8Array   then compare_signed(col.values_ptr[idx].to_i64, val)
        when Arrow::Int16Array  then compare_signed(col.values_ptr[idx].to_i64, val)
        when Arrow::Int32Array  then compare_signed(col.values_ptr[idx].to_i64, val)
        when Arrow::Int64Array  then compare_signed(col.values_ptr[idx], val)
        when Arrow::UInt8Array  then compare_unsigned(col.values_ptr[idx].to_u64, val)
        when Arrow::UInt16Array then compare_unsigned(col.values_ptr[idx].to_u64, val)
        when Arrow::UInt32Array then compare_unsigned(col.values_ptr[idx].to_u64, val)
        when Arrow::UInt64Array then compare_unsigned(col.values_ptr[idx], val)
        when Arrow::Float32Array
          compare_float(col.values_ptr[idx].to_f64, val)
        when Arrow::Float64Array
          compare_float(col.values_ptr[idx], val)
        when Arrow::Utf8ViewArray
          case val
          when String then compare_bytes(col.raw_bytes(idx), val.to_slice)
          when Bytes  then compare_bytes(col.raw_bytes(idx), val)
          else             nil
          end
        when Arrow::BooleanArray
          val.is_a?(Bool) ? ((col.raw_value(idx) ? 1 : 0) <=> (val ? 1 : 0)) : nil
        else
          nil
        end
      end
    end
  end
end

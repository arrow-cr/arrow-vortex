require "sync"
require "flatbuffers"
require "arrow-predicate"
require "arrow-stats"
require "./proto"
require "./dtype"
require "./encodings"

module Arrow
  module Vortex
    # Official 4-byte Vortex container magic header/trailer (`"VTXF"`).
    MAGIC = "VTXF".to_slice
    # Supported Vortex container wire format version (`1`).
    FORMAT_VERSION = 1_u16
    # Byte size of the Vortex EOF trailer (`u16 version + u16 postscript_length + 4-byte "VTXF"`).
    EOF_SIZE = 8

    # Wire ID for leaf `vortex.flat` single-segment layouts (`Footer.layout_specs`).
    LAYOUT_FLAT = "vortex.flat"
    # Wire ID for columnar `vortex.struct` field-splitting layouts (`Footer.layout_specs`).
    LAYOUT_STRUCT = "vortex.struct"
    # Wire ID for row-range `vortex.chunked` layouts (`Footer.layout_specs`).
    LAYOUT_CHUNKED = "vortex.chunked"
    # Wire ID for shared-dictionary `vortex.dict` layouts (`Footer.layout_specs`).
    LAYOUT_DICT = "vortex.dict"
    # Wire ID for Vortex 0.76 `vortex.zoned` aggregate zone-map layouts (`Footer.layout_specs`).
    LAYOUT_ZONED = "vortex.zoned"
    # Wire ID for legacy `vortex.stats` zone-map layouts (`Footer.layout_specs`).
    LAYOUT_STATS = "vortex.stats"

    # Registry for custom transparent wrapper layout IDs whose first child (`children[0]`)
    # delegates directly to the underlying data layout.
    @@transparent_layouts = Set(String).new
    @@transparent_layouts_lock = Sync::RWLock.new

    # Registers a custom transparent wrapper layout `id` whose first child (`children[0]`)
    # delegates directly to the underlying data layout during reads and pruning.
    #
    # ```
    # Arrow::Vortex.register_transparent_layout("custom.passthrough")
    # Arrow::Vortex.transparent_layout?("custom.passthrough") # => true
    # ```
    def self.register_transparent_layout(id : String) : Nil
      @@transparent_layouts_lock.write { @@transparent_layouts << id }
    end

    # Returns `true` if `id` was registered via `.register_transparent_layout`.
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
    #
    # ```
    # spec = Arrow::Vortex::SegmentSpec.new(offset: 64_u64, length: 128_u32, alignment_exponent: 6_u8)
    # spec.alignment_bytes # => 64
    # ```
    struct SegmentSpec
      # Serialized byte size of an inline `footer.fbs::SegmentSpec` struct (`16` bytes).
      BYTE_SIZE = 16

      # Byte offset of the segment from the start of the `.vortex` file.
      getter offset : UInt64
      # Physical byte length of the segment on disk.
      getter length : UInt32
      # Power-of-two alignment exponent (`2^alignment_exponent` bytes).
      getter alignment_exponent : UInt8
      # Segment-level compression code (`0` = none, `1` = LZ4, etc.).
      getter compression : UInt8
      # Segment-level encryption indicator (`0` = unencrypted).
      getter encryption : UInt16

      # Creates a `SegmentSpec` describing a physical segment at `offset` of `length` bytes.
      def initialize(
        @offset : UInt64,
        @length : UInt32,
        @alignment_exponent : UInt8 = 6_u8,
        @compression : UInt8 = 0_u8,
        @encryption : UInt16 = 0_u16,
      )
      end

      # Returns the segment alignment in bytes (`1 << #alignment_exponent`).
      def alignment_bytes : Int32
        1 << @alignment_exponent.to_i32
      end

      # :nodoc:
      def write_inline(b : FB::Builder) : UInt32
        b.prep(8, BYTE_SIZE)
        b.place_u16(@encryption)
        b.place_u8(@compression)
        b.place_u8(@alignment_exponent)
        b.place_u32(@length)
        b.place_u64(@offset)
        b.current_offset
      end

      # :nodoc:
      def self.read_at(bytes : Bytes, pos : Int32) : SegmentSpec
        off = IO::ByteFormat::LittleEndian.decode(UInt64, bytes[pos, 8])
        len = IO::ByteFormat::LittleEndian.decode(UInt32, bytes[pos + 8, 4])
        align = bytes[pos + 12]
        comp = bytes[pos + 13]
        enc = IO::ByteFormat::LittleEndian.decode(UInt16, bytes[pos + 14, 2])
        new(off, len, align, comp, enc)
      end

      # :nodoc:
      def write_postscript_segment(b : FB::Builder) : UInt32
        # table PostscriptSegment { offset: uint64(0), length: uint32(1), alignment_exponent: uint8(2), _compression(3), _encryption(4) }
        b.start_object(5)
        b.add_u64(0, @offset)
        b.add_u32(1, @length)
        b.add_u8(2, @alignment_exponent)
        b.end_object
      end

      # :nodoc:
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
    #
    # ```
    # seg = Arrow::Vortex::SegmentSpec.new(64_u64, 32_u32)
    # ps = Arrow::Vortex::Postscript.new(dtype: seg, layout: seg, footer: seg)
    # roundtripped = Arrow::Vortex::Postscript.from_flatbuffer(ps.to_flatbuffer)
    # roundtripped.footer.offset # => 64_u64
    # ```
    class Postscript
      # Optional segment locating the serialized root `DType` FlatBuffer.
      getter dtype : SegmentSpec?
      # Segment locating the serialized root `LayoutNode` FlatBuffer.
      getter layout : SegmentSpec
      # Optional segment locating file-level statistics.
      getter statistics : SegmentSpec?
      # Segment locating the serialized `Footer` FlatBuffer.
      getter footer : SegmentSpec

      # Creates a `Postscript` referencing the file's `dtype`, `layout`, `footer`, and optional `statistics` segments.
      def initialize(
        @dtype : SegmentSpec?,
        @layout : SegmentSpec,
        @footer : SegmentSpec,
        @statistics : SegmentSpec? = nil,
      )
      end

      # Serializes this `Postscript` to a `footer.fbs::Postscript` FlatBuffer byte slice.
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

      # Deserializes a `Postscript` from a `footer.fbs::Postscript` FlatBuffer byte slice.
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
    #
    # ```
    # footer = Arrow::Vortex::Footer.new(
    #   array_specs: [Arrow::Vortex::ENC_PRIMITIVE],
    #   layout_specs: [Arrow::Vortex::LAYOUT_FLAT],
    #   segment_specs: [Arrow::Vortex::SegmentSpec.new(64_u64, 128_u32)],
    # )
    # decoded = Arrow::Vortex::Footer.from_flatbuffer(footer.to_flatbuffer)
    # decoded.array_specs # => ["vortex.primitive"]
    # ```
    class Footer
      # Interned array encoding wire IDs referenced by `ArrayNode#encoding_idx`.
      getter array_specs : Array(String)
      # Interned layout encoding wire IDs referenced by `LayoutNode#encoding_idx`.
      getter layout_specs : Array(String)
      # Master table of physical `SegmentSpec` entries indexed by segment ID.
      getter segment_specs : Array(SegmentSpec)
      # Optional file-level compression spec table.
      getter compression_specs : Array(UInt8)
      # Number of encryption spec entries declared in the footer.
      getter encryption_specs_count : Int32

      # Creates a `Footer` with the given interned specs and segment table.
      def initialize(
        @array_specs : Array(String),
        @layout_specs : Array(String),
        @segment_specs : Array(SegmentSpec),
        @compression_specs : Array(UInt8) = [] of UInt8,
        @encryption_specs_count : Int32 = 0,
      )
      end

      # Serializes this `Footer` to a `footer.fbs::Footer` FlatBuffer byte slice.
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

      # Deserializes a `Footer` from a `footer.fbs::Footer` FlatBuffer byte slice.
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
    #
    # ```
    # node = Arrow::Vortex::LayoutNode.new(encoding_idx: 0_u16, row_count: 100_u64, segments: [0_u32])
    # decoded = Arrow::Vortex::LayoutNode.from_flatbuffer(node.to_flatbuffer)
    # decoded.row_count # => 100_u64
    # ```
    class LayoutNode
      # Index into `Footer.layout_specs` identifying this node's layout encoding.
      getter encoding_idx : UInt16
      # Total logical row count covered by this layout subtree.
      getter row_count : UInt64
      # Layout-specific binary metadata payload (e.g., `FlatLayoutMetadata` or `ZonedMetadata`).
      getter metadata : Bytes
      # Child layout nodes (e.g., struct fields, chunk children, or `[data, stats]`).
      getter children : Array(LayoutNode)
      # Segment IDs (indices into `Footer.segment_specs`) directly referenced by this node.
      getter segments : Array(UInt32)

      # Creates a `LayoutNode` with the given layout encoding index, row count, children, segments, and metadata.
      def initialize(
        @encoding_idx : UInt16,
        @row_count : UInt64,
        @children : Array(LayoutNode) = [] of LayoutNode,
        @segments : Array(UInt32) = [] of UInt32,
        @metadata : Bytes = Bytes.empty,
      )
      end

      # Serializes this layout tree to a `layout.fbs::Layout` FlatBuffer byte slice.
      def to_flatbuffer : Bytes
        b = FB::Builder.new(512)
        b.finish(write_fb(b))
      end

      # :nodoc:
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

      # Deserializes a `LayoutNode` tree from a `layout.fbs::Layout` FlatBuffer byte slice.
      def self.from_flatbuffer(bytes : Bytes) : LayoutNode
        read_fb(FB::Table.root(bytes))
      end

      # :nodoc:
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
      # Optional inline `array.fbs::Array` FlatBuffer stored in layout metadata rather than the segment tail.
      getter array_encoding_tree : Bytes?

      # Creates a `FlatLayoutMeta` with an optional `array_encoding_tree`.
      def initialize(@array_encoding_tree : Bytes? = nil)
      end

      # Parses `FlatLayoutMetadata` from Protobuf-encoded `bytes`.
      def self.parse(bytes : Bytes) : FlatLayoutMeta
        return new(nil) if bytes.empty?
        r = ::Protobuf::SliceReader.new(bytes)
        tree : Bytes? = nil
        r.each_field do |field, wire|
          case field
          when 1 then tree = r.read_slice
          else        r.skip_field(wire, field)
          end
        end
        new(tree)
      rescue ex : ::Protobuf::Error
        raise Error.new(ex.message)
      end
    end

    # Parsed metadata for `vortex.dict` layout (`DictLayoutMetadata`).
    struct DictLayoutMeta
      # Primitive integer type of the dictionary codes child layout.
      getter codes_ptype : PType
      # Optional nullability flag for the dictionary codes child layout.
      getter is_nullable_codes : Bool?
      # Optional hint indicating whether every dictionary value entry is referenced.
      getter all_values_referenced : Bool?

      # Creates a `DictLayoutMeta` descriptor.
      def initialize(
        @codes_ptype : PType,
        @is_nullable_codes : Bool? = nil,
        @all_values_referenced : Bool? = nil,
      )
      end

      # Parses `DictLayoutMetadata` from Protobuf-encoded `bytes`.
      def self.parse(bytes : Bytes) : DictLayoutMeta
        r = ::Protobuf::SliceReader.new(bytes)
        cp = PType::U8
        nullable_codes : Bool? = nil
        all_ref : Bool? = nil
        r.each_field do |field, wire|
          case field
          when 1 then cp = PType.from_value(r.read_varint.to_u8)
          when 2 then nullable_codes = r.read_bool
          when 3 then all_ref = r.read_bool
          else        r.skip_field(wire, field)
          end
        end
        new(cp, nullable_codes, all_ref)
      rescue ex : ::Protobuf::Error
        raise Error.new(ex.message)
      end
    end

    # Parsed metadata for `vortex.stats` (legacy zone map) and `vortex.zoned` (0.76 aggregate zone map).
    #
    # ```
    # col_dt = Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, nullable: true)
    # raw = Arrow::Vortex::ZoneLayoutMeta.encode_zoned(65_536_u32, ["vortex.min", "vortex.max", "vortex.null_count"])
    # meta = Arrow::Vortex::ZoneLayoutMeta.parse_zoned(raw, col_dt).not_nil!
    # meta.zone_len  # => 65_536_u32
    # meta.min_field # => "vortex.min"
    # ```
    struct ZoneLayoutMeta
      # Number of rows per fixed-size zone (`0` when zone boundaries follow child chunks).
      getter zone_len : UInt32
      # Logical `Struct` `DType` describing the decoded zone-map statistics table.
      getter stats_dtype : DType?
      # Field name holding per-zone minimum bounds, if present.
      getter min_field : String?
      # Field name holding per-zone maximum bounds, if present.
      getter max_field : String?
      # Field name holding per-zone `min_is_truncated` booleans, if present.
      getter min_trunc_field : String?
      # Field name holding per-zone `max_is_truncated` booleans, if present.
      getter max_trunc_field : String?
      # Field name holding per-zone null counts, if present.
      getter null_count_field : String?

      # Creates a `ZoneLayoutMeta` descriptor.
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
        pb = Proto.encode do |w|
          w.write_uint32_field(1, zone_len)
          aggregate_ids.each do |id|
            w.write_message(2) { |sw| sw.write_string_field(1, id, emit_empty: true) }
          end
        end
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

      # Returns `true` if `dtype` supports ordered min/max zone-map statistics.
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

      # Parses legacy `vortex.stats` metadata (`[u32 LE zone_len][StatKind bitset]`) for `col_dtype`.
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

      # Parses Vortex 0.76 `vortex.zoned` metadata (`[version=1][ZonedMetadata protobuf]`) for `col_dtype`.
      def self.parse_zoned(bytes : Bytes, col_dtype : DType) : ZoneLayoutMeta?
        return nil if bytes.size < 2 || bytes[0] != 1_u8
        r = ::Protobuf::SliceReader.new(bytes[1..])
        zone_len = 0_u32
        specs = [] of {String, Bytes}
        r.each_field do |field, wire|
          case field
          when 1
            zone_len = r.read_varint.to_u32
          when 2
            sr = r.read_sub_reader
            sid = ""
            sopts = Bytes.empty
            sr.each_field do |sf, sw|
              case sf
              when 1 then sid = sr.read_string
              when 2 then sopts = sr.read_slice
              else        sr.skip_field(sw, sf)
              end
            end
            specs << {sid, sopts}
          else
            r.skip_field(wire, field)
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

    # Per-column decoded zone-map summary used by `ZonePruner` during scans.
    # Owns the pool-allocated `#stats_struct` array; call `#release` when finished.
    class ColumnZoneMap
      # Fixed zone length in rows (`0` when explicit `#zone_ranges` are used).
      getter zone_len : Int64
      # Per-zone minimum values column, if available.
      getter min_col : Arrow::ColumnArray?
      # Per-zone maximum values column, if available.
      getter max_col : Arrow::ColumnArray?
      # Optional per-zone `min_is_truncated` boolean flags.
      getter min_trunc : Arrow::BooleanArray?
      # Optional per-zone `max_is_truncated` boolean flags.
      getter max_trunc : Arrow::BooleanArray?
      # Optional per-zone null-count column.
      getter null_count_col : Arrow::ColumnArray?
      # Underlying `Arrow::StructArray` holding all decoded zone statistics columns.
      getter stats_struct : Arrow::StructArray
      # Optional explicit `{start_row, end_row}` bounds per zone for non-uniform chunks.
      getter zone_ranges : Array({Int64, Int64})?
      # Total logical row count of the column.
      getter total_rows : Int64

      # Creates a `ColumnZoneMap` wrapping a decoded `stats_struct` and its extracted stat columns.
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

      # Returns the number of zones recorded in this zone map.
      def num_zones : Int32
        @stats_struct.length
      end

      # Returns the recorded null count for zone `zi`, or `nil` if unavailable or null.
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

      # Returns the number of logical rows covered by zone `zi`.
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

      # Copies this pool-backed zone map into an immutable, off-pool `CachedZoneMap`
      # suitable for long-lived caching on `FileMetadata`.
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
            when Arrow::Int8Array       then col.values_ptr[i].to_i64
            when Arrow::Int16Array      then col.values_ptr[i].to_i64
            when Arrow::Int32Array      then col.values_ptr[i].to_i64
            when Arrow::Int64Array      then col.values_ptr[i]
            when Arrow::UInt8Array      then col.values_ptr[i].to_u64
            when Arrow::UInt16Array     then col.values_ptr[i].to_u64
            when Arrow::UInt32Array     then col.values_ptr[i].to_u64
            when Arrow::UInt64Array     then col.values_ptr[i]
            when Arrow::Float32Array    then col.values_ptr[i].to_f64
            when Arrow::Float64Array    then col.values_ptr[i]
            when Arrow::Utf8ViewArray   then String.new(col.raw_bytes(i))
            when Arrow::BinaryViewArray then col.raw_bytes(i).dup
            when Arrow::Decimal128Array then col.values_ptr[i]
            when Arrow::BooleanArray    then col.raw_value(i)
            else                             nil
            end
          end
        end
      end

      # Releases the underlying pool-allocated `#stats_struct`.
      def release : Nil
        @stats_struct.release
      end
    end

    # Scalar bound type stored inside `CachedZoneMap` (alias for `Arrow::PredicateValue`).
    alias CachedZoneBound = Arrow::PredicateValue

    # Immutable, off-pool cached copy of a column's zone-map statistics stored
    # on `FileMetadata` so repeated filtered scans skip disk reads and Vortex
    # stats decoding without holding `Arrow::MemoryPool` buffers.
    class CachedZoneMap
      # Fixed zone length in rows (`0` when explicit `#zone_ranges` are used).
      getter zone_len : Int64
      # Number of zones recorded in this cached zone map.
      getter num_zones : Int32
      # Cached per-zone minimum bounds, or `nil` if min stats are absent.
      getter mins : Array(CachedZoneBound)?
      # Cached per-zone maximum bounds, or `nil` if max stats are absent.
      getter maxs : Array(CachedZoneBound)?
      # Optional per-zone `min_is_truncated` flags.
      getter min_trunc : Array(Bool)?
      # Optional per-zone `max_is_truncated` flags.
      getter max_trunc : Array(Bool)?
      # Optional explicit `{start_row, end_row}` bounds per zone for non-uniform chunks.
      getter zone_ranges : Array({Int64, Int64})?
      # Optional per-zone null counts.
      getter null_counts : Array(UInt64?)?
      # Total logical row count of the column.
      getter total_rows : Int64

      # Creates an immutable `CachedZoneMap`.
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

      # Returns the cached null count for zone `zi`, or `nil` if unavailable.
      def null_count_at(zi : Int32) : UInt64?
        ncs = @null_counts
        return nil unless ncs
        return nil if zi < 0 || zi >= ncs.size
        ncs[zi]
      end

      # Returns the number of logical rows covered by zone `zi`.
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

    # Comparison operator alias for `Arrow::PredicateOp`.
    alias PredicateOp = Arrow::PredicateOp
    # Predicate literal value alias for `Arrow::PredicateValue`.
    alias PredicateValue = Arrow::PredicateValue
    # Filter predicate alias for `Arrow::Predicate` used with `ZonePruner` and `Reader`.
    alias ZonePredicate = Arrow::Predicate

    # Evaluates `ZonePredicate` (`Arrow::Predicate`)s against per-column `ColumnZoneMap` /
    # `CachedZoneMap` min/max/null_count statistics by delegating predicate evaluation to
    # `Arrow::Stats::Pruner`.
    #
    # ```
    # preds = [Arrow::Vortex::ZonePredicate.gt("price", 250.0)]
    # Arrow::Vortex::ZonePruner.can_prune_range?(0_i64, 100_i64, zone_maps, schema, preds)
    # ```
    module ZonePruner
      extend self

      # Returns `true` if the row range `[range_start, range_end)` can be safely skipped
      # because no row in any overlapping zone can satisfy all `predicates`.
      def can_prune_range?(
        range_start : Int64,
        range_end : Int64,
        zone_maps : Hash(Int32, T),
        schema : Arrow::Schema,
        predicates : Array(ZonePredicate),
      ) : Bool forall T
        return false if predicates.empty? || range_end <= range_start
        return true if predicates.any?(&.kind.always_false?)
        return false if zone_maps.empty?

        if shared_zones = overlapping_shared_zones(range_start, range_end, zone_maps)
          return false if shared_zones.empty?
          cols = Hash(String, Arrow::Stats::ColumnStats).new(initial_capacity: zone_maps.size)
          return shared_zones.all? do |zi|
            cols.clear
            zone_maps.each do |col_idx, zm|
              cols[schema[col_idx].name] = zone_column_stats(zm, zi)
            end
            Arrow::Stats::Pruner.can_prune_all?(predicates, 2_i64, cols)
          end
        end

        cols = Hash(String, Arrow::Stats::ColumnStats).new(initial_capacity: zone_maps.size)
        zone_maps.each do |col_idx, zm|
          if merged = merged_column_stats(range_start, range_end, zm)
            cols[schema[col_idx].name] = merged
          end
        end
        Arrow::Stats::Pruner.can_prune_all?(predicates, 2_i64, cols)
      end

      private def overlapping_shared_zones(
        range_start : Int64,
        range_end : Int64,
        zone_maps : Hash(Int32, T),
      ) : Array(Int32)? forall T
        first_zm = zone_maps.each_value.first
        zone_maps.each_value do |zm|
          if zm.zone_len != first_zm.zone_len ||
             zm.num_zones != first_zm.num_zones ||
             zm.zone_ranges != first_zm.zone_ranges
            return nil
          end
        end
        overlapping_zones(range_start, range_end, first_zm)
      end

      private def overlapping_zones(
        range_start : Int64,
        range_end : Int64,
        zm : ColumnZoneMap | CachedZoneMap,
      ) : Array(Int32)?
        if ranges = zm.zone_ranges
          return nil if ranges.empty? || ranges.size > zm.num_zones
          zones = [] of Int32
          ranges.each_with_index do |(zs, ze), zi|
            next if ze <= range_start || zs >= range_end
            zones << zi
          end
          return zones
        end

        return nil unless zm.zone_len > 0
        first_z = (range_start // zm.zone_len).to_i32
        last_z = ((range_end - 1) // zm.zone_len).to_i32
        return nil if first_z < 0 || last_z >= zm.num_zones
        (first_z..last_z).to_a
      end

      private def merged_column_stats(
        range_start : Int64,
        range_end : Int64,
        zm : ColumnZoneMap | CachedZoneMap,
      ) : Arrow::Stats::ColumnStats?
        zones = overlapping_zones(range_start, range_end, zm)
        return nil if zones.nil? || zones.empty?

        all_zero_nulls = true
        all_full_nulls = true
        any_missing_min = false
        any_missing_max = false
        acc = Arrow::Stats::ColumnStats.new

        zones.each do |zi|
          st = zone_column_stats(zm, zi)
          all_zero_nulls = false if st.null_count != 0_i64
          all_full_nulls = false if st.null_count < 2_i64
          unless st.null_count >= 2_i64
            any_missing_min = true if st.min.nil?
            any_missing_max = true if st.max.nil?
            acc = acc.merge(st)
          end
        end

        eff_nc = all_full_nulls ? 2_i64 : (all_zero_nulls ? 0_i64 : 1_i64)
        Arrow::Stats::ColumnStats.new(
          null_count: eff_nc,
          min: any_missing_min ? nil : acc.min,
          max: any_missing_max ? nil : acc.max,
        )
      end

      # Builds an `Arrow::Stats::ColumnStats` for zone `zi` normalized to a 2-row
      # sentinel (`0` = zero nulls, `1` = mixed or unknown nulls, `2` = all null)
      # so `Arrow::Stats::Pruner` remains sound even when `null_count` is absent.
      private def zone_column_stats(
        zm : ColumnZoneMap | CachedZoneMap,
        zi : Int32,
      ) : Arrow::Stats::ColumnStats
        eff_nc = if nc = zm.null_count_at(zi)
                   rc = zm.zone_row_count(zi)
                   if rc > 0 && nc.to_i64 >= rc
                     2_i64
                   elsif nc == 0_u64
                     0_i64
                   else
                     1_i64
                   end
                 else
                   1_i64
                 end

        return Arrow::Stats::ColumnStats.new(null_count: 2_i64) if eff_nc == 2_i64

        min_v : PredicateValue = nil
        max_v : PredicateValue = nil
        if zm.is_a?(CachedZoneMap)
          if (mins = zm.mins) && (maxs = zm.maxs)
            min_ok = (mt = zm.min_trunc) ? mt[zi]? != true : true
            max_ok = (xt = zm.max_trunc) ? xt[zi]? != true : true
            min_v = mins[zi]? if min_ok
            max_v = maxs[zi]? if max_ok
          end
        else
          if (min_col = zm.min_col) && (max_col = zm.max_col)
            min_ok = (mt = zm.min_trunc) ? (mt.null?(zi) || !mt.raw_value(zi)) : true
            max_ok = (xt = zm.max_trunc) ? (xt.null?(zi) || !xt.raw_value(zi)) : true
            min_v = extract_col_elem(min_col, zi) if min_ok && zi < min_col.length && !min_col.null?(zi)
            max_v = extract_col_elem(max_col, zi) if max_ok && zi < max_col.length && !max_col.null?(zi)
          end
        end

        Arrow::Stats::ColumnStats.new(null_count: eff_nc, min: min_v, max: max_v)
      end

      private def extract_col_elem(col : Arrow::ColumnArray, idx : Int32) : PredicateValue
        case col
        when Arrow::Int8Array       then col.values_ptr[idx]
        when Arrow::Int16Array      then col.values_ptr[idx]
        when Arrow::Int32Array      then col.values_ptr[idx]
        when Arrow::Int64Array      then col.values_ptr[idx]
        when Arrow::UInt8Array      then col.values_ptr[idx]
        when Arrow::UInt16Array     then col.values_ptr[idx]
        when Arrow::UInt32Array     then col.values_ptr[idx]
        when Arrow::UInt64Array     then col.values_ptr[idx]
        when Arrow::Float32Array    then col.values_ptr[idx]
        when Arrow::Float64Array    then col.values_ptr[idx]
        when Arrow::Utf8ViewArray   then col.raw_bytes(idx)
        when Arrow::BinaryViewArray then col.raw_bytes(idx)
        when Arrow::Decimal128Array then col.values_ptr[idx]
        when Arrow::BooleanArray    then col.raw_value(idx)
        else                             nil
        end
      end
    end
  end
end

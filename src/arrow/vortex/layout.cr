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
    # Wire ID for zone-map layouts with several zone maps (`Footer.layout_specs`).
    LAYOUT_ZONED_V2 = "vortex.zoned.v2"
    # Wire ID for layouts that attach locating indexes to a data child (`Footer.layout_specs`).
    LAYOUT_INDEXED = "vortex.indexed"
    # Wire ID for lists split into elements, offsets and validity (`Footer.layout_specs`).
    LAYOUT_LIST = "vortex.list"
    # Wire ID for variants split into a core and a typed column (`Footer.layout_specs`).
    LAYOUT_VARIANT = "vortex.variant"

    # Registry for transparent wrapper layout IDs, built-in and custom, whose first child (`children[0]`)
    # delegates directly to the underlying data layout.
    @@transparent_layouts = Set{LAYOUT_INDEXED, LAYOUT_ZONED_V2}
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
        read_fb(FB::Table.root(bytes), TreeBudget.new(bytes))
      end

      # :nodoc:
      def self.read_fb(t : FB::Table, budget : TreeBudget) : LayoutNode
        enc = t.get_u16(0)
        rc = t.get_u64(1)
        meta = t.get_byte_vector(2) || Bytes.empty
        meta_copy = meta.empty? ? Bytes.empty : Bytes.new(meta.size).tap { |dst| meta.copy_to(dst) }
        children = budget.node { t.get_table_vector(3).map { |ct| read_fb(ct, budget) } }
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

    # :nodoc:
    # Metadata of `vortex.list` layouts: the integer type of the offsets.
    module ListLayoutMeta
      def self.parse(bytes : Bytes) : PType
        ptype = PType::U8
        r = ::Protobuf::SliceReader.new(bytes)
        r.each_field do |field, wire|
          if field == 1 && wire == ::Protobuf::WIRE_VARINT
            value = r.read_varint
            ptype = PType.from_value?(value) || raise Error.new("Unknown Vortex list offset type #{value}")
          else
            r.skip_field(wire, field)
          end
        end
        raise Error.new("Vortex list offsets cannot be #{ptype}") unless ptype.integer?
        ptype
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

    # :nodoc:
    # Shortens the bounds of long strings and bytes like the `vortex.bounded_min` and
    # `vortex.bounded_max` aggregates.
    module Bounds
      extend self

      # Bytes a bound may have, which is what official writers allow.
      MAX_BYTES = 64

      # Returns the longest prefix of `value`, or `nil` if it is short enough already.
      def lower(value : VortexScalar) : VortexScalar?
        case value.kind
        when .string?
          bytes = value.str_val.to_slice
          bytes.size > MAX_BYTES ? VortexScalar.utf8(String.new(bytes[0, text_end(bytes)])) : nil
        when .bytes?
          bytes = value.bytes_val
          bytes.size > MAX_BYTES ? VortexScalar.bytes(bytes[0, MAX_BYTES].dup) : nil
        end
      end

      # Returns a short bound above `value`, a null scalar if there is none, or `nil` if `value`
      # is short enough already.
      def upper(value : VortexScalar) : VortexScalar?
        case value.kind
        when .string?
          bytes = value.str_val.to_slice
          bytes.size > MAX_BYTES ? next_text(bytes[0, text_end(bytes)]) : nil
        when .bytes?
          bytes = value.bytes_val
          return nil unless bytes.size > MAX_BYTES
          last = (0...MAX_BYTES).reverse_each.find { |i| bytes[i] != 0xff_u8 } || return VortexScalar.null
          bound = bytes[0, last + 1].dup
          bound[last] += 1
          VortexScalar.bytes(bound)
        end
      end

      # Where to cut `bytes` without splitting a character.
      private def text_end(bytes : Bytes) : Int32
        at = MAX_BYTES
        while at > 0 && (bytes[at] & 0xc0) == 0x80
          at -= 1
        end
        at
      end

      # The smallest string above all that start with `prefix`, which replaces its last character
      # that has a successor no longer than itself.
      private def next_text(prefix : Bytes) : VortexScalar
        text = String.new(prefix)
        return VortexScalar.null if text.empty? || !text.valid_encoding?
        reader = Char::Reader.new(at_end: text)
        loop do
          char = reader.current_char
          code = char.ord + 1
          code = 0xe000 if code == 0xd800
          if code <= Char::MAX_CODEPOINT && code.unsafe_chr.bytesize == char.bytesize
            return VortexScalar.utf8(String.build { |str| str.write(prefix[0, reader.pos]); str << code.unsafe_chr })
          end
          break unless reader.has_previous?
          reader.previous_char
        end
        VortexScalar.null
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
      # Field name holding per-zone NaN counts, if present (floating-point columns only).
      getter nan_count_field : String?

      # Creates a `ZoneLayoutMeta` descriptor.
      def initialize(
        @zone_len : UInt32,
        @stats_dtype : DType? = nil,
        @min_field : String? = nil,
        @max_field : String? = nil,
        @min_trunc_field : String? = nil,
        @max_trunc_field : String? = nil,
        @null_count_field : String? = nil,
        @nan_count_field : String? = nil,
      )
      end

      # Encodes spec-compliant Vortex 0.76 `vortex.zoned` metadata:
      # `[version = 1_u8][ZonedMetadata protobuf { zone_len(1), aggregate_specs[](2) }]`.
      def self.encode_zoned(zone_len : UInt32, aggregate_ids : Array(String)) : Bytes
        raise ArgumentError.new("vortex.zoned zone_len must be > 0, got #{zone_len}") if zone_len == 0_u32
        pb = Proto.encode do |w|
          w.write_uint32_field(1, zone_len)
          aggregate_ids.each do |id|
            w.write_message(2) do |sw|
              sw.write_string_field(1, id, emit_empty: true)
              if id.in?("vortex.bounded_min", "vortex.bounded_max")
                options = Bytes.new(8)
                IO::ByteFormat::LittleEndian.encode(Bounds::MAX_BYTES.to_u64, options)
                sw.write_bytes_field(2, options)
              end
            end
          end
        end
        result = Bytes.new(1 + pb.size)
        result[0] = 1_u8
        pb.copy_to(result[1, pb.size]) unless pb.empty?
        result
      end

      # Builds the `Struct` DType for `vortex.zoned` stats (`vortex.min`, `vortex.max`, `vortex.null_count`,
      # and `vortex.nan_count` for floating-point columns). With `bounded`, the bounds are
      # `vortex.bounded_min` and `vortex.bounded_max`, which need not be values of the zone.
      def self.zoned_stats_dtype(col_dtype : DType, include_min_max : Bool = true, bounded : Bool = false) : DType
        names = [] of String
        dtypes = [] of DType
        if include_min_max && supports_min_max?(col_dtype)
          nd = col_dtype.as_nullable
          names << (bounded ? "vortex.bounded_min" : "vortex.min")
          dtypes << nd
          names << (bounded ? "vortex.bounded_max" : "vortex.max")
          dtypes << (bounded ? bounded_max_dtype(col_dtype) : nd)
        end
        names << "vortex.null_count"
        dtypes << DType.primitive(PType::U64, true)
        if include_min_max && counts_nans?(col_dtype)
          names << "vortex.nan_count"
          dtypes << DType.primitive(PType::U64, true)
        end
        DType.struct(names, dtypes, nullable: false)
      end

      # Returns `true` if min/max bounds of `dtype` say nothing about NaN rows, which must
      # then be counted separately.
      def self.counts_nans?(dtype : DType) : Bool
        stor = dtype.storage_dtype
        stor.tag.primitive? && stor.ptype.try(&.float?) == true
      end

      # Returns `true` if `dtype` supports ordered min/max zone-map statistics.
      def self.supports_min_max?(dtype : DType) : Bool
        case dtype.tag
        when .primitive?, .bool?, .utf8?, .binary?, .decimal?, .fixed_size_binary?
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
        nan_f : String? = nil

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
            if supports_min_max?(col_dtype)
              max_f = "max"
              max_tf = "max_is_truncated"
            end
          when .min?
            names << "min"
            dtypes << st_dt.as_nullable
            names << "min_is_truncated"
            dtypes << DType.bool(false)
            if supports_min_max?(col_dtype)
              min_f = "min"
              min_tf = "min_is_truncated"
            end
          when .null_count?
            names << "null_count"
            dtypes << st_dt.as_nullable
            nc_f = "null_count"
          else
            names << legacy_stat_name(stat)
            dtypes << st_dt.as_nullable
            nan_f = "nan_count" if stat.na_n_count?
          end
        end

        new(zone_len, DType.struct(names, dtypes, nullable: false), min_f, max_f, min_tf, max_tf, nc_f, nan_f)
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
        nan_f : String? = nil

        specs.each do |sid, _sopts|
          # An aggregate of unknown shape makes the position of every other field unknown.
          return nil unless known_aggregate?(sid)
          st_dt = aggregate_state_dtype(col_dtype, sid)
          next unless st_dt
          names << sid
          dtypes << st_dt.as_nullable
          next unless sid.in?("vortex.null_count", "vortex.nan_count") || supports_min_max?(col_dtype)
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
          when "vortex.nan_count"
            nan_f = sid
          end
        end

        new(zone_len, DType.struct(names, dtypes, nullable: false), min_f, max_f, min_tf, max_tf, nc_f, nan_f)
      end

      # Parses `vortex.zoned.v2` metadata, a list of `vortex.zoned` messages, returning the zone
      # map with the shortest zones that has bounds, or else null counts, and its child index.
      def self.parse_zoned_v2(bytes : Bytes, col_dtype : DType) : {ZoneLayoutMeta, Int32}?
        found = [] of {ZoneLayoutMeta, Int32}
        r = ::Protobuf::SliceReader.new(bytes)
        child = 0
        r.each_field do |field, wire|
          if field == 1 && wire == ::Protobuf::WIRE_LEN
            child += 1
            message = r.read_slice
            versioned = Bytes.new(message.size + 1, 1_u8)
            message.copy_to(versioned + 1)
            meta = parse_zoned(versioned, col_dtype)
            found << {meta, child} if meta && meta.zone_len > 0 && (meta.min_field || meta.max_field || meta.null_count_field)
          else
            r.skip_field(wire, field)
          end
        end
        found.min_by? { |meta, _| {meta.min_field || meta.max_field ? 0 : 1, meta.zone_len} }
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
          col_dtype.tag.null? ? nil : col_dtype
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
          when .decimal? then DType.decimal(Math.min(eff.decimal_precision.to_i32 + 10, 76).to_u8, eff.decimal_scale, false)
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

      # Types official writers may store zone bounds for. Bounds of lists are only accounted
      # for in the struct's shape, as there are no predicates on lists.
      private def self.stores_min_max?(dtype : DType) : Bool
        case dtype.tag
        when .extension?               then true
        when .list?, .fixed_size_list? then dtype.element_dtype.try { |element| stores_min_max?(element) } || false
        else                                supports_min_max?(dtype)
        end
      end

      private def self.known_aggregate?(id : String) : Bool
        case id
        when "vortex.min", "vortex.max", "vortex.bounded_min", "vortex.bounded_max", "vortex.null_count", "vortex.nan_count",
             "vortex.uncompressed_size_in_bytes", "vortex.count",
             "vortex.all_null", "vortex.all_non_null", "vortex.all_nan", "vortex.all_non_nan", "vortex.sum"
          true
        else
          false
        end
      end

      # A null `bound` with `unknown` set means the maximum was too long to be rounded up.
      private def self.bounded_max_dtype(col_dtype : DType) : DType
        DType.struct(["bound", "unknown"], [col_dtype.as_nullable, DType.bool(false)], nullable: true)
      end

      private def self.aggregate_state_dtype(col_dtype : DType, id : String) : DType?
        case id
        when "vortex.min", "vortex.max", "vortex.bounded_min"
          stores_min_max?(col_dtype) ? col_dtype : nil
        when "vortex.bounded_max"
          stores_min_max?(col_dtype) ? bounded_max_dtype(col_dtype) : nil
        when "vortex.all_null", "vortex.all_non_null", "vortex.all_nan", "vortex.all_non_nan"
          DType.bool(false)
        when "vortex.nan_count"
          legacy_stat_dtype(col_dtype, StatKind::NaNCount)
        when "vortex.null_count", "vortex.count", "vortex.uncompressed_size_in_bytes"
          DType.primitive(PType::U64, false)
        when "vortex.sum"
          legacy_stat_dtype(col_dtype, StatKind::Sum)
        else
          nil
        end
      end
    end

    # :nodoc:
    # Returns bound `i` of a zone map column as a predicate compares it, or `nil` if there is
    # none. Strings and bytes point into `col`. Decimals are unscaled; those beyond 128 bits
    # are replaced by the nearest bound that still holds.
    def self.zone_bound(col : Arrow::ColumnArray, i : Int32, lower : Bool) : Arrow::PredicateValue
      return nil if i >= col.length || col.null?(i)
      case col
      when Arrow::Int8Array            then col.values_ptr[i]
      when Arrow::Int16Array           then col.values_ptr[i]
      when Arrow::Int32Array           then col.values_ptr[i]
      when Arrow::Int64Array           then col.values_ptr[i]
      when Arrow::UInt8Array           then col.values_ptr[i]
      when Arrow::UInt16Array          then col.values_ptr[i]
      when Arrow::UInt32Array          then col.values_ptr[i]
      when Arrow::UInt64Array          then col.values_ptr[i]
      when Arrow::Float16Array         then col.values_ptr[i].to_f32
      when Arrow::Float32Array         then col.values_ptr[i]
      when Arrow::Float64Array         then col.values_ptr[i]
      when Arrow::Utf8ViewArray        then col.raw_bytes(i)
      when Arrow::BinaryViewArray      then col.raw_bytes(i)
      when Arrow::FixedSizeBinaryArray then col.raw_bytes(i)
      when Arrow::Decimal128Array      then col.values_ptr[i]
      when Arrow::BooleanArray         then col.raw_value(i)
      when Arrow::Int256Array
        value = col.values_ptr[i]
        return value.to_i128! if value == Arrow::Int256.new(value.to_i128!)
        return nil if value.negative? == lower
        lower ? Int128::MAX : Int128::MIN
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
      # Optional per-zone NaN-count column (floating-point columns only).
      getter nan_count_col : Arrow::ColumnArray?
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
        @nan_count_col : Arrow::ColumnArray? = nil,
      )
      end

      # Returns the number of zones recorded in this zone map.
      def num_zones : Int32
        @stats_struct.length
      end

      # Returns the recorded null count for zone `zi`, or `nil` if unavailable or null.
      def null_count_at(zi : Int32) : UInt64?
        count_at(@null_count_col, zi)
      end

      # Returns the recorded NaN count for zone `zi`, or `nil` if unavailable or null.
      def nan_count_at(zi : Int32) : UInt64?
        count_at(@nan_count_col, zi)
      end

      private def count_at(nc : Arrow::ColumnArray?, zi : Int32) : UInt64?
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
        mins = extract_cached_bounds(@min_col, nz, lower: true)
        maxs = extract_cached_bounds(@max_col, nz, lower: false)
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
        nans = Array(UInt64?).new(nz) { |i| nan_count_at(i) } if @nan_count_col
        CachedZoneMap.new(@zone_len, nz, mins, maxs, mt, xt, @zone_ranges, ncs, @total_rows, nans)
      end

      private def extract_cached_bounds(col : Arrow::ColumnArray?, nz : Int32, lower : Bool) : Array(CachedZoneBound)?
        return nil unless col
        Array(CachedZoneBound).new(nz) do |i|
          case bound = Vortex.zone_bound(col, i, lower)
          when Bytes then col.is_a?(Arrow::Utf8ViewArray) ? String.new(bound) : bound.dup
          else            bound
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
      # Optional per-zone NaN counts (floating-point columns only).
      getter nan_counts : Array(UInt64?)?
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
        @nan_counts : Array(UInt64?)? = nil,
      )
      end

      # Returns the cached NaN count for zone `zi`, or `nil` if unavailable.
      def nan_count_at(zi : Int32) : UInt64?
        @nan_counts.try(&.[zi]?)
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

        cols = Hash(String, Arrow::Stats::ColumnStats).new(initial_capacity: zone_maps.size)
        types = literal_types(schema)
        if shared_zones = overlapping_shared_zones(range_start, range_end, zone_maps)
          return false if shared_zones.empty?
          return shared_zones.all? do |zi|
            cols.clear
            zone_maps.each do |col_idx, zm|
              cols[schema[col_idx].name] = zone_column_stats(zm, zi, schema[col_idx].data_type)
            end
            Arrow::Stats::Pruner.can_prune_all?(predicates, ROWS, cols, schema: types)
          end
        end

        zone_maps.each do |col_idx, zm|
          if merged = merged_column_stats(range_start, range_end, zm, schema[col_idx].data_type)
            cols[schema[col_idx].name] = merged
          end
        end
        Arrow::Stats::Pruner.can_prune_all?(predicates, ROWS, cols, schema: types)
      ensure
        # The bounds in `cols` may be borrowed from the columns of the zone maps.
        Arrow.keep_alive(zone_maps)
      end

      # Zones of different columns differ in length, so all statistics are scaled to two rows:
      # no nulls, one for some, or two if all rows are null.
      private ROWS = 2_i64

      # The pruner compares the unscaled bounds of `Decimal128` columns only to unscaled
      # literals. Wider decimals need the same.
      private def literal_types(schema : Arrow::Schema) : Arrow::Schema
        return schema unless schema.fields.any?(&.data_type.kind.decimal256?)
        Arrow::Schema.new(schema.fields.map do |field|
          type = field.data_type
          type.kind.decimal256? ? field.with_data_type(Arrow::DataType.decimal128(38, type.decimal_scale)) : field
        end)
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
        type : Arrow::DataType,
      ) : Arrow::Stats::ColumnStats?
        zones = overlapping_zones(range_start, range_end, zm)
        return nil if zones.nil? || zones.empty?

        merged = zone_column_stats(zm, zones[0], type)
        rows = ROWS
        zones.each(within: 1..) do |zi|
          merged = merged.merge(zone_column_stats(zm, zi, type), rows, ROWS)
          rows += ROWS
        end
        Arrow::Stats::ColumnStats.reported(
          type,
          min: merged.min,
          max: merged.max,
          null_count: merged.all_null?(rows) ? ROWS : (merged.null_count.clamp(0_i64, 1_i64) if merged.null_count_known?),
          nan_count: (merged.nan_count.clamp(0_i64, 1_i64) if merged.nan_count_known?),
        )
      end

      private def zone_column_stats(
        zm : ColumnZoneMap | CachedZoneMap,
        zi : Int32,
        type : Arrow::DataType,
      ) : Arrow::Stats::ColumnStats
        nulls = zm.null_count_at(zi)
        rows = zm.zone_row_count(zi)
        if nulls && rows > 0 && nulls >= rows
          return Arrow::Stats::ColumnStats.reported(type, min: nil, max: nil, null_count: ROWS, nan_count: 0_i64)
        end

        min = max = nil
        if zm.is_a?(CachedZoneMap)
          min = zm.mins.try(&.[zi]?) unless zm.min_trunc.try(&.[zi]?)
          max = zm.maxs.try(&.[zi]?) unless zm.max_trunc.try(&.[zi]?)
        else
          min = zm.min_col.try { |col| Vortex.zone_bound(col, zi, true) } unless truncated?(zm.min_trunc, zi)
          max = zm.max_col.try { |col| Vortex.zone_bound(col, zi, false) } unless truncated?(zm.max_trunc, zi)
        end
        Arrow::Stats::ColumnStats.reported(
          type,
          min: min,
          max: max,
          null_count: nulls.try(&.clamp(0_u64, 1_u64).to_i64),
          nan_count: nan_rows(zm, zi),
        )
      end

      # Writers that count NaNs leave a count out where chunks with NaNs straddle zones.
      private def nan_rows(zm : ColumnZoneMap | CachedZoneMap, zi : Int32) : Int64?
        counted = zm.is_a?(CachedZoneMap) ? zm.nan_counts : zm.nan_count_col
        return nil unless counted
        (zm.nan_count_at(zi) || 1_u64).clamp(0_u64, 1_u64).to_i64
      end

      private def truncated?(flags : Arrow::BooleanArray?, zi : Int32) : Bool
        !flags.nil? && zi < flags.length && flags.valid?(zi) && flags.raw_value(zi)
      end
    end
  end
end

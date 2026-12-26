require "compress/zlib"
require "sync"
require "wait_group"
require "arrow-array"
require "arrow-predicate"
require "arrow-stats"
require "arrow-file"
require "arrow-select"
require "flatbuffers"
require "object-store"
require "./dtype"
require "./encodings"
require "./layout"

module Arrow
  module Vortex
    # Configuration options for writing `.vortex` files.
    #
    # ```
    # opts = Arrow::Vortex::WriterOptions.new(
    #   chunk_rows: 65_536,
    #   alignment_exponent: 6_u8,
    #   strategy: Arrow::Vortex::CompressionStrategy::Auto,
    #   write_zone_maps: true,
    # )
    # opts.alignment_bytes # => 64
    # ```
    struct WriterOptions
      # The largest `#alignment_exponent`: Vortex readers refuse segments aligned to more than 64 KiB.
      MAX_ALIGNMENT_EXPONENT = 16_u8

      # Target number of rows per physical chunk. Zero or less leaves batches as they are.
      getter chunk_rows : Int32
      # Power-of-two segment byte alignment exponent (default `6_u8` = 64-byte alignment).
      getter alignment_exponent : UInt8
      # Compression strategy used when encoding column chunks.
      getter strategy : CompressionStrategy
      # Returns `true` if per-column `vortex.zoned` min/max/null_count statistics are written.
      getter? write_zone_maps : Bool
      # Optional `Fiber::ExecutionContext` enabling parallel multi-column / multi-chunk encoding.
      getter execution_context : Fiber::ExecutionContext?
      # Returns `true` if strings are written as `vortex.onpair` wherever that is smaller than
      # `vortex.fsst`. Vortex 0.99 and newer read such files, older versions do not.
      getter? onpair : Bool
      # Bytes that a column of a chunk may take before it is encoded. Chunks with a wider column
      # are cut into smaller ones, down to single rows.
      getter chunk_bytes : Int64

      # Creates a `WriterOptions` configuration.
      #
      # Raises `ArgumentError` if `alignment_exponent` is above `MAX_ALIGNMENT_EXPONENT` or
      # `chunk_bytes` is not positive.
      def initialize(
        @chunk_rows : Int32 = 65_536,
        @alignment_exponent : UInt8 = 6_u8, # 2^6 = 64-byte alignment
        @strategy : CompressionStrategy = CompressionStrategy::Auto,
        @write_zone_maps : Bool = true,
        @execution_context : Fiber::ExecutionContext? = nil,
        @onpair : Bool = false,
        @chunk_bytes : Int64 = 128_i64 << 20,
      )
        if @alignment_exponent > MAX_ALIGNMENT_EXPONENT
          raise ArgumentError.new("Vortex alignment_exponent must be at most #{MAX_ALIGNMENT_EXPONENT}, got #{@alignment_exponent}")
        end
        raise ArgumentError.new("Vortex chunk_bytes must be positive, got #{@chunk_bytes}") if @chunk_bytes < 1
      end

      # Returns the segment alignment in bytes (`1 << #alignment_exponent`).
      def alignment_bytes : Int32
        1 << @alignment_exponent.to_i32
      end
    end

    # Decoded `.vortex` 0.76.0 file metadata loaded from the file tail.
    #
    # ```
    # meta = Arrow::Vortex::Reader.read_metadata(io)
    # meta.num_rows
    # meta.num_chunks
    # meta.schema.column_names
    # ```
    class FileMetadata
      include Arrow::File::Metadata

      # Container wire format version read from the EOF trailer (`FORMAT_VERSION`).
      getter version : UInt16
      # Decoded file-tail `Postscript` locating `dtype`, `layout`, `statistics`, and `footer`.
      getter postscript : Postscript
      # Decoded `Footer` containing interned encoding specs and the segment table.
      getter footer : Footer
      # Decoded top-level Vortex `Struct` logical `DType`.
      getter dtype : DType
      # Root `LayoutNode` describing the physical layout tree of the file.
      getter layout : LayoutNode
      # Interned array encoding registry built from `#footer`'s `array_specs`.
      getter array_registry : EncodingRegistry
      # Interned layout encoding registry built from `#footer`'s `layout_specs`.
      getter layout_registry : EncodingRegistry
      # Logical `{start_row, end_row}` ranges for every physical chunk in the file.
      getter chunk_ranges : Array({Int64, Int64})
      # Total number of logical rows in the file.
      getter num_rows : Int64
      # Optional cached byte size of the backing file (used for bounds validation).
      getter file_size : Int64?

      private MAX_FIXED_RANGES = 1 << 22
      # Most rows one range of `#chunk_ranges` covers, unless there are too many of them.
      MAX_RANGE_ROWS = 1_i64 << 23

      @schema : Arrow::Schema?
      @zone_map_mutex = Sync::RWLock.new
      @zone_map_cache = Hash(Int32, CachedZoneMap?).new
      @custom_wrapper_indices : Array(UInt16)

      # Creates a `FileMetadata` from the decoded trailer, `Postscript`, `Footer`, `DType`, and `LayoutNode`.
      def initialize(
        @version : UInt16,
        @postscript : Postscript,
        @footer : Footer,
        @dtype : DType,
        @layout : LayoutNode,
        @file_size : Int64? = nil,
      )
        @schema = begin
          @dtype.to_schema
        rescue UnsupportedError
          nil # The other columns stay readable; see `#schema` and `#project_schema`.
        end
        @array_registry = EncodingRegistry.new(@footer.array_specs)
        @layout_registry = EncodingRegistry.new(@footer.layout_specs)
        @custom_wrapper_indices = [] of UInt16
        @footer.layout_specs.each_with_index do |spec_id, idx|
          if Vortex.transparent_layout?(spec_id)
            @custom_wrapper_indices << idx.to_u16
          end
        end
        validate_row_counts(@layout)
        @num_rows = @layout.row_count.to_i64
        @chunk_ranges = split_long_ranges(compute_chunk_ranges)
      end

      # Arrow schema of every column.
      #
      # Raises `UnsupportedError` when a column has a logical type without an Arrow counterpart.
      # Its siblings can still be read by projection: `#dtype` names all columns, and
      # `#project_schema` returns the schema of a selection.
      def schema : Arrow::Schema
        @schema || @dtype.to_schema
      end

      # Arrow schema of the columns at `indices`, without touching the types of the others.
      def project_schema(indices : Array(Int32)) : Arrow::Schema
        if schema = @schema
          return schema.project(indices)
        end
        width = @dtype.field_names.size
        fields = indices.map do |i|
          unless 0 <= i < width
            raise Arrow::IndexOutOfBoundsError.new("Projection index #{i} out of bounds for schema width #{width}")
          end
          @dtype.arrow_field(i)
        end
        Arrow::Schema.new(fields)
      end

      # Schema for resolving column names, in which columns that have no Arrow type are `Null`.
      protected def lookup_schema : Arrow::Schema
        @schema || Arrow::Schema.new(Array(Arrow::Field).new(@dtype.field_names.size) do |i|
          @dtype.arrow_field(i)
        rescue UnsupportedError
          Arrow::Field.new(@dtype.field_names[i], Arrow::DataType.null, nullable: true)
        end)
      end

      # Returns `true` if `node` only wraps its first child: an indexed layout, one with several
      # zone maps, or one registered via `Arrow::Vortex.register_transparent_layout`.
      @[AlwaysInline]
      def transparent_wrapper?(node : LayoutNode) : Bool
        !@custom_wrapper_indices.empty? && @custom_wrapper_indices.includes?(node.encoding_idx)
      end

      # Returns physical chunk ranges relevant ONLY to `col_indices` (avoiding
      # unnecessary over-chunking when projected columns are single flat segments
      # while unprojected columns are chunked).
      def chunk_ranges_for_columns(col_indices : Array(Int32)) : Array({Int64, Int64})
        return [] of {Int64, Int64} if @num_rows <= 0
        root = unwrap_transparent(@layout)
        root_id = layout_id(root)
        return @chunk_ranges unless root_id == LAYOUT_STRUCT && !root.children.empty?

        offset = @dtype.nullable? ? 1 : 0
        col_indices.each do |ci|
          child = root.children[ci + offset]?
          next unless child
          fl = unwrap_wrapper(child)
          data_fl = unwrap_transparent(fl)
          if layout_id(data_fl) == LAYOUT_CHUNKED && data_fl.children.size > 1
            ranges = Array({Int64, Int64}).new(data_fl.children.size)
            acc = 0_i64
            data_fl.children.each do |c|
              rc = c.row_count.to_i64
              if rc > 0
                ranges << {acc, acc + rc}
                acc += rc
              end
            end
            return split_long_ranges(ranges) unless ranges.empty?
          end
        end

        split_long_ranges([{0_i64, @num_rows}])
      end

      # Divides ranges of more than `MAX_RANGE_ROWS` rows: a constant column needs no more than
      # a few bytes of file for any number of rows, which must not decide how much memory
      # decoding one range takes.
      private def split_long_ranges(ranges : Array({Int64, Int64})) : Array({Int64, Int64})
        return ranges if ranges.all? { |from, to| to - from <= MAX_RANGE_ROWS }
        # A corrupt row count must not turn into billions of ranges either.
        step = Math.max(MAX_RANGE_ROWS, @num_rows // MAX_FIXED_RANGES + 1)
        ranges.flat_map { |from, to| fixed_ranges(to - from, step).map { |a, b| {from + a, from + b} } }
      end

      # Looks up cached off-pool `CachedZoneMap`s for `col_indices`, returning
      # `{found_maps, missing_col_indices}`.
      def lookup_cached_zone_maps(col_indices : Array(Int32)) : {Hash(Int32, CachedZoneMap), Array(Int32)}
        found = {} of Int32 => CachedZoneMap
        missing = [] of Int32
        @zone_map_mutex.read do
          col_indices.each do |ci|
            if @zone_map_cache.has_key?(ci)
              if zm = @zone_map_cache[ci]
                found[ci] = zm
              end
            else
              missing << ci
            end
          end
        end
        {found, missing}
      end

      # Stores decoded `CachedZoneMap`s for `requested` column indices into the thread-safe cache.
      # Columns present in `requested` but absent from `loaded` are negatively cached as `nil`.
      def store_cached_zone_maps(requested : Array(Int32), loaded : Hash(Int32, CachedZoneMap)) : Nil
        @zone_map_mutex.write do
          requested.each do |ci|
            @zone_map_cache[ci] = loaded[ci]?
          end
        end
      end

      # Returns the number of physical chunks (`#chunk_ranges.size`) in this file.
      def num_chunks : Int32
        @chunk_ranges.size
      end

      def row_count : Int64
        @num_rows
      end

      def row_group_count : Int32
        @chunk_ranges.size
      end

      # Returns the `SegmentSpec` for `seg_id`, raising `Error` if out of range.
      def segment_spec(seg_id : UInt32) : SegmentSpec
        @footer.segment_specs[seg_id.to_i]? || raise Error.new("Invalid Vortex SegmentId #{seg_id}")
      end

      # Resolves `node.encoding_idx` to its layout wire ID string (e.g. `"vortex.flat"`).
      def layout_id(node : LayoutNode) : String
        @layout_registry.resolve(node.encoding_idx)
      end

      # Unwraps top-level transparent wrapper layouts (`vortex.zoned`, `vortex.stats`,
      # and any registered custom transparent wrapper layouts).
      def unwrap_transparent(node : LayoutNode) : LayoutNode
        cur = node
        loop do
          id = layout_id(cur)
          if (id == LAYOUT_ZONED || id == LAYOUT_STATS || transparent_wrapper?(cur)) && !cur.children.empty?
            cur = cur.children[0]
          else
            return cur
          end
        end
      end

      # Returns the `LayoutNode` for column `col_idx` when the root layout is `vortex.struct`.
      def root_struct_field_layout?(col_idx : Int32) : LayoutNode?
        root = unwrap_transparent(@layout)
        return nil unless layout_id(root) == LAYOUT_STRUCT
        offset = @dtype.nullable? ? 1 : 0
        root.children[col_idx + offset]?
      end

      # Binary-searches the chunk range index containing logical `row_idx`.
      def find_chunk_for_row(row_idx : Int64) : Int32
        raise IndexOutOfBoundsError.new("Row index #{row_idx} out of bounds for #{@num_rows} rows") if row_idx < 0 || row_idx >= @num_rows
        lo = 0
        hi = @chunk_ranges.size - 1
        while lo <= hi
          mid = (lo + hi) >> 1
          s, e = @chunk_ranges[mid]
          if row_idx < s
            hi = mid - 1
          elsif row_idx >= e
            lo = mid + 1
          else
            return mid
          end
        end
        lo
      end

      # Rejects layouts whose children disagree with their parent about the number of rows,
      # which would otherwise read as columns of the wrong length.
      private def validate_row_counts(node : LayoutNode) : Nil
        raise Error.new("Vortex row count #{node.row_count} out of range") if node.row_count > Int64::MAX.to_u64
        expected = node.row_count
        id = layout_id(node)
        case id
        when LAYOUT_CHUNKED
          total = node.children.sum(0_u128, &.row_count)
          raise Error.new("Vortex chunks hold #{total} rows, expected #{expected}") if total != expected
        when LAYOUT_STRUCT
          same_rows = node.children.all? { |c| c.row_count == expected }
          raise Error.new("Vortex struct fields do not all hold #{expected} rows") unless same_rows
        when LAYOUT_DICT
          codes = node.children[1]?
          raise Error.new("Vortex dictionary codes do not hold #{expected} rows") if codes && codes.row_count != expected
        when LAYOUT_ZONED, LAYOUT_STATS
          data = node.children[0]?
          raise Error.new("Vortex layout #{id} data child does not hold #{expected} rows") if data && data.row_count != expected
        when LAYOUT_LIST
          # Children past the elements, offsets and validity are extensions that readers skip.
          offsets = node.children[1]? || raise Error.new("Vortex list layout has no offsets")
          raise Error.new("Vortex list offsets hold #{offsets.row_count} rows for #{expected} lists") if offsets.row_count != expected + 1
          validity = node.children[2]?
          raise Error.new("Vortex list validity does not hold #{expected} rows") if validity && validity.row_count != expected
        when LAYOUT_VARIANT
          raise Error.new("Vortex variant layout has #{node.children.size} children") if node.children.size < 2
          unless node.children[0, 2].all? { |c| c.row_count == expected }
            raise Error.new("Vortex variant columns do not hold #{expected} rows")
          end
        else
          data = node.children[0]? if @custom_wrapper_indices.includes?(node.encoding_idx)
          raise Error.new("Vortex layout #{id} data child does not hold #{expected} rows") if data && data.row_count != expected
        end
        node.children.each { |c| validate_row_counts(c) }
      end

      private def compute_chunk_ranges : Array({Int64, Int64})
        return [] of {Int64, Int64} if @num_rows <= 0

        root = unwrap_transparent(@layout)
        root_id = layout_id(root)

        if root_id == LAYOUT_CHUNKED && !root.children.empty?
          ranges = Array({Int64, Int64}).new(root.children.size)
          acc = 0_i64
          root.children.each do |c|
            rc = c.row_count.to_i64
            if rc > 0
              ranges << {acc, acc + rc}
              acc += rc
            end
          end
          return ranges unless ranges.empty?
        elsif root_id == LAYOUT_STRUCT && !root.children.empty?
          # Inspect field layouts: prefer explicit `vortex.chunked` child boundaries first,
          # then fall back to `vortex.zoned` / `vortex.stats` fixed `zone_len` ranges.
          offset = @dtype.nullable? ? 1 : 0
          (offset...root.children.size).each do |ci|
            fl = unwrap_wrapper(root.children[ci])
            data_fl = unwrap_transparent(fl)
            if layout_id(data_fl) == LAYOUT_CHUNKED && data_fl.children.size > 1
              ranges = Array({Int64, Int64}).new(data_fl.children.size)
              acc = 0_i64
              data_fl.children.each do |c|
                rc = c.row_count.to_i64
                if rc > 0
                  ranges << {acc, acc + rc}
                  acc += rc
                end
              end
              return ranges unless ranges.empty?
            end
          end

          (offset...root.children.size).each do |ci|
            fl = unwrap_wrapper(root.children[ci], stop_at_zones: true)
            fid = layout_id(fl)
            if fid == LAYOUT_STATS && fl.metadata.size >= 4
              zlen = IO::ByteFormat::LittleEndian.decode(UInt32, fl.metadata[0, 4]).to_i64
              if zlen > 0 && zlen < @num_rows
                return fixed_ranges(@num_rows, zlen)
              end
            elsif fid == LAYOUT_ZONED && fl.metadata.size >= 2 && fl.metadata[0] == 1_u8
              col_dt = @dtype.field_dtypes[ci - offset]? || DType.null
              if zm = ZoneLayoutMeta.parse_zoned(fl.metadata, col_dt)
                zlen = zm.zone_len.to_i64
                if zlen > 0 && zlen < @num_rows
                  return fixed_ranges(@num_rows, zlen)
                end
              end
            elsif fid == LAYOUT_ZONED_V2
              col_dt = @dtype.field_dtypes[ci - offset]? || DType.null
              if found = ZoneLayoutMeta.parse_zoned_v2(fl.metadata, col_dt)
                zlen = found[0].zone_len.to_i64
                return fixed_ranges(@num_rows, zlen) if zlen < @num_rows
              end
            end
          end
        end

        [{0_i64, @num_rows}]
      end

      # Unwraps transparent wrappers around the layout of a column; its zone maps, if any, are
      # kept when `stop_at_zones` is set.
      def unwrap_wrapper(node : LayoutNode, stop_at_zones : Bool = false) : LayoutNode
        cur = node
        while transparent_wrapper?(cur) && !cur.children.empty?
          break if stop_at_zones && layout_id(cur) == LAYOUT_ZONED_V2
          cur = cur.children[0]
        end
        cur
      end

      private def fixed_ranges(total : Int64, step : Int64) : Array({Int64, Int64})
        # A corrupt zone length must not turn into billions of ranges.
        return [{0_i64, total}] if (total - 1) // step >= MAX_FIXED_RANGES
        ranges = [] of {Int64, Int64}
        pos = 0_i64
        while pos < total
          e = Math.min(pos + step, total)
          ranges << {pos, e}
          pos = e
        end
        ranges
      end
    end

    # Pure-Crystal Vortex 0.76.0 wire-compatible `.vortex` container writer.
    # Emits `VTXF` magic, 64B-aligned `vortex.flat` segments, `vortex.struct` root with
    # per-column `vortex.zoned` (optional) -> `vortex.chunked` -> `vortex.flat`, exact
    # `DType`, `Layout`, `Footer`, `Postscript` FlatBuffers, and 8-byte EOF trailer.
    #
    # ```
    # opts = Arrow::Vortex::WriterOptions.new(
    #   chunk_rows: 65_536,
    #   strategy: Arrow::Vortex::CompressionStrategy::Auto,
    #   write_zone_maps: true,
    # )
    # io = IO::Memory.new
    # rows = Arrow::Vortex::Writer.write_batches(schema, [batch], io, options: opts, pool: pool)
    # ```
    class Writer
      @io : IO
      @schema : Arrow::Schema
      @dtype : DType
      @options : WriterOptions
      @array_registry : EncodingRegistry
      @layout_registry : EncodingRegistry
      @segments : Array(SegmentSpec)
      @col_flat_nodes : Array(Array(LayoutNode))
      @col_chunk_mins : Array(Array(VortexScalar))
      @col_chunk_maxs : Array(Array(VortexScalar))
      @col_chunk_null_counts : Array(Array(UInt64))
      @col_chunk_nan_counts : Array(Array(UInt64))
      # Whether a bound of the column was too long to be kept. The others then only enclose the
      # values too, and a missing maximum next to a minimum is unknown.
      @col_bounded : Array(Bool)
      @chunk_row_counts : Array(Int32)
      @total_rows : Int64 = 0_i64
      @bytes_written : UInt64 = 0_u64
      @closed : Bool = false
      @failed : Bool = false

      # Creates a streaming `.vortex` writer writing to `io` for `schema` with `options`,
      # immediately emitting the leading 4-byte `VTXF` magic header.
      #
      # ```
      # io = IO::Memory.new
      # writer = Arrow::Vortex::Writer.new(io, schema)
      # writer.write_batch(batch, pool)
      # total_rows = writer.finish(pool)
      # ```
      def initialize(@io : IO, @schema : Arrow::Schema, @options : WriterOptions = WriterOptions.new)
        @dtype = DType.from_schema(@schema)
        @array_registry = EncodingRegistry.new(onpair: @options.onpair?)
        @layout_registry = EncodingRegistry.new
        @segments = [] of SegmentSpec
        @col_flat_nodes = Array(Array(LayoutNode)).new(@schema.size) { [] of LayoutNode }
        @col_chunk_mins = Array(Array(VortexScalar)).new(@schema.size) { [] of VortexScalar }
        @col_chunk_maxs = Array(Array(VortexScalar)).new(@schema.size) { [] of VortexScalar }
        @col_chunk_null_counts = Array(Array(UInt64)).new(@schema.size) { [] of UInt64 }
        @col_chunk_nan_counts = Array(Array(UInt64)).new(@schema.size) { [] of UInt64 }
        @col_bounded = Array(Bool).new(@schema.size, false)
        @chunk_row_counts = [] of Int32

        # Leading 4-byte 'VTXF' magic
        write_raw(MAGIC)
      end

      # Streams batches from `stream` into a `.vortex` container written to `io`,
      # coalescing batches into `options.chunk_rows`-sized chunks, releasing each
      # consumed batch, and returning total rows written. A chunk also ends before
      # a column of it takes more than `options.chunk_bytes`.
      #
      # ```
      # stream = Arrow::ArrayBatchStream.from_retained(schema, [batch])
      # written = Arrow::Vortex::Writer.write_stream(stream, io, pool)
      # ```
      def self.write_stream(
        stream : Arrow::BatchStream,
        io : IO,
        pool : Arrow::MemoryPool = Arrow::MemoryPool.default,
        options : WriterOptions = WriterOptions.new,
      ) : Int64
        pending = [] of Arrow::RecordBatch
        pending_rows = 0_i64
        pending_bytes = Array(Int64).new(stream.schema.size, 0_i64)

        begin
          writer = new(io, stream.schema, options)
          stream.each_batch do |batch|
            if batch.row_count == 0
              batch.release
              next
            end
            sizes = column_bytes(batch)
            unless pending.empty? || fits?(pending_rows, pending_bytes, batch, sizes, options)
              begin
                flush_pending(writer, pending, pool)
              rescue ex
                batch.release
                raise ex
              end
              pending_rows = 0_i64
              pending_bytes.fill(0_i64)
            end
            pending << batch
            pending_rows += batch.row_count
            sizes.each_with_index { |size, i| pending_bytes[i] += size if i < pending_bytes.size }
            if pending_rows >= options.chunk_rows
              flush_pending(writer, pending, pool)
              pending_rows = 0_i64
              pending_bytes.fill(0_i64)
            end
          end

          unless pending.empty?
            flush_pending(writer, pending, pool)
          end
          writer.finish(pool)
        ensure
          pending.each(&.release)
          stream.close
        end
      end

      # Bytes that the rows of each column of `batch` take before they are encoded.
      private def self.column_bytes(batch : Arrow::RecordBatch) : Array(Int64)
        batch.columns.map do |column|
          next 0_i64 if column.empty?
          bytes = Codec.plain_bytes(column, 0, column.length)
          # Only the selected rows are written.
          batch.selection ? (bytes.to_f * batch.row_count / column.length).to_i64 : bytes
        end
      end

      # Returns whether `batch` may join the batches held back, which have `rows` rows and take
      # `bytes`, without the chunk having to be cut again.
      private def self.fits?(rows : Int64, bytes : Array(Int64), batch : Arrow::RecordBatch, sizes : Array(Int64), options : WriterOptions) : Bool
        rows + batch.row_count <= Int32::MAX && bytes.each_with_index.all? { |held, i| held + (sizes[i]? || 0_i64) <= options.chunk_bytes }
      end

      # Writes `batches` into a `.vortex` container on `io` without taking
      # ownership of the caller's batches, returning total rows written.
      def self.write_batches(
        schema : Arrow::Schema,
        batches : Array(Arrow::RecordBatch),
        io : IO,
        options : WriterOptions = WriterOptions.new,
        pool : Arrow::MemoryPool = Arrow::MemoryPool.default,
      ) : Int64
        writer = new(io, schema, options)
        batches.each do |b|
          next if b.row_count == 0
          writer.write_batch(b, pool)
        end
        writer.finish(pool)
      end

      # Encodes and writes `batch` to the `.vortex` stream without taking ownership of `batch`.
      # Large batches are automatically split into `options.chunk_rows`-sized chunks.
      #
      # If this raises after the columns of `batch` were accepted, some of its rows may already be
      # in the file. The file cannot be completed then: later calls of this method and of
      # `#finish` raise.
      def write_batch(batch : Arrow::RecordBatch, pool : Arrow::MemoryPool = Arrow::MemoryPool.default) : Nil
        check_failed
        raise Error.new("Vortex Writer already finished") if @closed
        check_columns(batch)
        begin
          write_chunks(batch, pool)
        rescue ex : OverflowError
          @failed = true
          raise Error.new("A column of a Vortex chunk takes more than 2 GiB; lower WriterOptions#chunk_bytes or #chunk_rows", cause: ex)
        rescue ex
          @failed = true
          raise ex
        end
      end

      private def check_failed : Nil
        raise Error.new("Vortex Writer failed before, the file is incomplete") if @failed
      end

      private def write_chunks(batch : Arrow::RecordBatch, pool : Arrow::MemoryPool) : Nil
        dense = batch.selection ? Arrow::Kernels.concat_batches([batch], batch.schema, pool) : batch.retain
        begin
          rc = dense.row_count
          return if rc == 0

          chunks = chunk_ranges(dense)
          {% if flag?(:execution_context) %}
            if @options.execution_context && @schema.size >= 1 && chunks.size > 1
              flat_enc = @layout_registry.intern(LAYOUT_FLAT)
              # Encode up to 4 chunks concurrently to keep memory bounded while
              # overlapping serial FSST symbol-table training across chunks!
              chunks.each_slice(4) do |ranges|
                window = [] of Arrow::RecordBatch
                begin
                  ranges.each { |offset, rows| window << dense.slice(offset, rows) }
                  if window.size >= 2
                    write_multi_chunks_parallel(window, flat_enc, pool)
                  else
                    write_single_chunk(window[0], pool)
                  end
                ensure
                  window.each(&.release)
                end
              end
              return
            end
          {% end %}
          return write_single_chunk(dense, pool) if chunks.size == 1
          chunks.each do |offset, rows|
            chunk = dense.slice(offset, rows)
            begin
              write_single_chunk(chunk, pool)
            ensure
              chunk.release
            end
          end
        ensure
          dense.release
        end
      end

      # Raises unless the columns of `batch` are what the schema declares, as the file would
      # otherwise hold other values than the batch.
      private def check_columns(batch : Arrow::RecordBatch) : Nil
        if batch.column_count != @schema.size
          raise Arrow::SchemaError.new("Vortex schema has #{@schema.size} fields, got #{batch.column_count} columns")
        end
        @schema.fields.each_with_index do |field, i|
          type = batch[i].data_type
          next if DType.same_values?(type, field.data_type)
          raise Arrow::SchemaError.new("Column #{field.name.inspect} is #{type}, but the Vortex schema declares #{field.data_type}")
        end
      end

      # Offset and number of rows of each chunk of `batch`.
      private def chunk_ranges(batch : Arrow::RecordBatch) : Array({Int32, Int32})
        ranges = [] of {Int32, Int32}
        rows = batch.row_count
        step = @options.chunk_rows > 0 ? @options.chunk_rows : rows
        0.step(to: rows, by: step, exclusive: true) do |offset|
          split_chunk(batch, offset, Math.min(step, rows - offset), ranges)
        end
        ranges
      end

      private def split_chunk(batch : Arrow::RecordBatch, offset : Int32, rows : Int32, ranges : Array({Int32, Int32})) : Nil
        limit = @options.chunk_bytes
        if rows > 1 && batch.columns.any? { |column| Codec.plain_bytes(column, offset, offset + rows) > limit }
          split_chunk(batch, offset, rows // 2, ranges)
          split_chunk(batch, offset + rows // 2, rows - rows // 2, ranges)
        else
          ranges << {offset, rows}
        end
      end

      private struct EncodedColumnResult
        getter node : ArrayNode
        getter buffers : Array(BufferEntry)
        getter local_reg : EncodingRegistry
        getter null_count : UInt64
        getter min_scalar : VortexScalar?
        getter max_scalar : VortexScalar?

        def initialize(@node, @buffers, @local_reg, @null_count, @min_scalar, @max_scalar)
        end
      end

      private def write_single_chunk(dense : Arrow::RecordBatch, pool : Arrow::MemoryPool) : Nil
        rc = dense.row_count
        return if rc == 0

        flat_enc = @layout_registry.intern(LAYOUT_FLAT)
        ncols = @schema.size

        {% if flag?(:execution_context) %}
          if rc >= 4_096 && ncols >= 2
            write_single_chunk_parallel(dense, rc, flat_enc, pool)
            @chunk_row_counts << rc
            @total_rows += rc
            return
          end
        {% end %}

        ncols.times do |ci|
          col = dense[ci]
          col_dt = @dtype.field_dtypes[ci]
          local_bufs = [] of BufferEntry
          begin
            node = Codec.encode_node(col, col_dt, @array_registry, local_bufs, @options.strategy, depth: 0, pool: pool, execution_context: @options.execution_context, allow_owned_buffers: true)
            seg_id = append_segment_node(node, local_bufs, @options.alignment_exponent)
          ensure
            local_bufs.each(&.release)
          end
          @col_flat_nodes[ci] << LayoutNode.new(flat_enc, rc.to_u64, segments: [seg_id])

          if @options.write_zone_maps?
            @col_chunk_null_counts[ci] << count_nulls(col)
            if bounds?(col_dt)
              mn, mx, nans = compute_min_max_scalars(col, col_dt)
              @col_chunk_nan_counts[ci] << nans
              add_bounds(ci, mn, mx)
            end
          end
        end

        @chunk_row_counts << rc
        @total_rows += rc
      end

      {% if flag?(:execution_context) %}
        private def write_single_chunk_parallel(
          dense : Arrow::RecordBatch,
          rc : Int32,
          flat_enc : UInt16,
          pool : Arrow::MemoryPool,
        ) : Nil
          ncols = @schema.size
          results = Array(EncodedColumnResult?).new(ncols, nil)
          min_scalars = Array(VortexScalar?).new(ncols, nil)
          max_scalars = Array(VortexScalar?).new(ncols, nil)
          null_counts = Array(UInt64).new(ncols, 0_u64)
          nan_counts = Array(UInt64).new(ncols, 0_u64)

          strategy = @options.strategy
          write_zm = @options.write_zone_maps?
          field_dtypes = @dtype.field_dtypes
          exec_ctx = @options.execution_context

          # Schedule column encoding AND zone-map min/max computation in LPT order
          # (variable-width/UTF-8 columns first so FSST starts at t=0 concurrently with
          # fast numeric columns and min/max scans!).
          col_order = lpt_column_order
          total_tasks = write_zm ? ncols * 2 : ncols
          next_task = Atomic(Int32).new(0)
          workers = Math.min(total_tasks, Math.min(8, Math.max(2, System.cpu_count.to_i32)))
          wg = WaitGroup.new(workers)
          first_err = Atomic(Exception?).new(nil)

          workers.times do
            work = -> do
              begin
                loop do
                  tid = next_task.add(1)
                  break if tid >= total_tasks
                  if tid < ncols
                    ci = col_order[tid]
                    col = dense[ci]
                    col_dt = field_dtypes[ci]
                    local_reg = EncodingRegistry.new(onpair: @options.onpair?)
                    local_bufs = [] of BufferEntry
                    begin
                      node = Codec.encode_node(col, col_dt, local_reg, local_bufs, strategy, depth: 0, pool: pool, execution_context: exec_ctx, allow_owned_buffers: true)
                      results[ci] = EncodedColumnResult.new(node, local_bufs, local_reg, 0_u64, nil, nil)
                    rescue ex
                      local_bufs.each(&.release)
                      raise ex
                    end
                  else
                    ci = col_order[tid - ncols]
                    col = dense[ci]
                    col_dt = field_dtypes[ci]
                    null_counts[ci] = count_nulls(col)
                    if bounds?(col_dt)
                      mn, mx, nans = compute_min_max_scalars(col, col_dt)
                      nan_counts[ci] = nans
                      min_scalars[ci] = mn
                      max_scalars[ci] = mx
                    end
                  end
                end
              rescue ex
                first_err.compare_and_set(nil, ex)
              ensure
                wg.done
              end
            end
            if ctx = exec_ctx
              ctx.spawn(&work)
            else
              spawn(&work)
            end
          end

          if pctx = exec_ctx.as?(Fiber::ExecutionContext::Parallel)
            pctx.scale_up(to: workers)
          end

          wg.wait
          if ex = first_err.get
            results.each { |r| r.try { |er| er.buffers.each(&.release) } }
            raise ex
          end

          begin
            ncols.times do |ci|
              res = results[ci].not_nil!
              remapped = res.node.remap_encodings(res.local_reg, @array_registry)
              seg_id = append_segment_node(remapped, res.buffers, @options.alignment_exponent)
              @col_flat_nodes[ci] << LayoutNode.new(flat_enc, rc.to_u64, segments: [seg_id])

              if write_zm
                @col_chunk_null_counts[ci] << null_counts[ci]
                if (mn = min_scalars[ci]) && (mx = max_scalars[ci])
                  @col_chunk_nan_counts[ci] << nan_counts[ci]
                  add_bounds(ci, mn, mx)
                end
              end
            end
          ensure
            results.each { |r| r.try { |er| er.buffers.each(&.release) } }
          end
        end

        private def lpt_column_order : Array(Int32)
          ncols = @schema.size
          heavy = [] of Int32
          light = [] of Int32
          ncols.times do |ci|
            k = @schema[ci].data_type.kind
            if k.utf8_view? || k.binary_view? || k.list? || k.struct? || k.map? || k.fixed_size_list? || k.fixed_size_binary? || k.list_view? || k.union?
              heavy << ci
            else
              light << ci
            end
          end
          # Reverse heavy so trailing high-cardinality payload columns launch first
          heavy.reverse!
          heavy.concat(light)
          heavy
        end

        # Encodes multiple chunks concurrently across all columns + zone-map stats
        # (overlapping per-chunk FSST training and compression), then streams all
        # segments to `@io` in deterministic chunk order.
        private def write_multi_chunks_parallel(
          chunks : Array(Arrow::RecordBatch),
          flat_enc : UInt16,
          pool : Arrow::MemoryPool,
        ) : Nil
          nchunks = chunks.size
          ncols = @schema.size
          total_slots = nchunks * ncols
          results = Array(EncodedColumnResult?).new(total_slots, nil)
          min_scalars = Array(VortexScalar?).new(total_slots, nil)
          max_scalars = Array(VortexScalar?).new(total_slots, nil)
          null_counts = Array(UInt64).new(total_slots, 0_u64)
          nan_counts = Array(UInt64).new(total_slots, 0_u64)

          strategy = @options.strategy
          write_zm = @options.write_zone_maps?
          field_dtypes = @dtype.field_dtypes
          exec_ctx = @options.execution_context

          # Build task list in LPT order: heavy (UTF-8/nested) column encodes across
          # ALL chunks first, then light column encodes, then min/max scans.
          col_order = lpt_column_order
          tasks = Array({Int32, Int32, Bool}).new(write_zm ? total_slots * 2 : total_slots)
          col_order.each do |ci|
            nchunks.times { |chi| tasks << {chi, ci, false} }
          end
          if write_zm
            col_order.each do |ci|
              nchunks.times { |chi| tasks << {chi, ci, true} }
            end
          end

          total_tasks = tasks.size
          next_task = Atomic(Int32).new(0)
          workers = Math.min(total_tasks, Math.min(10, Math.max(2, System.cpu_count.to_i32)))
          wg = WaitGroup.new(workers)
          first_err = Atomic(Exception?).new(nil)

          workers.times do
            work = -> do
              begin
                loop do
                  tid = next_task.add(1)
                  break if tid >= total_tasks
                  chi, ci, is_zm = tasks[tid]
                  slot = chi * ncols + ci
                  col = chunks[chi][ci]
                  col_dt = field_dtypes[ci]
                  if !is_zm
                    local_reg = EncodingRegistry.new(onpair: @options.onpair?)
                    local_bufs = [] of BufferEntry
                    begin
                      node = Codec.encode_node(col, col_dt, local_reg, local_bufs, strategy, depth: 0, pool: pool, execution_context: exec_ctx, allow_owned_buffers: true)
                      results[slot] = EncodedColumnResult.new(node, local_bufs, local_reg, 0_u64, nil, nil)
                    rescue ex
                      local_bufs.each(&.release)
                      raise ex
                    end
                  else
                    null_counts[slot] = count_nulls(col)
                    if bounds?(col_dt)
                      mn, mx, nans = compute_min_max_scalars(col, col_dt)
                      nan_counts[slot] = nans
                      min_scalars[slot] = mn
                      max_scalars[slot] = mx
                    end
                  end
                end
              rescue ex
                first_err.compare_and_set(nil, ex)
              ensure
                wg.done
              end
            end
            if ctx = exec_ctx
              ctx.spawn(&work)
            else
              spawn(&work)
            end
          end

          if pctx = exec_ctx.as?(Fiber::ExecutionContext::Parallel)
            pctx.scale_up(to: workers)
          end

          wg.wait
          if ex = first_err.get
            results.each { |r| r.try { |er| er.buffers.each(&.release) } }
            raise ex
          end

          begin
            nchunks.times do |chi|
              rc = chunks[chi].row_count
              ncols.times do |ci|
                slot = chi * ncols + ci
                res = results[slot].not_nil!
                remapped = res.node.remap_encodings(res.local_reg, @array_registry)
                seg_id = append_segment_node(remapped, res.buffers, @options.alignment_exponent)
                @col_flat_nodes[ci] << LayoutNode.new(flat_enc, rc.to_u64, segments: [seg_id])

                if write_zm
                  @col_chunk_null_counts[ci] << null_counts[slot]
                  if (mn = min_scalars[slot]) && (mx = max_scalars[slot])
                    @col_chunk_nan_counts[ci] << nan_counts[slot]
                    add_bounds(ci, mn, mx)
                  end
                end
              end
              @chunk_row_counts << rc
              @total_rows += rc
            end
          ensure
            results.each { |r| r.try { |er| er.buffers.each(&.release) } }
          end
        end
      {% end %}

      # Bounds of wide fixed-size values, such as vectors, would only take space.
      private def bounds?(dtype : DType) : Bool
        storage = dtype.storage_dtype
        return false if storage.tag.fixed_size_binary? && storage.fixed_list_size > 1024
        ZoneLayoutMeta.supports_min_max?(dtype)
      end

      # Keeps the bounds of a chunk of column `ci`, shortened if they are long: they would be
      # repeated for each zone otherwise, and may take gigabytes.
      private def add_bounds(ci : Int32, min : VortexScalar, max : VortexScalar) : Nil
        if @dtype.field_dtypes[ci].storage_dtype.tag.in?(DTypeTag::Utf8, DTypeTag::Binary)
          short_min = Bounds.lower(min)
          short_max = Bounds.upper(max)
        end
        @col_bounded[ci] = true if short_min || short_max
        @col_chunk_mins[ci] << (short_min || min)
        @col_chunk_maxs[ci] << (short_max || max)
      end

      # Finalizes the `.vortex` 0.76.0 container (DType, Layout, Footer, Postscript, EOF trailer)
      # and returns total rows written. Raises if this or an earlier call of `#write_batch` failed,
      # as the file would lack rows.
      def finish(pool : Arrow::MemoryPool = Arrow::MemoryPool.default) : Int64
        check_failed
        return @total_rows if @closed
        @closed = true
        begin
          write_footer(pool)
        rescue ex
          @failed = true
          raise ex
        end
        @total_rows
      end

      private def write_footer(pool : Arrow::MemoryPool) : Nil
        flat_enc = @layout_registry.intern(LAYOUT_FLAT)
        struct_enc = @layout_registry.intern(LAYOUT_STRUCT)

        emit_zone_maps = @options.write_zone_maps? && !@chunk_row_counts.empty? && @total_rows > 0
        zone_len = 0_u32
        uniform_zones = false
        if emit_zone_maps
          first_len = @chunk_row_counts[0]
          if first_len > 0
            uniform_zones = true
            (0...(@chunk_row_counts.size - 1)).each do |i|
              if @chunk_row_counts[i] != first_len
                uniform_zones = false
                break
              end
            end
            uniform_zones = false if @chunk_row_counts.last > first_len
            if uniform_zones
              zone_len = first_len.to_u32
            else
              # Compute valid positive `zone_len` for spec-compliant `vortex.zoned`:
              # Prefer GCD of chunk row counts when it yields <= 4096 zones (aligns with chunk boundaries),
              # otherwise cap to <= 4096 fixed-stride zones with conservative merged stats.
              g = @chunk_row_counts.reduce(0) { |acc, rc| acc.gcd(rc) }
              g = 1 if g <= 0
              est_zones = (@total_rows + g.to_i64 - 1_i64) // g.to_i64
              zone_len = if est_zones <= 4096_i64
                           g.to_u32
                         else
                           Math.max(1_i64, (@total_rows + 4095_i64) // 4096_i64).to_u32
                         end
            end
          end
        end

        col_layouts = Array(LayoutNode).new(@schema.size)
        @schema.size.times do |ci|
          col_dt = @dtype.field_dtypes[ci]
          flats = @col_flat_nodes[ci]

          data_node = if flats.empty?
                        empty_arr = Codec.build_empty_array(col_dt, pool)
                        begin
                          seg_bytes = Codec.encode_segment(empty_arr, col_dt, @array_registry, CompressionStrategy::Canonical, pool: pool)
                          seg_id = append_segment(seg_bytes, segment_alignment(col_dt))
                          LayoutNode.new(flat_enc, 0_u64, segments: [seg_id])
                        ensure
                          empty_arr.release
                        end
                      elsif flats.size == 1
                        flats[0]
                      else
                        chunked_enc = @layout_registry.intern(LAYOUT_CHUNKED)
                        LayoutNode.new(chunked_enc, @total_rows.to_u64, children: flats)
                      end

          if emit_zone_maps && zone_len > 0_u32 && !@col_chunk_null_counts[ci].empty?
            has_mm = bounds?(col_dt) && !@col_chunk_mins[ci].empty?
            bounded = has_mm && @col_bounded[ci]
            stats_dt = ZoneLayoutMeta.zoned_stats_dtype(col_dt, include_min_max: has_mm, bounded: bounded)
            agg_ids = stats_dt.field_names
            z_nans = nil
            if has_mm && ZoneLayoutMeta.counts_nans?(col_dt)
              z_nans = if uniform_zones
                         @col_chunk_nan_counts[ci].map { |v| v.as(UInt64?) }
                       else
                         project_chunk_counts_to_zones(@chunk_row_counts, @col_chunk_nan_counts[ci], zone_len.to_i64)
                       end
            end

            decimal = col_dt.storage_dtype.tag.decimal?
            z_mins, z_maxs, z_ncs = if uniform_zones
                                      {
                                        @col_chunk_mins[ci],
                                        @col_chunk_maxs[ci],
                                        @col_chunk_null_counts[ci].map { |v| v.as(UInt64?) },
                                      }
                                    else
                                      project_chunk_stats_to_zones(
                                        @chunk_row_counts,
                                        @col_chunk_mins[ci],
                                        @col_chunk_maxs[ci],
                                        @col_chunk_null_counts[ci],
                                        zone_len.to_i64,
                                        has_mm,
                                        decimal,
                                      )
                                    end

            # Arrow counts rows whose selected child is null, Vortex only those that select none.
            z_ncs = Array(UInt64?).new(z_ncs.size, nil) if col_dt.tag.union?

            stats_arr = build_zoned_stats_struct(
              z_mins,
              z_maxs,
              z_ncs,
              z_nans,
              col_dt,
              stats_dt,
              has_mm,
              bounded,
              pool,
            )
            begin
              stats_seg_bytes = Codec.encode_segment(stats_arr, stats_dt, @array_registry, CompressionStrategy::Canonical, pool: pool)
              stats_seg_id = append_segment(stats_seg_bytes, segment_alignment(col_dt))
              stats_node = LayoutNode.new(flat_enc, stats_arr.length.to_u64, segments: [stats_seg_id])
              zoned_enc = @layout_registry.intern(LAYOUT_ZONED)
              meta = ZoneLayoutMeta.encode_zoned(zone_len, agg_ids)
              col_layouts << LayoutNode.new(zoned_enc, @total_rows.to_u64, children: [data_node, stats_node], metadata: meta)
            ensure
              stats_arr.release
            end
          else
            col_layouts << data_node
          end
        end

        root_layout = LayoutNode.new(struct_enc, @total_rows.to_u64, children: col_layouts)

        # Write metadata segments: DType, Layout, Footer
        dtype_fb = @dtype.to_flatbuffer
        dtype_seg = write_meta_segment(dtype_fb)

        layout_fb = root_layout.to_flatbuffer
        layout_seg = write_meta_segment(layout_fb)

        footer = Footer.new(@array_registry.ids, @layout_registry.ids, @segments)
        footer_fb = footer.to_flatbuffer
        footer_seg = write_meta_segment(footer_fb)

        # Write Postscript FlatBuffer + 8-byte EOF trailer:
        # [postscript bytes][u16 version][u16 postscript_length]['VTXF']
        ps = Postscript.new(dtype_seg, layout_seg, footer_seg, nil)
        ps_fb = ps.to_flatbuffer
        if ps_fb.size > (UInt16::MAX - EOF_SIZE)
          raise Error.new("Vortex Postscript exceeds 64KiB limit (#{ps_fb.size} bytes)")
        end
        write_raw(ps_fb)

        trailer = Bytes.new(EOF_SIZE)
        IO::ByteFormat::LittleEndian.encode(FORMAT_VERSION, trailer[0, 2])
        IO::ByteFormat::LittleEndian.encode(ps_fb.size.to_u16, trailer[2, 2])
        MAGIC.copy_to(trailer[4, 4])
        write_raw(trailer)
      end

      # Returns the smallest and largest non-NaN value and the number of NaN rows.
      private def compute_min_max_scalars(col : Arrow::ColumnArray, col_dt : DType) : {VortexScalar, VortexScalar, UInt64}
        case col
        when Arrow::RunEndEncodedArray
          return with_expanded(col) { |plain| compute_min_max_scalars(plain, col_dt) }
        when Arrow::DictionaryArray
          # Bounds of these types are taken here rather than by the collector.
          values = col.values.data_type
          if values.decimal? || values.kind.float16? || values.kind.fixed_size_binary? || values.kind.run_end_encoded?
            return with_expanded(col) { |plain| compute_min_max_scalars(plain, col_dt) }
          end
        when Arrow::ConstantArray
          return compute_min_max_scalars(col.value, col_dt) unless col.data_type.float?
        when Arrow::Float16Array
          return float16_bounds(col)
        when Arrow::FixedSizeBinaryArray
          return fixed_binary_bounds(col)
        end
        if col.data_type.decimal?
          {% begin %}
            case col
            {% for type in %w[Int32Array Int64Array Decimal128Array Int256Array] %}
              when Arrow::{{type.id}} then return decimal_bounds(col)
            {% end %}
            end
          {% end %}
        end
        stats = Arrow::Stats::Collector.collect_column(col)
        {
          predicate_value_to_scalar(stats.min, col_dt),
          predicate_value_to_scalar(stats.max, col_dt),
          stats.nan_count.to_u64,
        }
      end

      # Yields the rows of `col`, which stores its values only once, as a plain array.
      private def with_expanded(col : Arrow::RunEndEncodedArray | Arrow::DictionaryArray, & : Arrow::ColumnArray -> T) : T forall T
        pool = Arrow::MemoryPool.default
        case col
        in Arrow::RunEndEncodedArray then sel = col.value_indices(pool)
        in Arrow::DictionaryArray
          # Null rows drop out: they have no bounds.
          rows = Array(UInt32).new(col.length)
          col.length.times { |i| rows << col.key_at(i).to_u32 if col.valid?(i) }
          sel = Arrow::SelectionVector.from_indices(rows, pool: pool)
        end
        begin
          plain = Arrow::Kernels.take(col.values, sel, pool)
        ensure
          sel.release
        end
        begin
          yield plain
        ensure
          plain.release
        end
      end

      private def float16_bounds(col : Arrow::Float16Array) : {VortexScalar, VortexScalar, UInt64}
        low = Float32::INFINITY
        high = -Float32::INFINITY
        nans = 0_u64
        found = false
        col.length.times do |i|
          next if col.null?(i)
          value = col.values_ptr[i].to_f32
          if value.nan?
            nans += 1
            next
          end
          found = true
          low = value if value < low
          high = value if value > high
        end
        found ? {VortexScalar.f32(low), VortexScalar.f32(high), nans} : {VortexScalar.null, VortexScalar.null, nans}
      ensure
        Arrow.keep_alive(col)
      end

      # Returns the row whose value, as the block gives it, is smallest and the one whose is largest.
      private def extreme_rows(col : Arrow::ColumnArray, & : Int32 -> T) : {Int32, Int32}? forall T
        first = (0...col.length).find { |i| col.valid?(i) } || return nil
        low_row = high_row = first
        low = high = yield first
        ((first + 1)...col.length).each do |i|
          next if col.null?(i)
          value = yield i
          low, low_row = value, i if (value <=> low) < 0
          high, high_row = value, i if (value <=> high) > 0
        end
        {low_row, high_row}
      end

      private def decimal_bounds(col : Arrow::ColumnArray) : {VortexScalar, VortexScalar, UInt64}
        rows = extreme_rows(col) { |i| col.values_ptr[i] } || return {VortexScalar.null, VortexScalar.null, 0_u64}
        low, high = rows.map { |i| VortexScalar.from_bytes(Codec.decimal_bytes(col.values_ptr[i])) }
        {low, high, 0_u64}
      ensure
        Arrow.keep_alive(col)
      end

      private def fixed_binary_bounds(col : Arrow::FixedSizeBinaryArray) : {VortexScalar, VortexScalar, UInt64}
        rows = extreme_rows(col) { |i| col.raw_bytes(i) } || return {VortexScalar.null, VortexScalar.null, 0_u64}
        low, high = rows.map { |i| VortexScalar.bytes(col.raw_bytes(i).dup) }
        {low, high, 0_u64}
      ensure
        Arrow.keep_alive(col)
      end

      private def predicate_value_to_scalar(v : Arrow::PredicateValue, col_dt : DType) : VortexScalar
        case v
        when Nil     then VortexScalar.null
        when Bool    then VortexScalar.bool(v)
        when Int8    then VortexScalar.int(v.to_i64)
        when Int16   then VortexScalar.int(v.to_i64)
        when Int32   then VortexScalar.int(v.to_i64)
        when Int64   then VortexScalar.int(v)
        when UInt8   then VortexScalar.uint(v.to_u64)
        when UInt16  then VortexScalar.uint(v.to_u64)
        when UInt32  then VortexScalar.uint(v.to_u64)
        when UInt64  then VortexScalar.uint(v)
        when Float32 then VortexScalar.f32(v)
        when Float64 then VortexScalar.f64(v)
        when String  then col_dt.tag.binary? ? VortexScalar.bytes(v.to_slice.dup) : VortexScalar.utf8(v)
        when Bytes   then col_dt.tag.binary? ? VortexScalar.bytes(v) : VortexScalar.utf8(String.new(v))
        else              VortexScalar.null
        end
      end

      private def build_zoned_stats_struct(
        mins : Array(VortexScalar),
        maxs : Array(VortexScalar),
        null_counts : Array(UInt64?),
        nan_counts : Array(UInt64?)?,
        col_dt : DType,
        stats_dt : DType,
        has_mm : Bool,
        bounded : Bool,
        pool : Arrow::MemoryPool,
      ) : Arrow::StructArray
        n = null_counts.size
        children = [] of Arrow::ColumnArray
        begin
          if has_mm
            children << scalars_to_column(mins, col_dt, pool)
            max = scalars_to_column(maxs, col_dt, pool)
            children << (bounded ? bounded_max(mins, maxs, max, stats_dt.field_dtypes[1], pool) : max)
          end
          children << Arrow::UInt64Array.from_nullable(null_counts, pool: pool)
          children << Arrow::UInt64Array.from_nullable(nan_counts, pool: pool) if nan_counts
          Arrow::StructArray.new(
            stats_dt.field_names.dup,
            children,
            n,
            nil,
            stats_dt.to_data_type,
          )
        rescue ex
          children.each(&.release)
          raise ex
        end
      end

      # The `vortex.bounded_max` state of zones: null if they have no values, and `unknown` where
      # there is no bound. Takes ownership of `bound`.
      private def bounded_max(
        mins : Array(VortexScalar),
        maxs : Array(VortexScalar),
        bound : Arrow::ColumnArray,
        dtype : DType,
        pool : Arrow::MemoryPool,
      ) : Arrow::StructArray
        children = [bound]
        validity = nil
        children << Arrow::BooleanArray.from_nullable(maxs.map_with_index { |max, i| (max.null? && !mins[i].null?).as(Bool?) }, pool: pool)
        validity = Arrow::ValidityBitmap.from_bools(mins.map { |min| !min.null? }, pool: pool)
        Arrow::StructArray.new(dtype.field_names.dup, children, mins.size, validity, dtype.to_data_type)
      rescue ex
        children.try(&.each(&.release))
        validity.try(&.release)
        raise ex
      end

      private def project_chunk_stats_to_zones(
        chunk_rows : Array(Int32),
        chunk_mins : Array(VortexScalar),
        chunk_maxs : Array(VortexScalar),
        chunk_ncs : Array(UInt64),
        zone_len : Int64,
        has_mm : Bool,
        decimal : Bool,
      ) : {Array(VortexScalar), Array(VortexScalar), Array(UInt64?)}
        num_zones = ((@total_rows + zone_len - 1_i64) // zone_len).to_i32
        z_mins = Array(VortexScalar).new(has_mm ? num_zones : 0)
        z_maxs = Array(VortexScalar).new(has_mm ? num_zones : 0)
        z_ncs = Array(UInt64?).new(num_zones)

        # Precompute chunk [start, end) row ranges
        c_starts = Array(Int64).new(chunk_rows.size)
        c_ends = Array(Int64).new(chunk_rows.size)
        acc = 0_i64
        chunk_rows.each do |rc|
          c_starts << acc
          acc += rc.to_i64
          c_ends << acc
        end

        ci_hint = 0
        num_zones.times do |zi|
          zs = zi.to_i64 * zone_len
          ze = Math.min(zs + zone_len, @total_rows)
          z_rows = ze - zs

          while ci_hint < chunk_rows.size && c_ends[ci_hint] <= zs
            ci_hint += 1
          end

          mn = VortexScalar.null
          mx = VortexScalar.null
          unbounded = false
          all_zero_nulls = true
          all_full_nulls = true
          exact_nc : UInt64? = 0_u64

          ci = ci_hint
          while ci < chunk_rows.size && c_starts[ci] < ze
            cs = c_starts[ci]
            ce = c_ends[ci]
            nc = chunk_ncs[ci]
            crc = chunk_rows[ci].to_u64

            if has_mm
              cmn = chunk_mins[ci]
              cmx = chunk_maxs[ci]
              unbounded = true if cmx.null? && !cmn.null?
              unless cmn.null?
                mn = mn.null? ? cmn : (compare_scalars(cmn, mn, decimal) < 0 ? cmn : mn)
              end
              unless cmx.null?
                mx = mx.null? ? cmx : (compare_scalars(cmx, mx, decimal) > 0 ? cmx : mx)
              end
            end

            all_zero_nulls = false if nc != 0_u64
            all_full_nulls = false if nc != crc

            if cs >= zs && ce <= ze
              # Chunk completely inside zone: add exact null_count
              exact_nc = exact_nc ? (exact_nc + nc) : nil
            else
              # Chunk straddles zone boundary: only exact if 0 nulls or all-null
              ov = Math.min(ce, ze) - Math.max(cs, zs)
              if nc == 0_u64
                # 0 nulls in overlapping slice
              elsif nc == crc
                exact_nc = exact_nc ? (exact_nc + ov.to_u64) : nil
              else
                exact_nc = nil
              end
            end

            ci += 1
          end

          if has_mm
            z_mins << mn
            z_maxs << (unbounded ? VortexScalar.null : mx)
          end

          if all_zero_nulls
            z_ncs << 0_u64
          elsif all_full_nulls
            z_ncs << z_rows.to_u64
          else
            z_ncs << exact_nc
          end
        end

        {z_mins, z_maxs, z_ncs}
      end

      # Per-zone sums of per-chunk row counts; `nil` where a counted chunk straddles zones.
      private def project_chunk_counts_to_zones(chunk_rows : Array(Int32), counts : Array(UInt64), zone_len : Int64) : Array(UInt64?)
        zones = Array(UInt64?).new(((@total_rows + zone_len - 1_i64) // zone_len).to_i32, 0_u64)
        start = 0_i64
        chunk_rows.each_with_index do |rows, ci|
          if rows > 0 && counts[ci] != 0_u64
            first = (start // zone_len).to_i32
            last = ((start + rows - 1) // zone_len).to_i32
            (first..last).each do |zi|
              zones[zi] = first == last ? zones[zi].try(&.+(counts[ci])) : nil
            end
          end
          start += rows
        end
        zones
      end

      private def compare_scalars(a : VortexScalar, b : VortexScalar, decimal : Bool) : Int32
        return Codec.decimal_from(a.bytes_val) <=> Codec.decimal_from(b.bytes_val) if decimal
        case a.kind
        when .int64?   then a.i64_val <=> b.i64_val
        when .u_int64? then a.u64_val <=> b.u64_val
        when .float32? then (a.f32_val <=> b.f32_val) || 0
        when .float64? then (a.f64_val <=> b.f64_val) || 0
        when .bool?    then (a.bool_val ? 1 : 0) <=> (b.bool_val ? 1 : 0)
        when .string?
          a_slice = a.str_val.to_slice
          b_slice = b.str_val.to_slice
          Arrow::BytesUtil.compare_raw_bytes(a_slice.to_unsafe, a_slice.size, b_slice.to_unsafe, b_slice.size)
        when .bytes?
          Arrow::BytesUtil.compare_raw_bytes(a.bytes_val.to_unsafe, a.bytes_val.size, b.bytes_val.to_unsafe, b.bytes_val.size)
        else 0
        end
      end

      private def scalars_to_column(
        scalars : Array(VortexScalar),
        col_dt : DType,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        dt = col_dt.to_data_type
        n = scalars.size
        case dt.kind
        when .int8?  then build_prim_from_scalars(scalars, Int8, dt, pool) { |s| s.as_i64.to_i8 }
        when .int16? then build_prim_from_scalars(scalars, Int16, dt, pool) { |s| s.as_i64.to_i16 }
        when .int32?, .date32?, .time32?
          build_prim_from_scalars(scalars, Int32, dt, pool) { |s| s.as_i64.to_i32 }
        when .int64?, .timestamp?, .duration?, .date64?, .time64?
          build_prim_from_scalars(scalars, Int64, dt, pool) { |s| s.as_i64 }
        when .uint8?      then build_prim_from_scalars(scalars, UInt8, dt, pool) { |s| s.as_u64.to_u8 }
        when .uint16?     then build_prim_from_scalars(scalars, UInt16, dt, pool) { |s| s.as_u64.to_u16 }
        when .uint32?     then build_prim_from_scalars(scalars, UInt32, dt, pool) { |s| s.as_u64.to_u32 }
        when .uint64?     then build_prim_from_scalars(scalars, UInt64, dt, pool) { |s| s.as_u64 }
        when .decimal256? then build_prim_from_scalars(scalars, Arrow::Int256, dt, pool) { |s| Codec.decimal_from(s.bytes_val) }
        when .decimal128?
          values = scalars.map { |s| s.null? ? nil : Codec.decimal_from(s.bytes_val).to_i128 }
          Arrow::Decimal128Array.from_nullable(values, dt.decimal_precision, dt.decimal_scale, pool: pool)
        when .fixed_size_binary?
          Arrow::FixedSizeBinaryArray.from_nullable(scalars.map { |s| s.null? ? nil : s.as_bytes }, dt.fixed_byte_width, pool: pool)
        when .float16? then build_prim_from_scalars(scalars, Arrow::Float16, dt, pool) { |s| Arrow::Float16.new(s.as_f32) }
        when .float32? then build_prim_from_scalars(scalars, Float32, dt, pool) { |s| s.as_f32 }
        when .float64? then build_prim_from_scalars(scalars, Float64, dt, pool) { |s| s.as_f64 }
        when .boolean?
          vals = Array(Bool?).new(n) { |i| scalars[i].null? ? nil : scalars[i].as_bool }
          Arrow::BooleanArray.from_nullable(vals, pool: pool)
        when .utf8_view?
          builder = Arrow::Utf8ViewArrayBuilder.new(n, pool: pool)
          begin
            scalars.each do |s|
              if s.null?
                builder.append_null
              else
                builder.append_bytes(s.as_bytes)
              end
            end
            builder.finish
          rescue ex
            builder.release
            raise ex
          end
        when .binary_view?
          builder = Arrow::BinaryViewArrayBuilder.new(n, pool: pool)
          begin
            scalars.each do |s|
              if s.null?
                builder.append_null
              else
                builder.append_bytes(s.as_bytes)
              end
            end
            builder.finish
          rescue ex
            builder.release
            raise ex
          end
        else
          raise UnsupportedError.new("Unsupported stats scalar column type: #{dt}")
        end
      end

      private def build_prim_from_scalars(
        scalars : Array(VortexScalar),
        type : T.class,
        dt : Arrow::DataType,
        pool : Arrow::MemoryPool,
        &block : VortexScalar -> T
      ) : Arrow::PrimitiveArray(T) forall T
        n = scalars.size
        Arrow::Handles.collect do |handles|
          buf = handles.add(Arrow::AlignedBuffer.allocate(n.to_i64 * sizeof(T), pool: pool, zero: true))
          ptr = buf.as_ptr(T)
          valid_bits = Array(Bool).new(n, true)
          scalars.each_with_index do |s, i|
            if s.null?
              valid_bits[i] = false
            else
              ptr[i] = yield s
            end
          end
          val = valid_bits.all? ? nil : handles.add(Arrow::ValidityBitmap.from_bools(valid_bits, pool: pool))
          Arrow::PrimitiveArray(T).new(buf, n, val, dt)
        end
      end

      # Null rows of `col`, including those of a dictionary whose key selects a null value.
      private def count_nulls(col : Arrow::ColumnArray) : UInt64
        return col.null_count.to_u64 unless col.is_a?(Arrow::DictionaryArray) && col.values.null_count > 0
        (0...col.length).count { |i| col.null?(i) || col.values.null?(col.key_at(i)) }.to_u64
      end

      # Alignment of a segment holding values of `dtype`, whose buffers have to be aligned in the
      # file as well.
      private def segment_alignment(dtype : DType) : UInt8
        Math.max(@options.alignment_exponent, Codec.buffer_alignment(dtype))
      end

      private def append_segment(data : Bytes, align_exp : UInt8) : UInt32
        align = 1_u64 << align_exp.to_i32
        pad = ((align - (@bytes_written % align)) % align).to_i32
        write_zero_pad(pad) if pad > 0
        off = @bytes_written
        write_raw(data)
        seg_id = @segments.size.to_u32
        @segments << SegmentSpec.new(off, data.size.to_u32, align_exp)
        seg_id
      end

      # Streams an encoded `ArrayNode` + `BufferEntry`s straight to `@io` without
      # allocating or copying an intermediate segment `Bytes` buffer.
      private def append_segment_node(root : ArrayNode, buffers : Array(BufferEntry), align_exp : UInt8) : UInt32
        # Buffers are only aligned in the file if their segment is aligned at least as much.
        buffers.each { |buffer| align_exp = Math.max(align_exp, buffer.alignment_exponent) }
        align = 1_u64 << align_exp.to_i32
        pad = ((align - (@bytes_written % align)) % align).to_i32
        write_zero_pad(pad) if pad > 0
        off = @bytes_written
        written = ArraySegmentCodec.pack_to_io(root, buffers, @io)
        @bytes_written += written.to_u64
        seg_id = @segments.size.to_u32
        @segments << SegmentSpec.new(off, written, align_exp)
        seg_id
      end

      private def write_meta_segment(data : Bytes) : SegmentSpec
        align_exp = 3_u8 # 8-byte aligned FlatBuffers segments
        align = 8_u64
        pad = ((align - (@bytes_written % align)) % align).to_i32
        write_zero_pad(pad) if pad > 0
        off = @bytes_written
        write_raw(data)
        SegmentSpec.new(off, data.size.to_u32, align_exp)
      end

      private def write_raw(bytes : Bytes) : Nil
        return if bytes.empty?
        @io.write(bytes)
        @bytes_written += bytes.size.to_u64
      end

      private ZERO_PAD = StaticArray(UInt8, 64).new(0_u8)

      private def write_zero_pad(count : Int32) : Nil
        rem = count
        z = ZERO_PAD
        zslice = z.to_slice
        while rem > 0
          n = rem > 64 ? 64 : rem
          write_raw(zslice[0, n])
          rem -= n
        end
      end

      private def self.flush_pending(
        writer : Writer,
        pending : Array(Arrow::RecordBatch),
        pool : Arrow::MemoryPool,
      ) : Nil
        if pending.size == 1
          b = pending.pop
          begin
            writer.write_batch(b, pool)
          ensure
            b.release
          end
          return
        end

        schema = pending[0].schema
        merged = Arrow::Kernels.concat_batches(pending, schema, pool)
        begin
          writer.write_batch(merged, pool)
        ensure
          merged.release
          pending.each(&.release)
          pending.clear
        end
      end
    end

    # Vortex 0.76.0 wire-compatible reader supporting single-tail metadata loading,
    # recursive layout evaluation (`vortex.struct`, `vortex.chunked`, `vortex.zoned`,
    # `vortex.stats`, `vortex.dict`, `vortex.flat`, and custom transparent wrappers),
    # column projection pushdown, zone-map pruning, and fast random-access slicing/point lookups.
    #
    # ```
    # meta = Arrow::Vortex::Reader.read_metadata(io)
    # slice = Arrow::Vortex::Reader.read_slice(io, meta, 0_i64, 100_i64, pool, projection: [0, 1])
    # begin
    #   slice.row_count
    # ensure
    #   slice.release
    # end
    # ```
    module Reader
      extend self

      # Maximum physical byte size permitted for a single `.vortex` segment (256 MiB) if the
      # size of the file is unknown. Otherwise that bounds it.
      MAX_SEGMENT_BYTES = 256 * 1024 * 1024
      # Maximum decompressed byte size permitted for a single `.vortex` segment (512 MiB).
      MAX_DECOMPRESSED_SEGMENT_BYTES = 512 * 1024 * 1024

      private def known_io_size(io : IO) : Int64?
        if io.is_a?(IO::Memory) || io.is_a?(File)
          Arrow::File::IOUtils.io_size(io)
        elsif io.is_a?(::ObjectStore::LocalObjectStore::MmapReadIO)
          io.size
        elsif io.is_a?(::ObjectStore::RangeReadIO) || io.is_a?(RangeBlocks)
          io.size
        else
          nil
        end
      end

      # Opens a read IO for `(store, path)` using `LocalObjectStore#with_mapped_slice`
      # when `store` is an mmap-enabled `LocalObjectStore` (zero `File.open`/`pread`
      # syscalls and zero segment buffer copies), falling back to `store.open_read`.
      #
      # An `HttpObjectStore` sends a `HEAD` request for the size of the object unless `size`
      # tells it.
      def with_store_io(store : ::ObjectStore, path : String, size : Int64? = nil, &)
        if store.is_a?(::ObjectStore::LocalObjectStore) && store.use_mmap?
          store.with_mapped_slice(path) do |mapped|
            io = IO::Memory.new(mapped, writable: false)
            yield io
          end
        elsif size && store.is_a?(::ObjectStore::HttpObjectStore)
          remote = ::ObjectStore::RangeReadIO.new(store, path, size: size)
          begin
            yield remote
          ensure
            remote.close
          end
        else
          store.open_read(path) { |io| yield io }
        end
      end

      private def validate_segment_bounds(io : IO, spec : SegmentSpec, cached_file_size : Int64? = nil) : Int32
        fsize = cached_file_size || known_io_size(io)
        limit = fsize ? Int32::MAX : MAX_SEGMENT_BYTES
        if spec.length > limit
          raise Error.new("Vortex segment length #{spec.length} exceeds limit #{limit}")
        end
        if fsize
          off = spec.offset.to_i64
          len = spec.length.to_i64
          if off < 0_i64 || off > fsize || len > fsize - off
            raise Error.new("Vortex segment [#{off}, #{off + len}) exceeds file size #{fsize}")
          end
        end
        spec.length.to_i32
      end

      # Per-scan shared IO & segment cache shared across partitions of a single
      # scan execution. Eliminates redundant `File.open`/`pread` syscalls
      # when multiple partitions/chunks slice the same underlying Vortex segment.
      # Ref-counted across active streams: releases all cached buffers and closes
      # the shared IO immediately when the final partition finishes (zero leaks,
      # zero cross-query caching).
      class ScanIOContext
        @store : ::ObjectStore
        @path : String
        @mutex = Sync::RWLock.new
        @active_streams : Int32 = 0
        @shared_io : IO? = nil
        @shared_io_checked : Bool = false
        @segments = Hash(UInt32, {Arrow::AlignedBuffer, Int32}).new
        @woken = Atomic(Bool).new(false)

        # Creates a scan-scoped IO and segment cache context for `(store, path)`.
        def initialize(@store : ::ObjectStore, @path : String)
        end

        # Wakes all `target` parked OS threads on `Fiber::ExecutionContext::Parallel`
        # once per scan (Crystal's `external_enqueue` wakes only 1 thread per burst).
        @[AlwaysInline]
        def ensure_woken(ctx : Fiber::ExecutionContext?, target : Int32) : Nil
          {% if flag?(:execution_context) %}
            if target > 1 && !@woken.swap(true)
              if pctx = ctx.as?(Fiber::ExecutionContext::Parallel)
                pctx.scale_up(to: target)
              end
            end
          {% end %}
        end

        # Increments the active partition stream reference count on this scan context.
        def acquire_stream : Nil
          @mutex.write do
            @active_streams += 1
          end
        end

        # Decrements the active stream reference count and releases all cached
        # segment buffers and shared IO when the final stream finishes.
        def release_stream : Nil
          to_release : Array(Arrow::AlignedBuffer)? = nil
          io_to_close : IO? = nil
          @mutex.write do
            @active_streams -= 1
            if @active_streams <= 0
              @active_streams = 0
              @woken.set(false)
              unless @segments.empty?
                arr = Array(Arrow::AlignedBuffer).new(@segments.size)
                @segments.each_value { |(b, _)| arr << b }
                @segments.clear
                to_release = arr
              end
              io_to_close = @shared_io
              @shared_io = nil
              @shared_io_checked = false
            end
          end
          to_release.try(&.each(&.release))
          io_to_close.try { |io| io.close rescue nil }
        end

        # Returns a shared thread-safe IO (e.g. `File` for `pread` or `MmapReadIO`)
        # or `nil` when the store's IO is not thread-safe (caller opens its own IO).
        def shared_io? : IO?
          checked, cached = @mutex.read { {@shared_io_checked, @shared_io} }
          return cached if checked

          @mutex.write do
            return @shared_io if @shared_io_checked
            @shared_io_checked = true
            # Its IO cannot be shared, but opening it takes a request.
            return nil if @store.is_a?(::ObjectStore::HttpObjectStore)
            io = @store.open_read_io(@path)
            if Reader.thread_safe_io?(io)
              @shared_io = io
              return io
            else
              io.close rescue nil
              return nil
            end
          end
        end

        # Returns a retained `{buffer, byte_length}` pair for cached segment `seg_id`,
        # or `nil` if not currently cached. Caller must call `.release` on the buffer.
        def get_retained(seg_id : UInt32) : {Arrow::AlignedBuffer, Int32}?
          @mutex.read do
            if entry = @segments[seg_id]?
              return {entry[0].retain, entry[1]}
            end
            nil
          end
        end

        # Returns `true` if segment `seg_id` is currently cached.
        def cached?(seg_id : UInt32) : Bool
          @mutex.read { @segments.has_key?(seg_id) }
        end

        # Stores `buf` (transferring ownership to the cache if not already present)
        # and returns a retained `{buf, len}` pair for the caller to release.
        def put_and_retain(seg_id : UInt32, buf : Arrow::AlignedBuffer, len : Int32) : {Arrow::AlignedBuffer, Int32}
          existing_hit : {Arrow::AlignedBuffer, Int32}? = nil
          @mutex.write do
            if @active_streams <= 0
              # Stream already closed concurrently: do not cache, caller owns `buf`
              return {buf, len}
            end
            if ex = @segments[seg_id]?
              existing_hit = {ex[0].retain, ex[1]}
            else
              @segments[seg_id] = {buf, len}
              return {buf.retain, len}
            end
          end
          buf.release
          existing_hit.not_nil!
        end
      end

      # Returns `true` if `io` supports lock-free concurrent positional reads
      # (`File` via `pread`, `MmapReadIO`, or `IO::Memory`).
      @[AlwaysInline]
      def thread_safe_io?(io : IO) : Bool
        {% if flag?(:unix) %}
          io.is_a?(File) || io.is_a?(::ObjectStore::LocalObjectStore::MmapReadIO) || io.is_a?(IO::Memory)
        {% else %}
          io.is_a?(::ObjectStore::LocalObjectStore::MmapReadIO) || io.is_a?(IO::Memory)
        {% end %}
      end

      {% if flag?(:unix) %}
        private def pread_fully(fd : Int32, dst : Pointer(UInt8), len : Int32, offset : Int64) : Nil
          read_total = 0
          while read_total < len
            n = LibC.pread(
              fd,
              (dst + read_total).as(Void*),
              LibC::SizeT.new(len - read_total),
              LibC::OffT.new(offset + read_total.to_i64),
            )
            if n > 0
              read_total += n.to_i32
            elsif n == 0
              raise IO::EOFError.new("Unexpected EOF reading Vortex segment at offset #{offset + read_total}")
            else
              errno = Errno.value
              next if errno == Errno::EINTR
              raise IO::Error.from_errno("pread failed reading Vortex segment")
            end
          end
        end
      {% end %}

      # Reads the Vortex EOF trailer, `Postscript`, `DType`, `LayoutNode`, and
      # `Footer` from `io` without reading column data segments.
      def read_metadata(io : IO) : FileMetadata
        remote = io.is_a?(::ObjectStore::RangeReadIO)
        io = with_tail(io)
        # Read 8-byte EOF trailer first (single tail read on RangeReadIO / S3):
        # [u16 version][u16 postscript_len]['VTXF']
        trailer, _tail_off, fsize = Arrow::File::IOUtils.read_tail(io, EOF_SIZE)
        raise Error.new("Vortex file too small (#{fsize} bytes)") if fsize < EOF_SIZE + 4
        raise Error.new("Invalid Vortex trailing magic (expected VTXF)") unless trailer[4, 4] == MAGIC

        # Verify leading magic only on cheap local/in-memory IOs (avoid extra S3 range GET at offset 0).
        unless remote
          lead_magic = Arrow::File::IOUtils.read_range(io, 0_i64, 4)
          raise Error.new("Invalid Vortex leading magic (expected VTXF)") unless lead_magic == MAGIC
        end

        version = IO::ByteFormat::LittleEndian.decode(UInt16, trailer[0, 2])
        raise UnsupportedError.new("Unsupported Vortex file version #{version}") if version != FORMAT_VERSION
        ps_len = IO::ByteFormat::LittleEndian.decode(UInt16, trailer[2, 2]).to_i32
        if (EOF_SIZE + ps_len).to_i64 > fsize
          raise Error.new("Vortex postscript length #{ps_len} exceeds file size #{fsize}")
        end

        ps_bytes = Arrow::File::IOUtils.read_range(io, fsize - (EOF_SIZE + ps_len).to_i64, ps_len)
        ps = Postscript.from_flatbuffer(ps_bytes)

        dtype_spec = ps.dtype || raise Error.new("Vortex file has no embedded DType segment")
        dtype = DType.from_flatbuffer(read_segment_spec(io, dtype_spec))
        layout = LayoutNode.from_flatbuffer(read_segment_spec(io, ps.layout))
        footer = Footer.from_flatbuffer(read_segment_spec(io, ps.footer))

        FileMetadata.new(version, ps, footer, dtype, layout, file_size: fsize)
      rescue ex
        raise Vortex.corrupt(ex)
      end

      # Opens a streaming seekable IO (such as `RangeReadIO` on S3/HTTP, or a zero-copy
      # `with_mapped_slice` view on mmap-enabled `LocalObjectStore`) and reads only the
      # file tail metadata without buffering the whole object.
      def read_metadata(store : ::ObjectStore, path : String) : FileMetadata
        with_store_io(store, path) { |io| read_metadata(io) }
      end

      # Reads a contiguous row range `[start_row, end_row)` for projected `col_indices`.
      def read_range(
        io : IO,
        metadata : FileMetadata,
        start_row : Int64,
        end_row : Int64,
        col_indices : Array(Int32),
        pool : Arrow::MemoryPool,
        dict_cache : Hash(UInt64, Arrow::ColumnArray)? = nil,
        preserve_dictionary : Bool = false,
        execution_context : Fiber::ExecutionContext? = nil,
        scan_ctx : ScanIOContext? = nil,
      ) : Arrow::RecordBatch
        out_schema = metadata.project_schema(col_indices)
        clamped_start = Math.max(start_row, 0_i64)
        clamped_end = Math.min(end_row, metadata.num_rows)
        if clamped_end <= clamped_start
          return Arrow::RecordBatch.empty(out_schema, pool)
        end

        io = prefetch(io, metadata, clamped_start, clamped_end, col_indices, dict_cache, scan_ctx)
        root = metadata.unwrap_transparent(metadata.layout)
        read_root_node_range(
          io,
          metadata,
          root,
          clamped_start,
          clamped_end,
          col_indices,
          out_schema,
          pool,
          dict_cache,
          preserve_dictionary: preserve_dictionary,
          execution_context: execution_context,
          scan_ctx: scan_ctx,
        )
      rescue ex
        raise Vortex.corrupt(ex)
      end

      # Decodes only the requested `col_indices` from chunk `chunk_idx`.
      def read_chunk(
        io : IO,
        metadata : FileMetadata,
        chunk_idx : Int32,
        col_indices : Array(Int32),
        pool : Arrow::MemoryPool,
        dict_cache : Hash(UInt64, Arrow::ColumnArray)? = nil,
        preserve_dictionary : Bool = false,
        execution_context : Fiber::ExecutionContext? = nil,
      ) : Arrow::RecordBatch
        s, e = metadata.chunk_ranges[chunk_idx]
        read_range(io, metadata, s, e, col_indices, pool, dict_cache, preserve_dictionary: preserve_dictionary, execution_context: execution_context)
      end

      # Fast random-access contiguous row slice `[start_row, start_row + row_count)`.
      def read_slice(
        io : IO,
        metadata : FileMetadata,
        start_row : Int64,
        row_count : Int64,
        pool : Arrow::MemoryPool,
        projection : Array(Int32)? = nil,
        preserve_dictionary : Bool = false,
      ) : Arrow::RecordBatch
        col_indices = projection || (0...metadata.dtype.field_names.size).to_a
        out_schema = metadata.project_schema(col_indices)
        if row_count <= 0 || start_row >= metadata.num_rows
          return Arrow::RecordBatch.empty(out_schema, pool)
        end
        end_row = start_row > 0 && row_count > metadata.num_rows - start_row ? metadata.num_rows : start_row + row_count
        read_range(io, metadata, start_row, end_row, col_indices, pool, preserve_dictionary: preserve_dictionary)
      end

      # Takes the rows in the order of the file, so that each chunk is read and decoded once, and
      # puts them in the requested one.
      private def take_unsorted_rows(
        io : IO,
        metadata : FileMetadata,
        row_indices : Array(Int64),
        pool : Arrow::MemoryPool,
        col_indices : Array(Int32),
        out_schema : Arrow::Schema,
        preserve_dictionary : Bool,
      ) : Arrow::RecordBatch
        order = Array(Int32).new(row_indices.size, &.itself).sort_by! { |i| row_indices.unsafe_fetch(i) }
        places = Array(UInt32).new(order.size, 0_u32)
        order.each_with_index { |i, at| places[i] = at.to_u32 }
        ordered = take_rows(io, metadata, order.map { |i| row_indices[i] }, pool, projection: col_indices, preserve_dictionary: preserve_dictionary)
        begin
          Arrow::Handles.collect do |handles|
            sel = Arrow::SelectionVector.from_indices(places, pool: pool)
            columns = begin
              ordered.columns.map { |column| handles.add(Arrow::Kernels.take(column, sel, pool)).as(Arrow::ColumnArray) }
            ensure
              sel.release
            end
            Arrow::RecordBatch.new(schema_for_columns(out_schema, columns), columns, places.size)
          end
        ensure
          ordered.release
        end
      end

      # Fast random-access point lookup by arbitrary logical row indices.
      # Pushes `row_indices` directly into each column's layout & encoding decoders
      # (O(1) FastLanes single-element unpack, sparse FSST, sparse Dict, Sequence)
      # without materializing unrequested rows.
      #
      # ```
      # taken = Arrow::Vortex::Reader.take_rows(io, meta, [0_i64, 5_i64, 9_i64], pool, projection: [0, 1])
      # begin
      #   taken.row_count # => 3
      # ensure
      #   taken.release
      # end
      # ```
      def take_rows(
        io : IO,
        metadata : FileMetadata,
        row_indices : Array(Int64),
        pool : Arrow::MemoryPool,
        projection : Array(Int32)? = nil,
        preserve_dictionary : Bool = false,
      ) : Arrow::RecordBatch
        col_indices = projection || (0...metadata.dtype.field_names.size).to_a
        out_schema = metadata.project_schema(col_indices)
        return Arrow::RecordBatch.empty(out_schema, pool) if row_indices.empty?
        unless row_indices.each_cons_pair.all? { |row, following| row <= following }
          return take_unsorted_rows(io, metadata, row_indices, pool, col_indices, out_schema, preserve_dictionary)
        end

        # Validate bounds once and fast-path root StructLayout with direct column-level sparse pushdown
        root = metadata.unwrap_transparent(metadata.layout)
        if metadata.layout_id(root) == LAYOUT_STRUCT && metadata.num_rows <= Int32::MAX.to_i64
          u32_indices = Array(UInt32).new(row_indices.size)
          row_indices.each do |r|
            if r < 0_i64 || r >= metadata.num_rows
              raise IndexOutOfBoundsError.new("Row index #{r} out of bounds for #{metadata.num_rows} rows")
            end
            u32_indices << r.to_u32
          end

          io = prefetch(io, metadata, 0_i64, metadata.num_rows, col_indices, rows: row_indices)
          reject_null_rows(io, metadata, root, 0_i64, metadata.num_rows, pool)
          sel = Arrow::SelectionVector.from_indices(u32_indices, pool: pool)
          cols = Array(Arrow::ColumnArray?).new(col_indices.size, nil)
          begin
            offset = metadata.dtype.nullable? ? 1 : 0
            {% if flag?(:execution_context) %}
              if col_indices.size >= 2 && thread_safe_io?(io)
                wg = WaitGroup.new
                first_err = Atomic(Exception?).new(nil)
                begin
                  col_indices.each_with_index do |ci, pos|
                    fnode = root.children[ci + offset]? || raise Error.new("Missing field child #{ci} in root StructLayout")
                    fdt = metadata.dtype.field_dtypes[ci]
                    wg.add
                    spawn do
                      local_dc = {} of UInt64 => Arrow::ColumnArray
                      begin
                        cols[pos] = read_layout_range_rows(
                          io,
                          metadata,
                          fnode,
                          fdt,
                          0_i64,
                          metadata.num_rows,
                          u32_indices,
                          sel,
                          pool,
                          local_dc,
                          preserve_dictionary: preserve_dictionary,
                        )
                      rescue ex
                        first_err.compare_and_set(nil, ex)
                      ensure
                        local_dc.each_value(&.release)
                        wg.done
                      end
                    end
                  end
                ensure
                  wg.wait
                end
                if ex = first_err.get
                  raise ex
                end
                final_cols = cols.map(&.not_nil!)
                return Arrow::RecordBatch.new(schema_for_columns(out_schema, final_cols), final_cols, u32_indices.size, nil)
              end
            {% end %}

            dict_cache = {} of UInt64 => Arrow::ColumnArray
            begin
              col_indices.each_with_index do |ci, pos|
                fnode = root.children[ci + offset]? || raise Error.new("Missing field child #{ci} in root StructLayout")
                fdt = metadata.dtype.field_dtypes[ci]
                cols[pos] = read_layout_range_rows(
                  io,
                  metadata,
                  fnode,
                  fdt,
                  0_i64,
                  metadata.num_rows,
                  u32_indices,
                  sel,
                  pool,
                  dict_cache,
                  preserve_dictionary: preserve_dictionary,
                )
              end
              final_cols = cols.map(&.not_nil!)
              return Arrow::RecordBatch.new(schema_for_columns(out_schema, final_cols), final_cols, u32_indices.size, nil)
            ensure
              dict_cache.each_value(&.release)
            end
          rescue ex
            cols.each(&.try(&.release))
            raise ex
          ensure
            sel.release
          end
        end

        parts = [] of Arrow::RecordBatch
        dict_cache = {} of UInt64 => Arrow::ColumnArray
        begin
          i = 0
          while i < row_indices.size
            ci = metadata.find_chunk_for_row(row_indices[i])
            c_start, c_end = metadata.chunk_ranges[ci]
            local_idxs = [] of UInt32
            while i < row_indices.size && row_indices[i] >= c_start && row_indices[i] < c_end
              local_idxs << (row_indices[i] - c_start).to_u32
              i += 1
            end

            sel = Arrow::SelectionVector.from_indices(local_idxs, pool: pool)
            begin
              chunk_batch = read_range(io, metadata, c_start, c_end, col_indices, pool, dict_cache, preserve_dictionary: preserve_dictionary)
              taken_cols = Array(Arrow::ColumnArray).new(col_indices.size)
              begin
                chunk_batch.column_count.times do |k|
                  taken_cols << Arrow::Kernels.take(chunk_batch[k], sel, pool)
                end
                parts << Arrow::RecordBatch.new(schema_for_columns(out_schema, taken_cols), taken_cols)
              rescue ex
                taken_cols.each(&.release)
                raise ex
              end
            ensure
              sel.release
              chunk_batch.try(&.release)
            end
          end

          return parts[0] if parts.size == 1
          concat_batches(out_schema, parts, pool)
        rescue ex
          parts.each(&.release)
          raise ex
        ensure
          dict_cache.each_value(&.release)
        end
      rescue ex
        raise Vortex.corrupt(ex)
      end

      # Returns immutable cached `CachedZoneMap`s for `col_indices`, loading from disk
      # only on the first query for each `(file, column)` pair.
      def load_cached_zone_maps(
        store : ::ObjectStore,
        path : String,
        metadata : FileMetadata,
        col_indices : Array(Int32),
        pool : Arrow::MemoryPool,
      ) : Hash(Int32, CachedZoneMap)
        found, missing = metadata.lookup_cached_zone_maps(col_indices)
        return found if missing.empty?

        fresh = {} of Int32 => CachedZoneMap
        raw_maps = with_store_io(store, path, metadata.file_size) do |io|
          load_zone_maps(io, metadata, missing, pool)
        end
        begin
          raw_maps.each do |ci, zm|
            cz = zm.to_cached
            fresh[ci] = cz
            found[ci] = cz
          end
        ensure
          raw_maps.each_value(&.release)
        end
        metadata.store_cached_zone_maps(missing, fresh)
        found
      end

      # Prunes chunk indices of `metadata` against `predicates` using `FileMetadata`'s
      # cached zone maps. Returns `{active_chunk_indices, pruned_count}`.
      #
      # ```
      # active, pruned = Arrow::Vortex::Reader.prune_chunks_cached(
      #   store, "sales.vortex", meta, meta.schema,
      #   [Arrow::Vortex::ZonePredicate.gt("price", 250.0)],
      #   pool,
      # )
      # ```
      def prune_chunks_cached(
        store : ::ObjectStore,
        path : String,
        metadata : FileMetadata,
        full_schema : Arrow::Schema,
        predicates : Array(ZonePredicate),
        pool : Arrow::MemoryPool,
        candidates : Array(Int32)? = nil,
      ) : {Array(Int32), Int32}
        cands = candidates || (0...metadata.num_chunks).to_a
        return {cands, 0} if predicates.empty? || cands.empty?

        if predicates.any?(&.kind.always_false?)
          return {[] of Int32, cands.size}
        end

        filter_cols = collect_zone_predicate_cols(predicates, full_schema)
        zone_maps = filter_cols.empty? ? ({} of Int32 => CachedZoneMap) : load_cached_zone_maps(store, path, metadata, filter_cols, pool)

        active = [] of Int32
        pruned = 0
        cands.each do |ci|
          rs, re = metadata.chunk_ranges[ci]
          if ZonePruner.can_prune_range?(rs, re, zone_maps, full_schema, predicates)
            pruned += 1
          else
            active << ci
          end
        end
        {active, pruned}
      end

      # Collects the unique column indices in `schema` referenced by `predicates`.
      def collect_zone_predicate_cols(predicates : Array(ZonePredicate), schema : Arrow::Schema) : Array(Int32)
        names = Set(String).new
        predicates.each { |p| p.collect_columns(names) }
        idxs = Array(Int32).new(names.size)
        names.each do |name|
          if ci = schema.index_of?(name)
            idxs << ci
          end
        end
        idxs
      end

      # Decodes per-column zone maps (`vortex.stats` or `vortex.zoned`) for the requested
      # `col_indices`. Caller MUST call `.release` on every returned `ColumnZoneMap`.
      def load_zone_maps(
        io : IO,
        metadata : FileMetadata,
        col_indices : Array(Int32),
        pool : Arrow::MemoryPool,
      ) : Hash(Int32, ColumnZoneMap)
        result = {} of Int32 => ColumnZoneMap
        io = prefetch_zone_maps(io, metadata, col_indices)
        begin
          col_indices.each do |ci|
            fl = metadata.root_struct_field_layout?(ci)
            next unless fl

            fl = metadata.unwrap_wrapper(fl, stop_at_zones: true)
            fid = metadata.layout_id(fl)
            next unless fl.children.size >= 2

            col_dt = metadata.dtype.field_dtypes[ci]
            next unless col_dt.arrow_type?
            stats_child = 1
            zmeta = case fid
                    when LAYOUT_STATS then ZoneLayoutMeta.parse_legacy_stats(fl.metadata, col_dt)
                    when LAYOUT_ZONED then ZoneLayoutMeta.parse_zoned(fl.metadata, col_dt)
                    when LAYOUT_ZONED_V2
                      ZoneLayoutMeta.parse_zoned_v2(fl.metadata, col_dt).try do |meta, child|
                        stats_child = child
                        meta
                      end
                    end
            next unless zmeta
            next if zmeta.zone_len == 0 && fid != LAYOUT_STATS
            stats_dt = zmeta.stats_dtype
            next unless stats_dt && !stats_dt.field_names.empty?

            stats_node = fl.children[stats_child]? || next
            next if stats_node.row_count == 0

            raw_stats = read_layout_range(io, metadata, stats_node, stats_dt, 0_i64, stats_node.row_count.to_i64, pool, nil)
            unless raw_stats.is_a?(Arrow::StructArray)
              raw_stats.release
              next
            end

            zone_ranges : Array({Int64, Int64})? = nil
            if zmeta.zone_len == 0
              data_node = metadata.unwrap_transparent(fl.children[0])
              if metadata.layout_id(data_node) == LAYOUT_CHUNKED && data_node.children.size == raw_stats.length
                ranges = Array({Int64, Int64}).new(data_node.children.size)
                acc = 0_i64
                data_node.children.each do |c|
                  rc = c.row_count.to_i64
                  ranges << {acc, acc + rc}
                  acc += rc
                end
                zone_ranges = ranges
              elsif raw_stats.length == 1
                zone_ranges = [{0_i64, data_node.row_count.to_i64}]
              else
                raw_stats.release
                next
              end
            end

            min_col, min_trunc = extract_stat_bound(raw_stats, stats_dt, zmeta.min_field, zmeta.min_trunc_field)
            max_col, max_trunc = extract_stat_bound(raw_stats, stats_dt, zmeta.max_field, zmeta.max_trunc_field)
            nc_col : Arrow::ColumnArray? = nil
            if (ncf = zmeta.null_count_field) && !metadata.dtype.field_dtypes[ci].tag.union?
              if nidx = stats_dt.field_names.index(ncf)
                nc_col = raw_stats.children[nidx]
              end
            end
            nan_col = zmeta.nan_count_field.try { |nf| stats_dt.field_names.index(nf) }.try { |ni| raw_stats.children[ni] }
            result[ci] = ColumnZoneMap.new(
              zmeta.zone_len.to_i64,
              raw_stats,
              min_col,
              max_col,
              min_trunc,
              max_trunc,
              zone_ranges: zone_ranges,
              null_count_col: nc_col,
              total_rows: metadata.num_rows,
              nan_count_col: nan_col,
            )
          end
          result
        rescue ex
          result.each_value(&.release)
          raise ex
        end
      rescue ex
        raise Vortex.corrupt(ex)
      end

      # Reads, bounds-checks, and decompresses the physical segment described by `spec` from `io`.
      def read_segment_spec(io : IO, spec : SegmentSpec, compression_specs : Array(UInt8)? = nil) : Bytes
        validate_and_decode_segment(read_segment_raw(io, spec), spec, compression_specs)
      end

      private def read_segment_raw(io : IO, spec : SegmentSpec) : Bytes
        seg_len = validate_segment_bounds(io, spec)
        return Bytes.empty if seg_len == 0
        if io.is_a?(::ObjectStore::LocalObjectStore::MmapReadIO)
          return io.slice_at(spec.offset.to_i64, seg_len)
        end
        if io.is_a?(RangeBlocks) && (fetched = io.slice_at?(spec.offset.to_i64, seg_len))
          return fetched
        end
        Arrow::File::IOUtils.read_range(io, spec.offset.to_i64, seg_len)
      end

      # Yields decoded bytes for `spec`, using a zero-copy slice directly from
      # `MmapReadIO` or `IO::Memory` (zero syscalls, zero `AlignedBuffer` copy!)
      # and falling back to an off-GC `AlignedBuffer` read for regular `IO`s.
      private def with_decoded_segment(
        io : IO,
        metadata : FileMetadata,
        spec : SegmentSpec,
        pool : Arrow::MemoryPool,
        scan_ctx : ScanIOContext? = nil,
        cache_seg_id : UInt32? = nil,
        &
      )
        if spec.encryption != 0_u16
          raise UnsupportedError.new("Encrypted Vortex segments are not supported (encryption=#{spec.encryption})")
        end
        seg_len = validate_segment_bounds(io, spec, metadata.file_size)

        if io.is_a?(::ObjectStore::LocalObjectStore::MmapReadIO)
          seg_bytes = seg_len > 0 ? io.slice_at(spec.offset.to_i64, seg_len) : Bytes.empty
          decoded_seg = if spec.compression != 0_u8
                          validate_and_decode_segment(seg_bytes, spec, metadata.footer.compression_specs)
                        else
                          seg_bytes
                        end
          return yield decoded_seg
        elsif io.is_a?(IO::Memory)
          seg_bytes = seg_len > 0 ? io.to_slice[spec.offset.to_i32, seg_len] : Bytes.empty
          decoded_seg = if spec.compression != 0_u8
                          validate_and_decode_segment(seg_bytes, spec, metadata.footer.compression_specs)
                        else
                          seg_bytes
                        end
          return yield decoded_seg
        end

        # Fetched segments are decoded in place, unless other partitions want them too.
        if io.is_a?(RangeBlocks) && !(scan_ctx && cache_seg_id) && (fetched = io.slice_at?(spec.offset.to_i64, seg_len))
          if fetched.to_unsafe.address % 16 == 0 || spec.compression != 0_u8
            return yield validate_and_decode_segment(fetched, spec, metadata.footer.compression_specs)
          end
        end

        # Per-scan shared segment cache for uncompressed segments sliced across
        # multiple chunks/partitions (eliminates N-way redundant `pread` syscalls!).
        if scan_ctx && cache_seg_id && spec.compression == 0_u8 && seg_len > 0 && seg_len <= 4_194_304
          if hit = scan_ctx.get_retained(cache_seg_id)
            hbuf, hlen = hit
            begin
              return yield Bytes.new(hbuf.data_ptr, hlen)
            ensure
              hbuf.release
            end
          end

          seg_buf = Arrow::AlignedBuffer.allocate(seg_len, pool: pool, zero: false)
          begin
            {% if flag?(:unix) %}
              if io.is_a?(File)
                pread_fully(io.fd, seg_buf.data_ptr, seg_len, spec.offset.to_i64)
              else
                io.seek(spec.offset.to_i64, IO::Seek::Set)
                io.read_fully(Bytes.new(seg_buf.data_ptr, seg_len))
              end
            {% else %}
              io.seek(spec.offset.to_i64, IO::Seek::Set)
              io.read_fully(Bytes.new(seg_buf.data_ptr, seg_len))
            {% end %}
          rescue ex
            seg_buf.release
            raise ex
          end

          cbuf, clen = scan_ctx.put_and_retain(cache_seg_id, seg_buf, seg_len)
          begin
            return yield Bytes.new(cbuf.data_ptr, clen)
          ensure
            cbuf.release
          end
        end

        seg_buf = Arrow::AlignedBuffer.allocate(seg_len, pool: pool, zero: false)
        begin
          seg_bytes = Bytes.new(seg_buf.data_ptr, seg_len)
          if seg_len > 0
            {% if flag?(:unix) %}
              if io.is_a?(File)
                pread_fully(io.fd, seg_buf.data_ptr, seg_len, spec.offset.to_i64)
              else
                io.seek(spec.offset.to_i64, IO::Seek::Set)
                io.read_fully(seg_bytes)
              end
            {% else %}
              io.seek(spec.offset.to_i64, IO::Seek::Set)
              io.read_fully(seg_bytes)
            {% end %}
          end
          decoded_seg = if spec.compression != 0_u8
                          validate_and_decode_segment(seg_bytes, spec, metadata.footer.compression_specs)
                        else
                          seg_bytes
                        end
          yield decoded_seg
        ensure
          seg_buf.release
        end
      ensure
        Arrow.keep_alive(io)
      end

      # Enforces `SegmentSpec` encryption and compression flags explicitly so
      # encrypted or compressed segments are never silently decoded as raw garbage.
      def validate_and_decode_segment(raw : Bytes, spec : SegmentSpec, compression_specs : Array(UInt8)? = nil) : Bytes
        if spec.encryption != 0_u16
          raise UnsupportedError.new("Encrypted Vortex segments are not supported (encryption=#{spec.encryption})")
        end

        scheme = if spec.compression == 0_u8
                   0_u8
                 elsif cs = compression_specs
                   # Footer segment compression: look up in `Footer.compression_specs` if populated,
                   # otherwise treat the raw compression field as a direct `CompressionScheme` value.
                   if !cs.empty?
                     cs[spec.compression.to_i32 - 1]? || cs[spec.compression.to_i32]? || spec.compression
                   else
                     spec.compression
                   end
                 else
                   # PostscriptSegment carries inline `CompressionScheme` (0=None, 1=LZ4, 2=ZLib, 3=ZStd)
                   spec.compression
                 end

        case scheme
        when 0_u8
          raw
        when 1_u8 # CompressionScheme::LZ4
          raw.empty? ? Bytes.empty : Lz4Codec.decompress_size_prepended(raw)
        when 2_u8 # CompressionScheme::ZLib
          return Bytes.empty if raw.empty?
          io = IO::Memory.new(raw, writable: false)
          Compress::Zlib::Reader.open(io) do |zr|
            out_io = IO::Memory.new
            chunk = Bytes.new(16_384)
            total = 0_i64
            loop do
              n = zr.read(chunk)
              break if n == 0
              total += n.to_i64
              if total > MAX_DECOMPRESSED_SEGMENT_BYTES.to_i64
                raise Error.new("Decompressed Vortex ZLib segment exceeds limit #{MAX_DECOMPRESSED_SEGMENT_BYTES}")
              end
              out_io.write(chunk[0, n])
            end
            out_io.to_slice
          end
        when 3_u8 # CompressionScheme::ZStd
          raw.empty? ? Bytes.empty : ZstdCodec.decompress_frame(raw)
        else
          raise UnsupportedError.new("Unsupported Vortex segment compression scheme: #{scheme}")
        end
      end

      # Evaluates an exact UTF-8 equality predicate `col == target` directly inside
      # a single `vortex.flat` FSST segment for row range `[start_row, end_row)`
      # without materializing any strings. Returns `nil` when the column layout/encoding
      # is not a direct 3-buffer FSST segment (caller falls back to normal scan).
      def eval_range_eq_utf8_rows(
        io : IO,
        metadata : FileMetadata,
        start_row : Int64,
        end_row : Int64,
        col_idx : Int32,
        target : Bytes,
        pool : Arrow::MemoryPool,
      ) : Array(UInt32)?
        fnode = metadata.root_struct_field_layout?(col_idx)
        return nil unless fnode
        fdt = metadata.dtype.field_dtypes[col_idx]
        eval_layout_range_eq_utf8_rows(io, metadata, fnode, fdt, start_row, end_row, target, pool)
      end

      @[AlwaysInline]
      private def segment_fsst_key(metadata : FileMetadata, spec : SegmentSpec) : UInt64
        # Deterministic across cold re-opens of the same file (uses layout/footer offsets + segment offset/len)
        k = spec.offset ^ (spec.length.to_u64 << 32) ^ metadata.postscript.footer.offset
        k ^= metadata.num_rows.to_u64 &* 0x9e3779b97f4a7c15_u64
        k ^= k >> 33
        k
      end

      private def eval_layout_range_eq_utf8_rows(
        io : IO,
        metadata : FileMetadata,
        node : LayoutNode,
        dtype : DType,
        start_row : Int64,
        end_row : Int64,
        target : Bytes,
        pool : Arrow::MemoryPool,
      ) : Array(UInt32)?
        clamped_start = Math.max(start_row, 0_i64)
        clamped_end = Math.min(end_row, node.row_count.to_i64)
        return [] of UInt32 if clamped_end <= clamped_start

        if metadata.transparent_wrapper?(node)
          return nil if node.children.empty?
          return eval_layout_range_eq_utf8_rows(io, metadata, node.children[0], dtype, clamped_start, clamped_end, target, pool)
        end

        id = metadata.layout_id(node)
        case id
        when LAYOUT_ZONED, LAYOUT_STATS
          return nil if node.children.empty?
          eval_layout_range_eq_utf8_rows(io, metadata, node.children[0], dtype, clamped_start, clamped_end, target, pool)
        when LAYOUT_CHUNKED
          acc = 0_i64
          node.children.each do |child|
            crc = child.row_count.to_i64
            c_start = acc
            c_end = acc + crc
            acc = c_end
            if clamped_start >= c_start && clamped_end <= c_end
              return eval_layout_range_eq_utf8_rows(
                io,
                metadata,
                child,
                dtype,
                clamped_start - c_start,
                clamped_end - c_start,
                target,
                pool,
              )
            end
          end
          nil
        when LAYOUT_FLAT
          return nil unless clamped_start == 0_i64 && clamped_end == node.row_count.to_i64 && !node.segments.empty?
          spec = metadata.segment_spec(node.segments[0])
          with_decoded_segment(io, metadata, spec, pool) do |decoded_seg|
            flat_meta = FlatLayoutMeta.parse(node.metadata)
            Codec.eval_segment_eq_utf8_rows(
              decoded_seg,
              dtype,
              node.row_count.to_i32,
              metadata.array_registry,
              pool,
              target,
              flat_meta.array_encoding_tree,
              fsst_cache_key: segment_fsst_key(metadata, spec),
            )
          end
        else
          nil
        end
      rescue ex
        raise Vortex.corrupt(ex)
      end

      # Evaluates a fused FSST `col LIKE '%needle%'` substring predicate directly on
      # a single `vortex.flat` segment for `[start_row, end_row)`, returning
      # `{match_rows, matched_col, next_local}` or `nil` if not 3-buffer FSST.
      def eval_range_contains_utf8_rows(
        io : IO,
        metadata : FileMetadata,
        start_row : Int64,
        end_row : Int64,
        col_idx : Int32,
        needle : Bytes,
        start_local : Int32,
        limit : Int32,
        pool : Arrow::MemoryPool,
      ) : {Array(UInt32), Arrow::Utf8ViewArray, Int32}?
        fnode = metadata.root_struct_field_layout?(col_idx)
        return nil unless fnode
        fdt = metadata.dtype.field_dtypes[col_idx]
        eval_layout_range_contains_utf8_rows(io, metadata, fnode, fdt, start_row, end_row, needle, start_local, limit, pool)
      end

      private def eval_layout_range_contains_utf8_rows(
        io : IO,
        metadata : FileMetadata,
        node : LayoutNode,
        dtype : DType,
        start_row : Int64,
        end_row : Int64,
        needle : Bytes,
        start_local : Int32,
        limit : Int32,
        pool : Arrow::MemoryPool,
      ) : {Array(UInt32), Arrow::Utf8ViewArray, Int32}?
        clamped_start = Math.max(start_row, 0_i64)
        clamped_end = Math.min(end_row, node.row_count.to_i64)
        if clamped_end <= clamped_start
          return {[] of UInt32, Arrow::Utf8ViewArrayBuilder.new(0, pool: pool).finish, 0}
        end

        if metadata.transparent_wrapper?(node)
          return nil if node.children.empty?
          return eval_layout_range_contains_utf8_rows(io, metadata, node.children[0], dtype, clamped_start, clamped_end, needle, start_local, limit, pool)
        end

        id = metadata.layout_id(node)
        case id
        when LAYOUT_ZONED, LAYOUT_STATS
          return nil if node.children.empty?
          eval_layout_range_contains_utf8_rows(io, metadata, node.children[0], dtype, clamped_start, clamped_end, needle, start_local, limit, pool)
        when LAYOUT_CHUNKED
          acc = 0_i64
          node.children.each do |child|
            crc = child.row_count.to_i64
            c_start = acc
            c_end = acc + crc
            acc = c_end
            if clamped_start >= c_start && clamped_end <= c_end
              return eval_layout_range_contains_utf8_rows(
                io,
                metadata,
                child,
                dtype,
                clamped_start - c_start,
                clamped_end - c_start,
                needle,
                start_local,
                limit,
                pool,
              )
            end
          end
          nil
        when LAYOUT_FLAT
          return nil unless clamped_start == 0_i64 && clamped_end == node.row_count.to_i64 && !node.segments.empty?
          spec = metadata.segment_spec(node.segments[0])
          with_decoded_segment(io, metadata, spec, pool) do |decoded_seg|
            flat_meta = FlatLayoutMeta.parse(node.metadata)
            Codec.eval_segment_contains_utf8_rows(
              decoded_seg,
              dtype,
              node.row_count.to_i32,
              metadata.array_registry,
              pool,
              needle,
              start_local,
              limit,
              flat_meta.array_encoding_tree,
              fsst_cache_key: segment_fsst_key(metadata, spec),
            )
          end
        else
          nil
        end
      rescue ex
        raise Vortex.corrupt(ex)
      end

      # Reads ONLY the ascending local `row_indices` (relative to `[start_row, end_row)`)
      # for a single column `col_idx` in a root `vortex.struct` file. Uses selective
      # segment decoding (e.g. sparse FSST / Constant / prefix-decode) when the column
      # resolves directly to a single `vortex.flat` segment covering `[start_row, end_row)`.
      def read_range_column_rows(
        io : IO,
        metadata : FileMetadata,
        start_row : Int64,
        end_row : Int64,
        col_idx : Int32,
        row_indices : Array(UInt32),
        sel : Arrow::SelectionVector,
        pool : Arrow::MemoryPool,
        dict_cache : Hash(UInt64, Arrow::ColumnArray)? = nil,
        preserve_dictionary : Bool = false,
        scan_ctx : ScanIOContext? = nil,
      ) : Arrow::ColumnArray
        fnode = metadata.root_struct_field_layout?(col_idx) ||
                raise Error.new("Missing field child #{col_idx} in root StructLayout")
        fdt = metadata.dtype.field_dtypes[col_idx]
        read_layout_range_rows(
          io,
          metadata,
          fnode,
          fdt,
          start_row,
          end_row,
          row_indices,
          sel,
          pool,
          dict_cache,
          preserve_dictionary: preserve_dictionary,
          scan_ctx: scan_ctx,
        )
      end

      private def read_layout_range_rows(
        io : IO,
        metadata : FileMetadata,
        node : LayoutNode,
        dtype : DType,
        start_row : Int64,
        end_row : Int64,
        row_indices : Array(UInt32),
        sel : Arrow::SelectionVector,
        pool : Arrow::MemoryPool,
        dict_cache : Hash(UInt64, Arrow::ColumnArray)?,
        preserve_dictionary : Bool = false,
        scan_ctx : ScanIOContext? = nil,
      ) : Arrow::ColumnArray
        return Codec.build_empty_array(dtype, pool) if row_indices.empty?
        clamped_start = Math.max(start_row, 0_i64)
        clamped_end = Math.min(end_row, node.row_count.to_i64)
        if clamped_end <= clamped_start
          return Codec.build_empty_array(dtype, pool)
        end

        if metadata.transparent_wrapper?(node)
          raise Error.new("Vortex layout #{metadata.layout_id(node)} missing data child") if node.children.empty?
          return read_layout_range_rows(
            io,
            metadata,
            node.children[0],
            dtype,
            clamped_start,
            clamped_end,
            row_indices,
            sel,
            pool,
            dict_cache,
            preserve_dictionary: preserve_dictionary,
            scan_ctx: scan_ctx,
          )
        end

        id = metadata.layout_id(node)
        case id
        when LAYOUT_ZONED, LAYOUT_STATS
          raise Error.new("Vortex layout #{id} missing data child") if node.children.empty?
          read_layout_range_rows(
            io,
            metadata,
            node.children[0],
            dtype,
            clamped_start,
            clamped_end,
            row_indices,
            sel,
            pool,
            dict_cache,
            preserve_dictionary: preserve_dictionary,
            scan_ctx: scan_ctx,
          )
        when LAYOUT_CHUNKED
          # Fast path 1: entire `[clamped_start, clamped_end)` falls inside a single child chunk
          acc = 0_i64
          node.children.each do |child|
            crc = child.row_count.to_i64
            c_start = acc
            c_end = acc + crc
            acc = c_end
            if clamped_start >= c_start && clamped_end <= c_end
              return read_layout_range_rows(
                io,
                metadata,
                child,
                dtype,
                clamped_start - c_start,
                clamped_end - c_start,
                row_indices,
                sel,
                pool,
                dict_cache,
                preserve_dictionary: preserve_dictionary,
                scan_ctx: scan_ctx,
              )
            end
          end

          # Fast path 2: `row_indices` spans multiple child chunks (e.g. `take_rows` over 13 FSST chunks).
          # Partition contiguous runs belonging to each child chunk and decode ONLY those sparse rows!
          nchildren = node.children.size
          child_starts = Array(Int64).new(nchildren)
          child_ends = Array(Int64).new(nchildren)
          acc = 0_i64
          node.children.each do |child|
            child_starts << acc
            acc += child.row_count.to_i64
            child_ends << acc
          end

          parts = [] of Arrow::ColumnArray
          begin
            ri_pos = 0
            n_idx = row_indices.size
            c_hint = 0
            while ri_pos < n_idx
              abs_row = clamped_start + row_indices[ri_pos].to_i64
              if c_hint < nchildren && abs_row >= child_starts[c_hint]
                while c_hint < nchildren && abs_row >= child_ends[c_hint]
                  c_hint += 1
                end
              else
                lo = 0
                hi = nchildren - 1
                while lo < hi
                  mid = (lo + hi) >> 1
                  if abs_row >= child_ends[mid]
                    lo = mid + 1
                  else
                    hi = mid
                  end
                end
                c_hint = lo
              end
              raise Arrow::IndexOutOfBoundsError.new("Row #{abs_row} out of bounds for #{acc} rows") if c_hint >= nchildren || abs_row >= child_ends[c_hint]
              cs = child_starts[c_hint]
              ce = child_ends[c_hint]
              local_idxs = [] of UInt32
              while ri_pos < n_idx
                ar = clamped_start + row_indices[ri_pos].to_i64
                break if ar < cs || ar >= ce
                local_idxs << (ar - cs).to_u32
                ri_pos += 1
              end
              child = node.children[c_hint]
              local_sel = Arrow::SelectionVector.from_indices(local_idxs, pool: pool)
              begin
                parts << read_layout_range_rows(
                  io,
                  metadata,
                  child,
                  dtype,
                  0_i64,
                  child.row_count.to_i64,
                  local_idxs,
                  local_sel,
                  pool,
                  dict_cache,
                  preserve_dictionary: preserve_dictionary,
                  scan_ctx: scan_ctx,
                )
              ensure
                local_sel.release
              end
            end

            return Codec.build_empty_array(dtype, pool) if parts.empty?
            return parts[0] if parts.size == 1
            begin
              concat_column_parts(parts, pool)
            ensure
              parts.each(&.release)
            end
          rescue ex
            parts.each(&.release)
            raise ex
          end
        when LAYOUT_DICT
          raise Error.new("Vortex DictLayout requires 2 children (values, codes)") if node.children.size < 2
          dmeta = DictLayoutMeta.parse(node.metadata)
          codes_nullable = dmeta.is_nullable_codes.nil? ? dtype.nullable? : dmeta.is_nullable_codes.not_nil!
          codes_dt = DType.primitive(dmeta.codes_ptype, nullable: codes_nullable)

          vals_node = node.children[0]
          codes_node = node.children[1]

          cache_key = node.object_id
          owned_vals = false
          vals = if dict_cache && (cached = dict_cache[cache_key]?)
                   cached
                 else
                   decoded = read_layout_range(io, metadata, vals_node, dtype, 0_i64, vals_node.row_count.to_i64, pool, dict_cache, scan_ctx: scan_ctx)
                   if dict_cache
                     dict_cache[cache_key] = decoded
                   else
                     owned_vals = true
                   end
                   decoded
                 end

          taken_codes : Arrow::ColumnArray? = nil
          begin
            taken_codes = read_layout_range_rows(
              io,
              metadata,
              codes_node,
              codes_dt,
              clamped_start,
              clamped_end,
              row_indices,
              sel,
              pool,
              dict_cache,
              scan_ctx: scan_ctx,
            )
            if preserve_dictionary && vals.is_a?(Arrow::Utf8ViewArray)
              Codec.build_dictionary_array(taken_codes, vals, row_indices.size, pool)
            else
              Codec.gather_dict(taken_codes, vals, dtype, row_indices.size, pool)
            end
          ensure
            taken_codes.try(&.release)
            vals.release if owned_vals
          end
        when LAYOUT_FLAT
          if !node.segments.empty? && node.row_count <= Int32::MAX.to_u64
            seg_id = node.segments[0]
            spec = metadata.segment_spec(seg_id)
            cache_id = (scan_ctx && node.row_count.to_i64 > (clamped_end - clamped_start)) ? seg_id : nil
            abs_indices = if clamped_start == 0_i64
                            row_indices
                          else
                            shift = clamped_start.to_u32
                            Array(UInt32).new(row_indices.size) { |i| row_indices[i] + shift }
                          end
            abs_sel = clamped_start == 0_i64 ? sel : Arrow::SelectionVector.from_indices(abs_indices, pool: pool)
            begin
              return with_decoded_segment(io, metadata, spec, pool, scan_ctx: scan_ctx, cache_seg_id: cache_id) do |decoded_seg|
                flat_meta = FlatLayoutMeta.parse(node.metadata)
                Codec.decode_segment_rows(
                  decoded_seg,
                  dtype,
                  node.row_count.to_i32,
                  metadata.array_registry,
                  pool,
                  abs_indices,
                  abs_sel,
                  flat_meta.array_encoding_tree,
                  preserve_dictionary: preserve_dictionary,
                  fsst_cache_key: segment_fsst_key(metadata, spec),
                )
              end
            ensure
              abs_sel.release unless abs_sel.same?(sel)
            end
          end
          full = read_layout_range(io, metadata, node, dtype, clamped_start, clamped_end, pool, dict_cache, preserve_dictionary: preserve_dictionary, scan_ctx: scan_ctx)
          begin
            Arrow::Kernels.take(full, sel, pool)
          ensure
            full.release
          end
        else
          full = read_layout_range(io, metadata, node, dtype, clamped_start, clamped_end, pool, dict_cache, preserve_dictionary: preserve_dictionary, scan_ctx: scan_ctx)
          begin
            Arrow::Kernels.take(full, sel, pool)
          ensure
            full.release
          end
        end
      rescue ex
        raise Vortex.corrupt(ex)
      end

      # Recursively evaluates any Vortex 0.76.0 `LayoutNode` for row range `[start_row, end_row)`.
      def read_layout_range(
        io : IO,
        metadata : FileMetadata,
        node : LayoutNode,
        dtype : DType,
        start_row : Int64,
        end_row : Int64,
        pool : Arrow::MemoryPool,
        dict_cache : Hash(UInt64, Arrow::ColumnArray)?,
        preserve_dictionary : Bool = false,
        scan_ctx : ScanIOContext? = nil,
        execution_context : Fiber::ExecutionContext? = nil,
      ) : Arrow::ColumnArray
        clamped_start = Math.max(start_row, 0_i64)
        clamped_end = Math.min(end_row, node.row_count.to_i64)
        if clamped_end <= clamped_start
          return Codec.build_empty_array(dtype, pool)
        end

        if metadata.transparent_wrapper?(node)
          raise Error.new("Vortex layout #{metadata.layout_id(node)} missing data child") if node.children.empty?
          return read_layout_range(io, metadata, node.children[0], dtype, clamped_start, clamped_end, pool, dict_cache, preserve_dictionary: preserve_dictionary, scan_ctx: scan_ctx, execution_context: execution_context)
        end

        id = metadata.layout_id(node)
        case id
        when LAYOUT_ZONED, LAYOUT_STATS
          raise Error.new("Vortex layout #{id} missing data child") if node.children.empty?
          read_layout_range(io, metadata, node.children[0], dtype, clamped_start, clamped_end, pool, dict_cache, preserve_dictionary: preserve_dictionary, scan_ctx: scan_ctx, execution_context: execution_context)
        when LAYOUT_FLAT
          raise Error.new("Vortex FlatLayout missing segment") if node.segments.empty?
          seg_id = node.segments[0]
          spec = metadata.segment_spec(seg_id)
          if node.row_count > Int32::MAX.to_u64
            raise Error.new("Vortex FlatLayout row_count #{node.row_count} exceeds Int32::MAX")
          end
          slice_len = (clamped_end - clamped_start).to_i32
          cache_id = (scan_ctx && node.row_count.to_i64 > slice_len.to_i64) ? seg_id : nil
          with_decoded_segment(io, metadata, spec, pool, scan_ctx: scan_ctx, cache_seg_id: cache_id) do |decoded_seg|
            flat_meta = FlatLayoutMeta.parse(node.metadata)
            Codec.decode_segment(
              decoded_seg,
              dtype,
              node.row_count.to_i32,
              metadata.array_registry,
              pool,
              flat_meta.array_encoding_tree,
              preserve_dictionary: preserve_dictionary,
              fsst_cache_key: segment_fsst_key(metadata, spec),
              start_row: clamped_start.to_i32,
              slice_len: slice_len,
              execution_context: execution_context,
            )
          end
        when LAYOUT_CHUNKED
          overlaps = [] of {LayoutNode, Int64, Int64}
          acc = 0_i64
          node.children.each do |child|
            crc = child.row_count.to_i64
            c_start = acc
            c_end = acc + crc
            acc = c_end
            next if c_end <= clamped_start || c_start >= clamped_end
            ls = Math.max(clamped_start, c_start) - c_start
            le = Math.min(clamped_end, c_end) - c_start
            overlaps << {child, ls, le}
          end
          return Codec.build_empty_array(dtype, pool) if overlaps.empty?
          if overlaps.size == 1
            child, ls, le = overlaps[0]
            return read_layout_range(io, metadata, child, dtype, ls, le, pool, dict_cache, preserve_dictionary: preserve_dictionary, scan_ctx: scan_ctx, execution_context: execution_context)
          end

          {% if flag?(:execution_context) %}
            if execution_context && thread_safe_io?(io) && (clamped_end - clamped_start) >= 16_384_i64
              n_tasks = overlaps.size
              pparts = Array(Arrow::ColumnArray?).new(n_tasks, nil)
              wg = WaitGroup.new(n_tasks)
              first_err = Atomic(Exception?).new(nil)
              begin
                begin
                  overlaps.each_with_index do |(child, ls, le), idx|
                    execution_context.spawn do
                      begin
                        pparts[idx] = read_layout_range(io, metadata, child, dtype, ls, le, pool, nil, preserve_dictionary: preserve_dictionary, scan_ctx: scan_ctx, execution_context: nil)
                      rescue ex
                        first_err.compare_and_set(nil, ex)
                      ensure
                        wg.done
                      end
                    end
                  end
                  if pctx = execution_context.as?(Fiber::ExecutionContext::Parallel)
                    pctx.scale_up(to: Math.min(n_tasks, System.cpu_count.to_i32))
                  end
                ensure
                  wg.wait
                end
                if ex = first_err.get
                  raise ex
                end
                final_parts = pparts.map(&.not_nil!)
                begin
                  return concat_column_parts(final_parts, pool)
                ensure
                  final_parts.each(&.release)
                end
              rescue ex
                pparts.each(&.try(&.release))
                raise ex
              end
            end
          {% end %}

          parts = Array(Arrow::ColumnArray).new(overlaps.size)
          begin
            overlaps.each do |(child, ls, le)|
              parts << read_layout_range(io, metadata, child, dtype, ls, le, pool, dict_cache, preserve_dictionary: preserve_dictionary, scan_ctx: scan_ctx)
            end
            begin
              concat_column_parts(parts, pool)
            ensure
              parts.each(&.release)
            end
          rescue ex
            parts.each(&.release)
            raise ex
          end
        when LAYOUT_STRUCT
          raise Error.new("Vortex StructLayout applied to non-Struct DType #{dtype.tag}") unless dtype.tag.struct?
          offset = dtype.nullable? ? 1 : 0
          val_bmp : Arrow::ValidityBitmap? = nil
          if dtype.nullable? && !node.children.empty?
            v_arr = read_layout_range(io, metadata, node.children[0], DType.bool(false), clamped_start, clamped_end, pool, dict_cache, scan_ctx: scan_ctx)
            begin
              ba = v_arr.as(Arrow::BooleanArray)
              vb = Arrow::ValidityBitmapBuilder.new(ba.length, pool: pool)
              ba.length.times { |i| vb.append(!ba.null?(i) && ba.raw_value(i)) }
              val_bmp = vb.finish
            ensure
              v_arr.release
            end
          end

          fcols = Array(Arrow::ColumnArray).new(dtype.field_dtypes.size)
          begin
            dtype.field_dtypes.each_with_index do |fdt, fi|
              fnode = node.children[fi + offset]? || raise Error.new("Vortex StructLayout missing field child #{fi}")
              fcols << read_layout_range(io, metadata, fnode, fdt, clamped_start, clamped_end, pool, dict_cache, scan_ctx: scan_ctx)
            end
            Arrow::StructArray.new(dtype.field_names.dup, fcols, (clamped_end - clamped_start).to_i32, val_bmp, dtype.to_data_type)
          rescue ex
            fcols.each(&.release)
            val_bmp.try(&.release)
            raise ex
          end
        when LAYOUT_DICT
          raise Error.new("Vortex DictLayout requires 2 children (values, codes)") if node.children.size < 2
          dmeta = DictLayoutMeta.parse(node.metadata)
          codes_nullable = dmeta.is_nullable_codes.nil? ? dtype.nullable? : dmeta.is_nullable_codes.not_nil!
          codes_dt = DType.primitive(dmeta.codes_ptype, nullable: codes_nullable)

          vals_node = node.children[0]
          codes_node = node.children[1]

          # Cache dictionary values per DictLayout node during a scan
          cache_key = node.object_id
          owned_vals = false
          vals = if dict_cache && (cached = dict_cache[cache_key]?)
                   cached
                 else
                   decoded = read_layout_range(io, metadata, vals_node, dtype, 0_i64, vals_node.row_count.to_i64, pool, dict_cache, scan_ctx: scan_ctx)
                   if dict_cache
                     dict_cache[cache_key] = decoded
                   else
                     owned_vals = true
                   end
                   decoded
                 end

          codes : Arrow::ColumnArray? = nil
          begin
            codes = read_layout_range(io, metadata, codes_node, codes_dt, clamped_start, clamped_end, pool, dict_cache, scan_ctx: scan_ctx)
            if preserve_dictionary && vals.is_a?(Arrow::Utf8ViewArray)
              Codec.build_dictionary_array(codes, vals, (clamped_end - clamped_start).to_i32, pool)
            else
              Codec.gather_dict(codes, vals, dtype, (clamped_end - clamped_start).to_i32, pool)
            end
          ensure
            codes.try(&.release)
            vals.release if owned_vals
          end
        when LAYOUT_LIST
          read_list_layout(io, metadata, node, dtype, clamped_start, clamped_end, pool, scan_ctx)
        when LAYOUT_VARIANT
          read_variant_layout(io, metadata, node, dtype, clamped_start, clamped_end, pool, scan_ctx)
        else
          raise UnsupportedError.new("Unsupported Vortex layout encoding: #{id}")
        end
      rescue ex
        raise Vortex.corrupt(ex)
      end

      # Reads the lists `[start_row, end_row)` and only the elements they use.
      private def read_list_layout(
        io : IO,
        metadata : FileMetadata,
        node : LayoutNode,
        dtype : DType,
        start_row : Int64,
        end_row : Int64,
        pool : Arrow::MemoryPool,
        scan_ctx : ScanIOContext?,
      ) : Arrow::ColumnArray
        raise Error.new("Vortex list layout applied to #{dtype.tag}") unless dtype.tag.list?
        ptype = ListLayoutMeta.parse(node.metadata)
        len = (end_row - start_row).to_i32
        validity_node = node.children[2]? || raise Error.new("Vortex list layout has no validity") if dtype.nullable?

        offsets : Arrow::AlignedBuffer? = nil
        elements : Arrow::ColumnArray? = nil
        validity : Arrow::ValidityBitmap? = nil
        begin
          raw = read_layout_range(io, metadata, node.children[1], DType.primitive(ptype, false), start_row, end_row + 1, pool, nil, scan_ctx: scan_ctx)
          begin
            first, last, offsets = Codec.rebase_offsets(raw, len, node.children[0].row_count.to_i64, pool)
          ensure
            raw.release
          end
          element_dtype = dtype.element_dtype.not_nil!
          elements = read_layout_range(io, metadata, node.children[0], element_dtype, first, last, pool, nil, scan_ctx: scan_ctx)
          if validity_node
            valid = read_layout_range(io, metadata, validity_node, DType.bool(false), start_row, end_row, pool, nil, scan_ctx: scan_ctx)
            begin
              validity = valid.as(Arrow::BooleanArray).values.retain
            ensure
              valid.release
            end
          end
          Arrow::ListArray.new(offsets, elements, len, validity, 0, dtype.to_data_type)
        rescue ex
          offsets.try(&.release)
          elements.try(&.release)
          validity.try(&.release)
          raise ex
        end
      end

      # Reads variants whose typed parts are stored in a column of their own.
      private def read_variant_layout(
        io : IO,
        metadata : FileMetadata,
        node : LayoutNode,
        dtype : DType,
        start_row : Int64,
        end_row : Int64,
        pool : Arrow::MemoryPool,
        scan_ctx : ScanIOContext?,
      ) : Arrow::ColumnArray
        raise Error.new("Vortex variant layout applied to #{dtype.tag}") unless dtype.tag.variant?
        segment = node.segments[0]? || raise Error.new("Vortex variant layout has no dtype segment")
        typed_dtype = DType.from_flatbuffer(read_segment_spec(io, metadata.segment_spec(segment), metadata.footer.compression_specs))
        core = read_layout_range(io, metadata, node.children[0], dtype, start_row, end_row, pool, nil, scan_ctx: scan_ctx)
        begin
          typed = read_layout_range(io, metadata, node.children[1], typed_dtype, start_row, end_row, pool, nil, scan_ctx: scan_ctx)
          begin
            Codec.merge_variants(core, dtype, typed, typed_dtype, pool)
          ensure
            typed.release
          end
        ensure
          core.release
        end
      end

      private def raise_null_rows : NoReturn
        raise UnsupportedError.new("Vortex file has null rows in its root struct, which a RecordBatch cannot represent")
      end

      # A `RecordBatch` has no row validity: null root rows must not surface as values.
      private def reject_null_rows(io : IO, metadata : FileMetadata, root : LayoutNode, start_row : Int64, end_row : Int64, pool : Arrow::MemoryPool) : Nil
        return unless metadata.dtype.nullable?
        node = root.children[0]? || raise Error.new("Vortex StructLayout missing validity child")
        validity = read_layout_range(io, metadata, node, DType.bool(false), start_row, end_row, pool, nil)
        begin
          bools = validity.as?(Arrow::BooleanArray) || raise Error.new("Vortex StructLayout validity is not boolean")
          raise_null_rows if (0...bools.length).any? { |i| bools.null?(i) || !bools.raw_value(i) }
        ensure
          validity.release
        end
      end

      private def read_root_node_range(
        io : IO,
        metadata : FileMetadata,
        root : LayoutNode,
        start_row : Int64,
        end_row : Int64,
        col_indices : Array(Int32),
        out_schema : Arrow::Schema,
        pool : Arrow::MemoryPool,
        dict_cache : Hash(UInt64, Arrow::ColumnArray)?,
        preserve_dictionary : Bool = false,
        execution_context : Fiber::ExecutionContext? = nil,
        scan_ctx : ScanIOContext? = nil,
      ) : Arrow::RecordBatch
        root_id = metadata.layout_id(root)
        case root_id
        when LAYOUT_STRUCT
          reject_null_rows(io, metadata, root, start_row, end_row, pool)
          offset = metadata.dtype.nullable? ? 1 : 0
          row_len = end_row - start_row
          {% if flag?(:execution_context) %}
            has_heavy_col = col_indices.any? do |ci|
              t = metadata.dtype.field_dtypes[ci].tag
              t.utf8? || t.binary? || t.list? || t.struct?
            end
            if execution_context && col_indices.size >= 2 && thread_safe_io?(io) &&
               (has_heavy_col || col_indices.size >= 3 || row_len >= 262_144_i64) && row_len >= 16_384_i64
              pcols = Array(Arrow::ColumnArray?).new(col_indices.size, nil)
              wg = WaitGroup.new
              first_err = Atomic(Exception?).new(nil)
              begin
                begin
                  col_indices.each_with_index do |ci, pos|
                    fnode = root.children[ci + offset]? || raise Error.new("Missing field child #{ci} in root StructLayout")
                    fdt = metadata.dtype.field_dtypes[ci]
                    wg.add
                    execution_context.spawn do
                      begin
                        col_ec = (fdt.tag.utf8? || fdt.tag.binary?) ? execution_context : nil
                        pcols[pos] = read_layout_range(io, metadata, fnode, fdt, start_row, end_row, pool, nil, preserve_dictionary: preserve_dictionary, scan_ctx: scan_ctx, execution_context: col_ec)
                      rescue ex
                        first_err.compare_and_set(nil, ex)
                      ensure
                        wg.done
                      end
                    end
                  end
                  if pctx = execution_context.as?(Fiber::ExecutionContext::Parallel)
                    pctx.scale_up(to: col_indices.size)
                  end
                ensure
                  wg.wait
                end
                if ex = first_err.get
                  raise ex
                end
                final_cols = pcols.map(&.not_nil!)
                actual_schema = preserve_dictionary ? schema_for_columns(out_schema, final_cols) : out_schema
                return Arrow::RecordBatch.new(actual_schema, final_cols, row_len.to_i32, nil)
              rescue ex
                pcols.each(&.try(&.release))
                raise ex
              end
            end
          {% end %}
          cols = Array(Arrow::ColumnArray).new(col_indices.size)
          begin
            col_indices.each do |ci|
              fnode = root.children[ci + offset]? || raise Error.new("Missing field child #{ci} in root StructLayout")
              fdt = metadata.dtype.field_dtypes[ci]
              cols << read_layout_range(io, metadata, fnode, fdt, start_row, end_row, pool, dict_cache, preserve_dictionary: preserve_dictionary, scan_ctx: scan_ctx, execution_context: execution_context)
            end
            actual_schema = preserve_dictionary ? schema_for_columns(out_schema, cols) : out_schema
            Arrow::RecordBatch.new(actual_schema, cols, row_len.to_i32, nil)
          rescue ex
            cols.each(&.release)
            raise ex
          end
        when LAYOUT_CHUNKED
          batches = [] of Arrow::RecordBatch
          acc = 0_i64
          begin
            root.children.each do |child|
              crc = child.row_count.to_i64
              c_start = acc
              c_end = acc + crc
              acc = c_end
              next if c_end <= start_row || c_start >= end_row
              ls = Math.max(start_row, c_start) - c_start
              le = Math.min(end_row, c_end) - c_start
              unwrapped = metadata.unwrap_transparent(child)
              batches << read_root_node_range(io, metadata, unwrapped, ls, le, col_indices, out_schema, pool, dict_cache, preserve_dictionary: preserve_dictionary, scan_ctx: scan_ctx)
            end
            return Arrow::RecordBatch.empty(out_schema, pool) if batches.empty?
            return batches[0] if batches.size == 1
            concat_batches(out_schema, batches, pool)
          rescue ex
            batches.each(&.release)
            raise ex
          end
        else
          # Flat or other root layout producing a StructArray
          arr = read_layout_range(io, metadata, root, metadata.dtype, start_row, end_row, pool, dict_cache, preserve_dictionary: preserve_dictionary, scan_ctx: scan_ctx)
          begin
            sa = arr.as(Arrow::StructArray)
            raise_null_rows if sa.null_count > 0
            cols = col_indices.map { |ci| sa.children[ci].retain }
            actual_schema = preserve_dictionary ? schema_for_columns(out_schema, cols) : out_schema
            Arrow::RecordBatch.new(actual_schema, cols, sa.length, nil)
          rescue ex
            cols.try(&.each(&.release))
            raise ex
          ensure
            arr.release
          end
        end
      end

      private def extract_stat_bound(
        stats_struct : Arrow::StructArray,
        stats_dt : DType,
        field_name : String?,
        trunc_name : String?,
      ) : {Arrow::ColumnArray?, Arrow::BooleanArray?}
        return {nil, nil} unless field_name
        idx = stats_dt.field_names.index(field_name)
        return {nil, nil} unless idx
        col = stats_struct.children[idx]

        # `vortex.bounded_max` states are `{bound, unknown}`: an unknown bound is null as well.
        return {col.children[0], nil} if col.is_a?(Arrow::StructArray)

        trunc : Arrow::BooleanArray? = nil
        if tn = trunc_name
          if tidx = stats_dt.field_names.index(tn)
            trunc = stats_struct.children[tidx].as?(Arrow::BooleanArray)
          end
        end
        {col, trunc}
      end

      # Returns `base_schema` (or a new schema with updated field data types when
      # dictionary preservation causes decoded column types in `cols` to differ).
      def schema_for_columns(
        base_schema : Arrow::Schema,
        cols : Array(Arrow::ColumnArray),
      ) : Arrow::Schema
        mismatch = false
        cols.each_with_index do |col, i|
          if col.data_type != base_schema[i].data_type
            mismatch = true
            break
          end
        end
        return base_schema unless mismatch
        fields = Array(Arrow::Field).new(base_schema.size) do |i|
          f = base_schema[i]
          col_dt = cols[i].data_type
          if col_dt == f.data_type
            f
          else
            Arrow::Field.new(f.name, col_dt, nullable: f.nullable?)
          end
        end
        Arrow::Schema.new(fields)
      end

      private def concat_column_parts(
        parts : Array(Arrow::ColumnArray),
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        has_dict = parts.any?(&.is_a?(Arrow::DictionaryArray))
        if has_dict && parts.any? { |p| !p.is_a?(Arrow::DictionaryArray) }
          normalized = Array(Arrow::ColumnArray).new(parts.size)
          begin
            parts.each do |p|
              if p.is_a?(Arrow::DictionaryArray) && p.values.is_a?(Arrow::Utf8ViewArray)
                normalized << p.decode_utf8(pool)
              else
                normalized << p.retain
              end
            end
            return Arrow::Kernels.concat_arrays(normalized, pool)
          ensure
            normalized.each(&.release)
          end
        end
        Arrow::Kernels.concat_arrays(parts, pool)
      end

      private def concat_batches(
        schema : Arrow::Schema,
        batches : Array(Arrow::RecordBatch),
        pool : Arrow::MemoryPool,
      ) : Arrow::RecordBatch
        begin
          first_schema = batches[0].schema
          all_same = batches.all? { |b| b.schema == first_schema }
          if all_same
            return Arrow::Kernels.concat_batches(batches, first_schema, pool)
          end

          # Normalize columns whose chunks mix DictionaryArray and Utf8ViewArray
          col_count = schema.size
          merged_cols = Array(Arrow::ColumnArray).new(col_count)
          begin
            col_count.times do |ci|
              col_parts = batches.map { |b| b[ci] }
              merged_cols << concat_column_parts(col_parts, pool)
            end
            actual_schema = schema_for_columns(schema, merged_cols)
            Arrow::RecordBatch.new(actual_schema, merged_cols)
          rescue ex
            merged_cols.each(&.release)
            raise ex
          end
        ensure
          batches.each(&.release)
        end
      end
    end

    # Streaming chunk-by-chunk `Arrow::BatchStream` over a seekable `.vortex` `IO`.
    # Supports column projection, zone-map-pruned chunk ranges, chunk-level row
    # clamping for small limits, `ReadMetrics` row-group accounting, and
    # deterministic dictionary cache cleanup on `#close` or end-of-stream.
    #
    # ```
    # meta = Arrow::Vortex::Reader.read_metadata(io)
    # stream = Arrow::Vortex::FileBatchStream.new(
    #   io, meta, meta.schema, meta.chunk_ranges, (0...meta.schema.size).to_a, pool,
    # )
    # begin
    #   while batch = stream.next_batch
    #     begin
    #       batch.row_count
    #     ensure
    #       batch.release
    #     end
    #   end
    # ensure
    #   stream.close
    # end
    # ```
    class FileBatchStream
      include Arrow::BatchStream

      getter schema : Arrow::Schema

      @io : IO
      @metadata : FileMetadata
      @ranges : Array({Int64, Int64})
      @col_indices : Array(Int32)
      @pool : Arrow::MemoryPool
      @limit : Int64?
      @metrics : Arrow::Stats::ReadMetrics?
      @dict_cache = {} of UInt64 => Arrow::ColumnArray
      @range_idx : Int32 = 0
      # Segments of a remote file fetched for all ranges before `@ahead_until`.
      @ahead : IO?
      @ahead_until : Int32 = 0
      @rows_emitted : Int64 = 0_i64
      @closed : Bool = false

      # Creates a `FileBatchStream` reading `ranges` and projected `col_indices` from `io`.
      def initialize(
        @io : IO,
        @metadata : FileMetadata,
        @schema : Arrow::Schema,
        @ranges : Array({Int64, Int64}),
        @col_indices : Array(Int32),
        @pool : Arrow::MemoryPool,
        @limit : Int64? = nil,
        @metrics : Arrow::Stats::ReadMetrics? = nil,
      )
      end

      def next_batch : Arrow::RecordBatch?
        return nil if @closed

        while @range_idx < @ranges.size
          if lim = @limit
            remaining = lim - @rows_emitted
            if remaining <= 0_i64
              close
              return nil
            end
          else
            remaining = nil
          end

          io = @io
          if io.is_a?(::ObjectStore::RangeReadIO)
            if @range_idx >= @ahead_until && remaining.nil?
              @ahead, @ahead_until = Reader.prefetch_ahead(io, @metadata, @ranges, @range_idx, @col_indices, @dict_cache)
            end
            io = @ahead || io
          end
          rs, re = @ranges[@range_idx]
          if rem = remaining
            re = Math.min(re, rs + rem)
          end
          if re <= rs
            @range_idx += 1
            next
          end

          batch = Reader.read_range(io, @metadata, rs, re, @col_indices, @pool, @dict_cache)
          @range_idx += 1 # only now: a failed range is read again, not skipped
          @rows_emitted += batch.row_count.to_i64
          @metrics.try(&.record_row_group_read)
          return batch
        end

        close
        nil
      end

      def close : Nil
        return if @closed
        @closed = true
        @ahead = nil
        @dict_cache.each_value(&.release)
        @dict_cache.clear
      end
    end

    # Uniform `Arrow::File::Format` implementation for Vortex (`.vortex`, `.vtx`) files.
    #
    # ```
    # format = Arrow::Vortex::Format.new(
    #   Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Auto),
    # )
    # io = IO::Memory.new
    # format.write_batches(io, schema, [batch])
    #
    # meta = format.read_metadata(io)
    # batches = format.read_all(
    #   io,
    #   Arrow::File::ReadOptions.new(
    #     projection: [0],
    #     predicates: [Arrow::Predicate.gte("id", 10_i64)],
    #     pool: pool,
    #   ),
    # )
    # begin
    #   batches.sum(&.row_count)
    # ensure
    #   batches.each(&.release)
    # end
    # ```
    class Format
      include Arrow::File::Format

      # Default `WriterOptions` used by `#write_batches` and `#write_stream`.
      getter writer_options : WriterOptions

      # Creates a Vortex `Format` handler configured with `writer_options`.
      def initialize(@writer_options : WriterOptions = WriterOptions.new)
      end

      def name : String
        "vortex"
      end

      def file_extensions : Array(String)
        [".vortex", ".vtx"]
      end

      # Reads the Vortex EOF trailer, `Postscript`, `DType`, `LayoutNode`, and
      # `Footer` from `io` without reading column data segments.
      def read_metadata(io : IO) : FileMetadata
        Reader.read_metadata(io)
      end

      def open_stream(io : IO, options : Arrow::File::ReadOptions = Arrow::File::ReadOptions.new) : Arrow::BatchStream
        options.cancellation.try(&.check!)
        meta = Reader.read_metadata(io)
        full_schema = options.projection ? meta.lookup_schema : meta.schema
        col_indices = options.projection || (0...full_schema.size).to_a
        out_schema = meta.project_schema(col_indices)
        if empty = preflight_stream(full_schema, options)
          return empty
        end

        options.metrics.try(&.record_files_read)

        ranges = meta.chunk_ranges
        return Arrow::EmptyBatchStream.new(out_schema) if ranges.empty? || meta.num_rows <= 0_i64

        active_ranges = if options.predicates.empty?
                          ranges
                        else
                          filter_cols = Reader.collect_zone_predicate_cols(options.predicates, full_schema)
                          zone_maps = if filter_cols.empty?
                                        {} of Int32 => CachedZoneMap
                                      else
                                        found, missing = meta.lookup_cached_zone_maps(filter_cols)
                                        unless missing.empty?
                                          fresh = {} of Int32 => CachedZoneMap
                                          raw_maps = Reader.load_zone_maps(io, meta, missing, options.pool)
                                          begin
                                            raw_maps.each do |ci, zm|
                                              cz = zm.to_cached
                                              fresh[ci] = cz
                                              found[ci] = cz
                                            end
                                          ensure
                                            raw_maps.each_value(&.release)
                                          end
                                          meta.store_cached_zone_maps(missing, fresh)
                                        end
                                        found
                                      end

                          kept = Array({Int64, Int64}).new(ranges.size)
                          pruned = 0
                          ranges.each do |(rs, re)|
                            if ZonePruner.can_prune_range?(rs, re, zone_maps, full_schema, options.predicates)
                              pruned += 1
                            else
                              kept << {rs, re}
                            end
                          end
                          options.metrics.try { |m| m.record_row_groups_pruned(pruned) if pruned > 0 }
                          kept
                        end

        return Arrow::EmptyBatchStream.new(out_schema) if active_ranges.empty?

        inner = FileBatchStream.new(
          io,
          meta,
          out_schema,
          active_ranges,
          col_indices,
          options.pool,
          limit: options.limit,
          metrics: options.metrics,
        )
        Arrow::File::LimitedBatchStream.new(
          inner,
          limit: options.limit,
          cancellation: options.cancellation,
          metrics: options.metrics,
        )
      end

      def write_batches(io : IO, schema : Arrow::Schema, batches : Array(Arrow::RecordBatch)) : Nil
        Writer.write_batches(schema, batches, io, @writer_options)
      end

      def write_stream(io : IO, stream : Arrow::BatchStream) : Int64
        Writer.write_stream(stream, io, options: @writer_options)
      end
    end
  end
end

module Arrow
  module Vortex
    # A view of a remote object that holds the byte ranges a read is about to need, fetched
    # up front: nearby ranges in one request and the requests at the same time, instead of one
    # request after the other. Everything else is read from the wrapped IO.
    #
    # `Reader` wraps the `ObjectStore::RangeReadIO` it is given by itself.
    class RangeBlocks < IO
      # Most unneeded bytes between two ranges that are read to save a request.
      MAX_GAP = 256_i64 << 10
      # All unneeded bytes of a read together may make up a quarter of the needed ones, or this
      # much if that is more. So a read of ranges scattered over an object does not fetch it all.
      MAX_WASTE = 1_i64 << 20
      # Largest request made of several ranges.
      MAX_REQUEST = 8_i64 << 20
      # Most bytes held at a time; what exceeds them is read when it is needed.
      MAX_BYTES = 256_i64 << 20
      # Requests in flight at the same time.
      CONCURRENCY = 32

      @blocks : Array({Int64, Bytes})
      @pos = 0_i64

      # Fetches `ranges`, `{offset, length}` pairs, of the object behind `io`.
      def initialize(@io : ::ObjectStore::RangeReadIO, ranges : Array({Int64, Int64}))
        @blocks = fetch(RangeBlocks.coalesce(ranges, @io.size))
      end

      # Merges ranges that are close to each other: the smallest gaps first, until what is read
      # in vain reaches the limit (see `MAX_WASTE`). Drops ranges outside of an object of `size`
      # bytes and those that exceed `MAX_BYTES`.
      def self.coalesce(ranges : Array({Int64, Int64}), size : Int64) : Array({Int64, Int64})
        parts = [] of {Int64, Int64}
        inside = ranges.select { |offset, length| length > 0 && 0 <= offset <= size - length }
        inside.sort!.each do |offset, length|
          last = parts.last?
          if last && offset < last[0] + last[1]
            parts[-1] = {last[0], Math.max(last[1], offset + length - last[0])}
          else
            parts << {offset, length}
          end
        end

        widest = widest_gap(parts)
        merged = [] of {Int64, Int64}
        parts.each do |offset, length|
          if last = merged.last?
            total = offset + length - last[0]
            if offset - last[0] - last[1] <= widest && total <= MAX_REQUEST
              merged[-1] = {last[0], total}
              next
            end
          end
          merged << {offset, length}
        end
        budget = MAX_BYTES
        merged.select { |_, length| (budget -= length) >= 0 }
      end

      # The widest gap between `parts` that can be read along with all the narrower ones.
      private def self.widest_gap(parts : Array({Int64, Int64})) : Int64
        waste = Math.max(MAX_WASTE, parts.sum(&.[1]) // 4)
        gaps = [] of Int64
        parts.each_cons_pair do |(offset, length), (following, _)|
          gap = following - offset - length
          gaps << gap if 0 < gap <= MAX_GAP
        end
        widest = 0_i64
        # Gaps of the same size are all read or none of them.
        gaps.tally.to_a.sort!.each do |gap, count|
          break if (waste -= gap * count) < 0
          widest = gap
        end
        widest
      end

      # Returns the size of the object in bytes.
      def size : Int64
        @io.size
      end

      # Returns the `length` bytes at `offset` without copying them if they were fetched.
      def slice_at?(offset : Int64, length : Int32) : Bytes?
        at = @blocks.bsearch_index { |(start, data)| start + data.size > offset }
        return nil unless at
        start, data = @blocks[at]
        return nil if offset < start || offset + length > start + data.size
        data[(offset - start).to_i32, length]
      end

      def pos : Int64
        @pos
      end

      def seek(offset : Int, whence : IO::Seek = IO::Seek::Set) : Nil
        base = case whence
               in .set?     then 0_i64
               in .current? then @pos
               in .end?     then size
               end
        target = base + offset
        raise ArgumentError.new("Negative position #{target}") if target < 0
        @pos = target
      end

      def read(slice : Bytes) : Int32
        return 0 if slice.empty?
        block = @blocks.bsearch { |(start, data)| start + data.size > @pos }
        if block && block[0] <= @pos
          rest = block[1] + (@pos - block[0])
          count = Math.min(rest.size, slice.size)
          rest[0, count].copy_to(slice)
        else
          @io.seek(@pos, IO::Seek::Set)
          count = @io.read(slice)
        end
        @pos += count
        count
      end

      def write(slice : Bytes) : Nil
        raise IO::Error.new("RangeBlocks is read-only")
      end

      private def fetch(ranges : Array({Int64, Int64})) : Array({Int64, Bytes})
        store = @io.store
        path = @io.path
        found = Array(Bytes).new(ranges.size, Bytes.empty)
        if ranges.size == 1
          found[0] = store.get_range(path, *ranges[0])
        elsif ranges.size > 1
          failure = Atomic(Exception?).new(nil)
          following = Atomic(Int32).new(0)
          fibers = Math.min(CONCURRENCY, ranges.size)
          group = WaitGroup.new(fibers)
          fibers.times do
            spawn do
              while failure.get.nil? && (i = following.add(1)) < ranges.size
                found[i] = store.get_range(path, *ranges[i])
              end
            rescue ex
              failure.compare_and_set(nil, ex)
            ensure
              group.done
            end
          end
          group.wait
          failure.get.try { |ex| raise ex }
        end
        ranges.map_with_index { |(offset, _), i| {offset, found[i]} }.reject! { |_, data| data.empty? }
      end
    end

    module Reader
      # Bytes of the file end read at once to find the metadata.
      private TAIL_BYTES = 64_i64 << 10
      # Segment bytes a stream fetches ahead.
      READ_AHEAD_BYTES = 8_i64 << 20

      # Wraps the IO of a remote object into one that holds the end of the file. A small object
      # is left to the read-ahead of the IO itself, which covers all of it.
      private def with_tail(io : IO) : IO
        return io unless io.is_a?(::ObjectStore::RangeReadIO) && io.size > io.chunk_size
        RangeBlocks.new(io, [{io.size - TAIL_BYTES, TAIL_BYTES}].select { |offset, _| offset >= 0 })
      end

      # Wraps the IO of a remote object into one that holds the segments of rows
      # `[start_row, end_row)`, or of only the `rows` among them, of the columns `col_indices`.
      def prefetch(
        io : IO,
        metadata : FileMetadata,
        start_row : Int64,
        end_row : Int64,
        col_indices : Array(Int32),
        dict_cache : Hash(UInt64, Arrow::ColumnArray)? = nil,
        scan_ctx : ScanIOContext? = nil,
        rows : Array(Int64)? = nil,
      ) : IO
        return io unless io.is_a?(::ObjectStore::RangeReadIO)
        wanted = Wanted.new(metadata, dict_cache, scan_ctx, rows)
        wanted.add_columns(col_indices, start_row, end_row)
        hold(io, wanted.ranges)
      end

      # Like `#prefetch`, but for as many of `ranges`, starting with the one at `first`, as fit
      # into `READ_AHEAD_BYTES`. Also returns the index of the first range left out.
      # :nodoc:
      def prefetch_ahead(
        io : ::ObjectStore::RangeReadIO,
        metadata : FileMetadata,
        ranges : Array({Int64, Int64}),
        first : Int32,
        col_indices : Array(Int32),
        dict_cache : Hash(UInt64, Arrow::ColumnArray)?,
      ) : {IO, Int32}
        wanted = Wanted.new(metadata, dict_cache, nil, nil)
        i = first
        loop do
          wanted.add_columns(col_indices, *ranges[i])
          i += 1
          break if i >= ranges.size || wanted.bytes >= READ_AHEAD_BYTES
        end
        {hold(io, wanted.ranges), i}
      end

      private def prefetch_zone_maps(io : IO, metadata : FileMetadata, col_indices : Array(Int32)) : IO
        return io unless io.is_a?(::ObjectStore::RangeReadIO)
        wanted = Wanted.new(metadata, nil, nil, nil)
        col_indices.each do |ci|
          node = metadata.root_struct_field_layout?(ci) || next
          node = metadata.unwrap_wrapper(node, stop_at_zones: true)
          next unless metadata.layout_id(node).in?(LAYOUT_STATS, LAYOUT_ZONED, LAYOUT_ZONED_V2)
          node.children.each_with_index do |child, i|
            wanted.add(child, 0_i64, child.row_count.to_i64) if i > 0
          end
        end
        hold(io, wanted.ranges)
      end

      # A single small range is left to the read-ahead of the IO, which later reads profit from.
      private def hold(io : ::ObjectStore::RangeReadIO, ranges : Array({Int64, Int64})) : IO
        merged = RangeBlocks.coalesce(ranges, io.size)
        return io if merged.empty? || (merged.size == 1 && merged[0][1] <= io.chunk_size)
        RangeBlocks.new(io, merged)
      end

      # Collects the segments a read needs. Those that only decoding others can tell, like the
      # elements of a list layout, are left out.
      private class Wanted
        getter ranges = [] of {Int64, Int64}
        getter bytes = 0_i64
        @seen = Set(UInt32).new
        @rows : Array(Int64)?

        def initialize(
          @metadata : FileMetadata,
          @dict_cache : Hash(UInt64, Arrow::ColumnArray)?,
          @scan_ctx : ScanIOContext?,
          rows : Array(Int64)?,
        )
          @rows = rows.try(&.sort)
        end

        def add_columns(col_indices : Array(Int32), from : Int64, to : Int64) : Nil
          root = @metadata.unwrap_transparent(@metadata.layout)
          return add(root, from, to) unless @metadata.layout_id(root) == LAYOUT_STRUCT
          offset = 0
          if @metadata.dtype.nullable?
            offset = 1
            root.children[0]?.try { |validity| add(validity, from, to) }
          end
          col_indices.each { |ci| root.children[ci + offset]?.try { |node| add(node, from, to) } }
        end

        # Adds the segments of rows `[from, to)` of `node`, whose first row is row `base` of
        # the file.
        def add(node : LayoutNode, from : Int64, to : Int64, base : Int64? = 0_i64) : Nil
          to = Math.min(to, node.row_count.to_i64)
          return if to <= from
          if base && (rows = @rows)
            row = rows.bsearch { |r| r >= base + from }
            return unless row && row < base + to
          end
          if @metadata.transparent_wrapper?(node)
            return node.children[0]?.try { |child| add(child, from, to, base) }
          end
          case @metadata.layout_id(node)
          when LAYOUT_FLAT
            node.segments[0]?.try { |id| add_segment(id) }
          when LAYOUT_ZONED, LAYOUT_STATS
            node.children[0]?.try { |child| add(child, from, to, base) }
          when LAYOUT_CHUNKED
            start = 0_i64
            node.children.each do |child|
              count = child.row_count.to_i64
              if start < to && start + count > from
                add(child, Math.max(from - start, 0_i64), to - start, base.try(&.+(start)))
              end
              start += count
            end
          when LAYOUT_STRUCT, LAYOUT_VARIANT
            node.children.each { |child| add(child, from, to, base) }
          when LAYOUT_DICT
            node.children[0]?.try do |values|
              add(values, 0_i64, values.row_count.to_i64, nil) unless @dict_cache.try(&.has_key?(node.object_id))
            end
            node.children[1]?.try { |codes| add(codes, from, to, base) }
          when LAYOUT_LIST
            node.children[1]?.try { |offsets| add(offsets, from, to + 1, base) }
            node.children[2]?.try { |validity| add(validity, from, to, base) }
          end
        end

        private def add_segment(id : UInt32) : Nil
          return unless @seen.add?(id)
          return if @scan_ctx.try(&.cached?(id))
          spec = @metadata.footer.segment_specs[id.to_i64]? || return
          return if spec.length > Int32::MAX || spec.offset > Int64::MAX
          @ranges << {spec.offset.to_i64, spec.length.to_i64}
          @bytes += spec.length
        end
      end
    end
  end
end

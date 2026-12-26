module Arrow
  module Vortex
    module PcoCodec
      # Header of format version 4.0, which every Pco 1.x release reads.
      HEADER = Bytes[4, 0]
      # Numbers per chunk; each chunk has its own mode, delta order and bins.
      CHUNK_VALUES = 1 << 18
      # Numbers per page, the unit official readers slice by.
      PAGE_VALUES = 8192

      # One compressed chunk: its metadata, and for each page its number count and body.
      record EncodedChunk, meta : Bytes, pages : Array({Int32, Bytes}) do
        # Bytes the chunk occupies.
        def size : Int64
          pages.sum(meta.size.to_i64) { |_, body| body.size.to_i64 }
        end
      end

      # Compresses the `count` numbers of type `ptype` at `src` into wrapped Pco chunks, to be
      # read together with `HEADER`. Chooses among the Classic, IntMult, FloatMult and
      # FloatQuant modes and consecutive deltas of order 0 to 7 by their cost on a sample.
      def compress(ptype : PType, src : Pointer(UInt8), count : Int32) : Array(EncodedChunk)
        kind = if ptype.float?
                 Kind::Float
               elsif ptype.signed_int?
                 Kind::Signed
               else
                 Kind::Unsigned
               end
        case ptype.byte_width
        when 1 then compress_chunks(kind, src, count)
        when 2 then compress_chunks(kind, src.as(Pointer(UInt16)), count)
        when 4 then compress_chunks(kind, src.as(Pointer(UInt32)), count)
        else        compress_chunks(kind, src.as(Pointer(UInt64)), count)
        end
      end

      private def compress_chunks(kind : Kind, src : Pointer(L), count : Int32) : Array(EncodedChunk) forall L
        chunks = [] of EncodedChunk
        start = 0
        while start < count
          size = Math.min(CHUNK_VALUES, count - start)
          chunks << ChunkEncoder(L).new(kind, Slice.new(src + start, size, read_only: true)).encode
          start += size
        end
        chunks
      end

      # Little-endian bit writer.
      # :nodoc:
      class BitWriter
        @data : Bytes
        @size = 0
        @acc = 0_u64
        @used = 0

        def initialize(capacity : Int32 = 1024)
          @data = Bytes.new(capacity)
        end

        # Appends the low `count` (0 to 64) bits of `value`, which has no higher bits set.
        @[AlwaysInline]
        def write(value : UInt64, count : Int32) : Nil
          @acc |= value.unsafe_shl(@used)
          total = @used + count
          if total >= 64
            flush_word
            # Shifting in two steps keeps a shift by 64 defined as zero.
            @acc = value.unsafe_shr(63 - @used).unsafe_shr(1)
            total -= 64
          end
          @used = total
        end

        private def flush_word : Nil
          grow(8) if @size + 8 > @data.size
          (@data.to_unsafe + @size).as(Pointer(UInt64)).value = @acc
          @size += 8
        end

        private def grow(extra : Int32) : Nil
          bigger = Bytes.new(Math.max(@data.size * 2, @size + extra))
          @data[0, @size].copy_to(bigger)
          @data = bigger
        end

        # Pads the last byte with zeros and returns everything written.
        def finish : Bytes
          rest = (@used + 7) // 8
          grow(rest) if @size + rest > @data.size
          rest.times { |i| @data[@size + i] = @acc.unsafe_shr(8 * i).to_u8! }
          @data[0, @size + rest].dup
        end

        # Pads the last byte with zeros.
        def pad : Nil
          write(0_u64, -@used & 7)
        end
      end

      # A range of latents sharing one entropy coder symbol.
      # :nodoc:
      record Bin(L), lower : L, width : Int32, count : Int32

      # Splits sorted latents into the bins that store them in the fewest bits.
      # :nodoc:
      struct Binner(L)
        # Bits of the entropy coder table size assumed for the cost of a bin's metadata.
        TABLE_BITS = 10

        def self.width_field : Int32
          64 - (sizeof(L) * 8).to_u64.leading_zeros_count.to_i32
        end

        # Returns the bins and the estimated bits per latent and for the bins themselves.
        def self.bins(sorted : Slice(L), bins_log : Int32) : {Array(Bin(L)), Float64, Float64}
          return {[] of Bin(L), 0.0, 0.0} if sorted.empty?
          lows, highs, ends = histogram(sorted, bins_log)
          n = lows.size
          meta = (TABLE_BITS + sizeof(L) * 8 + width_field).to_f64
          total_log = Math.log2(sorted.size.to_f64)
          best = Array(Float64).new(n + 1, 0.0)
          from = Array(Int32).new(n + 1, 0)
          1.upto(n) do |j|
            high = highs.unsafe_fetch(j - 1)
            last = ends.unsafe_fetch(j - 1)
            cheapest = Float64::INFINITY
            i = j - 1
            while i >= 0
              count = last - (i == 0 ? 0 : ends.unsafe_fetch(i - 1))
              width = bit_length(high &- lows.unsafe_fetch(i))
              cost = best.unsafe_fetch(i) + meta + count * (width + total_log - Math.log2(count.to_f64))
              if cost < cheapest
                cheapest = cost
                from[j] = i
              end
              i -= 1
            end
            best[j] = cheapest
          end

          bins = [] of Bin(L)
          j = n
          while j > 0
            i = from[j]
            count = ends[j - 1] - (i == 0 ? 0 : ends[i - 1])
            bins << Bin(L).new(lows[i], bit_length(highs[j - 1] &- lows[i]), count)
            j = i
          end
          bins.reverse!
          {bins, best[n] - meta * bins.size, meta * bins.size}
        end

        # Splits `sorted` into about `2^bins_log` ranges that never divide equal latents.
        private def self.histogram(sorted : Slice(L), bins_log : Int32) : {Array(L), Array(L), Array(Int32)}
          lows = [] of L
          highs = [] of L
          ends = [] of Int32
          n = sorted.size
          step = Math.max(1, (n + (1 << bins_log) - 1) >> bins_log)
          start = 0
          while start < n
            stop = Math.min(start + step, n)
            value = sorted.unsafe_fetch(stop - 1)
            first = sorted[start, stop - start].bsearch_index { |v| v >= value }.not_nil! + start
            if first > start && stop < n && sorted.unsafe_fetch(stop) == value
              stop = first # a run crossing the boundary starts a bin of its own
            else
              rest = sorted[stop..].bsearch_index { |v| v > value }
              stop = rest ? stop + rest : n
            end
            lows << sorted.unsafe_fetch(start)
            highs << sorted.unsafe_fetch(stop - 1)
            ends << stop
            start = stop
          end
          {lows, highs, ends}
        end

        @[AlwaysInline]
        def self.bit_length(v : L) : Int32
          sizeof(L) * 8 - v.leading_zeros_count.to_i32
        end
      end

      # Bins and entropy coder tables of one latent variable of a chunk.
      # :nodoc:
      class LatentEncoder(L)
        # Largest table in use; the format allows 14.
        MAX_SIZE_LOG = 12

        @size_log = 0
        @bins : Array(Bin(L))
        @lowers : Slice(L)
        @weights : Slice(UInt32)
        # Per symbol: fewest bits to shift out, the state from which one more is needed, and
        # where its next states start, offset by its weight.
        @renorm : Slice(Int32)
        @cutoff : Slice(UInt32)
        @start : Slice(Int32)
        @next : Slice(UInt16)

        def initialize(sorted : Slice(L), bins_log : Int32)
          @bins = Binner(L).bins(sorted, bins_log)[0]
          n = @bins.size
          @lowers = Slice(L).new(n) { |i| @bins[i].lower }
          @weights = n > 1 ? quantize_weights(sorted.size) : Slice(UInt32).new(n, 1_u32)
          @renorm = Slice(Int32).new(n, 0)
          @cutoff = Slice(UInt32).new(n, 0_u32)
          @start = Slice(Int32).new(n, 0)
          @next = Slice(UInt16).new(1 << @size_log, 0_u16)
          build_table if n > 1
        end

        # Scales the bin counts to positive weights that sum to a power of two: the smallest
        # one that compresses about as well as larger ones, since small tables decode faster.
        private def quantize_weights(total : Int32) : Slice(UInt32)
          smallest = ceil_log2(@bins.size)
          largest = Math.max(smallest, Math.min(MAX_SIZE_LOG, ceil_log2(total)))
          options = (smallest..largest).map do |size_log|
            weights = scale_weights(total, size_log)
            {size_log, weights, coded_bits(weights, size_log)}
          end
          limit = options.min_of(&.[2]) * 1.001
          @size_log, weights, _ = options.find!(&.[2].<=(limit))
          while @size_log > 0 && weights.all?(&.even?)
            weights.map!(&.>>(1))
            @size_log -= 1
          end
          weights
        end

        # Bits all latents take, offsets included, with a table of these weights.
        private def coded_bits(weights : Slice(UInt32), size_log : Int32) : Float64
          bits = (weights.size * size_log).to_f64
          weights.each_with_index do |weight, i|
            bits += @bins[i].count * (@bins[i].width + size_log - Math.log2(weight.to_f64))
          end
          bits
        end

        private def scale_weights(total : Int32, size_log : Int32) : Slice(UInt32)
          n = @bins.size
          size = 1_i64 << size_log
          weights = Slice(UInt32).new(n) do |i|
            Math.max(1_i64, (@bins[i].count.to_i64 * size + total // 2) // total).to_u32
          end
          excess = weights.sum(0_i64) - size
          return weights if excess == 0
          order = Array.new(n, &.itself).sort_by! { |i| -weights[i].to_i64 }
          while excess != 0
            order.each do |i|
              break if excess == 0
              step = Math.max(weights[i].to_i64 // 8, 1_i64)
              if excess > 0
                step = Math.min(Math.min(excess, step), weights[i].to_i64 - 1)
                weights[i] -= step.to_u32
                excess -= step
              else
                step = Math.min(-excess, step)
                weights[i] += step.to_u32
                excess += step
              end
            end
          end
          weights
        end

        private def ceil_log2(v : Int32) : Int32
          v <= 1 ? 0 : 32 - (v - 1).to_u32.leading_zeros_count.to_i32
        end

        private def build_table : Nil
          size = 1 << @size_log
          offset = 0
          @weights.each_with_index do |weight, i|
            @renorm[i] = @size_log - (31 - (weight * 2 - 1).leading_zeros_count.to_i32)
            @cutoff[i] = (weight * 2) << @renorm[i]
            @start[i] = offset - weight.to_i32
            offset += weight.to_i32
          end
          symbols = Slice(UInt16).new(size, 0_u16)
          PcoCodec.spread_symbols(@weights, symbols)
          filled = Slice(Int32).new(@weights.size) { |i| @start[i] + @weights[i].to_i32 }
          size.times do |state|
            symbol = symbols[state]
            @next[filled[symbol]] = state.to_u16
            filled[symbol] += 1
          end
        end

        def write_meta(sink : BitWriter) : Nil
          sink.write(@size_log.to_u64, 4)
          sink.write(@bins.size.to_u64, 15)
          @bins.each_with_index do |bin, i|
            sink.write(@weights[i].to_u64 - 1, @size_log)
            sink.write(bin.lower.to_u64, sizeof(L) * 8)
            sink.write(bin.width.to_u64, Binner(L).width_field)
          end
        end

        # Prepares a page of `latents`: assigns bins and runs the entropy coder backwards.
        def start_page(latents : Slice(L)) : Page(L)
          page = Page(L).new(latents)
          return page if @bins.size <= 1
          bins = @bins.size
          lowers = @lowers.to_unsafe
          symbols = page.symbols.to_unsafe
          values = latents.to_unsafe
          latents.size.times do |i|
            v = values[i]
            low = 0
            span = bins
            while span > 1
              half = span >> 1
              low += half if lowers[low + half] <= v
              span -= half
            end
            symbols[i] = low.to_u16!
          end

          size = 1_u32 << @size_log
          states = StaticArray(UInt32, INTERLEAVING).new(size)
          codes = page.codes.to_unsafe
          i = latents.size - 1
          while i >= 0
            state = states.to_unsafe + (i & (INTERLEAVING - 1))
            x = state.value
            symbol = symbols[i]
            shift = @renorm.to_unsafe[symbol]
            shift += 1 if x >= @cutoff.to_unsafe[symbol]
            codes[i] = Code.new((x & (1_u32.unsafe_shl(shift) &- 1)).to_u16!, shift.to_u8!)
            state.value = size + @next.to_unsafe[@start.to_unsafe[symbol] + x.unsafe_shr(shift).to_i32!]
            i -= 1
          end
          page.states = states.map { |state| state - size }
          page
        end

        def write_states(page : Page(L), sink : BitWriter) : Nil
          page.states.each { |x| sink.write(x.to_u64, @size_log) }
        end

        # Writes the latents of one batch, starting at `from`.
        def write_batch(page : Page(L), from : Int32, sink : BitWriter) : Nil
          to = Math.min(from + BATCH, page.latents.size)
          return if from >= to
          latents = page.latents.to_unsafe
          if @bins.size <= 1
            bin = @bins[0]
            return if bin.width == 0
            from.upto(to - 1) { |i| sink.write((latents[i] &- bin.lower).to_u64, bin.width) }
            return
          end
          codes = page.codes.to_unsafe
          from.upto(to - 1) { |i| sink.write(codes[i].value.to_u64, codes[i].bits.to_i32) }
          symbols = page.symbols.to_unsafe
          from.upto(to - 1) do |i|
            bin = @bins.unsafe_fetch(symbols[i])
            sink.write((latents[i] &- bin.lower).to_u64, bin.width)
          end
        end
      end

      # Bits one entropy coder step shifts out.
      # :nodoc:
      record Code, value : UInt16, bits : UInt8

      # Entropy coder output for one latent variable of a page.
      # :nodoc:
      class Page(L)
        getter latents : Slice(L)
        getter symbols : Slice(UInt16)
        getter codes : Slice(Code)
        property states = StaticArray(UInt32, INTERLEAVING).new(0_u32)

        def initialize(@latents)
          @symbols = Slice(UInt16).new(@latents.size, 0_u16)
          @codes = Slice(Code).new(@latents.size, Code.new(0_u16, 0_u8))
        end
      end

      # Assigns the entropy coder states to symbols, in proportion to their weights.
      # :nodoc:
      def spread_symbols(weights : Slice(UInt32), symbols : Slice(UInt16)) : Nil
        size = symbols.size
        stride = (3 * size) // 5
        stride += 1 if stride.even?
        step = 0_u32
        weights.each_with_index do |weight, symbol|
          weight.times do
            symbols[((stride.to_u32 &* step) & (size - 1)).to_i32] = symbol.to_u16
            step += 1
          end
        end
      end

      # A mode with its parameter: the multiplier's bits, or the number of quantized bits.
      # :nodoc:
      record Plan(L), mode : Mode, base : L = L.zero

      # Compresses one chunk of numbers whose latents are of type `L`.
      # :nodoc:
      class ChunkEncoder(L)
        # Largest delta order the format allows.
        MAX_ORDER = 7
        # Numbers the mode and delta order are chosen by, in runs of adjacent ones.
        SAMPLE     = 4096
        SAMPLE_RUN =  256
        BINS_LOG   =    8

        def initialize(@kind : Kind, @numbers : Slice(L))
        end

        @[AlwaysInline]
        private def bit_size : Int32
          sizeof(L) * 8
        end

        @[AlwaysInline]
        private def mid : L
          L.new(1).unsafe_shl(bit_size - 1)
        end

        def encode : EncodedChunk
          plan, order = choose
          n = @numbers.size
          primary = Slice(L).new(n, L.zero)
          secondary = plan.mode.classic? ? Slice(L).empty : Slice(L).new(n, L.zero)
          split(plan, @numbers, primary, secondary)

          # Every page starts its deltas afresh.
          page_sizes = [] of Int32
          moments = [] of StaticArray(L, 7)
          stored = 0
          start = 0
          while start < n
            size = Math.min(PAGE_VALUES, n - start)
            page = primary[start, size]
            moments << take_deltas(page, order)
            kept = Math.max(size - order, 0)
            page[0, kept].move_to(primary[stored, kept])
            page_sizes << size
            stored += kept
            start += size
          end

          bins_log = (31 - n.leading_zeros_count.to_i32 - 4).clamp(0, BINS_LOG)
          first = LatentEncoder(L).new(primary[0, stored].dup.sort!, bins_log)
          second = LatentEncoder(L).new(secondary.dup.sort!, bins_log) unless plan.mode.classic?

          pages = [] of {Int32, Bytes}
          start = 0
          from = 0
          page_sizes.each_with_index do |page_size, i|
            kept = Math.max(page_size - order, 0)
            page = first.start_page(primary[from, kept])
            page2 = second.try(&.start_page(secondary[start, page_size]))
            sink = BitWriter.new(page_size * sizeof(L) // 2 + 64)
            order.times { |k| sink.write(moments[i][k].to_u64, bit_size) }
            first.write_states(page, sink)
            second.write_states(page2, sink) if second && page2
            sink.pad
            batch = 0
            while batch < page_size
              first.write_batch(page, batch, sink)
              second.write_batch(page2, batch, sink) if second && page2
              batch += BATCH
            end
            pages << {page_size, sink.finish}
            start += page_size
            from += kept
          end
          EncodedChunk.new(write_meta(plan, order, first, second), pages)
        end

        private def write_meta(plan : Plan(L), order : Int32, first : LatentEncoder(L), second : LatentEncoder(L)?) : Bytes
          sink = BitWriter.new
          sink.write(plan.mode.value.to_u64, 4)
          case plan.mode
          when .int_mult?    then sink.write(plan.base.to_u64, bit_size)
          when .float_mult?  then sink.write(to_ordered(plan.base).to_u64, bit_size)
          when .float_quant? then sink.write(plan.base.to_u64, 8)
          end
          if order == 0
            sink.write(0_u64, 4)
          else
            sink.write(1_u64, 4)
            sink.write(order.to_u64, 3)
            sink.write(0_u64, 1) # the secondary latents have no deltas
          end
          first.write_meta(sink)
          second.try(&.write_meta(sink))
          sink.finish
        end

        # Replaces `values` by their deltas of `order`, which leaves that many fewer of them,
        # and returns the leading value of every pass.
        private def take_deltas(values : Slice(L), order : Int32) : StaticArray(L, 7)
          moments = StaticArray(L, 7).new(L.zero)
          size = values.size
          p = values.to_unsafe
          order.times do |k|
            break if size == 0
            moments[k] = p[0]
            size -= 1
            size.times { |i| p[i] = p[i + 1] &- p[i] }
          end
          size.times { |i| p[i] = p[i] &+ mid } if order > 0
          moments
        end

        # ---------------------------------------------------------------------
        # Choice of mode and delta order
        # ---------------------------------------------------------------------

        private def choose : {Plan(L), Int32}
          runs = sample_runs
          sample = Slice(L).new(runs.sum(&.size), L.zero)
          offset = 0
          runs.each do |run|
            run.copy_to(sample[offset, run.size])
            offset += run.size
          end

          best = {Plan(L).new(Mode::Classic), 0}
          best_cost = Float64::INFINITY
          candidates(sample).each do |plan|
            primary = Slice(L).new(sample.size, L.zero)
            secondary = plan.mode.classic? ? Slice(L).empty : Slice(L).new(sample.size, L.zero)
            split(plan, sample, primary, secondary)
            second_cost = secondary.empty? ? 0.0 : cost(secondary)
            next if second_cost >= best_cost
            previous = Float64::INFINITY
            (0..MAX_ORDER).each do |order|
              total = second_cost + delta_cost(primary, runs, order) + order * bit_size * (@numbers.size // PAGE_VALUES + 1)
              if total < best_cost
                best_cost = total
                best = {plan, order}
              end
              break if total > previous
              previous = total
            end
          end
          best
        end

        private def sample_runs : Array(Slice(L))
          n = @numbers.size
          return [@numbers] if n <= SAMPLE
          count = SAMPLE // SAMPLE_RUN
          Array.new(count) do |i|
            @numbers[((n - SAMPLE_RUN).to_i64 * i // (count - 1)).to_i32, SAMPLE_RUN]
          end
        end

        private def delta_cost(primary : Slice(L), runs : Array(Slice(L)), order : Int32) : Float64
          return cost(primary) if order == 0
          deltas = primary.dup
          offset = 0
          kept = 0
          runs.each do |run|
            part = deltas[offset, run.size]
            take_deltas(part, order)
            size = Math.max(run.size - order, 0)
            part[0, size].move_to(deltas[kept, size])
            offset += run.size
            kept += size
          end
          return 0.0 if kept == 0
          cost(deltas[0, kept])
        end

        # Estimated bits for the whole chunk if all of it looks like `latents`.
        private def cost(latents : Slice(L)) : Float64
          _, bits, meta = Binner(L).bins(latents.dup.sort!, 6)
          bits * @numbers.size / latents.size + meta
        end

        private def candidates(sample : Slice(L)) : Array(Plan(L))
          plans = [Plan(L).new(Mode::Classic)]
          if @kind.float?
            {% if L == UInt32 %}
              float_mult_bases(sample, Float32).each { |base| plans << Plan(L).new(Mode::FloatMult, base.unsafe_as(L)) }
            {% elsif L == UInt64 %}
              float_mult_bases(sample, Float64).each { |base| plans << Plan(L).new(Mode::FloatMult, base.unsafe_as(L)) }
            {% end %}
            bits = quantized_bits(sample)
            plans << Plan(L).new(Mode::FloatQuant, L.new(bits)) if bits >= 4
          else
            int_mult_bases(sample).each { |base| plans << Plan(L).new(Mode::IntMult, base) }
          end
          plans
        end

        # The most common greatest common divisors of the distances in triples of numbers.
        private def int_mult_bases(sample : Slice(L)) : Array(L)
          tally = Hash(L, Int32).new(0)
          triples = 0
          each_triple(sample) do |a, b, c|
            x, y = to_ordered(a), to_ordered(b)
            z = to_ordered(c)
            gcd = gcd(distance(x, y), distance(y, z))
            next if gcd == 0
            triples += 1
            tally[gcd] += 1 if gcd > 1
          end
          tally.to_a.select! { |_, count| count * 20 > triples }.sort_by! { |_, count| -count }.first(3).map(&.[0])
        end

        # Yields triples of numbers from across the sample.
        private def each_triple(sample : Slice(L), & : L, L, L ->) : Nil
          n = sample.size
          return if n < 3
          count = Math.min(n // 3, 512)
          count.times do |i|
            at = i * 3 * (n // (count * 3))
            step = n // (count * 3)
            yield sample[at], sample[at + step], sample[at + 2 * step]
          end
        end

        private def distance(a : L, b : L) : L
          a > b ? a &- b : b &- a
        end

        private def gcd(a : L, b : L) : L
          while b != 0
            a, b = b, a.unsafe_mod(b)
          end
          a
        end

        # Low bits that are zero in nearly all numbers.
        private def quantized_bits(sample : Slice(L)) : Int32
          return 0 if sample.empty?
          max = {% if L == UInt16 %} 10 {% elsif L == UInt32 %} 23 {% elsif L == UInt64 %} 52 {% else %} 0 {% end %}
          zeros = Slice(Int32).new(sample.size) { |i| Math.min(sample[i].trailing_zeros_count.to_i32, max) }
          zeros.sort!
          zeros[sample.size // 20]
        end

        # Multipliers the numbers seem to be integral multiples of.
        private def float_mult_bases(sample : Slice(L), float : F.class) : Array(F) forall F
          bases = [] of F
          values = [] of F
          sample.each do |bits|
            v = bits.unsafe_as(F)
            values << v.abs if v.finite? && v != 0
          end
          return bases if values.size * 2 < sample.size
          digits = F == Float32 ? 7 : 15

          # Decimal fractions: the digits after the point that most numbers need, give or take
          # the rounding of arithmetic done on them.
          sorted = values.sort
          tolerance = sorted[sorted.size // 2].to_f64 * (F == Float32 ? 2.0 ** -21 : 2.0 ** -48)
          needed = [] of Int32
          values.each do |v|
            scale = 1.0
            (0..digits).each do |e|
              if ((v.to_f64 * scale).round / scale - v).abs <= tolerance
                needed << e
                break
              end
              scale *= 10
            end
          end
          if needed.size * 10 >= values.size * 8
            needed.sort!
            exponent = needed[needed.size * 95 // 100]
            bases << F.new(1.0 / 10.0 ** exponent)
          end

          # Other multiples: the most common approximate common divisor of pairs.
          epsilon = F == Float32 ? 2.0 ** -20 : 2.0 ** -46
          divisors = [] of Float64
          pairs = Math.min(values.size // 2, 512)
          pairs.times do |i|
            a = values[2 * i].to_f64
            b = values[2 * i + 1].to_f64
            limit = Math.max(a, b) * epsilon
            while b > limit
              a, b = b, a.remainder(b)
              b = 0.0 if a - b <= limit
            end
            divisors << a if a > limit * 16
          end
          unless divisors.empty?
            divisors.sort!
            # Most pairs share no factor besides the base; the others have larger divisors.
            base = divisors[divisors.size // 4]
            near = divisors.select { |d| (d - base).abs <= base * 0.01 }
            base = near.sum / near.size
            # Refine by the largest multiples, which determine the base best.
            exact = values.map(&.to_f64).select! { |v| v < base * 2.0 ** 40 }.sort!.last(64).compact_map do |v|
              k = (v / base).round
              v / k if k > 0 && (v / k - base).abs <= base * 1e-3
            end
            base = exact.sort![exact.size // 2] unless exact.empty?
            inverse = 1.0 / base
            base = 1.0 / inverse.round if inverse > 1.5 && (inverse - inverse.round).abs < inverse * epsilon
            bases << F.new(base)
          end
          bases.select! { |b| b.finite? && b > 0 }.uniq!
        end

        # ---------------------------------------------------------------------
        # Numbers to latents
        # ---------------------------------------------------------------------

        private def split(plan : Plan(L), numbers : Slice(L), primary : Slice(L), secondary : Slice(L)) : Nil
          n = numbers.size
          src = numbers.to_unsafe
          a = primary.to_unsafe
          b = secondary.to_unsafe
          base = plan.base
          case plan.mode
          when .int_mult?
            n.times do |i|
              v = to_ordered(src[i])
              quotient = v.unsafe_div(base)
              a[i] = quotient
              b[i] = v &- quotient &* base
            end
          when .float_mult?
            {% if L == UInt32 %}
              split_float_mult(base.unsafe_as(Float32), src, a, b, n)
            {% elsif L == UInt64 %}
              split_float_mult(base.unsafe_as(Float64), src, a, b, n)
            {% end %}
          when .float_quant?
            mask = L.new(1).unsafe_shl(base) &- 1
            n.times do |i|
              a[i] = to_ordered(src[i]).unsafe_shr(base)
              b[i] = src[i] & mask
            end
          else
            n.times { |i| a[i] = to_ordered(src[i]) }
          end
        end

        private def split_float_mult(base : F, src : Pointer(L), a : Pointer(L), b : Pointer(L), n : Int32) : Nil forall F
          exact = F == Float32 ? L.new(1_u32 << 24) : L.new(1_u64 << 53)
          pattern = (F == Float32 ? 2.0_f32 ** 24 : 2.0 ** 53).unsafe_as(L)
          n.times do |i|
            v = src[i].unsafe_as(F)
            # NaNs do not survive arithmetic bit by bit: store them as a distance from zero.
            multiple = v.nan? ? F.zero : (v / base).round
            magnitude = multiple.abs
            latent = magnitude < F.new(exact) ? L.new!(magnitude) : magnitude.unsafe_as(L) &- pattern &+ exact
            negative = multiple.unsafe_as(L) >= mid
            a[i] = negative ? ~(latent | mid) : latent | mid
            b[i] = to_ordered(src[i]) &- to_ordered((multiple * base).unsafe_as(L)) &+ mid
          end
        end

        # Maps a number's bits so that latents sort like the numbers.
        @[AlwaysInline]
        private def to_ordered(bits : L) : L
          case @kind
          in .unsigned? then bits
          in .signed?   then bits ^ mid
          in .float?    then bits ^ ((L.zero &- bits.unsafe_shr(bit_size - 1)) | mid)
          end
        end
      end
    end
  end
end

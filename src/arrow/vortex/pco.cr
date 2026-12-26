module Arrow
  module Vortex
    # Pure-Crystal codec for Pco (Pcodec) wrapped chunks and pages. The decoder reads versions
    # 0 to 4: every number type, mode (Classic, IntMult, FloatMult, FloatQuant, Dict) and
    # delta encoding (none, Consecutive, Lookback, Conv1).
    #
    # Pages carry no checksum, so a flipped offset bit is simply another valid page. All
    # redundancy the format does have is verified: bounds, bin tables, final entropy coder
    # states, latents outside the range their mode allows, zero padding and trailing bytes.
    module PcoCodec
      extend self

      # Numbers per batch, fixed by the format.
      BATCH = 256
      # Entropy coder states that are interleaved in one stream.
      INTERLEAVING = 4
      # Largest number of values the format allows in one chunk.
      MAX_CHUNK_VALUES = 1 << 24
      # Zero bytes kept after every input, more than one batch of one latent variable can
      # read past the end before its bounds are checked.
      PADDING = 4096

      # How latents map to numbers of the column type.
      # :nodoc:
      enum Kind
        Unsigned
        Signed
        Float
      end

      # :nodoc:
      enum Mode
        Classic
        IntMult
        FloatMult
        FloatQuant
        Dict
      end

      # Decompresses Pco-encoded chunks and pages for `ptype` into a contiguous
      # little-endian byte buffer of `total_values * ptype.byte_width` bytes.
      def decompress(
        ptype : PType,
        header : Bytes,
        chunk_metas : Array(Bytes),
        chunk_page_counts : Array(UInt32),
        pages : Array(Bytes),
        page_n_values : Array(UInt32),
        total_values : Int32,
      ) : Bytes
        dst = Bytes.new(total_values.to_i64 * ptype.byte_width)
        decompress_into(ptype, header, chunk_metas, chunk_page_counts, pages, page_n_values, total_values, dst.to_unsafe)
        dst
      end

      # Like `#decompress`, but writes the `total_values` numbers to `dst`.
      def decompress_into(
        ptype : PType,
        header : Bytes,
        chunk_metas : Array(Bytes),
        chunk_page_counts : Array(UInt32),
        pages : Array(Bytes),
        page_n_values : Array(UInt32),
        total_values : Int32,
        dst : Pointer(UInt8),
      ) : Nil
        return if total_values == 0
        kind = if ptype.float?
                 Kind::Float
               elsif ptype.signed_int?
                 Kind::Signed
               else
                 Kind::Unsigned
               end
        case ptype.byte_width
        when 1 then decode_chunks(UInt8, kind, header, chunk_metas, chunk_page_counts, pages, page_n_values, total_values, dst.as(Pointer(UInt8)))
        when 2 then decode_chunks(UInt16, kind, header, chunk_metas, chunk_page_counts, pages, page_n_values, total_values, dst.as(Pointer(UInt16)))
        when 4 then decode_chunks(UInt32, kind, header, chunk_metas, chunk_page_counts, pages, page_n_values, total_values, dst.as(Pointer(UInt32)))
        else        decode_chunks(UInt64, kind, header, chunk_metas, chunk_page_counts, pages, page_n_values, total_values, dst.as(Pointer(UInt64)))
        end
      end

      private def decode_chunks(
        t : L.class, kind : Kind, header : Bytes, chunk_metas : Array(Bytes), chunk_page_counts : Array(UInt32),
        pages : Array(Bytes), page_n_values : Array(UInt32), total_values : Int32, dst : Pointer(L),
      ) : Nil forall L
        raise Error.new("Pco chunk count mismatch") if chunk_metas.size != chunk_page_counts.size
        raise Error.new("Pco page count mismatch") if pages.size != page_n_values.size || chunk_page_counts.sum(0_i64, &.to_i64) != pages.size
        raise Error.new("Pco pages do not hold #{total_values} values") if page_n_values.sum(0_i64, &.to_i64) != total_values
        major = format_version(header)
        page = 0
        written = 0
        chunk_metas.each_with_index do |meta, ci|
          chunk = Chunk(L).new(meta, major, kind)
          raise Error.new("Pco chunk metadata has #{meta.size - chunk.byte_size} trailing bytes") if chunk.byte_size != meta.size
          in_chunk = 0_i64
          chunk_page_counts[ci].times do
            n = page_n_values[page].to_i32
            in_chunk += n
            raise Error.new("Pco chunk holds more than #{MAX_CHUNK_VALUES} values") if in_chunk > MAX_CHUNK_VALUES
            used = chunk.read_page(pages[page], n, dst + written)
            raise Error.new("Pco page has #{pages[page].size - used} trailing bytes") if used != pages[page].size
            written += n
            page += 1
          end
        end
      end

      # Validates the format version in `header` and returns its major number.
      # :nodoc:
      def format_version(header : Bytes) : UInt8
        major = header[0]? || raise Error.new("Pco header is empty")
        raise UnsupportedError.new("Unsupported Pco format version #{major}") if major > 4
        size = major >= 4 ? 2 : 1
        raise Error.new("Pco header holds #{header.size} bytes, expected #{size}") if header.size != size
        major
      end

      # :nodoc:
      @[AlwaysInline]
      def f16_to_f32(h : UInt16) : Float32
        sign = (h & 0x8000).to_u32 << 16
        exp = (h >> 10) & 0x1F
        frac = (h & 0x3FF).to_u32
        bits = if exp == 0x1F
                 # Conversion quiets NaNs.
                 0x7F800000_u32 | (frac << 13) | (frac == 0 ? 0_u32 : 0x400000_u32)
               elsif exp != 0
                 ((exp.to_u32 + 112) << 23) | (frac << 13)
               else
                 (frac.to_f32 * 2.0_f32 ** -24).unsafe_as(UInt32)
               end
        (sign | bits).unsafe_as(Float32)
      end

      # Rounds to the nearest half-precision float, ties to even.
      # :nodoc:
      @[AlwaysInline]
      def f32_to_f16(f : Float32) : UInt16
        bits = f.unsafe_as(UInt32)
        sign = ((bits >> 16) & 0x8000).to_u16
        abs = bits & 0x7FFFFFFF
        half = if abs > 0x7F800000
                 0x7E00_u16 | ((abs >> 13) & 0x3FF).to_u16
               elsif abs >= 0x477FF000 # rounds to 65536 or more
                 0x7C00_u16
               elsif abs >= 0x38800000
                 scaled = abs - (112_u32 << 23)
                 ((scaled + 0xFFF + ((scaled >> 13) & 1)) >> 13).to_u16
               else
                 # Subnormal result: let the FPU round to a multiple of 2^-24.
                 ((abs.unsafe_as(Float32) + 0.5_f32).unsafe_as(UInt32) &- 0.5_f32.unsafe_as(UInt32)).to_u16!
               end
        sign | half
      end

      # Little-endian bit cursor over a zero-padded copy of its input.
      # :nodoc:
      class Bits
        getter data : Pointer(UInt8)
        property pos : Int64 = 0_i64
        getter limit : Int64
        @buffer : Bytes

        def initialize(src : Bytes)
          @buffer = Bytes.new(src.size + PADDING)
          src.copy_to(@buffer)
          @data = @buffer.to_unsafe
          @limit = src.size.to_i64 * 8
        end

        # Reads `count` (0 to 64) bits.
        def read(count : Int32) : UInt64
          need(count.to_i64)
          v = Bits.fetch_wide(@data, @pos, count)
          @pos += count
          v
        end

        def need(count : Int64) : Nil
          raise Error.new("Pco data ends after #{@limit // 8} bytes") if count > @limit - @pos
        end

        def check : Nil
          need(0_i64)
        end

        # Skips to the next byte boundary, over bits that must be zero.
        def finish_byte : Nil
          check
          rest = (-@pos & 7).to_i32
          raise Error.new("Pco padding bits are not zero") if rest > 0 && read(rest) != 0
        end

        @[AlwaysInline]
        def self.mask(count : Int32) : UInt64
          half = count >> 1
          1_u64.unsafe_shl(half).unsafe_shl(count - half) &- 1
        end

        # At most 56 bits.
        @[AlwaysInline]
        def self.fetch(data : Pointer(UInt8), pos : Int64, count : Int32) : UInt64
          (data + (pos >> 3)).as(Pointer(UInt64)).value.unsafe_shr(pos & 7) & (1_u64.unsafe_shl(count) &- 1)
        end

        # At most 64 bits.
        @[AlwaysInline]
        def self.fetch_wide(data : Pointer(UInt8), pos : Int64, count : Int32) : UInt64
          shift = pos & 7
          low = (data + (pos >> 3)).as(Pointer(UInt64)).value.unsafe_shr(shift)
          high = (data + (pos >> 3) + 7).as(Pointer(UInt64)).value.unsafe_shl(56 - shift)
          (low | high) & mask(count)
        end
      end

      # How one latent variable was delta encoded.
      # :nodoc:
      record Delta,
        kind : Symbol = :none,
        state_n : Int32 = 0,
        window_n : Int64 = 0_i64,
        quantization : Int32 = 0,
        bias : Int64 = 0_i64,
        weights : Array(Int64) = [] of Int64

      # Decode table entry of one entropy coder state.
      # :nodoc:
      struct Node
        getter next_base : UInt16
        getter offset_bits : UInt8
        getter bits : UInt8

        def initialize(@next_base, @offset_bits, @bits)
        end
      end

      # One latent variable (delta, primary or secondary) of a chunk, with its page state.
      # :nodoc:
      class LatentVar(L)
        getter delta : Delta
        @size_log : Int32
        @n_bins : Int32
        @nodes : Slice(Node)
        @lowers : Slice(L)
        @max_offset_bits = 0
        @states = StaticArray(UInt32, INTERLEAVING).new(0_u32)
        @moments : Slice(L)
        # Values decoded so far, behind the page's stored state (Lookback only).
        @history = Slice(L).empty
        @done = 0

        def self.mid : L
          L.new(1).unsafe_shl((sizeof(L) * 8) - 1)
        end

        def initialize(bits : Bits, @delta : Delta)
          @size_log = bits.read(4).to_i32
          @n_bins = bits.read(15).to_i32
          raise Error.new("Pco entropy coder table of 2^#{@size_log} states is invalid for #{@n_bins} bins") if @size_log > 14 || (1 << @size_log) < @n_bins || (@n_bins <= 1 && @size_log > 0)
          offset_width = 64 - ((sizeof(L) * 8).to_u64.leading_zeros_count).to_i32
          bits.need(@n_bins.to_i64 * (@size_log + (sizeof(L) * 8) + offset_width))

          weights = Slice(UInt32).new(@n_bins, 1_u32)
          lowers = Slice(L).new(@n_bins, L.zero)
          widths = Slice(UInt8).new(@n_bins, 0_u8)
          total = 0_i64
          @n_bins.times do |i|
            weights[i] = bits.read(@size_log).to_u32 + 1
            total += weights[i]
            lowers[i] = L.new!(bits.read(sizeof(L) * 8))
            width = bits.read(offset_width).to_i32
            raise Error.new("Pco bin of #{width} offset bits exceeds its #{(sizeof(L) * 8)}-bit type") if width > (sizeof(L) * 8)
            widths[i] = width.to_u8
            @max_offset_bits = width if width > @max_offset_bits
          end
          table_size = 1 << @size_log
          raise Error.new("Pco bin weights sum to #{total}, expected #{table_size}") if @n_bins > 0 && total != table_size
          if @delta.kind == :lookbacks
            raise Error.new("Pco lookback bin lies outside its window") if lowers.any? { |low| low < 1 || low > @delta.window_n }
          end

          @nodes = Slice(Node).new(table_size, Node.new(0_u16, 0_u8, 0_u8))
          @lowers = Slice(L).new(table_size, L.zero)
          fill_table(table_size, weights, lowers, widths)
          @moments = Slice(L).new(@delta.kind == :lookback ? 0 : @delta.state_n, L.zero)
        end

        private def fill_table(table_size : Int32, weights : Slice(UInt32), lowers : Slice(L), widths : Slice(UInt8)) : Nil
          return if @n_bins == 0
          symbols = Slice(UInt16).new(table_size, 0_u16)
          PcoCodec.spread_symbols(weights, symbols)
          table_size.times do |i|
            symbol = symbols[i]
            x = weights[symbol]
            weights[symbol] = x + 1
            read = x.leading_zeros_count.to_i32 - table_size.leading_zeros_count.to_i32
            @nodes[i] = Node.new(((x << read) - table_size).to_u16, widths[symbol], read.to_u8)
            @lowers[i] = lowers[symbol]
          end
        end

        # Reads this variable's part of the page metadata for a page of `n` numbers, of which
        # all but `state_only` have stored primary latents.
        def start_page(bits : Bits, n : Int32, state_only : Int32) : Nil
          state_n = @delta.state_n
          bits.need(state_n.to_i64 * (sizeof(L) * 8) + INTERLEAVING * @size_log)
          raise Error.new("Pco page has #{n - state_only} latents but no bins") if @n_bins == 0 && n > state_only
          if @delta.kind == :lookback
            size = state_n + n
            @history = Slice(L).new(size, L.zero) if @history.size < size
          end
          target = @delta.kind == :lookback ? @history : @moments
          state_n.times { |i| target[i] = L.new!(bits.read(sizeof(L) * 8)) }
          INTERLEAVING.times { |i| @states[i] = bits.read(@size_log).to_u32 }
          @done = 0
        end

        # The encoder starts from state 0, so that is where decoding has to end.
        def finish_page : Nil
          raise Error.new("Pco entropy coder ended in an unexpected state") unless @states.all?(&.zero?)
        end

        # Decodes the next `count` numbers of the page into `latents`, which holds `BATCH`
        # latents. `encoded` of them are stored; the last ones come from delta state alone.
        def read_batch(bits : Bits, encoded : Int32, count : Int32, latents : Pointer(L), lookbacks : Pointer(UInt32)) : Nil
          read_encoded(bits, encoded, latents)
          bits.check
          i = encoded
          while i < count
            latents[i] = L.zero
            i += 1
          end
          case @delta.kind
          when :consecutive then undo_consecutive(latents, count)
          when :lookback    then undo_lookback(latents, encoded, count, lookbacks)
          when :conv1       then undo_conv1(latents, count)
          end
          @done += count
        end

        private def read_encoded(bits : Bits, count : Int32, latents : Pointer(L)) : Nil
          return if count == 0
          data = bits.data
          pos = bits.pos
          if @n_bins <= 1
            low = @lowers.to_unsafe[0]
            width = @nodes.to_unsafe[0].offset_bits.to_i32
            if width == 0
              count.times { |i| latents[i] = low }
              return
            end
            bad = false
            if width <= 56
              count.times do |i|
                v = low &+ L.new!(Bits.fetch(data, pos, width))
                bad |= v < low
                latents[i] = v
                pos += width
              end
            else
              count.times do |i|
                v = low &+ L.new!(Bits.fetch_wide(data, pos, width))
                bad |= v < low
                latents[i] = v
                pos += width
              end
            end
          else
            widths = uninitialized StaticArray(UInt8, BATCH)
            pos = read_symbols(data, pos, count, latents, widths.to_unsafe)
            return bits.pos = pos if @max_offset_bits == 0
            bad = false
            if @max_offset_bits <= 56
              count.times do |i|
                width = widths.to_unsafe[i].to_i32
                low = latents[i]
                v = low &+ L.new!(Bits.fetch(data, pos, width))
                bad |= v < low
                latents[i] = v
                pos += width
              end
            else
              count.times do |i|
                width = widths.to_unsafe[i].to_i32
                low = latents[i]
                v = low &+ L.new!(Bits.fetch_wide(data, pos, width))
                bad |= v < low
                latents[i] = v
                pos += width
              end
            end
          end
          raise Error.new("Pco offset exceeds its #{(sizeof(L) * 8)}-bit type") if bad
          bits.pos = pos
        end

        # Decodes `count` bins: their lower bounds go to `latents`, their offset widths to `widths`.
        private def read_symbols(data : Pointer(UInt8), pos : Int64, count : Int32, latents : Pointer(L), widths : Pointer(UInt8)) : Int64
          nodes = @nodes.to_unsafe
          lowers = @lowers.to_unsafe
          s0 = @states[0]
          s1 = @states[1]
          s2 = @states[2]
          s3 = @states[3]
          i = 0
          while i + INTERLEAVING <= count
            # Four symbols of at most 14 bits fit into one word at any bit offset.
            word = (data + (pos >> 3)).as(Pointer(UInt64)).value.unsafe_shr(pos & 7)
            {% for k in 0..3 %}
              node{{k}} = nodes[s{{k}}]
              latents[i + {{k}}] = lowers[s{{k}}]
              widths[i + {{k}}] = node{{k}}.offset_bits
              bits{{k}} = node{{k}}.bits
              s{{k}} = node{{k}}.next_base.to_u32! &+ (word & (1_u64.unsafe_shl(bits{{k}}) &- 1)).to_u32!
              word = word.unsafe_shr(bits{{k}})
              pos += bits{{k}}
            {% end %}
            i += INTERLEAVING
          end
          @states = StaticArray[s0, s1, s2, s3]
          while i < count
            state = @states.to_unsafe + (i & 3)
            node = nodes[state.value]
            latents[i] = lowers[state.value]
            widths[i] = node.offset_bits
            state.value = node.next_base.to_u32! &+ Bits.fetch(data, pos, node.bits.to_i32).to_u32!
            pos += node.bits
            i += 1
          end
          pos
        end

        private def undo_consecutive(latents : Pointer(L), count : Int32) : Nil
          mid = LatentVar(L).mid
          count.times { |i| latents[i] = latents[i] &+ mid }
          k = @moments.size - 1
          while k >= 0
            moment = @moments.to_unsafe[k]
            count.times do |i|
              delta = latents[i]
              latents[i] = moment
              moment = moment &+ delta
            end
            @moments.to_unsafe[k] = moment
            k -= 1
          end
        end

        private def undo_lookback(latents : Pointer(L), encoded : Int32, count : Int32, lookbacks : Pointer(UInt32)) : Nil
          mid = LatentVar(L).mid
          window = @delta.window_n
          history = @history.to_unsafe
          base = @delta.state_n + @done
          encoded.times do |i|
            back = lookbacks[i].to_i64
            raise Error.new("Pco lookback of #{back} lies outside its window") if back == 0 || back > window
            from = base + i - back
            # The window starts out filled with zeros.
            history[base + i] = latents[i] &+ mid &+ (from < 0 ? L.zero : history[from])
          end
          (history + @done).copy_to(latents, count)
        end

        private def undo_conv1(latents : Pointer(L), count : Int32) : Nil
          mid = LatentVar(L).mid
          order = @moments.size
          weights = @delta.weights.to_unsafe
          work = uninitialized StaticArray(L, 288) # BATCH plus the largest order
          values = work.to_unsafe
          @moments.to_unsafe.copy_to(values, order)
          count.times do |i|
            sum = @delta.bias
            order.times { |k| sum = sum &+ weights[k] &* values[i + k].to_i64! }
            sum = 0_i64 if sum < 0
            values[order + i] = latents[i] &+ mid &+ L.new!(sum.unsafe_shr(@delta.quantization))
          end
          values.copy_to(latents, count)
          (values + count).copy_to(@moments.to_unsafe, order)
        end
      end

      # Metadata of one chunk of numbers stored as latents of type `L`.
      # :nodoc:
      class Chunk(L)
        # Size of the metadata this chunk was read from.
        getter byte_size : Int32
        @mode : Mode
        # Multiplier, or number of quantized bits, depending on the mode.
        @base : L = L.zero
        @quantized_bits = 0
        @dict = Slice(L).empty
        @lookbacks : LatentVar(UInt32)?
        @primary : LatentVar(L)?
        @indices : LatentVar(UInt32)?
        @secondary : LatentVar(L)?

        def initialize(meta : Bytes, major : UInt8, @kind : Kind)
          bits = Bits.new(meta)
          @mode = Mode.from_value?(bits.read(4).to_i32) || raise Error.new("Unknown Pco mode")
          read_mode(bits, major)
          delta, secondary_delta = read_delta(bits, major)
          @lookbacks = LatentVar(UInt32).new(bits, Delta.new(:lookbacks, window_n: delta.window_n)) if delta.kind == :lookback
          if @mode.dict?
            check_conv1(delta, 32)
            @indices = LatentVar(UInt32).new(bits, delta)
          else
            check_conv1(delta, (sizeof(L) * 8))
            @primary = LatentVar(L).new(bits, delta)
          end
          unless @mode.classic? || @mode.dict?
            @secondary = LatentVar(L).new(bits, secondary_delta)
          end
          bits.finish_byte
          @byte_size = (bits.pos // 8).to_i32
        end

        private def read_mode(bits : Bits, major : UInt8) : Nil
          case @mode
          in .classic?
          in .int_mult?
            raise UnsupportedError.new("Pco 0.0.0 GCD encoding is not supported") if major == 0
            @base = L.new!(bits.read(sizeof(L) * 8))
            raise Error.new("Pco IntMult mode is invalid for this type or multiplier") if @kind.float? || @base == 0
          in .float_mult?
            @base = from_ordered(L.new!(bits.read(sizeof(L) * 8)))
            raise Error.new("Pco FloatMult mode is invalid for this type or multiplier") unless @kind.float? && finite_nonzero?(@base)
          in .float_quant?
            @quantized_bits = bits.read(8).to_i32
            raise Error.new("Pco FloatQuant mode is invalid for this type or width") unless @kind.float? && 0 < @quantized_bits <= mantissa_bits
          in .dict?
            size = bits.read(25).to_i64
            bits.finish_byte
            bits.need(size * (sizeof(L) * 8))
            @dict = Slice(L).new(size.to_i32) { from_ordered(L.new!(bits.read(sizeof(L) * 8))) }
          end
        end

        # Returns how the primary and the secondary latents were delta encoded.
        private def read_delta(bits : Bits, major : UInt8) : {Delta, Delta}
          none = Delta.new
          if major < 3
            order = bits.read(3).to_i32
            return {order == 0 ? none : Delta.new(:consecutive, order), none}
          end
          case bits.read(4)
          when 0
            {none, none}
          when 1
            order = bits.read(3).to_i32
            raise Error.new("Pco consecutive delta order must not be 0") if order == 0
            delta = Delta.new(:consecutive, order)
            {delta, bits.read(1) == 1 ? delta : none}
          when 2
            window_log = 1 + bits.read(5).to_i32
            state_log = bits.read(4).to_i32
            raise Error.new("Pco lookback window of 2^#{window_log} with state of 2^#{state_log} is invalid") if window_log > 24 || state_log > window_log
            delta = Delta.new(:lookback, 1 << state_log, 1_i64 << window_log)
            {delta, bits.read(1) == 1 ? delta : none}
          when 3
            quantization = bits.read(5).to_i32
            bias = (bits.read(64) ^ (1_u64 << 63)).to_i64!
            order = 1 + bits.read(5).to_i32
            weights = Array(Int64).new(order) { (bits.read(32).to_u32 ^ (1_u32 << 31)).to_i32!.to_i64 }
            {Delta.new(:conv1, order, quantization: quantization, bias: bias, weights: weights), none}
          else
            raise Error.new("Unknown Pco delta encoding")
          end
        end

        # Rejects convolutions that could overflow the accumulator the encoder used.
        private def check_conv1(delta : Delta, latent_bits : Int32) : Nil
          return unless delta.kind == :conv1
          raise Error.new("Pco Conv1 delta encoding is invalid for 64-bit types") if latent_bits > 32
          max = delta.bias.to_f64.abs + 2.0 ** latent_bits * delta.weights.sum(0.0, &.to_f64.abs)
          unless delta.quantization < latent_bits * 2 && max < 2.0 ** (latent_bits * 2 - 1)
            raise Error.new("Pco Conv1 weights could overflow")
          end
        end

        # Decodes a page of `n` numbers into `dst` and returns how many bytes of `page` it used.
        def read_page(page : Bytes, n : Int32, dst : Pointer(L)) : Int32
          bits = Bits.new(page)
          vars = {@lookbacks, @indices, @primary, @secondary}
          state_n = (@primary || @indices).not_nil!.delta.state_n
          vars.each(&.try(&.start_page(bits, n, state_n)))
          bits.finish_byte

          lookbacks = uninitialized StaticArray(UInt32, BATCH)
          indices = uninitialized StaticArray(UInt32, BATCH)
          first = uninitialized StaticArray(L, BATCH)
          second = uninitialized StaticArray(L, BATCH)
          done = 0
          while done < n
            left = n - done
            count = Math.min(BATCH, left)
            if var = @lookbacks
              # One lookback per number that is not part of the stored state.
              encoded = (left - state_n).clamp(0, BATCH)
              var.read_batch(bits, encoded, encoded, lookbacks.to_unsafe, lookbacks.to_unsafe)
            end
            if var = @indices
              read_var(var, bits, left, count, indices.to_unsafe, lookbacks.to_unsafe)
              join_dict(indices.to_unsafe, dst + done, count)
            elsif var = @primary
              # Full batches are decoded in place.
              values = count == BATCH ? dst + done : first.to_unsafe
              read_var(var, bits, left, count, values, lookbacks.to_unsafe)
              if var2 = @secondary
                read_var(var2, bits, left, count, second.to_unsafe, lookbacks.to_unsafe)
              end
              join(values, second.to_unsafe, dst + done, count)
            end
            done += count
          end
          bits.finish_byte
          vars.each(&.try(&.finish_page))
          (bits.pos // 8).to_i32
        end

        private def read_var(var, bits : Bits, left : Int32, count : Int32, latents, lookbacks : Pointer(UInt32)) : Nil
          var.read_batch(bits, (left - var.delta.state_n).clamp(0, BATCH), count, latents, lookbacks)
        end

        private def join_dict(indices : Pointer(UInt32), dst : Pointer(L), count : Int32) : Nil
          size = @dict.size
          count.times do |i|
            index = indices[i]
            raise Error.new("Pco dictionary index #{index} exceeds #{size} entries") if index >= size
            dst[i] = @dict.to_unsafe[index]
          end
        end

        private def join(a : Pointer(L), b : Pointer(L), dst : Pointer(L), count : Int32) : Nil
          mid = LatentVar(L).mid
          case @mode
          when .classic?
            case @kind
            in .unsigned? then a.copy_to(dst, count) if a != dst
            in .signed?   then count.times { |i| dst[i] = a[i] ^ mid }
            in .float?    then count.times { |i| dst[i] = from_ordered_float(a[i]) }
            end
          when .int_mult?
            base = @base
            flip = @kind.signed? ? mid : L.zero
            bad = false
            count.times do |i|
              bad |= b[i] >= base
              dst[i] = (a[i] &* base &+ b[i]) ^ flip
            end
            raise Error.new("Pco IntMult remainder exceeds its multiplier") if bad
          when .float_mult?
            join_float_mult(a, b, dst, count)
          when .float_quant?
            k = @quantized_bits
            cutoff = mid.unsafe_shr(k)
            high = ~(L.new(1).unsafe_shl(k) &- 1)
            bad = L.zero
            count.times do |i|
              bad |= b[i].unsafe_shr(k) | a[i].unsafe_shr((sizeof(L) * 8) - k)
              dst[i] = a[i].unsafe_shl(k) ^ b[i] ^ (a[i] < cutoff ? high : mid)
            end
            raise Error.new("Pco FloatQuant latent exceeds its width") if bad != 0
          end
        end

        private def join_float_mult(a : Pointer(L), b : Pointer(L), dst : Pointer(L), count : Int32) : Nil
          mid = LatentVar(L).mid
          {% if L == UInt8 %}
            raise Error.new("Pco FloatMult mode is invalid for 8-bit types")
          {% else %}
            {% float = L == UInt64 ? Float64 : Float32 %}
            {% if L == UInt16 %}
              base = PcoCodec.f16_to_f32(@base)
            {% else %}
              base = @base.unsafe_as({{float}})
            {% end %}
            count.times do |i|
              {% if L == UInt16 %}
                bits = PcoCodec.f32_to_f16(PcoCodec.f16_to_f32(int_float(a[i])) * base)
              {% else %}
                bits = (int_float(a[i]).unsafe_as({{float}}) * base).unsafe_as(L)
              {% end %}
              ordered = bits ^ ((L.zero &- bits.unsafe_shr((sizeof(L) * 8) - 1)) | mid)
              dst[i] = from_ordered_float(ordered &+ b[i] &+ mid)
            end
          {% end %}
        end

        # Bit pattern of the integral float with this latent: linear in value up to the
        # largest range of consecutive integers, linear in bit space above it.
        @[AlwaysInline]
        private def int_float(l : L) : L
          mid = LatentVar(L).mid
          negative = l < mid
          magnitude = (negative ? ~l : l) & (mid &- 1)
          pattern = {% if L == UInt16 %}
                      magnitude < 2048 ? PcoCodec.f32_to_f16(magnitude.to_f32) : magnitude &+ (0x6800_u16 &- 2048_u16)
                    {% elsif L == UInt32 %}
                      magnitude < (1_u32 << 24) ? magnitude.to_f32.unsafe_as(UInt32) : magnitude &+ (0x4B800000_u32 &- (1_u32 << 24))
                    {% elsif L == UInt64 %}
                      magnitude < (1_u64 << 53) ? magnitude.to_f64.unsafe_as(UInt64) : magnitude &+ (0x4340000000000000_u64 &- (1_u64 << 53))
                    {% else %}
                      magnitude
                    {% end %}
          negative ? pattern | mid : pattern
        end

        private def from_ordered(l : L) : L
          case @kind
          in .unsigned? then l
          in .signed?   then l ^ LatentVar(L).mid
          in .float?    then from_ordered_float(l)
          end
        end

        @[AlwaysInline]
        private def from_ordered_float(l : L) : L
          l ^ (~(L.zero &- l.unsafe_shr((sizeof(L) * 8) - 1)) | LatentVar(L).mid)
        end

        private def mantissa_bits : Int32
          {% if L == UInt16 %} 10 {% elsif L == UInt32 %} 23 {% elsif L == UInt64 %} 52 {% else %} 0 {% end %}
        end

        private def finite_nonzero?(bits : L) : Bool
          magnitude = bits & (LatentVar(L).mid &- 1)
          infinity = LatentVar(L).mid &- L.new(1).unsafe_shl(mantissa_bits)
          0 < magnitude < infinity
        end
      end
    end
  end
end

module Arrow
  module Vortex
    # :nodoc:
    # Finds the longest known token at the start of some text. Tokens hold 1 to 16 bytes, and all
    # 256 single bytes are always known, so every text can be split into tokens.
    class OnPairMatcher
      private EMPTY = -1

      private record Slot, low : UInt64 = 0_u64, high : UInt64 = 0_u64, size : Int32 = 0, id : Int32 = EMPTY

      # For each pair of leading bytes, bit `n` tells that a token of `n + 1` bytes starts so.
      @sizes : Slice(UInt16)
      @single : StaticArray(Int32, 256)
      @slots : Slice(Slot)
      @mask : UInt64

      def initialize(capacity : Int32)
        @sizes = Slice(UInt16).new(65_536)
        @single = StaticArray(Int32, 256).new { |byte| byte }
        slots = Math.pw2ceil(capacity * 4)
        @slots = Slice(Slot).new(slots, Slot.new)
        @mask = (slots - 1).to_u64
      end

      # Loads up to 16 bytes at `text`, of which `size` belong to the token. All 16 are readable.
      @[AlwaysInline]
      private def load(text : Pointer(UInt8), size : Int32) : {UInt64, UInt64}
        low = text.as(Pointer(UInt64)).value
        high = (text + 8).as(Pointer(UInt64)).value
        mask(low, high, size)
      end

      @[AlwaysInline]
      private def mask(low : UInt64, high : UInt64, size : Int32) : {UInt64, UInt64}
        if size >= 8
          size == 16 ? {low, high} : {low, high & ((1_u64 << ((size - 8) * 8)) &- 1)}
        else
          {low & ((1_u64 << (size * 8)) &- 1), 0_u64}
        end
      end

      @[AlwaysInline]
      private def slot_of(low : UInt64, high : UInt64, size : Int32) : UInt64
        hash = (low ^ (high &* 0xc2b2ae3d27d4eb4f_u64) ^ size) &* 0x9e3779b97f4a7c15_u64
        (hash ^ (hash >> 32)) & @mask
      end

      private def find(low : UInt64, high : UInt64, size : Int32) : Int32
        at = slot_of(low, high, size)
        loop do
          slot = @slots.to_unsafe[at]
          return slot.id if slot.id == EMPTY || (slot.low == low && slot.high == high && slot.size == size)
          at = (at &+ 1) & @mask
        end
      end

      # Makes the `size` bytes at `text` known as `id`. Returns `false` if they were known before.
      def insert(text : Pointer(UInt8), size : Int32, id : Int32) : Bool
        if size == 1
          @single[text[0]] = id
          return true
        end
        low, high = load(text, size)
        return false if find(low, high, size) != EMPTY
        at = slot_of(low, high, size)
        while @slots[at].id != EMPTY
          at = (at &+ 1) & @mask
        end
        @slots[at] = Slot.new(low, high, size, id)
        @sizes[low & 0xFFFF] |= 1_u16 << (size - 1)
        true
      end

      # Returns the id and size of the longest token that the `left` bytes at `text` start with.
      @[AlwaysInline]
      def longest(text : Pointer(UInt8), left : Int64) : {Int32, Int32}
        if left > 1
          low = text.as(Pointer(UInt64)).value
          sizes = @sizes.to_unsafe[low & 0xFFFF]
          sizes &= (1_u32 << left).to_u16! &- 1 if left < 16
          if sizes != 0
            high = (text + 8).as(Pointer(UInt64)).value
            while sizes != 0
              size = 16 - sizes.leading_zeros_count.to_i32
              id = find(*mask(low, high, size), size)
              return {id, size} if id != EMPTY
              sizes &= ~(1_u16 << (size - 1))
            end
          end
        end
        {@single.to_unsafe[text[0]], 1}
      end
    end

    # :nodoc:
    # Learns an OnPair dictionary from rows of text: neighbouring tokens that occur together often
    # enough are merged into a new one. How often is enough adapts so that the sample just fills
    # the dictionary.
    class OnPairTrainer
      TOKENS       =   4096
      SAMPLE_SHARE =   0.15
      SEED         = 42_u64
      INTERVAL     =     64

      getter offsets : Array(UInt32)
      getter bytes : Bytes
      getter matcher : OnPairMatcher
      # Bytes of text to learn from, and how many of them have been read.
      @budget : Int64
      @scanned = 0_i64
      @scanned_before = 0_i64
      @threshold = 2

      # `text` holds all rows back to back, `ends[i]` is where row `i` stops, and at least 16 bytes
      # are readable behind the last one.
      def initialize(text : Pointer(UInt8), ends : Pointer(UInt32), rows : Int32)
        @tokens = Array(UInt8).new(TOKENS * 8)
        @starts = Array(UInt32).new(TOKENS + 1)
        @learned = OnPairMatcher.new(TOKENS)
        256.times do |byte|
          @starts << byte.to_u32
          @tokens << byte.to_u8
        end
        @starts << 256_u32
        @budget = (ends[rows - 1] * SAMPLE_SHARE).to_i64
        learn(text, ends, rows)
        @offsets, @bytes, @matcher = sort
      end

      private def learn(text : Pointer(UInt8), ends : Pointer(UInt32), rows : Int32) : Nil
        pairs = Hash(UInt32, Int32).new(0)
        order = Array(Int32).new(rows, &.itself)
        random = Random::PCG32.new(SEED)
        rows.times do |i|
          # The next row of a random order, of which only as much is made as is used.
          swap = i + random.rand(rows - i)
          order[i], order[swap] = order[swap], order[i]
          from = order[i] == 0 ? 0_u32 : ends[order[i] - 1]
          return unless learn_row(text + from, (ends[order[i]] - from).to_i64, pairs)
        end
      end

      # Returns `false` once nothing more is to be learned.
      private def learn_row(row : Pointer(UInt8), size : Int64, pairs : Hash(UInt32, Int32)) : Bool
        return true if size == 0
        id, length = @learned.longest(row, size)
        at = length.to_i64
        @scanned += length
        while at < size
          return false if @scanned > @budget
          next_id, next_length = @learned.longest(row + at, size - at)
          @scanned += next_length
          merged = length + next_length
          if merged <= OnPairDictionary::MAX_TOKEN_LEN
            key = id.to_u32 << 16 | next_id
            if (pairs[key] += 1) >= @threshold
              pairs.delete(key)
              if add(row + (at - length), merged)
                return false if count == TOKENS
                adapt if (count - 256) % INTERVAL == 0
                id = count - 1
                length = merged
                at += next_length
                next
              end
            end
          end
          id = next_id
          length = next_length
          at += next_length
        end
        true
      end

      private def count : Int32
        @starts.size - 1
      end

      private def add(token : Pointer(UInt8), size : Int32) : Bool
        return false unless @learned.insert(token, size, count)
        size.times { |i| @tokens << token[i] }
        @starts << @tokens.size.to_u32
        true
      end

      # Compares how fast the dictionary has been filling with how fast it should.
      private def adapt : Nil
        rate = INTERVAL / Math.max(@scanned - @scanned_before, 1)
        target = (TOKENS - count) / Math.max(@budget - @scanned, 1)
        if rate > target * 2
          @threshold = Math.min(@threshold + 1, 255)
        elsif rate < target * 0.5
          @threshold = Math.max(@threshold - 1, 2)
        end
        @scanned_before = @scanned
      end

      # Readers search the dictionary, which is why its tokens are in order.
      private def sort : {Array(UInt32), Bytes, OnPairMatcher}
        tokens = Array(Bytes).new(count) { |i| @tokens.to_unsafe.to_slice(@tokens.size)[@starts[i]...@starts[i + 1]] }
        tokens.sort!
        # Decoders copy 16 bytes for every token.
        bytes = Bytes.new(tokens.sum(&.size) + OnPairDictionary::MAX_TOKEN_LEN)
        offsets = [0_u32]
        matcher = OnPairMatcher.new(TOKENS)
        tokens.each_with_index do |token, id|
          target = bytes + offsets.last
          token.copy_to(target)
          matcher.insert(target.to_unsafe, token.size, id)
          offsets << offsets.last + token.size
        end
        {offsets, bytes, matcher}
      end
    end

    module Codec
      # Every byte of a chunk may need a code of its own, and arrays hold up to 2^31 - 1 values.
      private MAX_ONPAIR_TEXT = Int32::MAX - OnPairDictionary::MAX_TOKEN_LEN

      # Encodes strings as `vortex.onpair`: a dictionary of up to 4,096 byte sequences, and for
      # each string the codes of the sequences it is made of. Vortex 0.99 and newer read it.
      def encode_onpair(
        col : Arrow::Utf8ViewArray | Arrow::BinaryViewArray,
        registry : EncodingRegistry,
        buffers : Array(BufferEntry),
        strategy : CompressionStrategy = CompressionStrategy::Auto,
        depth : Int32 = 0,
        pool : Arrow::MemoryPool = Arrow::MemoryPool.default,
      ) : ArrayNode
        rows = col.length
        raise ArgumentError.new("vortex.onpair needs at least one row") if rows == 0
        u32 = DType.primitive(PType::U32, false)
        text, ends, lengths = gather_onpair_text(col, pool)
        with_children do |owned|
          begin
            owned << Arrow::UInt32Array.new(lengths, rows)
            trainer = OnPairTrainer.new(text.data_ptr, ends.as_ptr(UInt32), rows)
            codes, offsets = split_onpair_text(text.data_ptr, ends.as_ptr(UInt32), rows, trainer.matcher, pool)
            owned << codes
            owned << offsets
          ensure
            text.release
            ends.release
          end
          owned << (starts = Arrow::UInt32Array.from_values(trainer.offsets, pool: pool))
          children = [
            encode_node(starts, u32, registry, buffers, strategy, depth + 1, pool),
            encode_node(codes, DType.primitive(PType::U16, false), registry, buffers, strategy, depth + 1, pool),
            encode_node(offsets, u32, registry, buffers, strategy, depth + 1, pool),
            encode_node(owned[0], u32, registry, buffers, strategy, depth + 1, pool),
          ]
          if validity = encode_validity_child(col, registry, buffers)
            children << validity
          end
          dictionary = add_buffer(buffers, trainer.bytes, 0_u8)
          meta = Proto::Writer.new
          meta.write_u32(1, PType::U32.value.to_u32)
          meta.write_u32(3, (trainer.offsets.size - 1).to_u32)
          meta.write_u64(4, codes.length.to_u64)
          meta.write_u32(5, PType::U32.value.to_u32)
          meta.write_u32(6, PType::U16.value.to_u32)
          meta.write_u32(7, PType::U32.value.to_u32)
          ArrayNode.new(registry.intern(ENC_ONPAIR), meta.to_slice, children: children, buffers: [dictionary])
        end
      end

      # Copies all strings back to back. Returns them with their ends and their lengths.
      private def gather_onpair_text(col : Arrow::Utf8ViewArray | Arrow::BinaryViewArray, pool : Arrow::MemoryPool) : {Arrow::AlignedBuffer, Arrow::AlignedBuffer, Arrow::AlignedBuffer}
        rows = col.length
        total = 0_i64
        rows.times { |i| total += col.raw_bytes(i).size unless col.null?(i) }
        raise ArgumentError.new("vortex.onpair chunk holds #{total} bytes of text") if total > MAX_ONPAIR_TEXT
        owned = [] of Arrow::AlignedBuffer
        begin
          owned << (text = Arrow::AlignedBuffer.allocate(total + OnPairDictionary::MAX_TOKEN_LEN, pool: pool, zero: false))
          owned << (ends = Arrow::AlignedBuffer.allocate(rows.to_i64 * 4, pool: pool, zero: false))
          owned << (lengths = Arrow::AlignedBuffer.allocate(rows.to_i64 * 4, pool: pool, zero: false))
          at = 0
          rows.times do |i|
            size = 0
            unless col.null?(i)
              bytes = col.raw_bytes(i)
              size = bytes.size
              bytes.copy_to(text.data_ptr + at, size)
            end
            at += size
            ends.as_ptr(UInt32)[i] = at.to_u32
            lengths.as_ptr(UInt32)[i] = size.to_u32
          end
          (text.data_ptr + at).clear(OnPairDictionary::MAX_TOKEN_LEN)
          {text, ends, lengths}
        rescue ex
          owned.each(&.release)
          raise ex
        end
      ensure
        Arrow.keep_alive(col, text, ends, lengths)
      end

      # Returns the codes of all rows, and for each row where its codes start.
      private def split_onpair_text(text : Pointer(UInt8), ends : Pointer(UInt32), rows : Int32, matcher : OnPairMatcher, pool : Arrow::MemoryPool) : {Arrow::UInt16Array, Arrow::UInt32Array}
        offsets = Arrow::AlignedBuffer.allocate((rows.to_i64 + 1) * 4, pool: pool, zero: false)
        codes = begin
          Arrow::AlignedBuffer.allocate(ends[rows - 1].to_i64 * 2, pool: pool, zero: false)
        rescue ex
          offsets.release
          raise ex
        end
        target = codes.as_ptr(UInt16)
        starts = offsets.as_ptr(UInt32)
        starts[0] = 0_u32
        count = 0
        at = 0_i64
        rows.times do |row|
          stop = ends[row].to_i64
          while at < stop
            id, size = matcher.longest(text + at, stop - at)
            target[count] = id.to_u16!
            count &+= 1
            at += size
          end
          starts[row + 1] = count.to_u32
        end
        {Arrow::UInt16Array.new(codes, count), Arrow::UInt32Array.new(offsets, rows + 1)}
      end
    end
  end
end

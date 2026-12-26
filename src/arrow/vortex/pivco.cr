module Arrow
  module Vortex
    # :nodoc:
    # Reader for the `pivco` byte codec: a Huffman-shaped wavelet tree stored per block as one
    # bitmap for each internal node and packed codes for each flat subtree. The layout is
    # specified by `FORMAT.md` of the `pivco` crate.
    class PivcoReader
      MAX_DEPTH      =     11
      MAX_BLOCK_SIZE = 32_768

      # Bit 31 of a body offset flags the block that ends there as stored uncompressed.
      RAW_FLAG = 0x8000_0000_u32

      private RANS_LANES      =         32
      private RANS_MIN_STATE  = 32_768_u32
      private RANS_SCALE_BITS =         11
      private RANS_SCALE      = 1 << RANS_SCALE_BITS

      # A tree node: an internal node with two children, or a subtree of `1 << bits` symbols
      # (a leaf when `bits` is 0) whose codes are packed horizontally or in vertical tiles.
      private record Node, left : Int32, right : Int32, bits : Int32, vertical : Bool, symbols : Bytes do
        def leaf? : Bool
          left < 0 && bits == 0
        end

        def internal? : Bool
          left >= 0
        end
      end

      @nodes = [] of Node
      @depth = 0
      # One block of symbols and one bitmap per tree level; a node writes its children's symbols
      # to the next level and merges them from there.
      @levels = [] of Bytes
      @bitmaps = [] of Bytes
      @headers = Bytes.empty
      @header_pos = 0
      @body = Bytes.empty
      @body_pos = 0

      def initialize(tree : Bytes)
        seen = StaticArray(Bool, 256).new(false)
        used = parse_node(tree, 0, 0, seen.to_slice)[1]
        raise Error.new("Vortex pivco tree has #{tree.size - used} trailing bytes") if used != tree.size
        (@depth + 1).times do
          @levels << Bytes.new(MAX_BLOCK_SIZE)
          @bitmaps << Bytes.new(MAX_BLOCK_SIZE // 8)
        end
      end

      # Decodes the bytes `[start, start + len)` of the encoded blocks to `dst`.
      def decode(
        block_offsets : Bytes,
        headers : Bytes,
        bodies : Bytes,
        block_size : Int32,
        last_block_len : Int32,
        start : Int32,
        len : Int32,
        dst : Pointer(UInt8),
      ) : Nil
        return if len == 0
        raise Error.new("Vortex pivco block size #{block_size} out of range") unless 1 <= block_size <= MAX_BLOCK_SIZE
        blocks = block_offsets.size // 8 - 1
        if block_offsets.size % 8 != 0 || blocks < 1 || !(1 <= last_block_len <= block_size)
          raise Error.new("Vortex pivco block directory of #{block_offsets.size} bytes is malformed")
        end
        if start.to_i64 + len > (blocks - 1).to_i64 * block_size + last_block_len
          raise Error.new("Vortex pivco blocks do not cover #{start.to_i64 + len} values")
        end
        scratch : Bytes? = nil
        first = start // block_size
        last = (start + len - 1) // block_size
        (first..last).each do |b|
          n = b == blocks - 1 ? last_block_len : block_size
          block_start = b * block_size
          from = Math.max(start, block_start) - block_start
          to = Math.min(start + len, block_start + n) - block_start
          target = dst + (block_start + from - start)
          body_end = word(block_offsets, b * 8 + 12)
          header_span = span(headers, word(block_offsets, b * 8), word(block_offsets, b * 8 + 8), "header")
          body = span(bodies, word(block_offsets, b * 8 + 4) & ~RAW_FLAG, body_end & ~RAW_FLAG, "body")
          if from == 0 && to == n
            decode_block(header_span, body, body_end & RAW_FLAG != 0, target, n)
          else
            whole = scratch ||= Bytes.new(block_size)
            decode_block(header_span, body, body_end & RAW_FLAG != 0, whole.to_unsafe, n)
            target.copy_from(whole.to_unsafe + from, to - from)
          end
        end
      end

      private def word(bytes : Bytes, at : Int32) : UInt32
        IO::ByteFormat::LittleEndian.decode(UInt32, bytes[at, 4])
      end

      private def span(bytes : Bytes, from : UInt32, to : UInt32, what : String) : Bytes
        raise Error.new("Vortex pivco #{what} offsets #{from}..#{to} exceed #{bytes.size} bytes") if from > to || to > bytes.size
        bytes[from.to_i32, (to - from).to_i32]
      end

      private def parse_node(tree : Bytes, pos : Int32, depth : Int32, seen : Slice(Bool)) : {Int32, Int32}
        op = tree[pos]
        pos += 1
        @depth = depth if depth > @depth
        if op == 0x01
          raise Error.new("Vortex pivco tree is deeper than #{MAX_DEPTH}") if depth >= MAX_DEPTH
          index = @nodes.size
          @nodes << Node.new(0, 0, 0, false, Bytes.empty)
          left, pos = parse_node(tree, pos, depth + 1, seen)
          right, pos = parse_node(tree, pos, depth + 1, seen)
          @nodes[index] = Node.new(left, right, 0, false, Bytes.empty)
          return {index, pos}
        end
        vertical = 0x12 <= op <= 0x17
        bits = (vertical ? op - 0x10 : op).to_i32
        raise Error.new("Unknown Vortex pivco tree opcode #{op}") if bits > 8
        raise Error.new("Vortex pivco tree is deeper than #{MAX_DEPTH}") if depth + bits > MAX_DEPTH
        symbols = tree[pos, 1 << bits]
        symbols.each do |sym|
          raise Error.new("Vortex pivco tree repeats symbol #{sym}") if seen[sym]
          seen[sym] = true
        end
        @nodes << Node.new(-1, -1, bits, vertical, symbols)
        {@nodes.size - 1, pos + symbols.size}
      end

      private def decode_block(headers : Bytes, body : Bytes, raw : Bool, dst : Pointer(UInt8), n : Int32) : Nil
        if raw
          raise Error.new("Vortex pivco raw block holds #{body.size} bytes for #{n} values") if body.size != (n + 3) & ~3 || !headers.empty?
          dst.copy_from(body.to_unsafe, n)
          return
        end
        @headers = headers
        @header_pos = 0
        @body = body
        @body_pos = 0
        decode_node(0, 0, 0, dst, n)
        raise Error.new("Vortex pivco block has #{headers.size - @header_pos} unread header bytes") if @header_pos != headers.size
        rest = body[@body_pos..]
        raise Error.new("Vortex pivco block has #{rest.size} unread body bytes") if rest.size > 3 || !rest.all?(0_u8)
      end

      # Writes the `n` symbols below a node to `dst`; its children use `[at, at + n)` of the
      # level below.
      private def decode_node(index : Int32, level : Int32, at : Int32, dst : Pointer(UInt8), n : Int32) : Nil
        node = @nodes[index]
        unless node.internal?
          if node.bits == 0
            Slice.new(dst, n).fill(node.symbols[0])
          else
            decode_flat(node, dst, n)
          end
          return
        end

        left = @nodes[node.left]
        right = @nodes[node.right]
        bitmap = @bitmaps[level].to_unsafe
        n_right = read_bitmap(left.leaf? && right.leaf?, bitmap, n)
        return decode_node(node.left, level + 1, at, dst, n) if n_right == 0
        return decode_node(node.right, level + 1, at, dst, n) if n_right == n

        if left.leaf? && right.leaf?
          syms = StaticArray[left.symbols[0], right.symbols[0]]
          n.times { |i| dst[i] = syms.unsafe_fetch((bitmap[i >> 3] >> (i & 7)) & 1) }
          return
        end
        base = @levels[level + 1].to_unsafe + at
        decode_node(node.left, level + 1, at, base, n - n_right)
        decode_node(node.right, level + 1, at + n - n_right, base + (n - n_right), n_right)
        l = 0
        r = n - n_right
        i = 0
        while i < n
          byte = bitmap[i >> 3].to_u32
          stop = Math.min(i + 8, n)
          while i < stop
            bit = (byte & 1).to_i32!
            dst[i] = base[bit == 0 ? l : r]
            r &+= bit
            l &+= 1 &- bit
            byte >>= 1
            i += 1
          end
        end
      end

      private def take_header(count : Int32) : Bytes
        part = @headers[@header_pos, count]
        @header_pos += count
        part
      end

      private def header_u16 : Int32
        IO::ByteFormat::LittleEndian.decode(UInt16, take_header(2)).to_i32
      end

      private def take_body(count : Int32) : Bytes
        part = @body[@body_pos, count]
        @body_pos += count
        part
      end

      private def align_body(alignment : Int32) : Nil
        pad = take_body(-@body_pos & (alignment - 1))
        raise Error.new("Vortex pivco padding is not zero") unless pad.all?(0_u8)
      end

      # Reads the bitmap of an internal node that `n` values reach and returns its number of
      # one bits. `bitmap` is only written when both sides receive values.
      private def read_bitmap(both_leaves : Bool, bitmap : Pointer(UInt8), n : Int32) : Int32
        marker = take_header(1)[0]
        return 0 if marker == 0x01
        return n if marker == 0x02
        declared = both_leaves ? nil : header_u16
        raise Error.new("Vortex pivco node routes #{declared} of #{n} values right") if declared && declared > n
        bytes = (n + 7) // 8
        case marker
        when 0x00
          bitmap.copy_from(take_body(bytes).to_unsafe, bytes)
        when 0x03, 0x04
          sparse_ones = marker == 0x03
          count = declared.nil? ? header_u16 : (sparse_ones ? declared : n - declared)
          raise Error.new("Vortex pivco sparse bitmap lists #{count} of #{n} bits") if count == 0 || count * 64 > n
          align_body(2)
          positions = take_body(count * 2)
          Slice.new(bitmap, bytes).fill(sparse_ones ? 0_u8 : 0xFF_u8)
          previous = -1
          count.times do |i|
            pos = IO::ByteFormat::LittleEndian.decode(UInt16, positions[i * 2, 2]).to_i32
            raise Error.new("Vortex pivco bit position #{pos} out of order or beyond #{n}") unless previous < pos < n
            bitmap[pos >> 3] ^= 1_u8 << (pos & 7)
            previous = pos
          end
        when 0x80..0xFF
          raise Error.new("Unknown Vortex pivco rANS variant") if marker & 0x30 != 0
          coded = header_u16
          raise Error.new("Vortex pivco rANS bitmap of #{coded} bytes is malformed") if coded < RANS_LANES * 4 || coded.odd?
          align_body(4)
          decode_rans(take_body(coded), PivcoReader.rans_table((marker & 0x0F).to_i32), marker & 0x40 != 0, bitmap, bytes)
        else
          raise Error.new("Unknown Vortex pivco bitmap marker #{marker}")
        end
        bitmap[bytes - 1] &= 0xFF_u8 >> (-n & 7)
        ones = Slice.new(bitmap, bytes).sum(0, &.popcount.to_i32)
        raise Error.new("Vortex pivco bitmap has #{ones} one bits, expected #{declared}") if declared && declared != ones
        ones
      end

      private def decode_rans(coded : Bytes, table : Pointer(UInt32), flip : Bool, bitmap : Pointer(UInt8), bytes : Int32) : Nil
        states = StaticArray(UInt32, RANS_LANES).new { |l| word(coded, l * 4) }
        raise Error.new("Vortex pivco rANS state is below its minimum") if states.any? { |state| state < RANS_MIN_STATE }
        invert = flip ? 0xFF_u8 : 0_u8
        pos = RANS_LANES * 4
        (0...bytes).step(RANS_LANES) do |stripe|
          RANS_LANES.times do |l|
            state = states.unsafe_fetch(l)
            entry = table[state & (RANS_SCALE - 1)]
            bitmap[stripe + l] = entry.to_u8! ^ invert if stripe + l < bytes
            state = ((entry >> 8) & 0xFFF) &* (state >> RANS_SCALE_BITS) &+ (entry >> 20)
            if state < RANS_MIN_STATE
              state = (state << 16) | IO::ByteFormat::LittleEndian.decode(UInt16, coded[pos, 2])
              pos += 2
            end
            states.unsafe_put(l, state)
          end
        end
        if pos != coded.size || states.any? { |state| state != RANS_MIN_STATE }
          raise Error.new("Vortex pivco rANS bitmap does not end in its initial state")
        end
      end

      private def decode_flat(node : Node, dst : Pointer(UInt8), n : Int32) : Nil
        bits = node.bits
        raw = take_body((n.to_i64 * bits + 7).to_i32 // 8)
        src = raw.to_unsafe
        symbols = node.symbols.to_unsafe
        if bits == 8
          n.times { |i| dst[i] = symbols[src[i]] }
          return
        end
        mask = (1_u32 << bits) - 1
        done = 0
        if node.vertical
          rows = 8 // bits.gcd(8)
          while n - done >= rows * 64
            rows.times do |row|
              bit = row * bits
              shift = bit & 7
              low = src + (bit >> 3) * 64
              if shift + bits > 8
                64.times { |l| dst[done + l] = symbols[((low[l].to_u32 >> shift) | (low[l + 64].to_u32 << (8 - shift))) & mask] }
              else
                64.times { |l| dst[done + l] = symbols[(low[l].to_u32 >> shift) & mask] }
              end
              done += 64
            end
            src += rows * bits * 8
          end
        end
        acc = 0_u32
        have = 0
        while done < n
          if have < bits
            acc |= src.value.to_u32 << have
            src += 1
            have += 8
          end
          dst[done] = symbols[acc & mask]
          acc >>= bits
          have -= bits
          done += 1
        end
      end

      # Slot tables of the 16 static byte alphabets, built on first use; an entry holds a
      # symbol, its frequency (12 bits) and the slot's distance from the symbol's first slot
      # (12 bits). Two threads that race here build equal tables.
      @@rans_tables = Array(Pointer(UInt32)).new(16, Pointer(UInt32).null)

      protected def self.rans_table(index : Int32) : Pointer(UInt32)
        table = @@rans_tables[index]
        if table.null?
          table = build_rans_table(index).to_unsafe
          # Whoever sees the pointer must see the table.
          Atomic.fence(:release)
          @@rans_tables[index] = table
        end
        table
      end

      private def self.build_rans_table(index : Int32) : Slice(UInt32)
        ones = (index + 1).to_i64
        weights = Array(Int64).new(256) do |b|
          RANS_SCALE.to_i64 * Array(Int64).new(8) { |bit| b.bit(bit) == 1 ? ones : 64_i64 - ones }.product
        end
        freqs = weights.map { |weight| Math.max(1_i64, weight >> 48) }
        residuals = Array(Int64).new(256) { |b| weights[b] - (freqs[b] << 48) }
        excess = freqs.sum - RANS_SCALE
        if excess < 0
          (0...256).to_a.sort_by! { |b| {-residuals[b], b} }.first(-excess).each { |b| freqs[b] += 1 }
        elsif excess > 0
          (0...256).to_a.sort_by! { |b| {residuals[b], -freqs[b], b} }.cycle do |b|
            break if excess == 0
            next unless freqs[b] > 1
            freqs[b] -= 1
            excess -= 1
          end
        end
        slots = Slice(UInt32).new(RANS_SCALE)
        slot = 0
        freqs.each_with_index do |freq, b|
          freq.times do |i|
            slots[slot] = b.to_u32 | (freq.to_u32 << 8) | (i.to_u32 << 20)
            slot += 1
          end
        end
        slots
      end
    end
  end
end

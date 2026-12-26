module Arrow
  module Vortex
    # :nodoc:
    # OnPair string dictionary: up to 65,536 tokens of 1 to 16 bytes, stored back to back. A
    # string is the concatenation of the tokens its codes name.
    class OnPairDictionary
      MAX_TOKEN_LEN = 16

      # Token starts and end; the bytes of a token are followed by enough padding to always
      # copy 16 of them.
      getter offsets : Slice(UInt32)
      getter bytes : Bytes

      def initialize(@offsets : Slice(UInt32), bytes : Bytes)
        size = @offsets.size - 1
        raise Error.new("Vortex OnPair dictionary has #{size} tokens") unless 1 <= size <= 65_536
        raise Error.new("Vortex OnPair dictionary starts at #{@offsets[0]}") if @offsets[0] != 0
        size.times do |i|
          unless @offsets[i] < @offsets[i + 1] <= @offsets[i].to_u64 + MAX_TOKEN_LEN
            raise Error.new("Vortex OnPair token #{i} spans bytes #{@offsets[i]}..#{@offsets[i + 1]}")
          end
        end
        raise Error.new("Vortex OnPair dictionary of #{bytes.size} bytes ends at #{@offsets[size]}") if @offsets[size] > bytes.size
        @bytes = if @offsets[size - 1].to_u64 + MAX_TOKEN_LEN <= bytes.size
                   bytes
                 else
                   Bytes.new(bytes.size + MAX_TOKEN_LEN).tap { |padded| bytes.copy_to(padded) }
                 end
      end

      def size : Int32
        @offsets.size - 1
      end
    end

    module Codec
      # Decodes `vortex.onpair`: all rows, the `count` rows from `start`, or the rows `picks`.
      private def decode_onpair(
        meta : Bytes,
        children : Array(ArrayNode),
        node_bufs : Array(Bytes),
        dtype : DType,
        len : Int32,
        src : Source,
        start : Int32 = 0,
        count : Int32 = len,
        picks : Array(UInt32)? = nil,
      ) : Arrow::ColumnArray
        tag = dtype.storage_dtype.tag
        raise Error.new("#{ENC_ONPAIR} cannot hold #{tag}") unless tag.utf8? || tag.binary?
        fields = meta_varints(meta)
        rows = picks.try(&.size) || count
        return build_empty_array(dtype, src.pool) if rows == 0
        dictionary = onpair_dictionary(node_bufs[0]? || Bytes.empty, children[0], fields[3], ptype_of(fields[5]), src)
        codes_len = fields[4].to_i32
        codes_dtype = DType.primitive(ptype_of(fields[6]), false)
        offsets_dtype = DType.primitive(ptype_of(fields[7]), false)
        lengths_dtype = DType.primitive(ptype_of(fields[1]), false)

        with_children do |owned|
          # `ends[i]` is the number of codes up to and including output row `i`.
          ends = fill_buffer(Int32, rows, src.pool) { |dst| dst.clear(rows) }
          validity : Arrow::ValidityBitmap? = nil
          begin
            ends_ptr = ends.as_ptr(Int32)
            if picks
              starts = src.pick(children[2], offsets_dtype, len + 1, picks)
              owned << starts
              owned << (stops = src.pick(children[2], offsets_dtype, len + 1, picks.map { |i| i + 1 }))
              total = 0_i64
              rows.times do |i|
                from = read_int_at(starts, i)
                to = read_int_at(stops, i)
                check_onpair_codes(from, to, codes_len)
                total += to - from
                raise Error.new("Vortex OnPair strings hold more than #{Int32::MAX} codes") if total > Int32::MAX
                ends_ptr[i] = total.to_i32
              end
              owned << (codes = pick_onpair_codes(children[1], codes_dtype, codes_len, starts, ends_ptr, rows, src))
              owned << (lengths = src.pick(children[3], lengths_dtype, len, picks))
              if full = validity_of(children[4]?, len, src)
                begin
                  validity = extract_validity_rows(full, picks, src.pool)
                ensure
                  full.release
                end
              end
            else
              owned << (offsets = src.slice(children[2], offsets_dtype, len + 1, start, count + 1))
              first = read_int_at(offsets, 0)
              fill_onpair_ends(offsets, first, codes_len, ends_ptr, count)
              used = ends_ptr[count - 1]
              codes = used == 0 ? build_empty_array(codes_dtype, src.pool) : src.slice(children[1], codes_dtype, codes_len, first.to_i32, used)
              owned << codes
              owned << (lengths = src.slice(children[3], lengths_dtype, len, start, count))
              if full = validity_of(children[4]?, len, src)
                validity = start == 0 && count == len ? full.retain : full.slice(start, count)
                full.release
              end
            end
            build_onpair_strings(dictionary, codes, ends_ptr, lengths, rows, validity, dtype, src.pool)
          rescue ex
            validity.try(&.release)
            raise ex
          ensure
            ends.release
          end
        end
      end

      # The codes of the rows that begin at `starts`, `ends[i]` of them up to and including row `i`.
      private def pick_onpair_codes(node : ArrayNode, dtype : DType, codes_len : Int32, starts : Arrow::ColumnArray, ends : Pointer(Int32), rows : Int32, src : Source) : Arrow::ColumnArray
        total = ends[rows - 1]
        return build_empty_array(dtype, src.pool) if total == 0
        # Corrupt offsets can make a few rows name very many codes: the list counts for the pool.
        size = total.to_i64 * sizeof(UInt32)
        src.pool.reserve(size)
        begin
          picks = Array(UInt32).new(total)
          rows.times do |i|
            from = read_int_at(starts, i).to_u32
            (ends[i] - picks.size).times { |k| picks << from + k }
          end
          src.pick(node, dtype, codes_len, picks)
        ensure
          src.pool.unreserve(size)
        end
      end

      private def onpair_dictionary(bytes : Bytes, node : ArrayNode, size : UInt64, ptype : PType, src : Source) : OnPairDictionary
        raise Error.new("Vortex OnPair dictionary has #{size} tokens") if size > 65_536
        offsets = src.decode(node, DType.primitive(ptype, false), size.to_i32 + 1)
        begin
          ends = Slice(UInt32).new(size.to_i32 + 1)
          ends.size.times { |i| ends[i] = read_u64_at(offsets, i).to_u32 }
          OnPairDictionary.new(ends, bytes)
        ensure
          offsets.release
        end
      end

      private def check_onpair_codes(from : Int64, to : Int64, codes_len : Int32) : Nil
        raise Error.new("Vortex OnPair string spans codes #{from}..#{to} of #{codes_len}") unless 0 <= from <= to <= codes_len
      end

      private def fill_onpair_ends(offsets : Arrow::ColumnArray, first : Int64, codes_len : Int32, ends : Pointer(Int32), count : Int32) : Nil
        check_onpair_codes(first, first, codes_len)
        case offsets
        when Arrow::UInt32Array then fill_onpair_ends_from(offsets.values_ptr, first, codes_len, ends, count)
        when Arrow::UInt16Array then fill_onpair_ends_from(offsets.values_ptr, first, codes_len, ends, count)
        when Arrow::UInt8Array  then fill_onpair_ends_from(offsets.values_ptr, first, codes_len, ends, count)
        else
          previous = first
          count.times do |i|
            stop = read_int_at(offsets, i + 1)
            check_onpair_codes(previous, stop, codes_len)
            ends[i] = (stop - first).to_i32
            previous = stop
          end
        end
      ensure
        Arrow.keep_alive(offsets)
      end

      private def fill_onpair_ends_from(offsets : Pointer(T), first : Int64, codes_len : Int32, ends : Pointer(Int32), count : Int32) : Nil forall T
        previous = first
        count.times do |i|
          stop = offsets[i + 1].to_i64
          check_onpair_codes(previous, stop, codes_len)
          ends[i] = (stop - first).to_i32!
          previous = stop
        end
      end

      # Concatenates the tokens of each row and builds the views over them. Takes over `validity`.
      private def build_onpair_strings(
        dictionary : OnPairDictionary,
        codes : Arrow::ColumnArray,
        ends : Pointer(Int32),
        lengths : Arrow::ColumnArray,
        rows : Int32,
        validity : Arrow::ValidityBitmap?,
        dtype : DType,
        pool : Arrow::MemoryPool,
      ) : Arrow::ColumnArray
        lens_ptr, lens_buf = borrow_i32_values(lengths, rows, pool)
        views : Arrow::AlignedBuffer? = nil
        data = [] of Arrow::AlignedBuffer
        begin
          views = Arrow::AlignedBuffer.allocate(rows.to_i64 * sizeof(Arrow::StringView), pool: pool, zero: false)
          vptr = views.as_ptr(Arrow::StringView)
          row = 0
          while row < rows
            # A view addresses its buffer with an Int32, so huge chunks need several buffers.
            first = row
            total = 0_i64
            while row < rows && total + lens_ptr[row] <= Int32::MAX - OnPairDictionary::MAX_TOKEN_LEN
              raise Error.new("Negative Vortex OnPair string length #{lens_ptr[row]}") if lens_ptr[row] < 0
              total += lens_ptr[row]
              row += 1
            end
            raise Error.new("Vortex OnPair string of #{lens_ptr[row]} bytes is too long") if row == first
            code_from = first == 0 ? 0 : ends[first - 1]
            if total > (ends[row - 1] - code_from).to_i64 * OnPairDictionary::MAX_TOKEN_LEN
              raise Error.new("Vortex OnPair codes cannot hold #{total} bytes")
            end
            buf = Arrow::AlignedBuffer.allocate(total + OnPairDictionary::MAX_TOKEN_LEN, pool: pool, zero: false)
            data << buf
            target = buf.data_ptr
            index = data.size - 1
            case codes
            when Arrow::UInt16Array then decode_onpair_rows(dictionary, codes.values_ptr, ends, lens_ptr, first, row, target, vptr, index)
            when Arrow::UInt8Array  then decode_onpair_rows(dictionary, codes.values_ptr, ends, lens_ptr, first, row, target, vptr, index)
            when Arrow::UInt32Array then decode_onpair_rows(dictionary, codes.values_ptr, ends, lens_ptr, first, row, target, vptr, index)
            else                         raise UnsupportedError.new("Vortex OnPair codes are #{codes.class}")
            end
            # Slack bytes must not expose what the pool's memory held before.
            (target + total).clear(OnPairDictionary::MAX_TOKEN_LEN)
          end
          rewrap_binary_if_needed(Arrow::Utf8ViewArray.new(views, data, rows, validity), dtype)
        rescue ex
          views.try(&.release)
          data.each(&.release)
          raise ex
        ensure
          lens_buf.try(&.release)
        end
      ensure
        Arrow.keep_alive(buf, codes)
      end

      private def decode_onpair_rows(
        dictionary : OnPairDictionary,
        codes : Pointer(C),
        ends : Pointer(Int32),
        lengths : Pointer(Int32),
        from : Int32,
        to : Int32,
        target : Pointer(UInt8),
        views : Pointer(Arrow::StringView),
        buffer : Int32,
      ) : Nil forall C
        offsets = dictionary.offsets.to_unsafe
        tokens = dictionary.bytes.to_unsafe
        size = dictionary.size
        code = from == 0 ? 0 : ends[from - 1]
        at = 0
        (from...to).each do |row|
          stop = ends[row]
          length = lengths[row]
          limit = at + length
          pos = at
          while code < stop
            token = codes[code].to_i32
            raise Error.new("Vortex OnPair code #{token} out of bounds for #{size} tokens") if token >= size
            start = offsets[token]
            # Every token written so far fits the string, so 16 more bytes fit the padding.
            break if pos > limit
            (target + pos).copy_from(tokens + start, 16)
            pos += (offsets[token + 1] &- start).to_i32!
            code += 1
          end
          raise Error.new("Vortex OnPair string decompressed to #{pos - at} bytes, expected #{length}") if pos != limit
          views[row] = if length > Arrow::StringView::INLINE_MAX_LEN
                         Arrow::StringView.make_outline(target + at, length, buffer, at)
                       elsif length > 0
                         Arrow::StringView.make_inline(target + at, length)
                       else
                         Arrow::StringView.new
                       end
          at = limit
        end
      ensure
        Arrow.keep_alive(dictionary)
      end
    end
  end
end

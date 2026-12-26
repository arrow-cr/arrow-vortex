require "flint"
require "sync"
require "wait_group"
require "./dtype"

module Arrow
  module Vortex
    # Exact FastLanes (1024-element transposed SIMD layout), ALP/ALP-RD, and FSST
    # bit-level kernels matching `vortex-fastlanes-0.76.0`, `vortex-alp-0.76.0`,
    # and `vortex-fsst-0.76.0` / `fsst-rs-0.5.11`.
    #
    # ```
    # input = Slice(UInt32).new(1024) { |i| (i % 16).to_u32 }
    # packed = Bytes.new(1024 * 4 // 8)
    # Arrow::Vortex::FastLanes.pack_chunk(input, 4, UInt32, packed, 0)
    #
    # output = Slice(UInt32).new(1024, 0_u32)
    # Arrow::Vortex::FastLanes.unpack_chunk(packed, 0, 4, UInt32, output)
    # output == input # => true
    # ```
    module FastLanes
      extend self

      # Fixed FastLanes SIMD chunk length (1024 elements).
      CHUNK = 1024
      # :nodoc:
      FL_ORDER = StaticArray[0, 4, 2, 6, 1, 5, 3, 7]

      # :nodoc:
      @[AlwaysInline]
      def fl_transpose(i : Int32) : Int32
        ((i & 15) << 6) + (FL_ORDER[(i >> 4) & 7] << 3) + (i >> 7)
      end

      # Compile-time bit-width specialized FastLanes unpack macro body.
      # Unrolls `row` at compile time inside its own dedicated `@[NoInline]` kernel
      # so each bit width is a small L1-I-cache-hot NEON function with zero register
      # pressure from the dispatch switch table.
      private macro fl_unpack_body(chunk_ptr, dst_ptr, bw, t_bits, log2_bits, lanes, elem_t, has_for, ref_val)
        mask = ({{elem_t}}.new(1) << {{bw}}) &- {{elem_t}}.new(1)
        {% fl_ord = [0, 4, 2, 6, 1, 5, 3, 7] %}
        {% for row in 0...t_bits %}
          {% row_base = (fl_ord[row >> 3] << 4) + ((row & 7) << 7) %}
          {% start_bit = row * bw %}
          {% word = start_bit >> log2_bits %}
          {% shift = start_bit & (t_bits - 1) %}
          {% rem = t_bits - shift %}
          src_lo = {{chunk_ptr}} + {{lanes * word}}
          dst_row = {{dst_ptr}} + {{row_base}}
          {% if rem >= bw %}
            {% if shift == 0 %}
              {{lanes}}.times do |lane|
                v = src_lo[lane] & mask
                {% if has_for %}
                  dst_row[lane] = v &+ {{ref_val}}
                {% else %}
                  dst_row[lane] = v
                {% end %}
              end
            {% elsif rem == bw %}
              {{lanes}}.times do |lane|
                v = src_lo[lane] >> {{shift}}
                {% if has_for %}
                  dst_row[lane] = v &+ {{ref_val}}
                {% else %}
                  dst_row[lane] = v
                {% end %}
              end
            {% else %}
              {{lanes}}.times do |lane|
                v = (src_lo[lane] >> {{shift}}) & mask
                {% if has_for %}
                  dst_row[lane] = v &+ {{ref_val}}
                {% else %}
                  dst_row[lane] = v
                {% end %}
              end
            {% end %}
          {% else %}
            src_hi = src_lo + {{lanes}}
            {{lanes}}.times do |lane|
              v = ((src_lo[lane] >> {{shift}}) | (src_hi[lane] << {{rem}})) & mask
              {% if has_for %}
                dst_row[lane] = v &+ {{ref_val}}
              {% else %}
                dst_row[lane] = v
              {% end %}
            end
          {% end %}
        {% end %}
      end

      private macro fl_pack_body(in_ptr, chunk_ptr, bw, t_bits, log2_bits, lanes, elem_t)
        mask = ({{elem_t}}.new(1) << {{bw}}) &- {{elem_t}}.new(1)
        {% fl_ord = [0, 4, 2, 6, 1, 5, 3, 7] %}
        {% for row in 0...t_bits %}
          {% row_base = (fl_ord[row >> 3] << 4) + ((row & 7) << 7) %}
          {% start_bit = row * bw %}
          {% word = start_bit >> log2_bits %}
          {% shift = start_bit & (t_bits - 1) %}
          {% rem = t_bits - shift %}
          src_row = {{in_ptr}} + {{row_base}}
          dst_lo = {{chunk_ptr}} + {{lanes * word}}
          {% if rem >= bw %}
            {% if shift == 0 %}
              {{lanes}}.times { |lane| dst_lo[lane] = src_row[lane] & mask }
            {% else %}
              {{lanes}}.times { |lane| dst_lo[lane] |= ((src_row[lane] & mask) << {{shift}}) }
            {% end %}
          {% else %}
            dst_hi = dst_lo + {{lanes}}
            {{lanes}}.times do |lane|
              val = src_row[lane] & mask
              dst_lo[lane] |= (val << {{shift}})
              dst_hi[lane] = (val >> {{rem}})
            end
          {% end %}
        {% end %}
      end

      # Generate isolated `@[NoInline]` specialized kernels per bit width so the
      # dispatch function stays tiny and each kernel stays 100% L1-I-cache-resident.
      {% for bw in 1..7 %}
        @[NoInline]
        private def unpack_u8_bw{{bw}}(chunk_ptr : Pointer(UInt8), dst_ptr : Pointer(UInt8)) : Nil
          fl_unpack_body(chunk_ptr, dst_ptr, {{bw}}, 8, 3, 128, UInt8, false, 0_u8)
        end

        @[NoInline]
        private def unpack_for_u8_bw{{bw}}(chunk_ptr : Pointer(UInt8), dst_ptr : Pointer(UInt8), ref_val : UInt8) : Nil
          fl_unpack_body(chunk_ptr, dst_ptr, {{bw}}, 8, 3, 128, UInt8, true, ref_val)
        end

        @[NoInline]
        private def pack_u8_bw{{bw}}(in_ptr : Pointer(UInt8), chunk_ptr : Pointer(UInt8)) : Nil
          fl_pack_body(in_ptr, chunk_ptr, {{bw}}, 8, 3, 128, UInt8)
        end
      {% end %}

      {% for bw in 1..15 %}
        @[NoInline]
        private def unpack_u16_bw{{bw}}(chunk_ptr : Pointer(UInt16), dst_ptr : Pointer(UInt16)) : Nil
          fl_unpack_body(chunk_ptr, dst_ptr, {{bw}}, 16, 4, 64, UInt16, false, 0_u16)
        end

        @[NoInline]
        private def unpack_for_u16_bw{{bw}}(chunk_ptr : Pointer(UInt16), dst_ptr : Pointer(UInt16), ref_val : UInt16) : Nil
          fl_unpack_body(chunk_ptr, dst_ptr, {{bw}}, 16, 4, 64, UInt16, true, ref_val)
        end

        @[NoInline]
        private def pack_u16_bw{{bw}}(in_ptr : Pointer(UInt16), chunk_ptr : Pointer(UInt16)) : Nil
          fl_pack_body(in_ptr, chunk_ptr, {{bw}}, 16, 4, 64, UInt16)
        end
      {% end %}

      {% for bw in 1..31 %}
        @[NoInline]
        private def unpack_u32_bw{{bw}}(chunk_ptr : Pointer(UInt32), dst_ptr : Pointer(UInt32)) : Nil
          fl_unpack_body(chunk_ptr, dst_ptr, {{bw}}, 32, 5, 32, UInt32, false, 0_u32)
        end

        @[NoInline]
        private def unpack_for_u32_bw{{bw}}(chunk_ptr : Pointer(UInt32), dst_ptr : Pointer(UInt32), ref_val : UInt32) : Nil
          fl_unpack_body(chunk_ptr, dst_ptr, {{bw}}, 32, 5, 32, UInt32, true, ref_val)
        end
      {% end %}

      {% for bw in 1..24 %}
        @[NoInline]
        private def pack_u32_bw{{bw}}(in_ptr : Pointer(UInt32), chunk_ptr : Pointer(UInt32)) : Nil
          fl_pack_body(in_ptr, chunk_ptr, {{bw}}, 32, 5, 32, UInt32)
        end
      {% end %}

      {% for bw in 1..32 %}
        @[NoInline]
        private def unpack_u64_bw{{bw}}(chunk_ptr : Pointer(UInt64), dst_ptr : Pointer(UInt64)) : Nil
          fl_unpack_body(chunk_ptr, dst_ptr, {{bw}}, 64, 6, 16, UInt64, false, 0_u64)
        end

        @[NoInline]
        private def unpack_for_u64_bw{{bw}}(chunk_ptr : Pointer(UInt64), dst_ptr : Pointer(UInt64), ref_val : UInt64) : Nil
          fl_unpack_body(chunk_ptr, dst_ptr, {{bw}}, 64, 6, 16, UInt64, true, ref_val)
        end
      {% end %}

      {% for bw in 1..24 %}
        @[NoInline]
        private def pack_u64_bw{{bw}}(in_ptr : Pointer(UInt64), chunk_ptr : Pointer(UInt64)) : Nil
          fl_pack_body(in_ptr, chunk_ptr, {{bw}}, 64, 6, 16, UInt64)
        end
      {% end %}

      @[NoInline]
      private def unpack_generic(chunk_ptr : Pointer(T), dst_ptr : Pointer(T), bit_width : Int32, t : T.class) : Nil forall T
        t_bits = {% if T == UInt8 %} 8 {% elsif T == UInt16 %} 16 {% elsif T == UInt32 %} 32 {% else %} 64 {% end %}
        log2_bits = {% if T == UInt8 %} 3 {% elsif T == UInt16 %} 4 {% elsif T == UInt32 %} 5 {% else %} 6 {% end %}
        lanes = {% if T == UInt8 %} 128 {% elsif T == UInt16 %} 64 {% elsif T == UInt32 %} 32 {% else %} 16 {% end %}
        fl = FL_ORDER.to_unsafe

        if bit_width == t_bits
          t_bits.times do |row|
            row_base = (fl[row >> 3] << 4) + ((row & 7) << 7)
            src_row = chunk_ptr + lanes * row
            dst_row = dst_ptr + row_base
            lanes.times { |lane| dst_row[lane] = src_row[lane] }
          end
          return
        end

        mask = (T.new(1) << bit_width) &- T.new(1)
        t_bits.times do |row|
          row_base = (fl[row >> 3] << 4) + ((row & 7) << 7)
          start_bit = row * bit_width
          word = start_bit >> log2_bits
          shift = start_bit & (t_bits - 1)
          rem = t_bits - shift
          src_lo = chunk_ptr + lanes * word
          dst_row = dst_ptr + row_base
          if rem >= bit_width
            lanes.times { |lane| dst_row[lane] = (src_lo[lane] >> shift) & mask }
          else
            src_hi = src_lo + lanes
            lanes.times { |lane| dst_row[lane] = ((src_lo[lane] >> shift) | (src_hi[lane] << rem)) & mask }
          end
        end
      end

      @[NoInline]
      private def unpack_for_generic(chunk_ptr : Pointer(T), dst_ptr : Pointer(T), bit_width : Int32, ref_val : T, t : T.class) : Nil forall T
        t_bits = {% if T == UInt8 %} 8 {% elsif T == UInt16 %} 16 {% elsif T == UInt32 %} 32 {% else %} 64 {% end %}
        log2_bits = {% if T == UInt8 %} 3 {% elsif T == UInt16 %} 4 {% elsif T == UInt32 %} 5 {% else %} 6 {% end %}
        lanes = {% if T == UInt8 %} 128 {% elsif T == UInt16 %} 64 {% elsif T == UInt32 %} 32 {% else %} 16 {% end %}
        fl = FL_ORDER.to_unsafe

        if bit_width == t_bits
          t_bits.times do |row|
            row_base = (fl[row >> 3] << 4) + ((row & 7) << 7)
            src_row = chunk_ptr + lanes * row
            dst_row = dst_ptr + row_base
            lanes.times { |lane| dst_row[lane] = src_row[lane] &+ ref_val }
          end
          return
        end

        mask = (T.new(1) << bit_width) &- T.new(1)
        t_bits.times do |row|
          row_base = (fl[row >> 3] << 4) + ((row & 7) << 7)
          start_bit = row * bit_width
          word = start_bit >> log2_bits
          shift = start_bit & (t_bits - 1)
          rem = t_bits - shift
          src_lo = chunk_ptr + lanes * word
          dst_row = dst_ptr + row_base
          if rem >= bit_width
            lanes.times { |lane| dst_row[lane] = ((src_lo[lane] >> shift) & mask) &+ ref_val }
          else
            src_hi = src_lo + lanes
            lanes.times { |lane| dst_row[lane] = (((src_lo[lane] >> shift) | (src_hi[lane] << rem)) & mask) &+ ref_val }
          end
        end
      end

      @[NoInline]
      private def pack_generic(in_ptr : Pointer(T), chunk_ptr : Pointer(T), bit_width : Int32, t : T.class) : Nil forall T
        t_bits = {% if T == UInt8 %} 8 {% elsif T == UInt16 %} 16 {% elsif T == UInt32 %} 32 {% else %} 64 {% end %}
        log2_bits = {% if T == UInt8 %} 3 {% elsif T == UInt16 %} 4 {% elsif T == UInt32 %} 5 {% else %} 6 {% end %}
        lanes = {% if T == UInt8 %} 128 {% elsif T == UInt16 %} 64 {% elsif T == UInt32 %} 32 {% else %} 16 {% end %}
        fl = FL_ORDER.to_unsafe

        if bit_width == t_bits
          t_bits.times do |row|
            row_base = (fl[row >> 3] << 4) + ((row & 7) << 7)
            src_row = in_ptr + row_base
            dst_row = chunk_ptr + lanes * row
            lanes.times { |lane| dst_row[lane] = src_row[lane] }
          end
          return
        end

        mask = (T.new(1) << bit_width) &- T.new(1)
        t_bits.times do |row|
          row_base = (fl[row >> 3] << 4) + ((row & 7) << 7)
          src_row = in_ptr + row_base
          start_bit = row * bit_width
          word = start_bit >> log2_bits
          shift = start_bit & (t_bits - 1)
          rem = t_bits - shift
          dst_lo = chunk_ptr + lanes * word
          if rem >= bit_width
            lanes.times do |lane|
              val = src_row[lane] & mask
              dst_lo[lane] |= (val << shift)
            end
          else
            dst_hi = dst_lo + lanes
            lanes.times do |lane|
              val = src_row[lane] & mask
              dst_lo[lane] |= (val << shift)
              dst_hi[lane] |= (val >> rem)
            end
          end
        end
      end

      # Raises unless `packed` holds the whole `bit_width`-packed chunk containing `last_idx`.
      # The unpackers below trust their caller to have checked this.
      def check_packed(packed : Bytes, last_idx : Int32, bit_width : Int32, t : T.class) : Nil forall T
        if bit_width < 0 || bit_width > sizeof(T) * 8
          raise Error.new("FastLanes bit width #{bit_width} out of range for #{sizeof(T) * 8}-bit values")
        end
        needed = ((last_idx >> 10).to_i64 + 1) * 128 * bit_width
        raise Error.new("FastLanes buffer holds #{packed.size} bytes, needs #{needed}") if last_idx < 0 || packed.size < needed
      end

      # Bounds-checked `unpack_element`.
      def unpack_checked(packed : Bytes, elem_idx : Int32, bit_width : Int32, t : T.class) : T forall T
        check_packed(packed, elem_idx, bit_width, T)
        unpack_element(packed.to_unsafe, elem_idx, bit_width, T)
      end

      # Unpacks a single 1024-element FastLanes bit-packed chunk of unsigned `T` (UInt8/UInt16/UInt32/UInt64).
      def unpack_chunk(packed : Bytes, chunk_byte_offset : Int32, bit_width : Int32, t : T.class, dst : Slice(T)) : Nil forall T
        if bit_width == 0
          dst.fill(T.zero)
          return
        end

        chunk_ptr = (packed.to_unsafe + chunk_byte_offset).as(Pointer(T))
        dst_ptr = dst.to_unsafe

        {% if T == UInt8 %}
          case bit_width
          {% for bw in 1..7 %}
          when {{bw}} then unpack_u8_bw{{bw}}(chunk_ptr, dst_ptr); return
          {% end %}
          end
        {% elsif T == UInt16 %}
          case bit_width
          {% for bw in 1..15 %}
          when {{bw}} then unpack_u16_bw{{bw}}(chunk_ptr, dst_ptr); return
          {% end %}
          end
        {% elsif T == UInt32 %}
          case bit_width
          {% for bw in 1..31 %}
          when {{bw}} then unpack_u32_bw{{bw}}(chunk_ptr, dst_ptr); return
          {% end %}
          end
        {% else %}
          case bit_width
          {% for bw in 1..32 %}
          when {{bw}} then unpack_u64_bw{{bw}}(chunk_ptr, dst_ptr); return
          {% end %}
          end
        {% end %}

        unpack_generic(chunk_ptr, dst_ptr, bit_width, T)
      end

      # Fused FastLanes BitUnpack + Frame-of-Reference (`&+ ref_val`) in a single
      # SIMD-friendly pass writing directly into `dst`.
      def unpack_chunk_for(packed : Bytes, chunk_byte_offset : Int32, bit_width : Int32, ref_val : T, t : T.class, dst : Slice(T)) : Nil forall T
        if bit_width == 0
          dst.fill(ref_val)
          return
        end

        chunk_ptr = (packed.to_unsafe + chunk_byte_offset).as(Pointer(T))
        dst_ptr = dst.to_unsafe

        {% if T == UInt8 %}
          case bit_width
          {% for bw in 1..7 %}
          when {{bw}} then unpack_for_u8_bw{{bw}}(chunk_ptr, dst_ptr, ref_val); return
          {% end %}
          end
        {% elsif T == UInt16 %}
          case bit_width
          {% for bw in 1..15 %}
          when {{bw}} then unpack_for_u16_bw{{bw}}(chunk_ptr, dst_ptr, ref_val); return
          {% end %}
          end
        {% elsif T == UInt32 %}
          case bit_width
          {% for bw in 1..31 %}
          when {{bw}} then unpack_for_u32_bw{{bw}}(chunk_ptr, dst_ptr, ref_val); return
          {% end %}
          end
        {% else %}
          case bit_width
          {% for bw in 1..32 %}
          when {{bw}} then unpack_for_u64_bw{{bw}}(chunk_ptr, dst_ptr, ref_val); return
          {% end %}
          end
        {% end %}

        unpack_for_generic(chunk_ptr, dst_ptr, bit_width, ref_val, T)
      end

      # Exact O(1) random-access unpacker for a single element `elem_idx` (including
      # encoding `offset`) from a FastLanes bit-packed buffer.
      @[AlwaysInline]
      def unpack_element(packed_ptr : Pointer(UInt8), elem_idx : Int32, bit_width : Int32, t : T.class) : T forall T
        return T.zero if bit_width == 0
        chunk = elem_idx >> 10
        k = elem_idx & 1023
        chunk_ptr = (packed_ptr + chunk * 128 * bit_width).as(Pointer(T))

        t_bits = {% if T == UInt8 %} 8 {% elsif T == UInt16 %} 16 {% elsif T == UInt32 %} 32 {% else %} 64 {% end %}
        log2_bits = {% if T == UInt8 %} 3 {% elsif T == UInt16 %} 4 {% elsif T == UInt32 %} 5 {% else %} 6 {% end %}
        lanes = {% if T == UInt8 %} 128 {% elsif T == UInt16 %} 64 {% elsif T == UInt32 %} 32 {% else %} 16 {% end %}
        lane = {% if T == UInt8 %} k & 127 {% elsif T == UInt16 %} k & 63 {% elsif T == UInt32 %} k & 31 {% else %} k & 15 {% end %}
        row = {% if T == UInt8 %}
                k >> 7
              {% elsif T == UInt16 %}
                (((k >> 6) & 1) << 3) | (k >> 7)
              {% elsif T == UInt32 %}
                (((((k >> 5) & 1) << 1) | ((k >> 6) & 1)) << 3) | (k >> 7)
              {% else %}
                (FL_ORDER.to_unsafe[(k >> 4) & 7] << 3) | (k >> 7)
              {% end %}

        return chunk_ptr[lanes * row + lane] if bit_width == t_bits

        start_bit = row * bit_width
        word = start_bit >> log2_bits
        shift = start_bit & (t_bits - 1)
        rem = t_bits - shift
        mask = (T.new(1) << bit_width) &- T.new(1)
        lo = chunk_ptr[lanes * word + lane] >> shift
        if rem >= bit_width
          lo & mask
        else
          hi = chunk_ptr[lanes * (word + 1) + lane]
          (lo | (hi << rem)) & mask
        end
      end

      # Packs a single 1024-element FastLanes bit-packed chunk of unsigned `T`.
      def pack_chunk(input : Slice(T), bit_width : Int32, t : T.class, dst : Bytes, chunk_byte_offset : Int32) : Nil forall T
        return if bit_width == 0
        in_ptr = input.to_unsafe
        chunk_ptr = (dst.to_unsafe + chunk_byte_offset).as(Pointer(T))

        {% if T == UInt8 %}
          case bit_width
          {% for bw in 1..7 %}
          when {{bw}} then pack_u8_bw{{bw}}(in_ptr, chunk_ptr); return
          {% end %}
          end
        {% elsif T == UInt16 %}
          case bit_width
          {% for bw in 1..15 %}
          when {{bw}} then pack_u16_bw{{bw}}(in_ptr, chunk_ptr); return
          {% end %}
          end
        {% elsif T == UInt32 %}
          case bit_width
          {% for bw in 1..24 %}
          when {{bw}} then pack_u32_bw{{bw}}(in_ptr, chunk_ptr); return
          {% end %}
          end
        {% else %}
          case bit_width
          {% for bw in 1..24 %}
          when {{bw}} then pack_u64_bw{{bw}}(in_ptr, chunk_ptr); return
          {% end %}
          end
        {% end %}

        pack_generic(in_ptr, chunk_ptr, bit_width, T)
      end

      # Undelta + untranspose a single 1024-element FastLanes delta chunk in a single
      # SIMD-friendly row-outer, lane-inner pass writing directly into `dst`.
      # Uses the exact involution identity: `fl_transpose(row_base + lane) == dst_base(lane) + row`.
      def undelta_chunk(
        bases : Slice(T),
        base_offset : Int32,
        deltas : Slice(T),
        delta_offset : Int32,
        t : T.class,
        dst : Slice(T),
      ) : Nil forall T
        b_ptr = bases.to_unsafe + base_offset
        d_ptr = deltas.to_unsafe + delta_offset
        dst_ptr = dst.to_unsafe
        fl = FL_ORDER.to_unsafe

        {% if T == UInt64 %}
          prev = uninitialized StaticArray(UInt64, 16)
          p_ptr = prev.to_unsafe
          16.times { |lane| p_ptr[lane] = b_ptr[lane] }
          64.times do |row|
            row_base = (fl[row >> 3] << 4) + ((row & 7) << 7)
            d_row = d_ptr + row_base
            16.times do |lane|
              v = p_ptr[lane] &+ d_row[lane]
              p_ptr[lane] = v
              dst_ptr[(lane << 6) + row] = v
            end
          end
        {% elsif T == UInt32 %}
          prev = uninitialized StaticArray(UInt32, 32)
          p_ptr = prev.to_unsafe
          32.times { |lane| p_ptr[lane] = b_ptr[lane] }
          32.times do |row|
            row_base = (fl[row >> 3] << 4) + ((row & 7) << 7)
            d_row = d_ptr + row_base
            16.times do |lane|
              v0 = p_ptr[lane] &+ d_row[lane]
              p_ptr[lane] = v0
              dst_ptr[(lane << 6) + row] = v0
              v1 = p_ptr[lane + 16] &+ d_row[lane + 16]
              p_ptr[lane + 16] = v1
              dst_ptr[(lane << 6) + 32 + row] = v1
            end
          end
        {% elsif T == UInt16 %}
          prev = uninitialized StaticArray(UInt16, 64)
          p_ptr = prev.to_unsafe
          64.times { |lane| p_ptr[lane] = b_ptr[lane] }
          16.times do |row|
            row_base = (fl[row >> 3] << 4) + ((row & 7) << 7)
            d_row = d_ptr + row_base
            64.times do |lane|
              v = p_ptr[lane] &+ d_row[lane]
              p_ptr[lane] = v
              dst_ptr[((lane & 15) << 6) + (fl[lane >> 4] << 3) + row] = v
            end
          end
        {% else %}
          prev = uninitialized StaticArray(UInt8, 128)
          p_ptr = prev.to_unsafe
          128.times { |lane| p_ptr[lane] = b_ptr[lane] }
          8.times do |row|
            d_row = d_ptr + (row << 7)
            128.times do |lane|
              v = p_ptr[lane] &+ d_row[lane]
              p_ptr[lane] = v
              dst_ptr[((lane & 15) << 6) + (fl[lane >> 4] << 3) + row] = v
            end
          end
        {% end %}
      end

      # Fused BitUnpack (+ optional FoR `ref_val`) + Undelta + Untranspose for a single
      # 1024-element chunk: unpacks into an L1 stack buffer via specialized NEON `unpack_chunk`
      # and immediately runs vectorized `undelta_chunk` straight into `dst` (zero intermediate
      # multi-MB `deltas` AlignedBuffer allocation!).
      def unpack_and_undelta_chunk(
        bases : Slice(T),
        base_offset : Int32,
        packed : Bytes,
        chunk_byte_offset : Int32,
        bit_width : Int32,
        ref_val : T,
        has_for : Bool,
        t : T.class,
        dst : Slice(T),
      ) : Nil forall T
        tmp = uninitialized StaticArray(T, 1024)
        tmp_slice = Slice.new(tmp.to_unsafe, CHUNK)
        if has_for
          unpack_chunk_for(packed, chunk_byte_offset, bit_width, ref_val, T, tmp_slice)
        else
          unpack_chunk(packed, chunk_byte_offset, bit_width, T, tmp_slice)
        end
        undelta_chunk(bases, base_offset, tmp_slice, 0, T, dst)
      end

      # Transpose + lane-wise delta encode a single 1024-element FastLanes chunk in a
      # single zero-allocation pass. Exact inverse of `undelta_chunk`.
      def delta_chunk(
        input : Slice(T),
        bases_dst : Slice(T),
        base_offset : Int32,
        deltas_dst : Slice(T),
        delta_offset : Int32,
        t : T.class,
      ) : Nil forall T
        in_ptr = input.to_unsafe
        b_ptr = bases_dst.to_unsafe + base_offset
        d_ptr = deltas_dst.to_unsafe + delta_offset
        fl = FL_ORDER.to_unsafe

        {% if T == UInt64 %}
          prev = uninitialized StaticArray(UInt64, 16)
          p_ptr = prev.to_unsafe
          16.times do |lane|
            v0 = in_ptr[lane << 6]
            b_ptr[lane] = v0
            p_ptr[lane] = v0
          end
          64.times do |row|
            row_base = (fl[row >> 3] << 4) + ((row & 7) << 7)
            d_row = d_ptr + row_base
            16.times do |lane|
              cur = in_ptr[(lane << 6) + row]
              d_row[lane] = cur &- p_ptr[lane]
              p_ptr[lane] = cur
            end
          end
        {% elsif T == UInt32 %}
          prev = uninitialized StaticArray(UInt32, 32)
          p_ptr = prev.to_unsafe
          16.times do |lane|
            v0 = in_ptr[lane << 6]
            b_ptr[lane] = v0
            p_ptr[lane] = v0
            v1 = in_ptr[(lane << 6) + 32]
            b_ptr[lane + 16] = v1
            p_ptr[lane + 16] = v1
          end
          32.times do |row|
            row_base = (fl[row >> 3] << 4) + ((row & 7) << 7)
            d_row = d_ptr + row_base
            16.times do |lane|
              c0 = in_ptr[(lane << 6) + row]
              d_row[lane] = c0 &- p_ptr[lane]
              p_ptr[lane] = c0
              c1 = in_ptr[(lane << 6) + 32 + row]
              d_row[lane + 16] = c1 &- p_ptr[lane + 16]
              p_ptr[lane + 16] = c1
            end
          end
        {% elsif T == UInt16 %}
          prev = uninitialized StaticArray(UInt16, 64)
          p_ptr = prev.to_unsafe
          64.times do |lane|
            v0 = in_ptr[((lane & 15) << 6) + (fl[lane >> 4] << 3)]
            b_ptr[lane] = v0
            p_ptr[lane] = v0
          end
          16.times do |row|
            row_base = (fl[row >> 3] << 4) + ((row & 7) << 7)
            d_row = d_ptr + row_base
            64.times do |lane|
              cur = in_ptr[((lane & 15) << 6) + (fl[lane >> 4] << 3) + row]
              d_row[lane] = cur &- p_ptr[lane]
              p_ptr[lane] = cur
            end
          end
        {% else %}
          prev = uninitialized StaticArray(UInt8, 128)
          p_ptr = prev.to_unsafe
          128.times do |lane|
            v0 = in_ptr[((lane & 15) << 6) + (fl[lane >> 4] << 3)]
            b_ptr[lane] = v0
            p_ptr[lane] = v0
          end
          8.times do |row|
            d_row = d_ptr + (row << 7)
            128.times do |lane|
              cur = in_ptr[((lane & 15) << 6) + (fl[lane >> 4] << 3) + row]
              d_row[lane] = cur &- p_ptr[lane]
              p_ptr[lane] = cur
            end
          end
        {% end %}
      end

      # Transposes a validity bitmap into FastLanes 1024-bit transposed chunks.
      # Exact inverse of `untranspose_bits` (pads trailing bits to valid=true).
      def transpose_bits(src_valid : Arrow::ValidityBitmap, orig_len : Int32, padded_len : Int32, pool : Arrow::MemoryPool) : Arrow::ValidityBitmap
        num_chunks = (padded_len + CHUNK - 1) // CHUNK
        words = Arrow::ValidityBitmap.words_for_bits(padded_len)
        buf = Arrow::AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
        dst = buf.data_ptr
        num_chunks.times do |c|
          base_bit = c * CHUNK
          CHUNK.times do |b|
            orig_idx = base_bit + b
            is_valid = orig_idx < orig_len ? src_valid.valid?(orig_idx) : true
            if is_valid
              dst_bit = base_bit + fl_transpose(b)
              dst[dst_bit >> 3] |= (1_u8 << (dst_bit & 7)) if dst_bit < padded_len
            end
          end
        end
        Arrow::ValidityBitmap.new(buf, 0, padded_len)
      end

      # Untransposes a FastLanes bit-transposed 1024-bit (128-byte) validity chunk.
      def untranspose_bits(src_valid : Arrow::ValidityBitmap, total_len : Int32, offset : Int32, out_len : Int32, pool : Arrow::MemoryPool) : Arrow::ValidityBitmap
        num_chunks = (total_len + CHUNK - 1) // CHUNK
        untransposed = Bytes.new(num_chunks * 128, 0_u8)
        num_chunks.times do |c|
          base_bit = c * CHUNK
          CHUNK.times do |b|
            src_idx = base_bit + fl_transpose(b)
            if src_idx < total_len && src_valid.valid?(src_idx)
              dst_bit = base_bit + b
              untransposed[dst_bit >> 3] |= (1_u8 << (dst_bit & 7))
            end
          end
        end

        words = Arrow::ValidityBitmap.words_for_bits(out_len)
        buf = Arrow::AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
        dst = buf.data_ptr
        out_len.times do |i|
          bit_idx = offset + i
          if ((untransposed[bit_idx >> 3] >> (bit_idx & 7)) & 1_u8) != 0_u8
            dst[i >> 3] |= (1_u8 << (i & 7))
          end
        end
        Arrow::ValidityBitmap.new(buf, 0, out_len)
      end

      @[AlwaysInline]
      private def from_u64(v : UInt64, t : T.class) : T forall T
        {% if T == UInt8 %}
          v.to_u8!
        {% elsif T == UInt16 %}
          v.to_u16!
        {% elsif T == UInt32 %}
          v.to_u32!
        {% else %}
          v
        {% end %}
      end
    end

    # Adaptive Lossless Floating-Point (ALP) encoders and lookup constants
    # matching `vortex-alp-0.76.0`.
    #
    # ```
    # pool = Arrow::MemoryPool.new
    # col = Arrow::Float64Array.from_values([1.25, 2.50, 3.75, 5.00], pool: pool)
    # begin
    #   if res = Arrow::Vortex::Alp.encode_f64(col)
    #     exp_e, exp_f, encoded, _patch_idx, _patch_vals = res
    #     encoded.size # => 4
    #   end
    # ensure
    #   col.release
    # end
    # ```
    module Alp
      # :nodoc:
      def valid_exponents?(e : Int32, f : Int32, ptype : PType) : Bool
        limit = ptype.f32? ? F10_F32.size : F10_F64.size
        0 <= e < limit && 0 <= f < limit
      end

      # :nodoc:
      F10_F32 = StaticArray[
        1.0_f32, 1e1_f32, 1e2_f32, 1e3_f32, 1e4_f32, 1e5_f32,
        1e6_f32, 1e7_f32, 1e8_f32, 1e9_f32, 1e10_f32,
      ]
      # :nodoc:
      IF10_F32 = StaticArray[
        1.0_f32, 1e-1_f32, 1e-2_f32, 1e-3_f32, 1e-4_f32, 1e-5_f32,
        1e-6_f32, 1e-7_f32, 1e-8_f32, 1e-9_f32, 1e-10_f32,
      ]
      # :nodoc:
      F10_F64 = StaticArray[
        1.0_f64, 1e1_f64, 1e2_f64, 1e3_f64, 1e4_f64, 1e5_f64,
        1e6_f64, 1e7_f64, 1e8_f64, 1e9_f64, 1e10_f64, 1e11_f64,
        1e12_f64, 1e13_f64, 1e14_f64, 1e15_f64, 1e16_f64, 1e17_f64,
        1e18_f64, 1e19_f64, 1e20_f64, 1e21_f64, 1e22_f64, 1e23_f64,
      ]
      # :nodoc:
      IF10_F64 = StaticArray[
        1.0_f64, 1e-1_f64, 1e-2_f64, 1e-3_f64, 1e-4_f64, 1e-5_f64,
        1e-6_f64, 1e-7_f64, 1e-8_f64, 1e-9_f64, 1e-10_f64, 1e-11_f64,
        1e-12_f64, 1e-13_f64, 1e-14_f64, 1e-15_f64, 1e-16_f64, 1e-17_f64,
        1e-18_f64, 1e-19_f64, 1e-20_f64, 1e-21_f64, 1e-22_f64, 1e-23_f64,
      ]

      # :nodoc:
      MAX_EXP_F64 = 18
      # :nodoc:
      MAX_EXP_F32 = 10
      # :nodoc:
      MAX_INT_F64 = 4_503_599_627_370_495.0_f64 # 2^52 - 1 (exact in IEEE-754 double)
      # :nodoc:
      MAX_INT_F32 = 8_388_607.0_f32 # 2^23 - 1 (exact in IEEE-754 float)
      # :nodoc:
      SWEET_F64 = 6_755_399_441_055_744.0_f64 # 2^51 + 2^52 (IEEE-754 fast round-to-nearest-even)
      # :nodoc:
      FAST_ROUND_MAX_F64 = 2_251_799_813_685_247.0_f64 # 2^51 - 1
      # :nodoc:
      SWEET_F32 = 12_582_912.0_f32 # 2^22 + 2^23
      # :nodoc:
      FAST_ROUND_MAX_F32 = 4_194_303.0_f32 # 2^22 - 1

      # Pure-Crystal ALP F64 encoder returning `{exp_e, exp_f, encoded_i64, patch_indices, patch_values}`
      # or `nil` if the exception rate exceeds `max_exception_ratio`.
      def encode_f64(
        col : Arrow::Float64Array,
        max_exception_ratio : Float64 = 0.10,
      ) : {Int32, Int32, Array(Int64), Array(UInt32), Array(Float64)}?
        len = col.length
        return nil if len == 0
        ptr = col.values_ptr

        # Collect up to 64 evenly-spaced non-null finite sample values
        samples = Array(Float64).new(Math.min(len, 64))
        step = Math.max(1, len // 64)
        i = 0
        while i < len && samples.size < 64
          if !col.null?(i)
            v = ptr[i]
            samples << v if v.finite?
          end
          i += step
        end
        return nil if samples.empty?

        best_e = 0
        best_f = 0
        best_score = Int64::MAX
        best_ok = 0

        (0..MAX_EXP_F64).each do |e|
          fe = F10_F64[e]
          ife = IF10_F64[e]
          (0..e).each do |f|
            ff = F10_F64[f]
            iff = IF10_F64[f]
            ok = 0
            min_enc = Int64::MAX
            max_enc = Int64::MIN
            samples.each do |v|
              scaled = (v * fe) * iff
              next unless scaled.finite? && scaled >= -MAX_INT_F64 && scaled <= MAX_INT_F64
              enc = scaled.round.to_i64
              dec = (enc.to_f64 * ff) * ife
              if dec.unsafe_as(UInt64) == v.unsafe_as(UInt64)
                ok += 1
                min_enc = enc if enc < min_enc
                max_enc = enc if enc > max_enc
              end
            end
            next if ok == 0
            exc = samples.size - ok
            span = (max_enc.to_u64! &- min_enc.to_u64!)
            bw = span == 0_u64 ? 0 : (64 - span.leading_zeros_count.to_i32)
            score = exc.to_i64 * 96_i64 + bw.to_i64 * samples.size.to_i64
            if score < best_score || (score == best_score && ok > best_ok)
              best_score = score
              best_e = e
              best_f = f
              best_ok = ok
            end
          end
        end

        return nil if best_ok == 0
        sample_exc_ratio = (samples.size - best_ok).to_f64 / samples.size.to_f64
        return nil if sample_exc_ratio > max_exception_ratio * 2.0

        fe = F10_F64[best_e]
        ife = IF10_F64[best_e]
        ff = F10_F64[best_f]
        iff = IF10_F64[best_f]

        encoded = Array(Int64).new(len, 0_i64)
        patch_indices = [] of UInt32
        patch_values = [] of Float64
        first_valid_enc : Int64? = nil
        max_exc = (len.to_f64 * max_exception_ratio).to_i32

        len.times do |idx|
          if col.null?(idx)
            encoded[idx] = first_valid_enc || 0_i64
            next
          end
          v = ptr[idx]
          matched = false
          if v.finite?
            scaled = (v * fe) * iff
            if scaled.finite? && scaled >= -MAX_INT_F64 && scaled <= MAX_INT_F64
              enc = scaled.round.to_i64
              dec = (enc.to_f64 * ff) * ife
              if dec.unsafe_as(UInt64) == v.unsafe_as(UInt64)
                encoded[idx] = enc
                first_valid_enc ||= enc
                matched = true
              end
            end
          end
          unless matched
            patch_indices << idx.to_u32
            patch_values << v
            return nil if patch_indices.size > max_exc
          end
        end

        # Fill exception / null slots with `first_valid_enc` to keep integer range minimal for FoR+BitPacking
        if fill = first_valid_enc
          patch_indices.each { |pi| encoded[pi.to_i32] = fill }
          if col.null_count > 0
            len.times { |idx| encoded[idx] = fill if col.null?(idx) }
          end
        end

        {best_e, best_f, encoded, patch_indices, patch_values}
      ensure
        Arrow.keep_alive(col)
      end

      # Pure-Crystal ALP F32 encoder returning `{exp_e, exp_f, encoded_i32, patch_indices, patch_values}`
      # or `nil` if the exception rate exceeds `max_exception_ratio`.
      def encode_f32(
        col : Arrow::Float32Array,
        max_exception_ratio : Float64 = 0.10,
      ) : {Int32, Int32, Array(Int32), Array(UInt32), Array(Float32)}?
        len = col.length
        return nil if len == 0
        ptr = col.values_ptr

        samples = Array(Float32).new(Math.min(len, 64))
        step = Math.max(1, len // 64)
        i = 0
        while i < len && samples.size < 64
          if !col.null?(i)
            v = ptr[i]
            samples << v if v.finite?
          end
          i += step
        end
        return nil if samples.empty?

        best_e = 0
        best_f = 0
        best_score = Int64::MAX
        best_ok = 0

        (0..MAX_EXP_F32).each do |e|
          fe = F10_F32[e]
          ife = IF10_F32[e]
          (0..e).each do |f|
            ff = F10_F32[f]
            iff = IF10_F32[f]
            ok = 0
            min_enc = Int32::MAX
            max_enc = Int32::MIN
            samples.each do |v|
              scaled = (v * fe) * iff
              next unless scaled.finite? && scaled >= -MAX_INT_F32 && scaled <= MAX_INT_F32
              enc = scaled.round.to_i32
              dec = (enc.to_f32 * ff) * ife
              if dec.unsafe_as(UInt32) == v.unsafe_as(UInt32)
                ok += 1
                min_enc = enc if enc < min_enc
                max_enc = enc if enc > max_enc
              end
            end
            next if ok == 0
            exc = samples.size - ok
            span = (max_enc.to_i64 - min_enc.to_i64).to_u64
            bw = span == 0_u64 ? 0 : (64 - span.leading_zeros_count.to_i32)
            score = exc.to_i64 * 64_i64 + bw.to_i64 * samples.size.to_i64
            if score < best_score || (score == best_score && ok > best_ok)
              best_score = score
              best_e = e
              best_f = f
              best_ok = ok
            end
          end
        end

        return nil if best_ok == 0
        sample_exc_ratio = (samples.size - best_ok).to_f64 / samples.size.to_f64
        return nil if sample_exc_ratio > max_exception_ratio * 2.0

        fe = F10_F32[best_e]
        ife = IF10_F32[best_e]
        ff = F10_F32[best_f]
        iff = IF10_F32[best_f]

        encoded = Array(Int32).new(len, 0_i32)
        patch_indices = [] of UInt32
        patch_values = [] of Float32
        first_valid_enc : Int32? = nil
        max_exc = (len.to_f64 * max_exception_ratio).to_i32

        len.times do |idx|
          if col.null?(idx)
            encoded[idx] = first_valid_enc || 0_i32
            next
          end
          v = ptr[idx]
          matched = false
          if v.finite?
            scaled = (v * fe) * iff
            if scaled.finite? && scaled >= -MAX_INT_F32 && scaled <= MAX_INT_F32
              enc = scaled.round.to_i32
              dec = (enc.to_f32 * ff) * ife
              if dec.unsafe_as(UInt32) == v.unsafe_as(UInt32)
                encoded[idx] = enc
                first_valid_enc ||= enc
                matched = true
              end
            end
          end
          unless matched
            patch_indices << idx.to_u32
            patch_values << v
            return nil if patch_indices.size > max_exc
          end
        end

        if fill = first_valid_enc
          patch_indices.each { |pi| encoded[pi.to_i32] = fill }
          if col.null_count > 0
            len.times { |idx| encoded[idx] = fill if col.null?(idx) }
          end
        end

        {best_e, best_f, encoded, patch_indices, patch_values}
      ensure
        Arrow.keep_alive(col)
      end

      # Pool-backed zero-GC ALP F64 encoder writing directly into an `AlignedBuffer`.
      def encode_f64_pooled(
        col : Arrow::Float64Array,
        pool : Arrow::MemoryPool,
        max_exception_ratio : Float64 = 0.10,
      ) : {Int32, Int32, Arrow::AlignedBuffer, Array(UInt32), Array(Float64)}?
        len = col.length
        return nil if len == 0
        ptr = col.values_ptr
        has_nulls = col.null_count > 0

        samples = Array(Float64).new(Math.min(len, 64))
        step = Math.max(1, len // 64)
        i = 0
        while i < len && samples.size < 64
          if !has_nulls || !col.null?(i)
            v = ptr[i]
            samples << v if v.finite?
          end
          i += step
        end
        return nil if samples.empty?

        best_e = 0
        best_f = 0
        best_score = Int64::MAX
        best_ok = 0

        (0..MAX_EXP_F64).each do |e|
          fe = F10_F64[e]
          ife = IF10_F64[e]
          (0..e).each do |f|
            ff = F10_F64[f]
            iff = IF10_F64[f]
            ok = 0
            min_enc = Int64::MAX
            max_enc = Int64::MIN
            samples.each do |v|
              scaled = (v * fe) * iff
              next unless scaled.finite? && scaled >= -MAX_INT_F64 && scaled <= MAX_INT_F64
              enc = scaled.round.to_i64
              dec = (enc.to_f64 * ff) * ife
              if dec.unsafe_as(UInt64) == v.unsafe_as(UInt64)
                ok += 1
                min_enc = enc if enc < min_enc
                max_enc = enc if enc > max_enc
              end
            end
            next if ok == 0
            exc = samples.size - ok
            span = (max_enc.to_u64! &- min_enc.to_u64!)
            bw = span == 0_u64 ? 0 : (64 - span.leading_zeros_count.to_i32)
            score = exc.to_i64 * 96_i64 + bw.to_i64 * samples.size.to_i64
            if score < best_score || (score == best_score && ok > best_ok)
              best_score = score
              best_e = e
              best_f = f
              best_ok = ok
            end
          end
        end

        return nil if best_ok == 0
        sample_exc_ratio = (samples.size - best_ok).to_f64 / samples.size.to_f64
        return nil if sample_exc_ratio > max_exception_ratio * 2.0

        fe = F10_F64[best_e]
        ife = IF10_F64[best_e]
        ff = F10_F64[best_f]
        iff = IF10_F64[best_f]

        enc_buf = Arrow::AlignedBuffer.allocate(len.to_i64 * 8_i64, pool: pool, zero: false)
        enc_ptr = enc_buf.as_ptr(Int64)
        patch_indices = [] of UInt32
        patch_values = [] of Float64
        first_valid_enc : Int64? = nil
        max_exc = (len.to_f64 * max_exception_ratio).to_i32

        begin
          if !has_nulls
            # Branchless 1024-element chunked ALP fast-round loop (LLVM NEON vectorizable!)
            # Matches `vortex-alp`'s `SWEET = 2^51 + 2^52` round-to-nearest-even kernel.
            chunk_start = 0
            while chunk_start < len
              chunk_n = Math.min(1024, len - chunk_start)
              in_p = ptr + chunk_start
              out_p = enc_ptr + chunk_start
              chunk_exc = 0

              if best_f == 0
                if chunk_n == 1024
                  1024.times do |k|
                    v = in_p[k]
                    scaled = v * fe
                    safe_s = (scaled.abs <= FAST_ROUND_MAX_F64) ? scaled : 0.0_f64
                    enc = ((safe_s + SWEET_F64) - SWEET_F64).to_i64!
                    dec = enc.to_f64 * ife
                    out_p[k] = enc
                    chunk_exc &+= (dec.unsafe_as(UInt64) != v.unsafe_as(UInt64)) ? 1 : 0
                  end
                else
                  k = 0
                  while k < chunk_n
                    v = in_p[k]
                    scaled = v * fe
                    safe_s = (scaled.abs <= FAST_ROUND_MAX_F64) ? scaled : 0.0_f64
                    enc = ((safe_s + SWEET_F64) - SWEET_F64).to_i64!
                    dec = enc.to_f64 * ife
                    out_p[k] = enc
                    chunk_exc &+= (dec.unsafe_as(UInt64) != v.unsafe_as(UInt64)) ? 1 : 0
                    k += 1
                  end
                end
              else
                if chunk_n == 1024
                  1024.times do |k|
                    v = in_p[k]
                    scaled = (v * fe) * iff
                    safe_s = (scaled.abs <= FAST_ROUND_MAX_F64) ? scaled : 0.0_f64
                    enc = ((safe_s + SWEET_F64) - SWEET_F64).to_i64!
                    dec = (enc.to_f64 * ff) * ife
                    out_p[k] = enc
                    chunk_exc &+= (dec.unsafe_as(UInt64) != v.unsafe_as(UInt64)) ? 1 : 0
                  end
                else
                  k = 0
                  while k < chunk_n
                    v = in_p[k]
                    scaled = (v * fe) * iff
                    safe_s = (scaled.abs <= FAST_ROUND_MAX_F64) ? scaled : 0.0_f64
                    enc = ((safe_s + SWEET_F64) - SWEET_F64).to_i64!
                    dec = (enc.to_f64 * ff) * ife
                    out_p[k] = enc
                    chunk_exc &+= (dec.unsafe_as(UInt64) != v.unsafe_as(UInt64)) ? 1 : 0
                    k += 1
                  end
                end
              end

              if chunk_exc == 0
                first_valid_enc ||= out_p[0]
              else
                if patch_indices.size + chunk_exc > max_exc
                  enc_buf.release
                  return nil
                end
                k = 0
                while k < chunk_n
                  v = in_p[k]
                  enc = out_p[k]
                  dec = best_f == 0 ? (enc.to_f64 * ife) : ((enc.to_f64 * ff) * ife)
                  if dec.unsafe_as(UInt64) != v.unsafe_as(UInt64)
                    patch_indices << (chunk_start + k).to_u32
                    patch_values << v
                  else
                    first_valid_enc ||= enc
                  end
                  k += 1
                end
              end
              chunk_start += chunk_n
            end
          else
            # Nullable fast-round chunked path: encode all lanes unconditionally, then
            # filter out exceptions at null indices and fill null slots cleanly!
            chunk_start = 0
            while chunk_start < len
              chunk_n = Math.min(1024, len - chunk_start)
              in_p = ptr + chunk_start
              out_p = enc_ptr + chunk_start
              chunk_exc = 0

              if best_f == 0
                k = 0
                while k < chunk_n
                  v = in_p[k]
                  scaled = v * fe
                  safe_s = (scaled.abs <= FAST_ROUND_MAX_F64) ? scaled : 0.0_f64
                  enc = ((safe_s + SWEET_F64) - SWEET_F64).to_i64!
                  dec = enc.to_f64 * ife
                  out_p[k] = enc
                  chunk_exc &+= (dec.unsafe_as(UInt64) != v.unsafe_as(UInt64)) ? 1 : 0
                  k += 1
                end
              else
                k = 0
                while k < chunk_n
                  v = in_p[k]
                  scaled = (v * fe) * iff
                  safe_s = (scaled.abs <= FAST_ROUND_MAX_F64) ? scaled : 0.0_f64
                  enc = ((safe_s + SWEET_F64) - SWEET_F64).to_i64!
                  dec = (enc.to_f64 * ff) * ife
                  out_p[k] = enc
                  chunk_exc &+= (dec.unsafe_as(UInt64) != v.unsafe_as(UInt64)) ? 1 : 0
                  k += 1
                end
              end

              if chunk_exc > 0
                k = 0
                while k < chunk_n
                  idx = chunk_start + k
                  unless col.null?(idx)
                    v = in_p[k]
                    enc = out_p[k]
                    dec = best_f == 0 ? (enc.to_f64 * ife) : ((enc.to_f64 * ff) * ife)
                    if dec.unsafe_as(UInt64) != v.unsafe_as(UInt64)
                      patch_indices << idx.to_u32
                      patch_values << v
                      if patch_indices.size > max_exc
                        enc_buf.release
                        return nil
                      end
                    else
                      first_valid_enc ||= enc
                    end
                  end
                  k += 1
                end
              elsif first_valid_enc.nil?
                k = 0
                while k < chunk_n
                  unless col.null?(chunk_start + k)
                    first_valid_enc = out_p[k]
                    break
                  end
                  k += 1
                end
              end
              chunk_start += chunk_n
            end
          end

          if fill = first_valid_enc
            patch_indices.each { |pi| enc_ptr[pi.to_i32] = fill }
            if has_nulls
              len.times { |idx| enc_ptr[idx] = fill if col.null?(idx) }
            end
          end

          {best_e, best_f, enc_buf, patch_indices, patch_values}
        rescue ex
          enc_buf.release
          raise ex
        end
      ensure
        Arrow.keep_alive(col, enc_buf)
      end

      # Pool-backed zero-GC ALP F32 encoder writing directly into an `AlignedBuffer`.
      def encode_f32_pooled(
        col : Arrow::Float32Array,
        pool : Arrow::MemoryPool,
        max_exception_ratio : Float64 = 0.10,
      ) : {Int32, Int32, Arrow::AlignedBuffer, Array(UInt32), Array(Float32)}?
        len = col.length
        return nil if len == 0
        ptr = col.values_ptr
        has_nulls = col.null_count > 0

        samples = Array(Float32).new(Math.min(len, 64))
        step = Math.max(1, len // 64)
        i = 0
        while i < len && samples.size < 64
          if !has_nulls || !col.null?(i)
            v = ptr[i]
            samples << v if v.finite?
          end
          i += step
        end
        return nil if samples.empty?

        best_e = 0
        best_f = 0
        best_score = Int64::MAX
        best_ok = 0

        (0..MAX_EXP_F32).each do |e|
          fe = F10_F32[e]
          ife = IF10_F32[e]
          (0..e).each do |f|
            ff = F10_F32[f]
            iff = IF10_F32[f]
            ok = 0
            min_enc = Int32::MAX
            max_enc = Int32::MIN
            samples.each do |v|
              scaled = (v * fe) * iff
              next unless scaled.finite? && scaled >= -MAX_INT_F32 && scaled <= MAX_INT_F32
              enc = scaled.round.to_i32
              dec = (enc.to_f32 * ff) * ife
              if dec.unsafe_as(UInt32) == v.unsafe_as(UInt32)
                ok += 1
                min_enc = enc if enc < min_enc
                max_enc = enc if enc > max_enc
              end
            end
            next if ok == 0
            exc = samples.size - ok
            span = (max_enc.to_i64 - min_enc.to_i64).to_u64
            bw = span == 0_u64 ? 0 : (64 - span.leading_zeros_count.to_i32)
            score = exc.to_i64 * 64_i64 + bw.to_i64 * samples.size.to_i64
            if score < best_score || (score == best_score && ok > best_ok)
              best_score = score
              best_e = e
              best_f = f
              best_ok = ok
            end
          end
        end

        return nil if best_ok == 0
        sample_exc_ratio = (samples.size - best_ok).to_f64 / samples.size.to_f64
        return nil if sample_exc_ratio > max_exception_ratio * 2.0

        fe = F10_F32[best_e]
        ife = IF10_F32[best_e]
        ff = F10_F32[best_f]
        iff = IF10_F32[best_f]

        enc_buf = Arrow::AlignedBuffer.allocate(len.to_i64 * 4_i64, pool: pool, zero: false)
        enc_ptr = enc_buf.as_ptr(Int32)
        patch_indices = [] of UInt32
        patch_values = [] of Float32
        first_valid_enc : Int32? = nil
        max_exc = (len.to_f64 * max_exception_ratio).to_i32

        begin
          chunk_start = 0
          while chunk_start < len
            chunk_n = Math.min(1024, len - chunk_start)
            in_p = ptr + chunk_start
            out_p = enc_ptr + chunk_start
            chunk_exc = 0

            if best_f == 0
              k = 0
              while k < chunk_n
                v = in_p[k]
                scaled = v * fe
                safe_s = (scaled.abs <= FAST_ROUND_MAX_F32) ? scaled : 0.0_f32
                enc = ((safe_s + SWEET_F32) - SWEET_F32).to_i32!
                dec = enc.to_f32 * ife
                out_p[k] = enc
                chunk_exc &+= (dec.unsafe_as(UInt32) != v.unsafe_as(UInt32)) ? 1 : 0
                k += 1
              end
            else
              k = 0
              while k < chunk_n
                v = in_p[k]
                scaled = (v * fe) * iff
                safe_s = (scaled.abs <= FAST_ROUND_MAX_F32) ? scaled : 0.0_f32
                enc = ((safe_s + SWEET_F32) - SWEET_F32).to_i32!
                dec = (enc.to_f32 * ff) * ife
                out_p[k] = enc
                chunk_exc &+= (dec.unsafe_as(UInt32) != v.unsafe_as(UInt32)) ? 1 : 0
                k += 1
              end
            end

            if chunk_exc == 0
              if first_valid_enc.nil?
                if !has_nulls
                  first_valid_enc = out_p[0]
                else
                  k = 0
                  while k < chunk_n
                    unless col.null?(chunk_start + k)
                      first_valid_enc = out_p[k]
                      break
                    end
                    k += 1
                  end
                end
              end
            else
              k = 0
              while k < chunk_n
                idx = chunk_start + k
                unless has_nulls && col.null?(idx)
                  v = in_p[k]
                  enc = out_p[k]
                  dec = best_f == 0 ? (enc.to_f32 * ife) : ((enc.to_f32 * ff) * ife)
                  if dec.unsafe_as(UInt32) != v.unsafe_as(UInt32)
                    patch_indices << idx.to_u32
                    patch_values << v
                    if patch_indices.size > max_exc
                      enc_buf.release
                      return nil
                    end
                  else
                    first_valid_enc ||= enc
                  end
                end
                k += 1
              end
            end
            chunk_start += chunk_n
          end

          if fill = first_valid_enc
            patch_indices.each { |pi| enc_ptr[pi.to_i32] = fill }
            if has_nulls
              len.times { |idx| enc_ptr[idx] = fill if col.null?(idx) }
            end
          end

          {best_e, best_f, enc_buf, patch_indices, patch_values}
        rescue ex
          enc_buf.release
          raise ex
        end
      ensure
        Arrow.keep_alive(col, enc_buf)
      end

      extend self
    end

    # Thread-safe pooled LZ4 block codec backed by `Flint::BlockCodec` for Vortex
    # LZ4-compressed buffers and segments (preserving 4-byte LE size-prepended framing
    # and `Arrow::Vortex::Error` semantics).
    #
    # ```
    # data = ("vortex-lz4-block-" * 16).to_slice
    # compressed = Arrow::Vortex::Lz4Codec.compress_size_prepended(data)
    # restored = Arrow::Vortex::Lz4Codec.decompress_size_prepended(compressed)
    # restored == data # => true
    # ```
    module Lz4Codec
      extend self

      # :nodoc:
      MAX_POOLED_CODECS = 32
      @@codec_mutex = Sync::Mutex.new
      @@codec_pool = [] of ::Flint::BlockCodec

      private def with_codec(& : ::Flint::BlockCodec -> T) : T forall T
        codec = @@codec_mutex.synchronize { @@codec_pool.pop? } || ::Flint::BlockCodec.new
        begin
          yield codec
        ensure
          @@codec_mutex.synchronize do
            @@codec_pool << codec if @@codec_pool.size < MAX_POOLED_CODECS
          end
        end
      end

      # Decompresses an LZ4 block with a 4-byte LE uncompressed size prefix.
      def decompress_size_prepended(src : Bytes) : Bytes
        raise Error.new("LZ4 buffer too short (#{src.size} bytes)") if src.size < 4
        expected = IO::ByteFormat::LittleEndian.decode(UInt32, src[0, 4])
        if expected > Int32::MAX.to_u32
          raise Error.new("LZ4 prepended uncompressed size overflow: #{expected}")
        end
        return Bytes.empty if expected == 0_u32 && src.size == 4
        # An LZ4 block cannot expand by more than 255x.
        raise Error.new("LZ4 block of #{src.size} bytes cannot hold #{expected} bytes") if expected > src.size.to_u64 * 255
        decompress_block(src[4..], expected.to_i32)
      end

      # Decompresses a raw LZ4 block `src` whose exact uncompressed byte length is `expected_len`.
      def decompress_block(src : Bytes, expected_len : Int32) : Bytes
        raise Error.new("Negative expected_len: #{expected_len}") if expected_len < 0
        return Bytes.empty if expected_len == 0 && src.empty?
        with_codec { |c| c.decompress_raw_exact(src, expected_len) }
      rescue ex : ::Flint::Error
        raise Error.new(ex.message)
      end

      # Compresses `src` as an LZ4 block prefixed with its 4-byte little-endian uncompressed size.
      def compress_size_prepended(src : Bytes) : Bytes
        with_codec { |c| c.compress(src) }
      rescue ex : ::Flint::Error
        raise Error.new(ex.message)
      end

      # Compresses `src` into a raw LZ4 block without a length prefix.
      def compress_block(src : Bytes) : Bytes
        return Bytes.empty if src.empty?
        with_codec { |c| c.compress_raw(src) }
      rescue ex : ::Flint::Error
        raise Error.new(ex.message)
      end
    end

    # Exact FSST byte-level trainer, compressor & decompressor (`fsst-rs-0.5.11`).
    #
    # ```
    # samples = ["https://api.example.com/v1/orders".to_slice, "https://api.example.com/v1/users".to_slice]
    # table = Arrow::Vortex::Fsst.train_table(samples)
    # buf = IO::Memory.new
    # table.compress_into(samples[0], buf)
    # restored = Arrow::Vortex::Fsst.decompress(table.symbols, table.symbol_lengths, buf.to_slice, samples[0].size)
    # restored == samples[0] # => true
    # ```
    module Fsst
      extend self

      # Escape byte (`0xFF`) introducing a single literal uncompressed byte in an FSST stream.
      ESCAPE_CODE = 0xFF_u8
      # Maximum number of symbols in an FSST symbol table (`0..254`).
      MAX_SYMBOLS = 255
      # Maximum byte length of a single FSST symbol (`1..8` bytes).
      MAX_SYM_LEN = 8

      # :nodoc:
      struct SymKey
        # Slot count of the lossy hash table that `fsst-rs` rebuilds from a stored symbol table.
        OFFICIAL_SLOTS = 2048

        getter word : UInt64
        getter len : UInt8

        # Slot this symbol of 3 or more bytes occupies in `fsst-rs`'s lossy hash table.
        def official_slot : Int32
          prefix = @word & 0xFFFFFF_u64
          ((prefix &* 2_971_215_073_u64 ^ (prefix >> 15)) & (OFFICIAL_SLOTS - 1)).to_i32
        end

        def initialize(@word : UInt64, @len : UInt8)
        end

        @[AlwaysInline]
        def self.from_slice(ptr : Pointer(UInt8), len : Int32) : SymKey
          w = 0_u64
          k = 0
          while k < len
            w |= ptr[k].to_u64 << (k * 8)
            k += 1
          end
          new(w, len.to_u8)
        end

        def to_bytes : Bytes
          b = Bytes.new(@len.to_i32)
          w = @word
          @len.to_i32.times do |k|
            b[k] = (w & 0xFF_u64).to_u8
            w >>= 8
          end
          b
        end
      end

      # :nodoc:
      struct HashSlot
        getter val : UInt64
        getter icl : UInt64

        def initialize(@val : UInt64 = 0_u64, @icl : UInt64 = 0_u64)
        end
      end

      # Compiled symbol table for O(1) L1-hot direct-mapped longest-prefix matching
      # (zero GC Hash lookups, single 16-byte load on 3..8-byte symbol hits).
      #
      # ```
      # table = Arrow::Vortex::Fsst::SymbolTable.new(["http://".to_slice, ".com".to_slice])
      # table.num_syms # => 2
      # ```
      class SymbolTable
        # :nodoc:
        HASH_SIZE = 2048
        # :nodoc:
        HASH_MASK = 2047
        # :nodoc:
        HASH_SHIFT = 53
        # :nodoc:
        HASH_MULT = 0x9e3779b97f4a7c15_u64

        # Packed symbol buffer (`#num_syms * 8` bytes, 8 bytes per symbol).
        getter symbols : Bytes
        # Byte length of each symbol (`#num_syms` bytes, each `1..8`).
        getter symbol_lengths : Bytes
        # Number of symbols stored in this table (`0..255`).
        getter num_syms : Int32
        # Single-byte direct lookup (0..254 code, or 0xFF if absent)
        @single : StaticArray(UInt8, 256)
        # Packed 64-bit symbols + lengths (used by train_table)
        @sym_u64 : StaticArray(UInt64, 256)
        @sym_lens : StaticArray(UInt8, 256)
        # 2048-slot (32 KiB, L1-cache-resident) direct-mapped table for 3..8-byte symbols
        @hash_tab : Slice(HashSlot)
        # 65536-entry direct 2-byte prefix fallback table: bits 0..7 = code, bits 8..15 = len (1 or 2)
        @short_tab : Slice(UInt16)

        # Builds a compiled `SymbolTable` from `sym_list`, sorting symbols into
        # official `vortex-fsst` order (multi-byte symbols in non-decreasing length
        # order followed by single-byte symbols).
        def initialize(
          sym_list : Array(Bytes),
          short_tab_storage : Slice(UInt16)? = nil,
          hash_tab_storage : Slice(HashSlot)? = nil,
        )
          # Enforce official FSST symbol table ordering (required by vortex-fsst):
          # multi-byte symbols first in non-decreasing length order (2..8),
          # followed by 1-byte symbols at the end. Empty symbols are excluded.
          ordered = Array(Bytes).new(Math.min(sym_list.size, MAX_SYMBOLS))
          sym_list.each do |s|
            next if s.empty?
            break if ordered.size >= MAX_SYMBOLS
            ordered << s
          end
          ordered.sort! do |a, b|
            la = Math.min(a.size, MAX_SYM_LEN)
            lb = Math.min(b.size, MAX_SYM_LEN)
            ka = la == 1 ? 9 : la
            kb = lb == 1 ? 9 : lb
            ka <=> kb
          end

          @num_syms = ordered.size
          @symbols = Bytes.new(@num_syms * 8, 0_u8)
          @symbol_lengths = Bytes.new(@num_syms, 0_u8)
          @single = StaticArray(UInt8, 256).new(ESCAPE_CODE)
          @sym_u64 = StaticArray(UInt64, 256).new(0_u64)
          @sym_lens = StaticArray(UInt8, 256).new(0_u8)
          @short_tab = short_tab_storage || Slice(UInt16).new(65_536)
          if hts = hash_tab_storage
            Intrinsics.memset(hts.to_unsafe.as(Void*), 0_u8, (HASH_SIZE * sizeof(HashSlot)).to_u64, false)
            @hash_tab = hts
          else
            @hash_tab = Slice(HashSlot).new(HASH_SIZE, HashSlot.new)
          end

          @num_syms.times do |code|
            s = ordered[code]
            slen = Math.min(s.size, MAX_SYM_LEN)
            @symbol_lengths[code] = slen.to_u8
            @sym_lens[code] = slen.to_u8
            w = 0_u64
            slen.times do |k|
              b = s[k]
              @symbols[code * 8 + k] = b
              w |= b.to_u64 << (k * 8)
            end
            @sym_u64[code] = w
            if slen == 1
              @single[s[0].to_i32] = code.to_u8
            end
          end

          # Populate 65536-entry 2-byte fallback table via 8 doubling memcpys (~1 us)
          st_ptr = @short_tab.to_unsafe
          256.times do |b0|
            st_ptr[b0] = @single.to_unsafe[b0].to_u16 | 0x0100_u16
          end
          chunk = 256
          while chunk < 65_536
            Intrinsics.memcpy((st_ptr + chunk).as(Void*), st_ptr.as(Void*), (chunk * 2).to_u64, false)
            chunk <<= 1
          end

          # Overlay 2-byte symbols directly into @short_tab
          @num_syms.times do |code|
            if @sym_lens.to_unsafe[code] == 2_u8
              key2 = (@sym_u64.to_unsafe[code] & 0xFFFF_u64).to_i32
              st_ptr[key2] = code.to_u16 | 0x0200_u16
            end
          end

          # Insert 3..8-byte symbols into open-addressed 2048-slot L1-hot hash table
          # (load factor <= 12.5%, zero dropped symbols), iterating longest-first so
          # the first matching entry in a probe chain is guaranteed to be longest.
          ht_ptr = @hash_tab.to_unsafe
          (@num_syms - 1).downto(0) do |code|
            slen = @sym_lens.to_unsafe[code].to_i32
            next if slen < 3
            w = @sym_u64.to_unsafe[code]
            h3 = (((w & 0xFFFFFF_u64) &* HASH_MULT) >> HASH_SHIFT).to_i32
            while ht_ptr[h3].icl != 0_u64
              h3 = (h3 + 1) & HASH_MASK
            end
            ignored_bits = ((8 - slen) * 8).to_u64
            icl = ignored_bits | (code.to_u64 << 8) | (slen.to_u64 << 16)
            ht_ptr[h3] = HashSlot.new(w, icl)
          end
        end

        # :nodoc:
        @[AlwaysInline]
        def sym_u64_at(code : Int32) : UInt64
          @sym_u64.to_unsafe[code]
        end

        # :nodoc:
        @[AlwaysInline]
        def sym_len_at(code : Int32) : Int32
          @sym_lens.to_unsafe[code].to_i32
        end

        # Finds the longest matching symbol at `src_ptr[0, rem]`, returning `{code, matched_len}`
        # or `{ESCAPE_CODE, 1}` if no symbol matches. L1 hash probe + O(1) short fallback!
        @[AlwaysInline]
        def find_longest_ptr(src_ptr : Pointer(UInt8), rem : Int32) : {UInt8, Int32}
          if rem >= 8
            w = src_ptr.as(UInt64*).value
            ht_ptr = @hash_tab.to_unsafe
            h3 = (((w & 0xFFFFFF_u64) &* HASH_MULT) >> HASH_SHIFT).to_i32
            while (icl = ht_ptr[h3].icl) != 0_u64
              mask = UInt64::MAX >> (icl & 63_u64)
              if (w & mask) == ht_ptr[h3].val
                return {((icl >> 8) & 0xFF_u64).to_u8, ((icl >> 16) & 0xFF_u64).to_i32}
              end
              h3 = (h3 + 1) & HASH_MASK
            end
            entry = @short_tab.to_unsafe[(w & 0xFFFF_u64).to_i32]
            return {(entry & 0xFF_u16).to_u8, (entry >> 8).to_i32}
          elsif rem >= 2
            w = if rem >= 4
                  v = src_ptr.as(UInt32*).value.to_u64
                  k = 4
                  while k < rem
                    v |= src_ptr[k].to_u64 << (k * 8)
                    k += 1
                  end
                  v
                elsif rem == 3
                  src_ptr.as(UInt16*).value.to_u64 | (src_ptr[2].to_u64 << 16)
                else
                  src_ptr.as(UInt16*).value.to_u64
                end
            if rem >= 3
              ht_ptr = @hash_tab.to_unsafe
              h3 = (((w & 0xFFFFFF_u64) &* HASH_MULT) >> HASH_SHIFT).to_i32
              while (icl = ht_ptr[h3].icl) != 0_u64
                slen = ((icl >> 16) & 0xFF_u64).to_i32
                if slen <= rem
                  mask = UInt64::MAX >> (icl & 63_u64)
                  if (w & mask) == ht_ptr[h3].val
                    return {((icl >> 8) & 0xFF_u64).to_u8, slen}
                  end
                end
                h3 = (h3 + 1) & HASH_MASK
              end
            end
            entry = @short_tab.to_unsafe[(w & 0xFFFF_u64).to_i32]
            return {(entry & 0xFF_u16).to_u8, (entry >> 8).to_i32}
          end
          {@single.to_unsafe[src_ptr[0].to_i32], 1}
        end

        # Finds the longest matching symbol starting at `src[pos..]`, returning
        # `{code, matched_len}` or `{ESCAPE_CODE, 1}` when no symbol matches.
        @[AlwaysInline]
        def find_longest(src : Bytes, pos : Int32) : {UInt8, Int32}
          find_longest_ptr(src.to_unsafe + pos, src.size - pos)
        end

        # Returns the slice of bytes represented by symbol `code`.
        def symbol_bytes(code : Int32) : Bytes
          slen = @symbol_lengths[code].to_i32
          @symbols[code * 8, slen]
        end

        # Compresses `src_ptr[0, len]` directly into `dst_ptr` (caller guarantees
        # at least `len * 2` writable bytes at `dst_ptr`). Returns bytes written.
        @[AlwaysInline]
        def compress_raw(src_ptr : Pointer(UInt8), len : Int32, dst_ptr : Pointer(UInt8)) : Int32
          pos = 0
          out_p = dst_ptr
          ht_ptr = @hash_tab.to_unsafe
          st_ptr = @short_tab.to_unsafe

          # Fast main loop while >= 8 bytes remain: 1-probe L1-hot fast path +
          # branchless speculative escape store (matching `fsst-rs` `compress_word`).
          fast_end = len - 8
          while pos <= fast_end
            w = (src_ptr + pos).as(UInt64*).value
            h3 = (((w & 0xFFFFFF_u64) &* HASH_MULT) >> HASH_SHIFT).to_i32
            slot0 = ht_ptr[h3]
            icl = slot0.icl
            if icl != 0_u64
              mask = UInt64::MAX >> (icl & 63_u64)
              if (w & mask) == slot0.val
                out_p.value = ((icl >> 8) & 0xFF_u64).to_u8
                out_p += 1
                pos += ((icl >> 16) & 0xFF_u64).to_i32
                next
              end
              # Rare collision chain fallback (~5% of probes)
              matched = false
              h3 = (h3 + 1) & HASH_MASK
              while (icl = ht_ptr[h3].icl) != 0_u64
                mask = UInt64::MAX >> (icl & 63_u64)
                if (w & mask) == ht_ptr[h3].val
                  out_p.value = ((icl >> 8) & 0xFF_u64).to_u8
                  out_p += 1
                  pos += ((icl >> 16) & 0xFF_u64).to_i32
                  matched = true
                  break
                end
                h3 = (h3 + 1) & HASH_MASK
              end
              next if matched
            end
            # Branchless 1/2-byte symbol or escape store (speculatively writes literal byte at out_p[1])
            entry = st_ptr[(w & 0xFFFF_u64).to_i32]
            code = (entry & 0xFF_u16).to_u8
            out_p[0] = code
            out_p[1] = (w & 0xFF_u64).to_u8
            out_p += (code == ESCAPE_CODE ? 2 : 1)
            pos += (entry >> 8).to_i32
          end

          # Tail (< 8 bytes remaining)
          while pos < len
            code, mlen = find_longest_ptr(src_ptr + pos, len - pos)
            if code == ESCAPE_CODE
              out_p[0] = ESCAPE_CODE
              out_p[1] = src_ptr[pos]
              out_p += 2
              pos += 1
            else
              out_p.value = code
              out_p += 1
              pos += mlen
            end
          end
          (out_p - dst_ptr).to_i32
        end

        # Compresses `src` using this symbol table and appends the FSST-encoded bytes
        # to `dst`, returning the number of compressed bytes written.
        def compress_into(src : Bytes, dst : IO::Memory | Arrow::AlignedBufferIO) : Int32
          start_pos = dst.pos.to_i32
          pos = 0
          len = src.size
          src_ptr = src.to_unsafe
          while pos < len
            code, mlen = find_longest_ptr(src_ptr + pos, len - pos)
            if code == ESCAPE_CODE
              dst.write_byte(ESCAPE_CODE)
              dst.write_byte(src_ptr[pos])
              pos += 1
            else
              dst.write_byte(code)
              pos += mlen
            end
          end
          dst.pos.to_i32 - start_pos
        end
      end

      # Trains an FSST symbol table on a sample of `col` and compresses all valid strings
      # into Vortex 0.76's 3-buffer representation:
      # `{symbols, symbol_lengths, compressed_bytes, uncompressed_lengths, codes_offsets}`
      def train_and_compress(col : Arrow::Utf8ViewArray) : {Bytes, Bytes, Bytes, Array(UInt32), Array(UInt32)}
        len = col.length
        # Gather sample up to ~32 KiB
        sample = [] of Bytes
        sample_bytes = 0
        max_sample = 32_768
        step = Math.max(1, len // 512)
        i = 0
        while i < len && sample_bytes < max_sample
          unless col.null?(i)
            s = col.raw_bytes(i)
            unless s.empty?
              sample << s
              sample_bytes += s.size
            end
          end
          i += step
        end
        if sample_bytes < max_sample && step > 1
          len.times do |j|
            break if sample_bytes >= max_sample
            next if j % step == 0 || col.null?(j)
            s = col.raw_bytes(j)
            unless s.empty?
              sample << s
              sample_bytes += s.size
            end
          end
        end

        table = train_table(sample)

        uncomp_lens = Array(UInt32).new(len, 0_u32)
        codes_offsets = Array(UInt32).new(len + 1, 0_u32)
        comp_io = IO::Memory.new(Math.max(sample_bytes, 64))

        len.times do |idx|
          codes_offsets[idx] = comp_io.pos.to_u32
          unless col.null?(idx)
            s = col.raw_bytes(idx)
            uncomp_lens[idx] = s.size.to_u32
            table.compress_into(s, comp_io) unless s.empty?
          end
        end
        codes_offsets[len] = comp_io.pos.to_u32

        {table.symbols, table.symbol_lengths, comp_io.to_slice, uncomp_lens, codes_offsets}
      ensure
        Arrow.keep_alive(col)
      end

      # Zero-GC pool-backed FSST trainer + compressor returning the compressed data
      # inside an off-GC `AlignedBuffer` (plus byte length) so large string flushes
      # avoid multi-MiB Boehm GC allocations and pauses.
      def train_and_compress_to_buffer(
        col : Arrow::Utf8ViewArray,
        pool : Arrow::MemoryPool,
        execution_context : Fiber::ExecutionContext? = nil,
      ) : {Bytes, Bytes, Arrow::AlignedBuffer, Int32, Arrow::UInt32Array, Arrow::UInt32Array}
        len = col.length
        has_nulls = col.null_count > 0
        sample = [] of Bytes
        sample_bytes = 0
        # Official FSST sample cap (16 KiB) with an ODD stride coprime to all powers of 2
        # (prevents power-of-2 modulo aliasing like `i % 256` on periodic columns!).
        max_sample = 16_384
        raw_step = Math.max(1, len // 300)
        step = raw_step > 1 ? (raw_step | 1) : 1
        i = 0
        while i < len && sample_bytes < max_sample
          if !has_nulls || !col.null?(i)
            s = col.raw_bytes(i)
            unless s.empty?
              sample << s
              sample_bytes += s.size
            end
          end
          i += step
        end
        if sample_bytes < max_sample && step > 1
          len.times do |j|
            break if sample_bytes >= max_sample
            next if j % step == 0 || (has_nulls && col.null?(j))
            s = col.raw_bytes(j)
            unless s.empty?
              sample << s
              sample_bytes += s.size
            end
          end
        end

        table = train_table(sample)

        ul_buf = Arrow::AlignedBuffer.allocate(len.to_i64 * 4_i64, pool: pool, zero: has_nulls)
        co_buf = begin
          Arrow::AlignedBuffer.allocate((len + 1).to_i64 * 4_i64, pool: pool, zero: false)
        rescue ex
          ul_buf.release
          raise ex
        end
        begin
          ul_ptr = ul_buf.as_ptr(UInt32)
          co_ptr = co_buf.as_ptr(UInt32)

          {% if flag?(:execution_context) %}
            if len >= 8_192
              workers = Math.min(8, Math.max(2, System.cpu_count.to_i32))
              if workers >= 2
                comp_buf, comp_len = compress_column_parallel_buf(col, table, ul_ptr, co_ptr, len, has_nulls, workers, pool, execution_context)
                ul_col = Arrow::UInt32Array.new(ul_buf, len)
                co_col = Arrow::UInt32Array.new(co_buf, len + 1)
                return {table.symbols, table.symbol_lengths, comp_buf, comp_len, ul_col, co_col}
              end
            end
          {% end %}

          comp_buf, comp_len = compress_column_serial_buf(col, table, ul_ptr, co_ptr, len, has_nulls, pool)
          ul_col = Arrow::UInt32Array.new(ul_buf, len)
          co_col = Arrow::UInt32Array.new(co_buf, len + 1)
          {table.symbols, table.symbol_lengths, comp_buf, comp_len, ul_col, co_col}
        rescue ex
          ul_buf.release
          co_buf.release
          raise ex
        end
      ensure
        Arrow.keep_alive(col)
      end

      # Pool-backed variant returning off-GC `UInt32Array`s for `uncomp_lens` and
      # `codes_offsets` and a `Bytes` copy of compressed data.
      def train_and_compress_pooled(
        col : Arrow::Utf8ViewArray,
        pool : Arrow::MemoryPool,
        execution_context : Fiber::ExecutionContext? = nil,
      ) : {Bytes, Bytes, Bytes, Arrow::UInt32Array, Arrow::UInt32Array}
        syms, lens, comp_buf, comp_len, ul_col, co_col = train_and_compress_to_buffer(col, pool, execution_context)
        begin
          comp_bytes = Bytes.new(comp_len)
          Arrow::AlignedLibC.memcpy(comp_bytes.to_unsafe.as(Void*), comp_buf.data_ptr.as(Void*), comp_len.to_u64) if comp_len > 0
          {syms, lens, comp_bytes, ul_col, co_col}
        ensure
          comp_buf.release
        end
      end

      private def compress_column_serial_buf(
        col : Arrow::Utf8ViewArray,
        table : SymbolTable,
        ul_ptr : Pointer(UInt32),
        co_ptr : Pointer(UInt32),
        len : Int32,
        has_nulls : Bool,
        pool : Arrow::MemoryPool,
      ) : {Arrow::AlignedBuffer, Int32}
        views_ptr = col.views_ptr
        data_bufs_ptr = col.data_buffers.to_unsafe
        validity = has_nulls ? col.validity : nil

        total_raw = 0_i64
        if validity
          len.times do |idx|
            if validity.valid?(idx)
              slen = views_ptr[idx].length
              ul_ptr[idx] = slen.to_u32
              total_raw += slen.to_i64
            end
          end
        else
          len.times do |idx|
            slen = views_ptr[idx].length
            ul_ptr[idx] = slen.to_u32
            total_raw += slen.to_i64
          end
        end

        init_cap = Math.max(64_i64, Math.min(total_raw + 256_i64, (total_raw * 2_i64) + 16_i64))
        out_buf = Arrow::AlignedBuffer.allocate(init_cap, pool: pool, zero: false)
        begin
          out_ptr = out_buf.data_ptr
          out_cap = init_cap
          out_pos = 0_i64

          len.times do |idx|
            co_ptr[idx] = out_pos.to_u32
            next if validity && !validity.valid?(idx)
            vp = views_ptr + idx
            slen = vp.value.length
            next if slen == 0
            needed = out_pos + slen.to_i64 * 2_i64
            if needed > out_cap
              new_cap = Math.max(needed, out_cap * 2_i64)
              new_buf = Arrow::AlignedBuffer.allocate(new_cap, pool: pool, zero: false)
              Arrow::AlignedLibC.memcpy(new_buf.data_ptr.as(Void*), out_ptr.as(Void*), out_pos.to_u64) if out_pos > 0
              out_buf.release
              out_buf = new_buf
              out_ptr = new_buf.data_ptr
              out_cap = new_cap
            end
            sptr = if slen <= Arrow::StringView::INLINE_MAX_LEN
                     vp.as(Pointer(UInt8)) + 4
                   else
                     data_bufs_ptr[vp.value.buffer_index].data_ptr + vp.value.buffer_offset
                   end
            out_pos += table.compress_raw(sptr, slen, out_ptr + out_pos).to_i64
          end
          co_ptr[len] = out_pos.to_u32
          {out_buf, out_pos.to_i32}
        rescue ex
          out_buf.release
          raise ex
        end
      ensure
        Arrow.keep_alive(col, out_buf)
      end

      {% if flag?(:execution_context) %}
        private def compress_column_parallel_buf(
          col : Arrow::Utf8ViewArray,
          table : SymbolTable,
          ul_ptr : Pointer(UInt32),
          co_ptr : Pointer(UInt32),
          len : Int32,
          has_nulls : Bool,
          workers : Int32,
          pool : Arrow::MemoryPool,
          execution_context : Fiber::ExecutionContext?,
        ) : {Arrow::AlignedBuffer, Int32}
          views_ptr = col.views_ptr
          data_bufs_ptr = col.data_buffers.to_unsafe
          validity = has_nulls ? col.validity : nil

          part_bufs = Array(Arrow::AlignedBuffer?).new(workers, nil)
          part_lens = Array(Int64).new(workers, 0_i64)
          wg = WaitGroup.new(workers)
          first_err = Atomic(Exception?).new(nil)
          base = len // workers
          rem = len % workers

          workers.times do |w|
            w_start = w * base + Math.min(w, rem)
            w_count = base + (w < rem ? 1 : 0)
            w_end = w_start + w_count

            work = -> do
              local_buf : Arrow::AlignedBuffer? = nil
              begin
                local_raw = 0_i64
                idx = w_start
                if validity
                  while idx < w_end
                    if validity.valid?(idx)
                      slen = views_ptr[idx].length
                      ul_ptr[idx] = slen.to_u32
                      local_raw += slen.to_i64
                    end
                    idx += 1
                  end
                else
                  while idx < w_end
                    slen = views_ptr[idx].length
                    ul_ptr[idx] = slen.to_u32
                    local_raw += slen.to_i64
                    idx += 1
                  end
                end

                cap = Math.max(64_i64, local_raw + 256_i64)
                buf = Arrow::AlignedBuffer.allocate(cap, pool: pool, zero: false)
                local_buf = buf
                out_ptr = buf.data_ptr
                out_pos = 0_i64

                idx = w_start
                while idx < w_end
                  co_ptr[idx] = out_pos.to_u32
                  if validity && !validity.valid?(idx)
                    idx += 1
                    next
                  end
                  vp = views_ptr + idx
                  slen = vp.value.length
                  if slen > 0
                    needed = out_pos + slen.to_i64 * 2_i64
                    if needed > cap
                      new_cap = Math.max(needed, cap * 2_i64)
                      new_buf = Arrow::AlignedBuffer.allocate(new_cap, pool: pool, zero: false)
                      Arrow::AlignedLibC.memcpy(new_buf.data_ptr.as(Void*), out_ptr.as(Void*), out_pos.to_u64) if out_pos > 0
                      buf.release
                      buf = new_buf
                      local_buf = buf
                      out_ptr = buf.data_ptr
                      cap = new_cap
                    end
                    sptr = if slen <= Arrow::StringView::INLINE_MAX_LEN
                             vp.as(Pointer(UInt8)) + 4
                           else
                             data_bufs_ptr[vp.value.buffer_index].data_ptr + vp.value.buffer_offset
                           end
                    out_pos += table.compress_raw(sptr, slen, out_ptr + out_pos).to_i64
                  end
                  idx += 1
                end

                part_bufs[w] = buf
                part_lens[w] = out_pos
                local_buf = nil
              rescue ex
                local_buf.try(&.release)
                first_err.compare_and_set(nil, ex)
              ensure
                wg.done
              end
            end

            if ctx = execution_context
              ctx.spawn(&work)
            else
              spawn(&work)
            end
          end

          if pctx = execution_context.as?(Fiber::ExecutionContext::Parallel)
            pctx.scale_up(to: workers)
          end

          wg.wait
          if ex = first_err.get
            part_bufs.each(&.try(&.release))
            raise ex
          end

          total_comp = 0_i64
          part_lens.each { |pl| total_comp += pl }
          comp_buf : Arrow::AlignedBuffer? = nil
          begin
            comp_buf = Arrow::AlignedBuffer.allocate(Math.max(1_i64, total_comp), pool: pool, zero: false)
            dst_ptr = comp_buf.data_ptr

            byte_off = 0_i64
            workers.times do |w|
              w_start = w * base + Math.min(w, rem)
              w_count = base + (w < rem ? 1 : 0)
              w_end = w_start + w_count
              plen = part_lens[w]

              if plen > 0
                if pb = part_bufs[w]
                  Arrow::AlignedLibC.memcpy((dst_ptr + byte_off).as(Void*), pb.data_ptr.as(Void*), plen.to_u64)
                end
              end
              if byte_off > 0_i64
                bo_u32 = byte_off.to_u32
                idx = w_start
                while idx < w_end
                  co_ptr[idx] &+= bo_u32
                  idx += 1
                end
              end
              byte_off += plen
            end
            co_ptr[len] = total_comp.to_u32
            {comp_buf, total_comp.to_i32}
          rescue ex
            comp_buf.try(&.release)
            raise ex
          ensure
            part_bufs.each(&.try(&.release))
          end
        ensure
          Arrow.keep_alive(col, comp_buf)
        end
      {% end %}

      # Iterative 5-generation FSST symbol table trainer using flat 1D + open-addressed
      # pair counter arrays (zero per-position Hash lookups or String allocations).
      def train_table(samples : Array(Bytes)) : SymbolTable
        return SymbolTable.new([] of Bytes) if samples.empty?

        # Seed with most frequent 1-byte symbols
        byte_counts = StaticArray(Int32, 256).new(0)
        samples.each do |s|
          sp = s.to_unsafe
          n = s.size
          k = 0
          while k < n
            byte_counts.to_unsafe[sp[k].to_i32] += 1
            k += 1
          end
        end
        init_syms = [] of Bytes
        freq_bytes = (0...256).select { |b| byte_counts[b] > 0 }.sort_by! { |b| -byte_counts[b] }
        freq_bytes.first(MAX_SYMBOLS).each do |b|
          init_syms << Bytes[b.to_u8]
        end

        short_tab_storage = Slice(UInt16).new(65_536)
        hash_tab_storage = Slice(HashSlot).new(SymbolTable::HASH_SIZE, HashSlot.new)
        table = SymbolTable.new(init_syms, short_tab_storage, hash_tab_storage)

        pair_cap = 8192
        pair_mask = pair_cap - 1
        pair_keys = Slice(UInt32).new(pair_cap, 0xFFFF_FFFF_u32)
        pair_counts = Slice(UInt32).new(pair_cap, 0_u32)
        pair_used = Array(Int32).new(1024)
        sym_gains = Hash(SymKey, Int64).new(0_i64, initial_capacity: 1024)

        pk_ptr = pair_keys.to_unsafe
        pc_ptr = pair_counts.to_unsafe

        # 5 generations of pair merging + gain-based selection using progressive
        # sampling (1/8, 1/4, 1/2, 1/2, 1/1) matching official FSST.
        use_prog = samples.size >= 32
        5.times do |gen|
          gen_mask = if use_prog
                       case gen
                       when 0    then 7
                       when 1    then 3
                       when 2, 3 then 1
                       else           0
                       end
                     else
                       0
                     end
          count1 = StaticArray(UInt32, 512).new(0_u32)
          c1_ptr = count1.to_unsafe
          pair_used.each { |s| pk_ptr[s] = 0xFFFF_FFFF_u32 }
          pair_used.clear

          samples.each_with_index do |s, s_idx|
            next if gen_mask > 0 && (s_idx & gen_mask) != (gen & gen_mask)
            s_ptr = s.to_unsafe
            pos = 0
            slen = s.size
            prev_id = -1
            prev_len = 0

            while pos < slen
              code, mlen = table.find_longest_ptr(s_ptr + pos, slen - pos)
              cur_id = code == ESCAPE_CODE ? (256 + s_ptr[pos].to_i32) : code.to_i32
              c1_ptr[cur_id] &+= 1_u32

              if prev_id >= 0 && prev_len + mlen <= MAX_SYM_LEN
                pk = (prev_id.to_u32 << 9) | cur_id.to_u32
                slot = ((pk &* 0x9e3779b1_u32) >> 19).to_i32 & pair_mask
                loop do
                  existing = pk_ptr[slot]
                  if existing == pk
                    pc_ptr[slot] &+= 1_u32
                    break
                  elsif existing == 0xFFFF_FFFF_u32
                    if pair_used.size < 6000
                      pk_ptr[slot] = pk
                      pc_ptr[slot] = 1_u32
                      pair_used << slot
                    end
                    break
                  end
                  slot = (slot + 1) & pair_mask
                end
              end

              prev_id = cur_id
              prev_len = mlen
              pos += mlen
            end
          end

          # Aggregate gains by deduplicated SymKey (only ~500-2000 distinct items!)
          sym_gains.clear
          512.times do |cid|
            cnt = c1_ptr[cid]
            next if cnt == 0_u32
            if cid < 256
              w = table.sym_u64_at(cid)
              l = table.sym_len_at(cid)
              sk = SymKey.new(w, l.to_u8)
              sym_gains[sk] = sym_gains[sk] + cnt.to_i64 * l.to_i64
            else
              sk = SymKey.new((cid - 256).to_u64, 1_u8)
              sym_gains[sk] = sym_gains[sk] + cnt.to_i64
            end
          end

          pair_used.each do |slot|
            pk = pk_ptr[slot]
            cnt = pc_ptr[slot]
            pid = (pk >> 9).to_i32
            cid = (pk & 0x1FF_u32).to_i32
            pw, pl = pid < 256 ? {table.sym_u64_at(pid), table.sym_len_at(pid)} : {(pid - 256).to_u64, 1}
            cw, cl = cid < 256 ? {table.sym_u64_at(cid), table.sym_len_at(cid)} : {(cid - 256).to_u64, 1}
            ml = pl + cl
            next if ml > MAX_SYM_LEN
            mw = pw | (cw << (pl * 8))
            sk = SymKey.new(mw, ml.to_u8)
            sym_gains[sk] = sym_gains[sk] + cnt.to_i64 * ml.to_i64
          end

          break if sym_gains.empty?

          candidates = sym_gains.to_a
          candidates.sort! do |a, b|
            cmp = b[1] <=> a[1]
            cmp == 0 ? (b[0].len <=> a[0].len) : cmp
          end

          next_syms = Array(Bytes).new(Math.min(candidates.size, MAX_SYMBOLS))
          slot_taken = StaticArray(Bool, SymKey::OFFICIAL_SLOTS).new(false)
          candidates.each do |sk, _gain|
            break if next_syms.size >= MAX_SYMBOLS
            # Official readers recompress filter literals with this table: they abort if two
            # symbols share a slot, and match a trailing NUL against zero padding.
            next if sk.len > 1 && sk.word >> ((sk.len - 1) * 8) == 0
            if sk.len >= 3
              slot = sk.official_slot
              next if slot_taken[slot]
              slot_taken[slot] = true
            end
            next_syms << sk.to_bytes
          end
          table = SymbolTable.new(next_syms, short_tab_storage, hash_tab_storage)
        end

        table
      end

      # Pre-unpacked immutable FSST decoder table cached across queries so repeated
      # point lookups and scans never re-parse symbol tables or recompute symbol masks.
      class DecodeTable
        # Number of valid symbols in this decoder table (`0..255`).
        getter num_syms : Int32
        # :nodoc:
        getter raw_symbols_size : Int32
        # :nodoc:
        getter raw_symbol_lengths_size : Int32
        # :nodoc:
        getter hash_lo : UInt64
        # :nodoc:
        getter hash_hi : UInt64
        # :nodoc:
        getter quick_tag : UInt64
        # :nodoc:
        getter sym_u64 : StaticArray(UInt64, 256)
        # :nodoc:
        getter sym_lens : StaticArray(UInt8, 256)
        # :nodoc:
        getter sym_masks : StaticArray(UInt64, 256)
        # :nodoc:
        getter sym_last_byte : StaticArray(UInt8, 256)
        # :nodoc:
        getter sym_prev_byte : StaticArray(UInt8, 256)

        # Unpacks raw `symbols` (`num_syms * 8` bytes) and `symbol_lengths` into
        # fast fixed-size lookup arrays for SWAR decompression.
        def initialize(
          symbols : Bytes,
          symbol_lengths : Bytes,
          @hash_lo : UInt64 = 0_u64,
          @hash_hi : UInt64 = 0_u64,
          @quick_tag : UInt64 = 0_u64,
        )
          @raw_symbols_size = symbols.size
          @raw_symbol_lengths_size = symbol_lengths.size
          if @quick_tag == 0_u64
            @quick_tag = Fsst.quick_table_tag(symbols, symbol_lengths)
          end

          @sym_u64 = StaticArray(UInt64, 256).new(0_u64)
          @sym_lens = StaticArray(UInt8, 256).new(0_u8)
          @sym_masks = StaticArray(UInt64, 256).new(0_u64)
          @sym_last_byte = StaticArray(UInt8, 256).new(0_u8)
          @sym_prev_byte = StaticArray(UInt8, 256).new(0_u8)

          n = Math.min(255, Math.min(symbol_lengths.size, symbols.size // 8))
          @num_syms = n
          s_ptr = symbols.to_unsafe
          l_ptr = symbol_lengths.to_unsafe
          i = 0
          while i < n
            w = (s_ptr + i * 8).as(UInt64*).value
            sl_raw = l_ptr[i]
            sl = sl_raw <= 8_u8 ? sl_raw : 8_u8
            @sym_u64.to_unsafe[i] = w
            @sym_lens.to_unsafe[i] = sl
            @sym_masks.to_unsafe[i] = sl == 8_u8 ? UInt64::MAX : ((1_u64 << (sl.to_i32 * 8)) - 1_u64)
            if sl > 0_u8
              @sym_last_byte.to_unsafe[i] = ((w >> ((sl.to_i32 - 1) * 8)) & 0xFF_u64).to_u8
              if sl >= 2_u8
                @sym_prev_byte.to_unsafe[i] = ((w >> ((sl.to_i32 - 2) * 8)) & 0xFF_u64).to_u8
              end
            end
            i += 1
          end
        end

        # :nodoc:
        @[AlwaysInline]
        def sym_u64_ptr : Pointer(UInt64)
          @sym_u64.to_unsafe
        end

        # :nodoc:
        @[AlwaysInline]
        def sym_lens_ptr : Pointer(UInt8)
          @sym_lens.to_unsafe
        end

        # :nodoc:
        @[AlwaysInline]
        def sym_masks_ptr : Pointer(UInt64)
          @sym_masks.to_unsafe
        end

        # :nodoc:
        @[AlwaysInline]
        def sym_last_byte_ptr : Pointer(UInt8)
          @sym_last_byte.to_unsafe
        end

        # :nodoc:
        @[AlwaysInline]
        def sym_prev_byte_ptr : Pointer(UInt8)
          @sym_prev_byte.to_unsafe
        end

        # :nodoc:
        @[AlwaysInline]
        def matches_hash?(h_lo : UInt64, h_hi : UInt64, sym_size : Int32, lens_size : Int32) : Bool
          @hash_lo == h_lo && @hash_hi == h_hi && @raw_symbols_size == sym_size && @raw_symbol_lengths_size == lens_size
        end

        # :nodoc:
        @[AlwaysInline]
        def matches_tag?(tag : UInt64, sym_size : Int32, lens_size : Int32) : Bool
          @quick_tag == tag && @raw_symbols_size == sym_size && @raw_symbol_lengths_size == lens_size
        end
      end

      # Alias for `DecodeTable`.
      alias Decoder = DecodeTable

      # Fast O(1) 4-word fingerprint of `(symbols, symbol_lengths)` used to validate
      # keyed `(segment_offset)` cache hits in ~2 nanoseconds without scanning 2.3 KiB.
      @[AlwaysInline]
      def quick_table_tag(symbols : Bytes, symbol_lengths : Bytes) : UInt64
        s_len = symbols.size
        l_len = symbol_lengths.size
        tag = (s_len.to_u64 << 32) | l_len.to_u64
        if s_len >= 8
          sp = symbols.to_unsafe
          tag ^= sp.as(UInt64*).value
          tag &*= 0x9e3779b97f4a7c15_u64
          tag ^= (sp + (s_len - 8)).as(UInt64*).value
          tag &*= 0xbf58476d1ce4e5b9_u64
          if s_len >= 16
            tag ^= (sp + ((s_len >> 1) & ~7)).as(UInt64*).value
          end
        end
        if l_len >= 8
          lp = symbol_lengths.to_unsafe
          tag ^= lp.as(UInt64*).value ^ (lp + (l_len - 8)).as(UInt64*).value
        elsif l_len > 0
          tag ^= symbol_lengths[0].to_u64 ^ (symbol_lengths[l_len - 1].to_u64 << 8)
        end
        tag ^= tag >> 33
        tag == 0_u64 ? 1_u64 : tag
      end

      # Bounded, thread-safe LRU cache of pre-unpacked `Fsst::DecodeTable`s supporting
      # both O(1) keyed segment lookups (`get_or_prepare_by_key`) and single-pass
      # 128-bit content-hashed lookups (`get_or_prepare`).
      #
      # ```
      # cache = Arrow::Vortex::Fsst::DecodeTableCache.new(max_entries: 64)
      # table = Arrow::Vortex::Fsst::SymbolTable.new(["prefix_".to_slice])
      # dt = cache.get_or_prepare(table.symbols, table.symbol_lengths)
      # cache.size # => 1
      # ```
      class DecodeTableCache
        # Default maximum number of cached FSST decode tables.
        DEFAULT_MAX_ENTRIES = 512

        # Maximum number of entries retained in this LRU cache before eviction.
        getter max_entries : Int32

        @rwlock = Sync::RWLock.new
        @entries = {} of UInt64 => DecodeTable
        @mru_key : UInt64 = 0_u64
        @has_mru : Bool = false
        @hits = Atomic(Int64).new(0_i64)
        @misses : Int64 = 0_i64
        @evictions : Int64 = 0_i64

        # Creates a new `DecodeTableCache` holding at most `max_entries` tables.
        # Pass `0` to disable caching.
        def initialize(@max_entries : Int32 = DEFAULT_MAX_ENTRIES)
          raise ArgumentError.new("max_entries must be non-negative, got #{@max_entries}") if @max_entries < 0
        end

        # Returns the current number of cached decode tables.
        def size : Int32
          @rwlock.read { @entries.size }
        end

        # Returns the total number of cache hits recorded since creation or `#clear`.
        def hits : Int64
          @hits.get
        end

        # Returns the total number of cache misses recorded since creation or `#clear`.
        def misses : Int64
          @rwlock.read { @misses }
        end

        # Returns the total number of LRU evictions performed since creation or `#clear`.
        def evictions : Int64
          @rwlock.read { @evictions }
        end

        # Empties the cache and resets hit, miss, and eviction counters to zero.
        def clear : Nil
          @rwlock.write do
            @entries.clear
            @has_mru = false
            @mru_key = 0_u64
            @hits.set(0_i64)
            @misses = 0_i64
            @evictions = 0_i64
          end
        end

        # O(1) keyed lookup (e.g. keyed by segment offset + length) validated by
        # `quick_table_tag` so overwritten files never serve stale tables.
        # Uses a shared RWLock read fast path (zero write-lock contention across cores!).
        def get_or_prepare_by_key(cache_key : UInt64, symbols : Bytes, symbol_lengths : Bytes) : DecodeTable
          return DecodeTable.new(symbols, symbol_lengths) if @max_entries <= 0

          # The key identifies a position, not a file: two files often have different tables
          # of the same size there, so the tag has to cover every symbol.
          h_lo, h_hi = hash_table_128(symbols, symbol_lengths)
          tag = h_lo ^ h_hi.rotate_left(32)
          s_len = symbols.size
          l_len = symbol_lengths.size

          need_promote = false
          cached = @rwlock.read do
            if entry = @entries[cache_key]?
              if entry.matches_tag?(tag, s_len, l_len)
                need_promote = @entries.size >= (@max_entries >> 1) && !(@has_mru && @mru_key == cache_key)
                @hits.add(1_i64)
                next entry
              end
            end
            nil
          end
          if cached
            if need_promote
              @rwlock.write do
                if ex = @entries[cache_key]?
                  if ex.matches_tag?(tag, s_len, l_len)
                    @entries.delete(cache_key)
                    @entries[cache_key] = ex
                    @mru_key = cache_key
                    @has_mru = true
                  end
                end
              end
            end
            return cached
          end

          table = DecodeTable.new(symbols, symbol_lengths, hash_lo: cache_key, hash_hi: tag, quick_tag: tag)
          @rwlock.write do
            @misses += 1_i64
            if existing = @entries[cache_key]?
              if existing.matches_tag?(tag, s_len, l_len)
                unless @has_mru && @mru_key == cache_key
                  @entries.delete(cache_key)
                  @entries[cache_key] = existing
                  @mru_key = cache_key
                  @has_mru = true
                end
                next existing
              else
                @entries.delete(cache_key)
              end
            end
            while @entries.size >= @max_entries
              @entries.shift
              @evictions += 1_i64
            end
            @entries[cache_key] = table
            @mru_key = cache_key
            @has_mru = true
            table
          end
        end

        # Content-hashed lookup returning a cached `DecodeTable` for `(symbols, symbol_lengths)`,
        # unpacking and inserting it on a cache miss.
        def get_or_prepare(symbols : Bytes, symbol_lengths : Bytes) : DecodeTable
          return DecodeTable.new(symbols, symbol_lengths) if @max_entries <= 0

          h_lo, h_hi = hash_table_128(symbols, symbol_lengths)
          s_len = symbols.size
          l_len = symbol_lengths.size

          need_promote = false
          cached = @rwlock.read do
            if entry = @entries[h_lo]?
              if entry.matches_hash?(h_lo, h_hi, s_len, l_len)
                need_promote = @entries.size >= (@max_entries >> 1) && !(@has_mru && @mru_key == h_lo)
                @hits.add(1_i64)
                next entry
              end
            end
            nil
          end
          if cached
            if need_promote
              @rwlock.write do
                if ex = @entries[h_lo]?
                  if ex.matches_hash?(h_lo, h_hi, s_len, l_len)
                    @entries.delete(h_lo)
                    @entries[h_lo] = ex
                    @mru_key = h_lo
                    @has_mru = true
                  end
                end
              end
            end
            return cached
          end

          table = DecodeTable.new(symbols, symbol_lengths, hash_lo: h_lo, hash_hi: h_hi)
          @rwlock.write do
            @misses += 1_i64
            if existing = @entries[h_lo]?
              if existing.matches_hash?(h_lo, h_hi, s_len, l_len)
                unless @has_mru && @mru_key == h_lo
                  @entries.delete(h_lo)
                  @entries[h_lo] = existing
                  @mru_key = h_lo
                  @has_mru = true
                end
                next existing
              else
                @entries.delete(h_lo)
              end
            end
            while @entries.size >= @max_entries
              @entries.shift
              @evictions += 1_i64
            end
            @entries[h_lo] = table
            @mru_key = h_lo
            @has_mru = true
            table
          end
        end

        # Single-pass 2-lane 128-bit word hash (no redundant second-pass memcmp).
        @[AlwaysInline]
        private def hash_table_128(symbols : Bytes, symbol_lengths : Bytes) : {UInt64, UInt64}
          h1 = 0x9e3779b97f4a7c15_u64 ^ (symbols.size.to_u64 << 32) ^ symbol_lengths.size.to_u64
          h2 = 0xbf58476d1ce4e5b9_u64 ^ (symbol_lengths.size.to_u64 << 32) ^ symbols.size.to_u64
          h1, h2 = mix_bytes_128(h1, h2, symbols)
          mix_bytes_128(h1, h2, symbol_lengths)
        end

        @[AlwaysInline]
        private def mix_bytes_128(h1 : UInt64, h2 : UInt64, data : Bytes) : {UInt64, UInt64}
          ptr = data.to_unsafe
          len = data.size
          pos = 0
          while pos + 16 <= len
            w0 = (ptr + pos).as(UInt64*).value
            w1 = (ptr + pos + 8).as(UInt64*).value
            h1 = (h1 ^ w0) &* 0x9e3779b97f4a7c15_u64
            h2 = (h2 ^ w1) &* 0xbf58476d1ce4e5b9_u64
            pos += 16
          end
          if pos + 8 <= len
            h1 = (h1 ^ (ptr + pos).as(UInt64*).value) &* 0x9e3779b97f4a7c15_u64
            pos += 8
          end
          while pos < len
            h2 = (h2 ^ ptr[pos].to_u64) &* 0x100000001b3_u64
            pos += 1
          end
          h1 ^= h1 >> 33
          h2 ^= h2 >> 33
          {h1 ^ (h2 &* 0x94d049bb133111eb_u64), h2 ^ (h1 &* 0xbf58476d1ce4e5b9_u64)}
        end
      end

      @@decode_table_cache = DecodeTableCache.new

      # Returns the process-wide `DecodeTableCache` shared by FSST decoders.
      def decode_table_cache : DecodeTableCache
        @@decode_table_cache
      end

      # Looks up or builds a cached `DecodeTable` for `(symbols, symbol_lengths)`,
      # using the O(1) keyed fast path when `cache_key` is provided.
      @[AlwaysInline]
      def cached_decode_table(symbols : Bytes, symbol_lengths : Bytes, cache_key : UInt64? = nil) : DecodeTable
        if k = cache_key
          @@decode_table_cache.get_or_prepare_by_key(k, symbols, symbol_lengths)
        else
          @@decode_table_cache.get_or_prepare(symbols, symbol_lengths)
        end
      end

      # Builds fast stack-allocated 64-bit lookup tables for zero-alloc FSST decompression.
      @[AlwaysInline]
      def prepare_decode_tables(
        symbols : Bytes,
        symbol_lengths : Bytes,
      ) : {StaticArray(UInt64, 256), StaticArray(UInt8, 256)}
        sym_u64 = StaticArray(UInt64, 256).new(0_u64)
        sym_lens = StaticArray(UInt8, 256).new(0_u8)
        n = Math.min(255, Math.min(symbol_lengths.size, symbols.size // 8))
        s_ptr = symbols.to_unsafe
        l_ptr = symbol_lengths.to_unsafe
        i = 0
        while i < n
          sym_u64.to_unsafe[i] = (s_ptr + i * 8).as(UInt64*).value
          sl = l_ptr[i]
          sym_lens.to_unsafe[i] = sl <= 8_u8 ? sl : 8_u8
          i += 1
        end
        {sym_u64, sym_lens}
      end

      # High-speed zero-allocation FSST decompression directly into `dst_ptr`.
      # SAFETY: caller MUST ensure `dst_ptr` has at least `expected_len + 8` writable bytes
      # so each symbol can be written via a single 64-bit store without an inner byte loop.
      @[AlwaysInline]
      def decompress_into_padded(
        sym_u64 : Pointer(UInt64),
        sym_lens : Pointer(UInt8),
        src_ptr : Pointer(UInt8),
        src_len : Int32,
        dst_ptr : Pointer(UInt8),
        expected_len : Int32,
      ) : Int32
        return 0 if src_len <= 0 # `pend - 4` would wrap around for a null pointer
        p = src_ptr
        pend = src_ptr + src_len
        out_p = dst_ptr
        out_end = dst_ptr + expected_len

        # 4-symbol SWAR fast loop with exact first-escape-position jump:
        # avoids re-scanning the same escape byte up to 3x!
        fast_pend = pend - 4
        fast_oend = out_end - 32
        while p <= fast_pend && out_p <= fast_oend
          w = p.as(UInt32*).value
          inv = ~w
          esc_mask = (inv &- 0x0101_0101_u32) & ~inv & 0x8080_8080_u32
          if esc_mask == 0_u32
            c0 = (w & 0xFF_u32)
            out_p.as(UInt64*).value = sym_u64[c0]
            out_p += sym_lens[c0]
            c1 = ((w >> 8) & 0xFF_u32)
            out_p.as(UInt64*).value = sym_u64[c1]
            out_p += sym_lens[c1]
            c2 = ((w >> 16) & 0xFF_u32)
            out_p.as(UInt64*).value = sym_u64[c2]
            out_p += sym_lens[c2]
            c3 = (w >> 24)
            out_p.as(UInt64*).value = sym_u64[c3]
            out_p += sym_lens[c3]
            p += 4
          else
            first_esc = (esc_mask.trailing_zeros_count >> 3).to_i32
            case first_esc
            when 0
              out_p.value = ((w >> 8) & 0xFF_u32).to_u8
              out_p += 1
              p += 2
            when 1
              c0 = (w & 0xFF_u32)
              out_p.as(UInt64*).value = sym_u64[c0]
              out_p += sym_lens[c0]
              out_p.value = ((w >> 16) & 0xFF_u32).to_u8
              out_p += 1
              p += 3
            when 2
              c0 = (w & 0xFF_u32)
              out_p.as(UInt64*).value = sym_u64[c0]
              out_p += sym_lens[c0]
              c1 = ((w >> 8) & 0xFF_u32)
              out_p.as(UInt64*).value = sym_u64[c1]
              out_p += sym_lens[c1]
              out_p.value = (w >> 24).to_u8
              out_p += 1
              p += 4
            else # 3
              c0 = (w & 0xFF_u32)
              out_p.as(UInt64*).value = sym_u64[c0]
              out_p += sym_lens[c0]
              c1 = ((w >> 8) & 0xFF_u32)
              out_p.as(UInt64*).value = sym_u64[c1]
              out_p += sym_lens[c1]
              c2 = ((w >> 16) & 0xFF_u32)
              out_p.as(UInt64*).value = sym_u64[c2]
              out_p += sym_lens[c2]
              p += 3
            end
          end
        end

        while p < pend && out_p < out_end
          code = p.value
          if code != ESCAPE_CODE
            out_p.as(UInt64*).value = sym_u64[code]
            out_p += sym_lens[code]
            p += 1
          else
            p += 1
            break if p >= pend
            out_p.value = p.value
            out_p += 1
            p += 1
          end
        end
        out_len = (out_p - dst_ptr).to_i32
        out_len > expected_len ? expected_len : out_len
      end

      # Bulk 8-symbol SWAR FSST decompressor with exact `first_escape_pos` jump and
      # 4-literal all-escape fast path (matching `fsst-rs` `decompress_into`).
      # Returns exact number of bytes written (may slightly exceed `expected_len` only on
      # malformed input, bounded by `+64` tail padding).
      # SAFETY: caller MUST ensure `dst_ptr` has at least `expected_len + 64` writable bytes.
      @[AlwaysInline]
      def decompress_bulk_padded64(
        sym_u64 : Pointer(UInt64),
        sym_lens : Pointer(UInt8),
        src_ptr : Pointer(UInt8),
        src_len : Int32,
        dst_ptr : Pointer(UInt8),
        expected_len : Int32,
      ) : Int32
        return 0 if src_len <= 0 # `pend - 8` would wrap around for a null pointer
        p = src_ptr
        pend = src_ptr + src_len
        out_p = dst_ptr
        out_end = dst_ptr + expected_len

        fast8_pend = pend - 8
        while p <= fast8_pend && out_p < out_end
          w = p.as(UInt64*).value
          inv = ~w
          esc_mask = (inv &- 0x0101_0101_0101_0101_u64) & ~inv & 0x8080_8080_8080_8080_u64
          if esc_mask == 0_u64
            c0 = (w & 0xFF_u64)
            out_p.as(UInt64*).value = sym_u64[c0]
            out_p += sym_lens[c0]
            c1 = ((w >> 8) & 0xFF_u64)
            out_p.as(UInt64*).value = sym_u64[c1]
            out_p += sym_lens[c1]
            c2 = ((w >> 16) & 0xFF_u64)
            out_p.as(UInt64*).value = sym_u64[c2]
            out_p += sym_lens[c2]
            c3 = ((w >> 24) & 0xFF_u64)
            out_p.as(UInt64*).value = sym_u64[c3]
            out_p += sym_lens[c3]
            c4 = ((w >> 32) & 0xFF_u64)
            out_p.as(UInt64*).value = sym_u64[c4]
            out_p += sym_lens[c4]
            c5 = ((w >> 40) & 0xFF_u64)
            out_p.as(UInt64*).value = sym_u64[c5]
            out_p += sym_lens[c5]
            c6 = ((w >> 48) & 0xFF_u64)
            out_p.as(UInt64*).value = sym_u64[c6]
            out_p += sym_lens[c6]
            c7 = (w >> 56)
            out_p.as(UInt64*).value = sym_u64[c7]
            out_p += sym_lens[c7]
            p += 8
          elsif (w & 0x00FF_00FF_00FF_00FF_u64) == 0x00FF_00FF_00FF_00FF_u64
            # 4 consecutive escaped literal bytes in a single 8-byte word
            out_p[0] = ((w >> 8) & 0xFF_u64).to_u8
            out_p[1] = ((w >> 24) & 0xFF_u64).to_u8
            out_p[2] = ((w >> 40) & 0xFF_u64).to_u8
            out_p[3] = (w >> 56).to_u8
            out_p += 4
            p += 8
          else
            # Jump directly past the first escape byte + its literal in one step!
            first_esc = (esc_mask.trailing_zeros_count >> 3).to_i32
            case first_esc
            when 0
              out_p.value = ((w >> 8) & 0xFF_u64).to_u8
              out_p += 1
              p += 2
            when 1
              c0 = (w & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c0]
              out_p += sym_lens[c0]
              out_p.value = ((w >> 16) & 0xFF_u64).to_u8
              out_p += 1
              p += 3
            when 2
              c0 = (w & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c0]
              out_p += sym_lens[c0]
              c1 = ((w >> 8) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c1]
              out_p += sym_lens[c1]
              out_p.value = ((w >> 24) & 0xFF_u64).to_u8
              out_p += 1
              p += 4
            when 3
              c0 = (w & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c0]
              out_p += sym_lens[c0]
              c1 = ((w >> 8) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c1]
              out_p += sym_lens[c1]
              c2 = ((w >> 16) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c2]
              out_p += sym_lens[c2]
              out_p.value = ((w >> 32) & 0xFF_u64).to_u8
              out_p += 1
              p += 5
            when 4
              c0 = (w & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c0]
              out_p += sym_lens[c0]
              c1 = ((w >> 8) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c1]
              out_p += sym_lens[c1]
              c2 = ((w >> 16) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c2]
              out_p += sym_lens[c2]
              c3 = ((w >> 24) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c3]
              out_p += sym_lens[c3]
              out_p.value = ((w >> 40) & 0xFF_u64).to_u8
              out_p += 1
              p += 6
            when 5
              c0 = (w & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c0]
              out_p += sym_lens[c0]
              c1 = ((w >> 8) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c1]
              out_p += sym_lens[c1]
              c2 = ((w >> 16) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c2]
              out_p += sym_lens[c2]
              c3 = ((w >> 24) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c3]
              out_p += sym_lens[c3]
              c4 = ((w >> 32) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c4]
              out_p += sym_lens[c4]
              out_p.value = ((w >> 48) & 0xFF_u64).to_u8
              out_p += 1
              p += 7
            when 6
              c0 = (w & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c0]
              out_p += sym_lens[c0]
              c1 = ((w >> 8) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c1]
              out_p += sym_lens[c1]
              c2 = ((w >> 16) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c2]
              out_p += sym_lens[c2]
              c3 = ((w >> 24) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c3]
              out_p += sym_lens[c3]
              c4 = ((w >> 32) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c4]
              out_p += sym_lens[c4]
              c5 = ((w >> 40) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c5]
              out_p += sym_lens[c5]
              out_p.value = (w >> 56).to_u8
              out_p += 1
              p += 8
            else # 7: emit 7 non-escape symbols, leave 0xFF at p[0] for next iter/tail
              c0 = (w & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c0]
              out_p += sym_lens[c0]
              c1 = ((w >> 8) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c1]
              out_p += sym_lens[c1]
              c2 = ((w >> 16) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c2]
              out_p += sym_lens[c2]
              c3 = ((w >> 24) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c3]
              out_p += sym_lens[c3]
              c4 = ((w >> 32) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c4]
              out_p += sym_lens[c4]
              c5 = ((w >> 40) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c5]
              out_p += sym_lens[c5]
              c6 = ((w >> 48) & 0xFF_u64)
              out_p.as(UInt64*).value = sym_u64[c6]
              out_p += sym_lens[c6]
              p += 7
            end
          end
        end

        while p < pend && out_p < out_end
          code = p.value
          if code != ESCAPE_CODE
            out_p.as(UInt64*).value = sym_u64[code]
            out_p += sym_lens[code]
            p += 1
          else
            p += 1
            break if p >= pend
            out_p.value = p.value
            out_p += 1
            p += 1
          end
        end
        (out_p - dst_ptr).to_i32
      end

      # Full-string 8-symbol SWAR FSST decompressor.
      # SAFETY: caller MUST ensure `dst_ptr` has at least `expected_len + 64` writable bytes.
      @[AlwaysInline]
      def decompress_into_padded64(
        sym_u64 : Pointer(UInt64),
        sym_lens : Pointer(UInt8),
        src_ptr : Pointer(UInt8),
        src_len : Int32,
        dst_ptr : Pointer(UInt8),
        expected_len : Int32,
      ) : Int32
        out_len = decompress_bulk_padded64(sym_u64, sym_lens, src_ptr, src_len, dst_ptr, expected_len)
        out_len > expected_len ? expected_len : out_len
      end

      # Decompresses FSST-encoded `compressed` bytes using `symbols` and `symbol_lengths`
      # into a newly allocated byte slice of up to `expected_len` bytes.
      def decompress(symbols : Bytes, symbol_lengths : Bytes, compressed : Bytes, expected_len : Int32) : Bytes
        return Bytes.empty if expected_len == 0
        table = cached_decode_table(symbols, symbol_lengths)
        # Allocate +8 bytes tail padding for 64-bit speculative writes, then slice to actual length
        buf = Bytes.new(expected_len + 8)
        out_len = decompress_into_padded(
          table.sym_u64_ptr,
          table.sym_lens_ptr,
          compressed.to_unsafe,
          compressed.size,
          buf.to_unsafe,
          expected_len,
        )
        buf[0, out_len]
      ensure
        Arrow.keep_alive(buf)
      end
    end
  end
end

require "zstd"

module Arrow
  module Vortex
    # Thin delegation to `::Zstd` preserving the `Arrow::Vortex::ZstdCodec` API
    # and wrapping `::Zstd::Error` in `Arrow::Vortex::Error`.
    #
    # ```
    # sample = ("vortex-zstd-" * 32).to_slice
    # compressed = Arrow::Vortex::ZstdCodec.compress(sample)
    # restored = Arrow::Vortex::ZstdCodec.decompress(compressed, sample.size)
    # restored == sample # => true
    # ```
    module ZstdCodec
      extend self

      # Borrows a pooled Zstandard decompression context and yields it to the block.
      def with_dctx(&)
        ::Zstd.with_dctx { |dctx| yield dctx }
      rescue ex : ::Zstd::Error
        raise Error.new(ex.message)
      end

      # Borrows a pooled Zstandard compression context and yields it to the block.
      def with_cctx(&)
        ::Zstd.with_cctx { |cctx| yield cctx }
      rescue ex : ::Zstd::Error
        raise Error.new(ex.message)
      end

      # Decompresses `src` into caller-owned buffer `dst_ptr` (capacity `dst_cap`)
      # using an existing decompression context `dctx` and optional dictionary `ddict`.
      # Returns the number of decompressed bytes written.
      def decompress_into(
        src : Bytes,
        dst_ptr : Pointer(UInt8),
        dst_cap : Int32,
        dctx : ::LibZstd::DCtx,
        ddict : ::Zstd::DDict? = nil,
      ) : Int32
        return 0 if dst_cap == 0
        if dd = ddict
          ::Zstd.decompress_using_ddict_into_with_ctx(dctx, src, dd, dst_ptr, dst_cap)
        else
          ::Zstd.decompress_into_with_ctx(dctx, src.to_unsafe, src.size, dst_ptr, dst_cap)
        end
      rescue ex : ::Zstd::Error
        raise Error.new(ex.message)
      end

      # Decompresses `src` into a newly allocated buffer of `expected_size` bytes,
      # optionally using a raw Zstandard dictionary `dict`.
      def decompress(src : Bytes, expected_size : Int32, dict : Bytes? = nil) : Bytes
        return Bytes.empty if expected_size == 0
        if d = dict
          ddict = ::Zstd::DDict.new(d)
          begin
            ::Zstd.decompress_using_ddict(src, ddict, expected_size)
          ensure
            ddict.close
          end
        else
          ::Zstd.decompress(src, expected_size)
        end
      rescue ex : ::Zstd::Error
        raise Error.new(ex.message)
      end

      # Compresses `src` into a Zstandard frame at the specified compression `level`.
      def compress(src : Bytes, level : Int32 = ::Zstd::DEFAULT_LEVEL) : Bytes
        ::Zstd.compress(src, level)
      rescue ex : ::Zstd::Error
        raise Error.new(ex.message)
      end

      # Raises if `src` is too small to possibly hold `size` bytes (each block of at least
      # 4 bytes yields at most 128 KiB), before anything of that size is allocated.
      def check_ratio(src : Bytes, size : Int32) : Nil
        raise Error.new("Zstd frame of #{src.size} bytes cannot hold #{size} bytes") if size < 0 || size > src.size.to_i64 * 32_768
      end

      # Decompresses a self-describing Zstd frame whose content size is stored in the frame header.
      def decompress_frame(src : Bytes) : Bytes
        return Bytes.empty if src.empty?
        if size = ::Zstd.decompressed_size(src)
          check_ratio(src, size > Int32::MAX ? -1 : size.to_i32)
        end
        ::Zstd.decompress(src)
      rescue ex : ::Zstd::Error
        raise Error.new(ex.message)
      end
    end
  end
end

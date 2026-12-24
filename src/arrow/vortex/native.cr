require "zstd"

module Arrow
  module Vortex
    # :nodoc:
    @[Link(ldflags: "#{__DIR__}/../../../native/libvortex_pco_shim.a")]
    lib LibVortexPco
      fun vortex_pco_decompress(
        ptype : UInt8,
        header_ptr : UInt8*,
        header_len : LibC::SizeT,
        chunk_meta_ptrs : UInt8**,
        chunk_meta_lens : LibC::SizeT*,
        n_chunks : LibC::SizeT,
        chunk_page_counts : UInt32*,
        page_ptrs : UInt8**,
        page_lens : LibC::SizeT*,
        page_n_values : UInt32*,
        total_pages : LibC::SizeT,
        out_ptr : UInt8*,
        out_len : LibC::SizeT,
      ) : Int32
    end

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

      # Decompresses a self-describing Zstd frame whose content size is stored in the frame header.
      def decompress_frame(src : Bytes) : Bytes
        return Bytes.empty if src.empty?
        ::Zstd.decompress(src)
      rescue ex : ::Zstd::Error
        raise Error.new(ex.message)
      end
    end

    # Pco (Pcodec) numerical decompression wrapper backed by the bundled
    # Rust `native/pco_shim` static library (`libvortex_pco_shim.a`).
    module PcoCodec
      extend self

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
        out_len = total_values * ptype.byte_width
        return Bytes.empty if out_len == 0
        dst = Bytes.new(out_len)

        cm_ptrs = chunk_metas.map(&.to_unsafe)
        cm_lens = chunk_metas.map { |b| LibC::SizeT.new(b.size) }
        p_ptrs = pages.map(&.to_unsafe)
        p_lens = pages.map { |b| LibC::SizeT.new(b.size) }

        rc = LibVortexPco.vortex_pco_decompress(
          ptype.value,
          header.to_unsafe,
          LibC::SizeT.new(header.size),
          cm_ptrs.empty? ? Pointer(Pointer(UInt8)).null : cm_ptrs.to_unsafe,
          cm_lens.empty? ? Pointer(LibC::SizeT).null : cm_lens.to_unsafe,
          LibC::SizeT.new(chunk_metas.size),
          chunk_page_counts.empty? ? Pointer(UInt32).null : chunk_page_counts.to_unsafe,
          p_ptrs.empty? ? Pointer(Pointer(UInt8)).null : p_ptrs.to_unsafe,
          p_lens.empty? ? Pointer(LibC::SizeT).null : p_lens.to_unsafe,
          page_n_values.empty? ? Pointer(UInt32).null : page_n_values.to_unsafe,
          LibC::SizeT.new(pages.size),
          dst.to_unsafe,
          LibC::SizeT.new(out_len)
        )
        raise Error.new("Pco decompression failed with code #{rc} for ptype=#{ptype}") if rc != 0
        dst
      end
    end
  end
end

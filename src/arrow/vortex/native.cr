require "sync"

module Arrow
  module Vortex
    @[Link("zstd", pkg_config: "libzstd")]
    lib LibZstd
      alias DCtx = Void*
      alias CCtx = Void*
      alias DDict = Void*

      fun create_dctx = ZSTD_createDCtx : DCtx
      fun free_dctx = ZSTD_freeDCtx(dctx : DCtx) : LibC::SizeT
      fun create_cctx = ZSTD_createCCtx : CCtx
      fun free_cctx = ZSTD_freeCCtx(cctx : CCtx) : LibC::SizeT
      fun create_ddict = ZSTD_createDDict(dict : Void*, dict_size : LibC::SizeT) : DDict
      fun free_ddict = ZSTD_freeDDict(ddict : DDict) : LibC::SizeT
      fun decompress_dctx = ZSTD_decompressDCtx(
        dctx : DCtx,
        dst : Void*,
        dst_capacity : LibC::SizeT,
        src : Void*,
        src_size : LibC::SizeT,
      ) : LibC::SizeT
      fun decompress_using_ddict = ZSTD_decompress_usingDDict(
        dctx : DCtx,
        dst : Void*,
        dst_capacity : LibC::SizeT,
        src : Void*,
        src_size : LibC::SizeT,
        ddict : DDict,
      ) : LibC::SizeT
      fun compress_cctx = ZSTD_compressCCtx(
        cctx : CCtx,
        dst : Void*,
        dst_capacity : LibC::SizeT,
        src : Void*,
        src_size : LibC::SizeT,
        compression_level : LibC::Int,
      ) : LibC::SizeT
      fun compress = ZSTD_compress(
        dst : Void*,
        dst_capacity : LibC::SizeT,
        src : Void*,
        src_size : LibC::SizeT,
        compression_level : LibC::Int,
      ) : LibC::SizeT
      fun compress_bound = ZSTD_compressBound(src_size : LibC::SizeT) : LibC::SizeT
      fun get_frame_content_size = ZSTD_getFrameContentSize(src : Void*, src_size : LibC::SizeT) : UInt64
      fun is_error = ZSTD_isError(code : LibC::SizeT) : LibC::UInt
      fun get_error_name = ZSTD_getErrorName(code : LibC::SizeT) : LibC::Char*
    end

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

    module ZstdCodec
      extend self

      MAX_POOLED_CTX = 32
      @@dctx_mutex = Sync::Mutex.new
      @@dctx_pool = [] of LibZstd::DCtx
      @@cctx_mutex = Sync::Mutex.new
      @@cctx_pool = [] of LibZstd::CCtx

      def with_dctx(&)
        dctx = @@dctx_mutex.synchronize { @@dctx_pool.pop? } || LibZstd.create_dctx
        raise Error.new("Failed to create ZSTD_DCtx") if dctx.null?
        begin
          yield dctx
        ensure
          returned = @@dctx_mutex.synchronize do
            if @@dctx_pool.size < MAX_POOLED_CTX
              @@dctx_pool << dctx
              true
            else
              false
            end
          end
          LibZstd.free_dctx(dctx) unless returned
        end
      end

      def with_cctx(&)
        cctx = @@cctx_mutex.synchronize { @@cctx_pool.pop? } || LibZstd.create_cctx
        raise Error.new("Failed to create ZSTD_CCtx") if cctx.null?
        begin
          yield cctx
        ensure
          returned = @@cctx_mutex.synchronize do
            if @@cctx_pool.size < MAX_POOLED_CTX
              @@cctx_pool << cctx
              true
            else
              false
            end
          end
          LibZstd.free_cctx(cctx) unless returned
        end
      end

      def decompress_into(
        src : Bytes,
        dst_ptr : Pointer(UInt8),
        dst_cap : Int32,
        dctx : LibZstd::DCtx,
        ddict : LibZstd::DDict? = nil,
      ) : Int32
        return 0 if dst_cap == 0
        res = if dd = ddict
                LibZstd.decompress_using_ddict(
                  dctx,
                  dst_ptr.as(Void*),
                  dst_cap.to_u64,
                  src.to_unsafe.as(Void*),
                  src.size.to_u64,
                  dd
                )
              else
                LibZstd.decompress_dctx(
                  dctx,
                  dst_ptr.as(Void*),
                  dst_cap.to_u64,
                  src.to_unsafe.as(Void*),
                  src.size.to_u64
                )
              end
        if LibZstd.is_error(res) != 0
          msg = String.new(LibZstd.get_error_name(res))
          raise Error.new("Zstd decompression failed: #{msg}")
        end
        res.to_i32
      end

      def decompress(src : Bytes, expected_size : Int32, dict : Bytes? = nil) : Bytes
        return Bytes.empty if expected_size == 0
        dst = Bytes.new(expected_size)
        with_dctx do |dctx|
          ddict : LibZstd::DDict? = nil
          begin
            if d = dict
              dd = LibZstd.create_ddict(d.to_unsafe.as(Void*), d.size.to_u64)
              raise Error.new("Failed to create ZSTD_DDict") if dd.null?
              ddict = dd
            end
            n = decompress_into(src, dst.to_unsafe, dst.size, dctx, ddict)
            dst[0, n]
          ensure
            if dd = ddict
              LibZstd.free_ddict(dd)
            end
          end
        end
      end

      def compress(src : Bytes, level : Int32 = 3) : Bytes
        bound = LibZstd.compress_bound(src.size.to_u64).to_i32
        dst = Bytes.new(bound)
        with_cctx do |cctx|
          res = LibZstd.compress_cctx(
            cctx,
            dst.to_unsafe.as(Void*),
            dst.size.to_u64,
            src.to_unsafe.as(Void*),
            src.size.to_u64,
            level
          )
          if LibZstd.is_error(res) != 0
            msg = String.new(LibZstd.get_error_name(res))
            raise Error.new("Zstd compression failed: #{msg}")
          end
          dst[0, res.to_i32]
        end
      end

      # Decompresses a self-describing Zstd frame whose content size is stored in the frame header.
      def decompress_frame(src : Bytes) : Bytes
        return Bytes.empty if src.empty?
        content_size = LibZstd.get_frame_content_size(src.to_unsafe.as(Void*), src.size.to_u64)
        # ZSTD_CONTENTSIZE_UNKNOWN = -1 (UInt64::MAX), ZSTD_CONTENTSIZE_ERROR = -2 (UInt64::MAX - 1)
        if content_size == UInt64::MAX || content_size == UInt64::MAX - 1_u64
          raise Error.new("Zstd frame missing known content size")
        end
        decompress(src, content_size.to_i32, nil)
      end
    end

    module PcoCodec
      extend self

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

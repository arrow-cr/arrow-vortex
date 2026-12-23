require "./spec_helper"
require "file_utils"

describe "Arrow::Vortex (vortex.dev) Columnar File Format" do
  it "roundtrips VTXF container with aligned segments, FlatBuffers Postscript/Footer/DType/Layout, nulls, timestamps, booleans, and nested types" do
    with_checked_pool do |pool|
      struct_dt = Arrow::DataType.struct_type([
        {"code", Arrow::DataType.int32},
        {"label", Arrow::DataType.utf8_view},
      ])
      schema = Arrow::Schema.new([
        Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("ts", Arrow::DataType.timestamp(Arrow::TimeUnit::Nanosecond, "UTC"), nullable: false),
        Arrow::Field.new("price", Arrow::DataType.float64, nullable: true),
        Arrow::Field.new("active", Arrow::DataType.boolean, nullable: true),
        Arrow::Field.new("region", Arrow::DataType.utf8_view, nullable: true),
        Arrow::Field.new("tags", Arrow::DataType.list(Arrow::DataType.utf8_view), nullable: true),
        Arrow::Field.new("meta", struct_dt, nullable: true),
      ])

      s_code = Arrow::Int32Array.from_values([200, 201, 404, 500], pool: pool)
      s_lbl = Arrow::Utf8ViewArray.from_values(["ok", "created", "missing", "error"], pool: pool)
      s_arr = Arrow::StructArray.new(["code", "label"], [s_code, s_lbl] of Arrow::ColumnArray, 4, nil, struct_dt)

      batch = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([1001_i64, 1002_i64, 1003_i64, 1004_i64], pool: pool),
        Arrow::Int64Array.from_values([1_700_000_000_000_i64, 1_700_000_001_000_i64, 1_700_000_002_000_i64, 1_700_000_003_000_i64], pool: pool, data_type: schema[1].data_type),
        Arrow::Float64Array.from_nullable([10.5, nil, 30.25, 45.0], pool: pool),
        Arrow::BooleanArray.from_nullable([true, false, nil, true], pool: pool),
        Arrow::Utf8ViewArray.from_nullable(["us-east-1", nil, "very-long-out-of-line-region-identifier", "eu-west-1"], pool: pool),
        Arrow::ListArray.from_utf8_lists([["a", "b"], nil, [] of String, ["z"]], pool: pool),
        s_arr,
      ] of Arrow::ColumnArray)

      store = ObjectStore::MemoryObjectStore.new
      begin
        [Arrow::Vortex::CompressionStrategy::Auto, Arrow::Vortex::CompressionStrategy::Canonical].each do |strat|
          path = "test_#{strat}.vortex"
          opts = Arrow::Vortex::WriterOptions.new(
            chunk_rows: 4,
            alignment_exponent: 6_u8,
            strategy: strat,
          )
          written = 0_i64
          store.open_write(path) do |io|
            stream = Arrow::ArrayBatchStream.from_retained(schema, [batch])
            written = Arrow::Vortex::Writer.write_stream(stream, io, pool, opts)
          end
          written.should eq(4_i64)

          # Verify VTXF leading and trailing magic + EOF trailer
          raw = store.get(path)
          raw[0, 4].should eq("VTXF".to_slice)
          raw[raw.size - 4, 4].should eq("VTXF".to_slice)
          ver = IO::ByteFormat::LittleEndian.decode(UInt16, raw[raw.size - 8, 2])
          ver.should eq(Arrow::Vortex::FORMAT_VERSION)

          meta = Arrow::Vortex::Reader.read_metadata(store, path)
          meta.num_rows.should eq(4_i64)
          meta.num_chunks.should eq(1)
          meta.schema.column_names.should eq(["id", "ts", "price", "active", "region", "tags", "meta"])
          meta.schema[1].data_type.time_unit.should eq(Arrow::TimeUnit::Nanosecond)
          meta.schema[1].data_type.timezone.should eq("UTC")

          # Verify every data segment is 64-byte aligned (alignment_exponent == 6)
          meta.footer.segment_specs.each do |spec|
            spec.alignment_exponent.should eq(6_u8)
            (spec.offset % 64_u64).should eq(0_u64)
          end

          b = Arrow::Vortex::Reader.with_store_io(store, path) do |io|
            Arrow::Vortex::Reader.read_chunk(io, meta, 0, (0...schema.size).to_a, pool)
          end
          begin
            b["id"].as(Arrow::Int64Array).to_a.should eq([1001_i64, 1002_i64, 1003_i64, 1004_i64])
            b["ts"].as(Arrow::Int64Array).to_a.should eq([1_700_000_000_000_i64, 1_700_000_001_000_i64, 1_700_000_002_000_i64, 1_700_000_003_000_i64])
            b["price"].as(Arrow::Float64Array).to_a.should eq([10.5, nil, 30.25, 45.0])
            b["active"].as(Arrow::BooleanArray).to_a.should eq([true, false, nil, true])
            b["region"].as(Arrow::Utf8ViewArray).to_a.should eq(["us-east-1", nil, "very-long-out-of-line-region-identifier", "eu-west-1"])

            tags = b["tags"].as(Arrow::ListArray)
            tags.null?(1).should be_true
            s0 = tags.list_slice(0).as(Arrow::Utf8ViewArray)
            s0.to_a.should eq(["a", "b"])
            s0.release
            s2 = tags.list_slice(2).as(Arrow::Utf8ViewArray)
            s2.to_a.should eq([] of String?)
            s2.release
            s3 = tags.list_slice(3).as(Arrow::Utf8ViewArray)
            s3.to_a.should eq(["z"])
            s3.release

            meta_col = b["meta"].as(Arrow::StructArray)
            meta_col.child("code").as(Arrow::Int32Array).to_a.should eq([200, 201, 404, 500])
            meta_col.child("label").as(Arrow::Utf8ViewArray).to_a.should eq(["ok", "created", "missing", "error"])
          ensure
            b.release
          end
        end
      ensure
        batch.release
      end
    end
  end

  it "roundtrips sliced ListArray without double-applying slice offset" do
    with_checked_pool do |pool|
      schema = Arrow::Schema.new([
        Arrow::Field.new("tags", Arrow::DataType.list(Arrow::DataType.utf8_view), nullable: true),
      ])
      full_list = Arrow::ListArray.from_utf8_lists([["a"], ["b", "c"], nil, ["d", "e", "f"], ["g"]], pool: pool)
      sliced_list = full_list.slice(2, 3) # [nil, ["d", "e", "f"], ["g"]]
      full_list.release

      batch = Arrow::RecordBatch.new(schema, [sliced_list] of Arrow::ColumnArray)
      io = IO::Memory.new
      begin
        Arrow::Vortex::Writer.write_batches(schema, [batch], io, Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Auto), pool: pool)
      ensure
        batch.release
      end

      io.rewind
      meta = Arrow::Vortex::Reader.read_metadata(io)
      dec = Arrow::Vortex::Reader.read_chunk(io, meta, 0, [0], pool)
      begin
        tags = dec["tags"].as(Arrow::ListArray)
        tags.length.should eq(3)
        tags.null?(0).should be_true
        s1 = tags.list_slice(1).as(Arrow::Utf8ViewArray)
        s1.to_a.should eq(["d", "e", "f"])
        s1.release
        s2 = tags.list_slice(2).as(Arrow::Utf8ViewArray)
        s2.to_a.should eq(["g"])
        s2.release
      ensure
        dec.release
      end
    end
  end

  it "applies cascading BtrBlocks-style encodings (Constant, FOR+BitPacked, RunEnd, Dictionary) and achieves high compression ratios" do
    with_checked_pool do |pool|
      n = 1_000
      schema = Arrow::Schema.new([
        Arrow::Field.new("const_env", Arrow::DataType.utf8_view, nullable: false),
        Arrow::Field.new("seq_id", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("run_status", Arrow::DataType.int32, nullable: false),
        Arrow::Field.new("dict_service", Arrow::DataType.utf8_view, nullable: true),
      ])

      const_vals = Array(String).new(n, "production")
      seq_vals = Array(Int64).new(n) { |i| 1_000_000_000_i64 + i.to_i64 }
      run_vals = Array(Int32).new(n) { |i| i < 700 ? 200 : (i < 950 ? 201 : 500) }
      services = ["api-gateway", "checkout-svc", "billing-svc", "inventory-svc"]
      dict_vals = Array(String?).new(n) { |i| i % 50 == 0 ? nil : services[i % services.size] }

      batch = Arrow::RecordBatch.new(schema, [
        Arrow::Utf8ViewArray.from_values(const_vals, pool: pool),
        Arrow::Int64Array.from_values(seq_vals, pool: pool),
        Arrow::Int32Array.from_values(run_vals, pool: pool),
        Arrow::Utf8ViewArray.from_nullable(dict_vals, pool: pool),
      ] of Arrow::ColumnArray)

      auto_io = IO::Memory.new
      canon_io = IO::Memory.new
      begin
        Arrow::Vortex::Writer.write_batches(schema, [batch], auto_io, Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Auto), pool: pool)
        Arrow::Vortex::Writer.write_batches(schema, [batch], canon_io, Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Canonical), pool: pool)
      ensure
        batch.release
      end

      auto_io.size.should be < (canon_io.size // 4)

      auto_io.rewind
      meta = Arrow::Vortex::Reader.read_metadata(auto_io)
      meta.footer.array_specs.should contain(Arrow::Vortex::ENC_CONSTANT)
      meta.footer.array_specs.should contain(Arrow::Vortex::ENC_FL_FOR)
      meta.footer.array_specs.should contain(Arrow::Vortex::ENC_FL_BITPACKED)
      meta.footer.array_specs.should contain(Arrow::Vortex::ENC_RUNEND)
      meta.footer.array_specs.should contain(Arrow::Vortex::ENC_DICT)

      decoded = Arrow::Vortex::Reader.read_chunk(auto_io, meta, 0, [0, 1, 2, 3], pool)
      begin
        decoded["const_env"].as(Arrow::Utf8ViewArray).to_a.should eq(const_vals)
        decoded["seq_id"].as(Arrow::Int64Array).to_a.should eq(seq_vals)
        decoded["run_status"].as(Arrow::Int32Array).to_a.should eq(run_vals)
        decoded["dict_service"].as(Arrow::Utf8ViewArray).to_a.should eq(dict_vals)
      ensure
        decoded.release
      end
    end
  end

  it "prunes chunks via ZonedLayout statistics with ZonePredicate and supports fast random-access slicing & point lookups" do
    with_checked_pool do |pool|
      schema = Arrow::Schema.new([
        Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("price", Arrow::DataType.float64, nullable: false),
        Arrow::Field.new("unused", Arrow::DataType.utf8_view, nullable: false),
      ])

      # 3 distinct chunks: prices [5..10], [100..110], [500..600]
      b1 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([1_i64, 2_i64, 3_i64], pool: pool),
        Arrow::Float64Array.from_values([5.0, 7.5, 10.0], pool: pool),
        Arrow::Utf8ViewArray.from_values(["a", "b", "c"], pool: pool),
      ] of Arrow::ColumnArray)
      b2 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([4_i64, 5_i64, 6_i64], pool: pool),
        Arrow::Float64Array.from_values([100.0, 105.0, 110.0], pool: pool),
        Arrow::Utf8ViewArray.from_values(["d", "e", "f"], pool: pool),
      ] of Arrow::ColumnArray)
      b3 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([7_i64, 8_i64, 9_i64], pool: pool),
        Arrow::Float64Array.from_values([500.0, 550.0, 600.0], pool: pool),
        Arrow::Utf8ViewArray.from_values(["g", "h", "i"], pool: pool),
      ] of Arrow::ColumnArray)

      store = ObjectStore::MemoryObjectStore.new
      begin
        store.open_write("sales.vortex") do |io|
          Arrow::Vortex::Writer.write_batches(schema, [b1, b2, b3], io, Arrow::Vortex::WriterOptions.new(chunk_rows: 3), pool: pool)
        end
      ensure
        b1.release
        b2.release
        b3.release
      end

      meta = Arrow::Vortex::Reader.read_metadata(store, "sales.vortex")
      meta.num_chunks.should eq(3)
      meta.num_rows.should eq(9_i64)

      # ZonePredicate pruning: price > 250.0 -> only chunk 2 survives
      active, pruned = Arrow::Vortex::Reader.prune_chunks_cached(
        store,
        "sales.vortex",
        meta,
        schema,
        [Arrow::Vortex::ZonePredicate.gt("price", 250.0)],
        pool,
      )
      active.should eq([2])
      pruned.should eq(2)

      chunk2 = Arrow::Vortex::Reader.with_store_io(store, "sales.vortex") do |io|
        Arrow::Vortex::Reader.read_chunk(io, meta, active[0], [0, 1], pool)
      end
      begin
        chunk2["id"].as(Arrow::Int64Array).to_a.should eq([7_i64, 8_i64, 9_i64])
        chunk2["price"].as(Arrow::Float64Array).to_a.should eq([500.0, 550.0, 600.0])
      ensure
        chunk2.release
      end

      # Fast random-access contiguous slice spanning chunks 0 and 1
      sl = Arrow::Vortex::Reader.with_store_io(store, "sales.vortex") do |io|
        Arrow::Vortex::Reader.read_slice(io, meta, 2_i64, 3_i64, pool, projection: [0, 2])
      end
      begin
        sl["id"].as(Arrow::Int64Array).to_a.should eq([3_i64, 4_i64, 5_i64])
        sl["unused"].as(Arrow::Utf8ViewArray).to_a.should eq(["c", "d", "e"])
      ensure
        sl.release
      end

      # Fast random-access point lookups across chunks 0 and 2 (skipping chunk 1 entirely)
      taken = Arrow::Vortex::Reader.with_store_io(store, "sales.vortex") do |io|
        Arrow::Vortex::Reader.take_rows(io, meta, [0_i64, 2_i64, 7_i64, 8_i64], pool, projection: [0, 1])
      end
      begin
        taken["id"].as(Arrow::Int64Array).to_a.should eq([1_i64, 3_i64, 8_i64, 9_i64])
        taken["price"].as(Arrow::Float64Array).to_a.should eq([5.0, 10.0, 550.0, 600.0])
      ensure
        taken.release
      end
    end
  end

  it "handles all-null columns, all primitive widths, Date32/Duration extensions, and DictionaryArray input" do
    with_checked_pool do |pool|
      schema = Arrow::Schema.new([
        Arrow::Field.new("d", Arrow::DataType.date32, nullable: false),
        Arrow::Field.new("dur", Arrow::DataType.duration(Arrow::TimeUnit::Millisecond), nullable: false),
        Arrow::Field.new("i8", Arrow::DataType.int8, nullable: false),
        Arrow::Field.new("u64", Arrow::DataType.uint64, nullable: false),
        Arrow::Field.new("f32", Arrow::DataType.float32, nullable: true),
        Arrow::Field.new("all_null", Arrow::DataType.utf8_view, nullable: true),
        Arrow::Field.new("svc", Arrow::DataType.dictionary(Arrow::DataType.int32, Arrow::DataType.utf8_view), nullable: false),
      ])

      raw_svc = Arrow::Utf8ViewArray.from_values(["api", "api", "billing", "api", "billing", "auth"], pool: pool)
      dict_svc = Arrow::DictionaryArray.encode(raw_svc, pool: pool)
      raw_svc.release

      batch = Arrow::RecordBatch.new(schema, [
        Arrow::Int32Array.from_values([19_000, 19_001, 19_002, 19_003, 19_004, 19_005], pool: pool, data_type: schema[0].data_type),
        Arrow::Int64Array.from_values([10_i64, 20_i64, 30_i64, 40_i64, 50_i64, 60_i64], pool: pool, data_type: schema[1].data_type),
        Arrow::Int8Array.from_values([-5_i8, -2_i8, 0_i8, 1_i8, 7_i8, 12_i8], pool: pool),
        Arrow::UInt64Array.from_values([100_u64, 101_u64, 102_u64, 103_u64, 104_u64, 105_u64], pool: pool),
        Arrow::Float32Array.from_nullable([1.5_f32, nil, 3.5_f32, 4.5_f32, nil, 6.5_f32], pool: pool),
        Arrow::Utf8ViewArray.from_nullable([nil, nil, nil, nil, nil, nil], pool: pool),
        dict_svc,
      ] of Arrow::ColumnArray)

      store = ObjectStore::MemoryObjectStore.new
      store.open_write("all_types.vortex") do |io|
        Arrow::Vortex::Writer.write_batches(schema, [batch], io, Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Compact), pool: pool)
      end
      batch.release

      meta = Arrow::Vortex::Reader.read_metadata(store, "all_types.vortex")
      meta.schema[0].data_type.kind.should eq(Arrow::TypeKind::Date32)
      meta.schema[1].data_type.kind.should eq(Arrow::TypeKind::Duration)

      sl = Arrow::Vortex::Reader.with_store_io(store, "all_types.vortex") do |io|
        Arrow::Vortex::Reader.read_slice(io, meta, 0_i64, 3_i64, pool)
      end
      begin
        sl.row_count.should eq(3)
        sl["d"].as(Arrow::Int32Array).to_a.should eq([19_000, 19_001, 19_002])
        sl["dur"].as(Arrow::Int64Array).to_a.should eq([10_i64, 20_i64, 30_i64])
        sl["i8"].as(Arrow::Int8Array).to_a.should eq([-5_i8, -2_i8, 0_i8])
        sl["u64"].as(Arrow::UInt64Array).to_a.should eq([100_u64, 101_u64, 102_u64])
        sl["f32"].as(Arrow::Float32Array).to_a.should eq([1.5_f32, nil, 3.5_f32])
        sl["all_null"].as(Arrow::Utf8ViewArray).to_a.should eq([nil, nil, nil])
        sl["svc"].as(Arrow::Utf8ViewArray).to_a.should eq(["api", "api", "billing"])
      ensure
        sl.release
      end
    end
  end

  it "links libzstd portably via pkg-config and roundtrips ZstdCodec compression" do
    sample = ("observability-trace-span-payload-" * 64).to_slice
    compressed = Arrow::Vortex::ZstdCodec.compress(sample)
    compressed.size.should be < sample.size
    decompressed = Arrow::Vortex::ZstdCodec.decompress(compressed, sample.size)
    decompressed.should eq(sample)
  end

  it "emits zone-map stats and prunes non-uniform chunks without MemoryPool.default bypasses" do
    with_checked_pool do |pool|
      schema = Arrow::Schema.new([
        Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("val", Arrow::DataType.int64, nullable: false),
      ])

      # Non-uniform chunk row counts: 2, 5, 3
      b1 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([1_i64, 2_i64], pool: pool),
        Arrow::Int64Array.from_values([10_i64, 20_i64], pool: pool),
      ] of Arrow::ColumnArray)
      b2 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([3_i64, 4_i64, 5_i64, 6_i64, 7_i64], pool: pool),
        Arrow::Int64Array.from_values([100_i64, 110_i64, 120_i64, 130_i64, 140_i64], pool: pool),
      ] of Arrow::ColumnArray)
      b3 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([8_i64, 9_i64, 10_i64], pool: pool),
        Arrow::Int64Array.from_values([500_i64, 550_i64, 600_i64], pool: pool),
      ] of Arrow::ColumnArray)

      store = ObjectStore::MemoryObjectStore.new
      store.open_write("non_uniform.vortex") do |io|
        Arrow::Vortex::Writer.write_batches(schema, [b1, b2, b3], io, Arrow::Vortex::WriterOptions.new, pool: pool)
      end
      b1.release
      b2.release
      b3.release

      meta = Arrow::Vortex::Reader.read_metadata(store, "non_uniform.vortex")
      meta.num_chunks.should eq(3)
      meta.chunk_ranges.should eq([{0_i64, 2_i64}, {2_i64, 7_i64}, {7_i64, 10_i64}])
      meta.footer.layout_specs.should contain(Arrow::Vortex::LAYOUT_ZONED)
      meta.footer.layout_specs.should_not contain(Arrow::Vortex::LAYOUT_STATS)

      fl0 = meta.root_struct_field_layout?(0).not_nil!
      zm0 = Arrow::Vortex::ZoneLayoutMeta.parse_zoned(fl0.metadata, meta.dtype.field_dtypes[0]).not_nil!
      zm0.zone_len.should be > 0_u32
      zm0.null_count_field.should eq("vortex.null_count")

      pred = Arrow::Vortex::ZonePredicate.and(
        Arrow::Vortex::ZonePredicate.gte("val", 100_i64),
        Arrow::Vortex::ZonePredicate.lte("val", 150_i64),
      )
      active, pruned = Arrow::Vortex::Reader.prune_chunks_cached(store, "non_uniform.vortex", meta, schema, [pred], pool)
      active.should eq([1])
      pruned.should eq(2)
    end
  end

  it "decodes fastlanes.rle (ENC_FL_RLE) across multiple 1024-element chunks with slice offset and nulls" do
    with_checked_pool do |pool|
      registry = Arrow::Vortex::EncodingRegistry.new
      buffers = [] of Arrow::Vortex::BufferEntry

      vals_arr = [100_i64, 200_i64, 300_i64, 700_i64, 800_i64]
      offsets_arr = [0_u32, 3_u32]
      indices_arr = Array(UInt16).new(2048) do |i|
        if i < 1024
          (i < 400 ? 0_u16 : (i < 900 ? 1_u16 : 2_u16))
        else
          ((i - 1024) < 600 ? 0_u16 : 1_u16)
        end
      end

      vals_col = Arrow::Int64Array.from_values(vals_arr, pool: pool)
      idx_col = Arrow::UInt16Array.from_values(indices_arr, pool: pool)
      off_col = Arrow::UInt32Array.from_values(offsets_arr, pool: pool)

      slice_offset = 500
      slice_len = 1200
      valid_bools = Array(Bool).new(slice_len) { |i| (i % 100) != 0 }
      valid_col = Arrow::BooleanArray.from_values(valid_bools, pool: pool)

      begin
        v_node = Arrow::Vortex::Codec.encode_node(vals_col, Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, false), registry, buffers, Arrow::Vortex::CompressionStrategy::Canonical, 0, pool)
        i_node = Arrow::Vortex::Codec.encode_node(idx_col, Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::U16, false), registry, buffers, Arrow::Vortex::CompressionStrategy::Canonical, 0, pool)
        o_node = Arrow::Vortex::Codec.encode_node(off_col, Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::U32, false), registry, buffers, Arrow::Vortex::CompressionStrategy::Canonical, 0, pool)
        val_node = Arrow::Vortex::Codec.encode_node(valid_col, Arrow::Vortex::DType.bool(false), registry, buffers, Arrow::Vortex::CompressionStrategy::Canonical, 0, pool)

        mw = Arrow::Vortex::Proto::Writer.new
        mw.write_u64(1, vals_arr.size.to_u64)
        mw.write_u64(2, indices_arr.size.to_u64)
        mw.write_u32(3, Arrow::Vortex::PType::U16.value.to_u32)
        mw.write_u64(4, offsets_arr.size.to_u64)
        mw.write_u32(5, Arrow::Vortex::PType::U32.value.to_u32)
        mw.write_u64(6, slice_offset.to_u64)

        rle_node = Arrow::Vortex::ArrayNode.new(
          registry.intern(Arrow::Vortex::ENC_FL_RLE),
          mw.to_slice,
          children: [v_node, i_node, o_node, val_node],
        )
        seg_bytes = Arrow::Vortex::ArraySegmentCodec.pack(rle_node, buffers)

        decoded = Arrow::Vortex::Codec.decode_segment(
          seg_bytes,
          Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, true),
          slice_len,
          registry,
          pool,
        ).as(Arrow::Int64Array)
        begin
          decoded.length.should eq(slice_len)
          slice_len.times do |i|
            if !valid_bools[i]
              decoded.null?(i).should be_true
            else
              decoded.null?(i).should be_false
              pos = slice_offset + i
              expected = if pos < 900
                           200_i64
                         elsif pos < 1024
                           300_i64
                         elsif pos < 1624
                           700_i64
                         else
                           800_i64
                         end
              decoded.raw_value(i).should eq(expected)
            end
          end
        ensure
          decoded.release
        end
      ensure
        vals_col.release
        idx_col.release
        off_col.release
        valid_col.release
      end
    end
  end

  it "reads footers and projected columns from remote stores via RangeReadIO without full object get()" do
    with_checked_pool do |pool|
      inner = ObjectStore::MemoryObjectStore.new
      schema = Arrow::Schema.new([
        Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("payload", Arrow::DataType.utf8_view, nullable: false),
      ])

      n = 2_000
      ids = Array(Int64).new(n) { |i| i.to_i64 }
      payloads = Array(String).new(n) { |i| "large-unprojected-column-payload-#{i}-#{"x" * 120}" }
      batch = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values(ids, pool: pool),
        Arrow::Utf8ViewArray.from_values(payloads, pool: pool),
      ] of Arrow::ColumnArray)

      inner.open_write("remote.vortex") do |io|
        Arrow::Vortex::Writer.write_batches(schema, [batch], io, Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Canonical), pool: pool)
      end
      batch.release

      range_store = RangeOnlyVortexStore.new(inner)
      meta = Arrow::Vortex::Reader.read_metadata(range_store, "remote.vortex")
      meta.num_rows.should eq(n.to_i64)
      range_store.full_get_calls.should eq(0)
      range_store.range_get_calls.should be > 0

      total_file_size = inner.head_size("remote.vortex")
      proj_batch = Arrow::Vortex::Reader.with_store_io(range_store, "remote.vortex") do |io|
        Arrow::Vortex::Reader.read_range(io, meta, 0_i64, meta.num_rows, [0], pool)
      end
      begin
        proj_batch.row_count.should eq(n)
        proj_batch["id"].as(Arrow::Int64Array).raw_value(n - 1).should eq((n - 1).to_i64)
      ensure
        proj_batch.release
      end

      range_store.full_get_calls.should eq(0)
      range_store.range_bytes_read.should be < total_file_size
    end
  end

  it "prunes zones on OR, !=, IN, NOT IN, NOT, IS NULL, and IS NOT NULL using vortex.zoned null_count" do
    with_checked_pool do |pool|
      schema = Arrow::Schema.new([
        Arrow::Field.new("k", Arrow::DataType.int64, nullable: true),
        Arrow::Field.new("tag", Arrow::DataType.utf8_view, nullable: true),
      ])

      # Chunk 0: k=[10, 10, 10] (constant 10, 0 nulls), tag=[nil, nil, nil] (all null!)
      b0 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_nullable([10_i64, 10_i64, 10_i64], pool: pool),
        Arrow::Utf8ViewArray.from_nullable([nil, nil, nil], pool: pool),
      ] of Arrow::ColumnArray)
      # Chunk 1: k=[100, 150, 200] (0 nulls), tag=["a", nil, "b"] (1 null)
      b1 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_nullable([100_i64, 150_i64, 200_i64], pool: pool),
        Arrow::Utf8ViewArray.from_nullable(["a", nil, "b"], pool: pool),
      ] of Arrow::ColumnArray)
      # Chunk 2: k=[500, 600, 700] (0 nulls), tag=["x", "y", "z"] (0 nulls!)
      b2 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_nullable([500_i64, 600_i64, 700_i64], pool: pool),
        Arrow::Utf8ViewArray.from_nullable(["x", "y", "z"], pool: pool),
      ] of Arrow::ColumnArray)

      store = ObjectStore::MemoryObjectStore.new
      store.open_write("prune.vortex") do |io|
        Arrow::Vortex::Writer.write_batches(schema, [b0, b1, b2], io, Arrow::Vortex::WriterOptions.new(chunk_rows: 3), pool: pool)
      end
      b0.release
      b1.release
      b2.release

      meta = Arrow::Vortex::Reader.read_metadata(store, "prune.vortex")
      zp = Arrow::Vortex::ZonePredicate

      # OR: k = 10 OR k = 600 -> prunes chunk 1
      active_or, pruned_or = Arrow::Vortex::Reader.prune_chunks_cached(store, "prune.vortex", meta, schema, [zp.or(zp.eq("k", 10_i64), zp.eq("k", 600_i64))], pool)
      active_or.should eq([0, 2])
      pruned_or.should eq(1)

      # != : k != 10 -> prunes chunk 0 (min == max == 10)
      active_neq, pruned_neq = Arrow::Vortex::Reader.prune_chunks_cached(store, "prune.vortex", meta, schema, [zp.neq("k", 10_i64)], pool)
      active_neq.should eq([1, 2])
      pruned_neq.should eq(1)

      # IN: k IN (10, 150) -> prunes chunk 2
      active_in, pruned_in = Arrow::Vortex::Reader.prune_chunks_cached(store, "prune.vortex", meta, schema, [zp.in_list("k", [10_i64, 150_i64])], pool)
      active_in.should eq([0, 1])
      pruned_in.should eq(1)

      # NOT IN: k NOT IN (10, 999) -> prunes chunk 0
      active_nin, pruned_nin = Arrow::Vortex::Reader.prune_chunks_cached(store, "prune.vortex", meta, schema, [zp.not_in_list("k", [10_i64, 999_i64])], pool)
      active_nin.should eq([1, 2])
      pruned_nin.should eq(1)

      # BETWEEN: k >= 100 AND k <= 200 -> prunes chunks 0 and 2
      btw = zp.and(zp.gte("k", 100_i64), zp.lte("k", 200_i64))
      active_btw, pruned_btw = Arrow::Vortex::Reader.prune_chunks_cached(store, "prune.vortex", meta, schema, [btw], pool)
      active_btw.should eq([1])
      pruned_btw.should eq(2)

      # NOT BETWEEN: NOT (k >= 50 AND k <= 300) -> prunes chunk 1
      nbtw = zp.not(zp.and(zp.gte("k", 50_i64), zp.lte("k", 300_i64)))
      active_nbtw, pruned_nbtw = Arrow::Vortex::Reader.prune_chunks_cached(store, "prune.vortex", meta, schema, [nbtw], pool)
      active_nbtw.should eq([0, 2])
      pruned_nbtw.should eq(1)

      # IS NULL: tag IS NULL -> prunes chunk 2 (null_count == 0)
      active_null, pruned_null = Arrow::Vortex::Reader.prune_chunks_cached(store, "prune.vortex", meta, schema, [zp.is_null("tag")], pool)
      active_null.should eq([0, 1])
      pruned_null.should eq(1)

      # IS NOT NULL: tag IS NOT NULL -> prunes chunk 0 (all-null: null_count == 3)
      active_nn, pruned_nn = Arrow::Vortex::Reader.prune_chunks_cached(store, "prune.vortex", meta, schema, [zp.is_not_null("tag")], pool)
      active_nn.should eq([1, 2])
      pruned_nn.should eq(1)

      # AlwaysFalse -> prunes all chunks
      active_af, pruned_af = Arrow::Vortex::Reader.prune_chunks_cached(store, "prune.vortex", meta, schema, [zp.always_false], pool)
      active_af.should be_empty
      pruned_af.should eq(3)
    end
  end

  it "remains backward compatible with legacy vortex.stats layouts including zone_len = 0 and supports custom transparent wrapper layouts" do
    with_checked_pool do |pool|
      custom_wrapper = "custom.test_wrapper"
      Arrow::Vortex.register_transparent_layout(custom_wrapper)

      arr_reg = Arrow::Vortex::EncodingRegistry.new
      lay_reg = Arrow::Vortex::EncodingRegistry.new
      segments = [] of Arrow::Vortex::SegmentSpec
      io = IO::Memory.new
      io.write(Arrow::Vortex::MAGIC)

      col_dt = Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, false)
      root_dt = Arrow::Vortex::DType.struct(["v"], [col_dt], nullable: false)

      c0 = Arrow::Int64Array.from_values([1_i64, 2_i64], pool: pool)
      c1 = Arrow::Int64Array.from_values([100_i64, 200_i64, 300_i64], pool: pool)
      stats_dt = Arrow::Vortex::DType.struct(
        ["max", "max_is_truncated", "min", "min_is_truncated"],
        [col_dt.as_nullable, Arrow::Vortex::DType.bool(false), col_dt.as_nullable, Arrow::Vortex::DType.bool(false)],
        nullable: false,
      )
      stats_struct = Arrow::StructArray.new(
        stats_dt.field_names.dup,
        [
          Arrow::Int64Array.from_values([2_i64, 300_i64], pool: pool),
          Arrow::BooleanArray.from_values([false, false], pool: pool),
          Arrow::Int64Array.from_values([1_i64, 100_i64], pool: pool),
          Arrow::BooleanArray.from_values([false, false], pool: pool),
        ] of Arrow::ColumnArray,
        2,
        nil,
        stats_dt.to_data_type,
      )
      begin
        flat_enc = lay_reg.intern(Arrow::Vortex::LAYOUT_FLAT)
        chunked_enc = lay_reg.intern(Arrow::Vortex::LAYOUT_CHUNKED)
        stats_enc = lay_reg.intern(Arrow::Vortex::LAYOUT_STATS)
        struct_enc = lay_reg.intern(Arrow::Vortex::LAYOUT_STRUCT)
        wrapper_enc = lay_reg.intern(custom_wrapper)

        s0_bytes = Arrow::Vortex::Codec.encode_segment(c0, col_dt, arr_reg, Arrow::Vortex::CompressionStrategy::Canonical, pool)
        s0_off = io.pos.to_u64
        io.write(s0_bytes)
        segments << Arrow::Vortex::SegmentSpec.new(s0_off, s0_bytes.size.to_u32, 0_u8)

        s1_bytes = Arrow::Vortex::Codec.encode_segment(c1, col_dt, arr_reg, Arrow::Vortex::CompressionStrategy::Canonical, pool)
        s1_off = io.pos.to_u64
        io.write(s1_bytes)
        segments << Arrow::Vortex::SegmentSpec.new(s1_off, s1_bytes.size.to_u32, 0_u8)

        st_bytes = Arrow::Vortex::Codec.encode_segment(stats_struct, stats_dt, arr_reg, Arrow::Vortex::CompressionStrategy::Canonical, pool)
        st_off = io.pos.to_u64
        io.write(st_bytes)
        segments << Arrow::Vortex::SegmentSpec.new(st_off, st_bytes.size.to_u32, 0_u8)

        data_node = Arrow::Vortex::LayoutNode.new(chunked_enc, 5_u64, children: [
          Arrow::Vortex::LayoutNode.new(flat_enc, 2_u64, segments: [0_u32]),
          Arrow::Vortex::LayoutNode.new(flat_enc, 3_u64, segments: [1_u32]),
        ])
        stats_node = Arrow::Vortex::LayoutNode.new(flat_enc, 2_u64, segments: [2_u32])
        # Legacy vortex.stats metadata: zone_len=0_u32 + bitset 0x18, 0x00 (Max | Min)
        legacy_meta = Bytes[0_u8, 0_u8, 0_u8, 0_u8, 0x18_u8, 0x00_u8]
        stats_layout = Arrow::Vortex::LayoutNode.new(stats_enc, 5_u64, children: [data_node, stats_node], metadata: legacy_meta)
        wrapped_col = Arrow::Vortex::LayoutNode.new(wrapper_enc, 5_u64, children: [stats_layout])
        root_layout = Arrow::Vortex::LayoutNode.new(struct_enc, 5_u64, children: [wrapped_col])

        dt_fb = root_dt.to_flatbuffer
        dt_seg = Arrow::Vortex::SegmentSpec.new(io.pos.to_u64, dt_fb.size.to_u32, 0_u8)
        io.write(dt_fb)

        lay_fb = root_layout.to_flatbuffer
        lay_seg = Arrow::Vortex::SegmentSpec.new(io.pos.to_u64, lay_fb.size.to_u32, 0_u8)
        io.write(lay_fb)

        ft_fb = Arrow::Vortex::Footer.new(arr_reg.ids, lay_reg.ids, segments).to_flatbuffer
        ft_seg = Arrow::Vortex::SegmentSpec.new(io.pos.to_u64, ft_fb.size.to_u32, 0_u8)
        io.write(ft_fb)

        ps_fb = Arrow::Vortex::Postscript.new(dt_seg, lay_seg, ft_seg).to_flatbuffer
        io.write(ps_fb)
        trailer = Bytes.new(8)
        IO::ByteFormat::LittleEndian.encode(Arrow::Vortex::FORMAT_VERSION, trailer[0, 2])
        IO::ByteFormat::LittleEndian.encode(ps_fb.size.to_u16, trailer[2, 2])
        Arrow::Vortex::MAGIC.copy_to(trailer[4, 4])
        io.write(trailer)
      ensure
        c0.release
        c1.release
        stats_struct.release
      end

      store = ObjectStore::MemoryObjectStore.new
      store.put("legacy.vortex", io.to_slice)
      meta = Arrow::Vortex::Reader.read_metadata(store, "legacy.vortex")

      active, pruned = Arrow::Vortex::Reader.prune_chunks_cached(
        store,
        "legacy.vortex",
        meta,
        meta.schema,
        [Arrow::Vortex::ZonePredicate.gt("v", 50_i64)],
        pool,
      )
      active.should eq([1])
      pruned.should eq(1)

      b = Arrow::Vortex::Reader.with_store_io(store, "legacy.vortex") do |rio|
        Arrow::Vortex::Reader.read_chunk(rio, meta, active[0], [0], pool)
      end
      begin
        b["v"].as(Arrow::Int64Array).to_a.should eq([100_i64, 200_i64, 300_i64])
      ensure
        b.release
      end
    end
  end

  it "decodes fastlanes.bitpacked patches honoring chunk_offsets and offset_within_chunk" do
    with_checked_pool do |pool|
      registry = Arrow::Vortex::EncodingRegistry.new
      buffers = [] of Arrow::Vortex::BufferEntry

      bw = 4
      packed = Bytes.new(2 * 128 * bw, 0_u8)
      chunk0 = Slice(UInt32).new(1024, 1_u32)
      chunk1 = Slice(UInt32).new(1024, 2_u32)
      Arrow::Vortex::FastLanes.pack_chunk(chunk0, bw, UInt32, packed, 0)
      Arrow::Vortex::FastLanes.pack_chunk(chunk1, bw, UInt32, packed, 128 * bw)
      bi = buffers.size.to_u16
      buffers << Arrow::Vortex::BufferEntry.new(packed, 2_u8)

      p_idxs_col = Arrow::UInt32Array.from_values([15_u32, 500_u32, 1030_u32, 1400_u32], pool: pool)
      p_vals_col = Arrow::UInt32Array.from_values([999_u32, 888_u32, 777_u32, 666_u32], pool: pool)
      co_col = Arrow::UInt32Array.from_values([0_u32, 3_u32], pool: pool)

      begin
        dt = Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::U32, false)
        pi_node = Arrow::Vortex::Codec.encode_node(p_idxs_col, dt, registry, buffers, Arrow::Vortex::CompressionStrategy::Canonical, 0, pool)
        pv_node = Arrow::Vortex::Codec.encode_node(p_vals_col, dt, registry, buffers, Arrow::Vortex::CompressionStrategy::Canonical, 0, pool)
        co_node = Arrow::Vortex::Codec.encode_node(co_col, dt, registry, buffers, Arrow::Vortex::CompressionStrategy::Canonical, 0, pool)

        pm = Arrow::Vortex::Proto::Writer.new
        pm.write_u64(1, 4_u64)
        pm.write_u64(2, 10_u64)
        pm.write_u32(3, Arrow::Vortex::PType::U32.value.to_u32)
        pm.write_u64(4, 2_u64)
        pm.write_u32(5, Arrow::Vortex::PType::U32.value.to_u32)
        pm.write_u64(6, 1_u64)

        bp_meta = Arrow::Vortex::Proto::Writer.new
        bp_meta.write_u32(1, bw.to_u32)
        bp_meta.write_u32(2, 10_u32)
        bp_meta.write_bytes(3, pm.to_slice)

        bp_node = Arrow::Vortex::ArrayNode.new(
          registry.intern(Arrow::Vortex::ENC_FL_BITPACKED),
          bp_meta.to_slice,
          children: [pi_node, pv_node, co_node],
          buffers: [bi],
        )
        seg = Arrow::Vortex::ArraySegmentCodec.pack(bp_node, buffers)
        decoded = Arrow::Vortex::Codec.decode_segment(seg, dt, 1500, registry, pool).as(Arrow::UInt32Array)
        begin
          decoded.length.should eq(1500)
          decoded.raw_value(0).should eq(1_u32)
          decoded.raw_value(5).should eq(999_u32)
          decoded.raw_value(490).should eq(888_u32)
          decoded.raw_value(1014).should eq(2_u32)
          decoded.raw_value(1020).should eq(777_u32)
          decoded.raw_value(1390).should eq(666_u32)
        ensure
          decoded.release
        end
      ensure
        p_idxs_col.release
        p_vals_col.release
        co_col.release
      end
    end
  end

  it "explicitly checks SegmentSpec and Buffer compression/encryption flags (decompressing ZStd/ZLib and rejecting encryption)" do
    payload = ("vortex-segment-compression-check-" * 16).to_slice

    zstd_bytes = Arrow::Vortex::ZstdCodec.compress(payload)
    zstd_spec = Arrow::Vortex::SegmentSpec.new(0_u64, zstd_bytes.size.to_u32, 0_u8, 3_u8, 0_u16)
    Arrow::Vortex::Reader.validate_and_decode_segment(zstd_bytes, zstd_spec).should eq(payload)

    zlib_io = IO::Memory.new
    Compress::Zlib::Writer.open(zlib_io) { |zw| zw.write(payload) }
    zlib_bytes = zlib_io.to_slice
    zlib_spec = Arrow::Vortex::SegmentSpec.new(0_u64, zlib_bytes.size.to_u32, 0_u8, 2_u8, 0_u16)
    Arrow::Vortex::Reader.validate_and_decode_segment(zlib_bytes, zlib_spec).should eq(payload)

    enc_spec = Arrow::Vortex::SegmentSpec.new(0_u64, payload.size.to_u32, 0_u8, 0_u8, 1_u16)
    expect_raises(Arrow::UnsupportedError, /Encrypted/) do
      Arrow::Vortex::Reader.validate_and_decode_segment(payload, enc_spec)
    end

    bad_comp_spec = Arrow::Vortex::SegmentSpec.new(0_u64, payload.size.to_u32, 0_u8, 99_u8, 0_u16)
    expect_raises(Arrow::UnsupportedError, /compression/) do
      Arrow::Vortex::Reader.validate_and_decode_segment(payload, bad_comp_spec)
    end

    b = ::FlatBuffers::Builder.new(128)
    root_off = Arrow::Vortex::ArrayNode.new(0_u16, buffers: [0_u16]).write_fb(b)
    b.start_vector(8, 1, 4)
    b.prep(4, 8)
    b.place_u32(4_u32)
    b.place_u8(9_u8)
    b.place_u8(0_u8)
    b.place_u16(0_u16)
    bufs_vec = b.end_vector(1)
    b.start_object(2)
    b.add_uoffset(0, root_off)
    b.add_uoffset(1, bufs_vec)
    fb = b.finish(b.end_object)
    seg_io = IO::Memory.new
    seg_io.write(Bytes[1, 2, 3, 4])
    seg_io.write(fb)
    seg_io.write_bytes(fb.size.to_u32, IO::ByteFormat::LittleEndian)
    expect_raises(Arrow::UnsupportedError, /Buffer compression/) do
      Arrow::Vortex::ArraySegmentCodec.unpack(seg_io.to_slice)
    end
  end

  it "decodes DTypeTag::Decimal (vortex.decimal I64/I128, constant, null) and vortex.time without crashing" do
    with_checked_pool do |pool|
      registry = Arrow::Vortex::EncodingRegistry.new
      dec_dt = Arrow::Vortex::DType.decimal(18_u8, 2_i8, nullable: true)

      raw = Bytes.new(24)
      IO::ByteFormat::LittleEndian.encode(12345_i64, raw[0, 8])
      IO::ByteFormat::LittleEndian.encode(-500_i64, raw[8, 8])
      IO::ByteFormat::LittleEndian.encode(0_i64, raw[16, 8])
      mw = Arrow::Vortex::Proto::Writer.new
      mw.write_u32(1, 3_u32)
      buffers = [Arrow::Vortex::BufferEntry.new(raw, 3_u8)]
      node = Arrow::Vortex::ArrayNode.new(registry.intern(Arrow::Vortex::ENC_DECIMAL), mw.to_slice, buffers: [0_u16])
      seg = Arrow::Vortex::ArraySegmentCodec.pack(node, buffers)
      arr = Arrow::Vortex::Codec.decode_segment(seg, dec_dt, 3, registry, pool).as(Arrow::Decimal128Array)
      begin
        arr.precision.should eq(18_u8)
        arr.scale.should eq(2_i8)
        arr.to_a.should eq([12345_i128, -500_i128, 0_i128])
        arr.format_value(0).should eq("123.45")
        arr.format_value(1).should eq("-5.00")
      ensure
        arr.release
      end

      c_bufs = [Arrow::Vortex::BufferEntry.new(Arrow::Vortex::VortexScalar.from_i64(4299_i64).to_proto, 0_u8)]
      c_node = Arrow::Vortex::ArrayNode.new(registry.intern(Arrow::Vortex::ENC_CONSTANT), buffers: [0_u16])
      c_arr = Arrow::Vortex::Codec.decode_segment(Arrow::Vortex::ArraySegmentCodec.pack(c_node, c_bufs), dec_dt, 2, registry, pool).as(Arrow::Decimal128Array)
      begin
        c_arr.to_a.should eq([4299_i128, 4299_i128])
      ensure
        c_arr.release
      end

      null_arr = Arrow::Vortex::Codec.decode_segment(
        Arrow::Vortex::ArraySegmentCodec.pack(
          Arrow::Vortex::ArrayNode.new(registry.intern(Arrow::Vortex::ENC_NULL)),
          [] of Arrow::Vortex::BufferEntry
        ),
        dec_dt,
        2,
        registry,
        pool,
      ).as(Arrow::Decimal128Array)
      begin
        null_arr.to_a.should eq([nil, nil])
      ensure
        null_arr.release
      end

      empty_dec = Arrow::Vortex::Codec.build_empty_array(dec_dt, pool).as(Arrow::Decimal128Array)
      empty_dec.length.should eq(0)
      empty_dec.precision.should eq(18_u8)
      empty_dec.scale.should eq(2_i8)
      empty_dec.release

      time_ns = Arrow::Vortex::DType.extension(Arrow::Vortex::EXT_TIME, Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, false), Bytes[0_u8])
      time_ns.to_data_type.kind.should eq(Arrow::TypeKind::Duration)
      time_ns.to_data_type.time_unit.should eq(Arrow::TimeUnit::Nanosecond)
      time_s = Arrow::Vortex::DType.extension(Arrow::Vortex::EXT_TIME, Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I32, false), Bytes[3_u8])
      time_s.to_data_type.kind.should eq(Arrow::TypeKind::Int32)
    end
  end

  it "roundtrips BinaryView and Decimal128 columns with exact Arrow::DataType preservation and zero leaks" do
    with_checked_pool do |pool|
      dec_dt = Arrow::DataType.decimal128(20_u8, 4_i8)
      schema = Arrow::Schema.new([
        Arrow::Field.new("bin", Arrow::DataType.binary_view, nullable: true),
        Arrow::Field.new("amt", dec_dt, nullable: true),
      ])

      b0 = Arrow::RecordBatch.new(schema, [
        Arrow::BinaryViewArray.from_nullable([Bytes[0_u8, 1_u8, 255_u8], nil, Bytes[0xDE_u8, 0xAD_u8, 0xBE_u8, 0xEF_u8, 0x01_u8, 0x02_u8, 0x03_u8, 0x04_u8, 0x05_u8, 0x06_u8, 0x07_u8, 0x08_u8, 0x09_u8, 0x0A_u8]], pool: pool),
        Arrow::Decimal128Array.from_nullable([1234567890123456_i128, nil, -987654321_i128], precision: 20, scale: 4, pool: pool),
      ] of Arrow::ColumnArray)
      b1 = Arrow::RecordBatch.new(schema, [
        Arrow::BinaryViewArray.from_nullable([Bytes[0xAA_u8, 0xBB_u8], Bytes[0xAA_u8, 0xBB_u8]], pool: pool),
        Arrow::Decimal128Array.from_nullable([420000_i128, 420000_i128], precision: 20, scale: 4, pool: pool),
      ] of Arrow::ColumnArray)

      io = IO::Memory.new
      begin
        Arrow::Vortex::Writer.write_batches(schema, [b0, b1], io, Arrow::Vortex::WriterOptions.new(chunk_rows: 3), pool: pool)
      ensure
        b0.release
        b1.release
      end

      meta = Arrow::Vortex::Reader.read_metadata(io)
      meta.schema[0].data_type.should eq(Arrow::DataType.binary_view)
      meta.schema[1].data_type.should eq(dec_dt)

      fmt = Arrow::Vortex::Format.new
      batches = fmt.read_all(io, Arrow::File::ReadOptions.new(pool: pool))
      begin
        bins = [] of Bytes?
        amts = [] of Int128?
        batches.each do |b|
          bins.concat(b["bin"].as(Arrow::BinaryViewArray).to_a)
          amts.concat(b["amt"].as(Arrow::Decimal128Array).to_a)
        end
        bins.should eq([
          Bytes[0_u8, 1_u8, 255_u8],
          nil,
          Bytes[0xDE_u8, 0xAD_u8, 0xBE_u8, 0xEF_u8, 0x01_u8, 0x02_u8, 0x03_u8, 0x04_u8, 0x05_u8, 0x06_u8, 0x07_u8, 0x08_u8, 0x09_u8, 0x0A_u8],
          Bytes[0xAA_u8, 0xBB_u8],
          Bytes[0xAA_u8, 0xBB_u8],
        ])
        amts.should eq([1234567890123456_i128, nil, -987654321_i128, 420000_i128, 420000_i128])
      ensure
        batches.each(&.release)
      end
    end
  end

  it "encodes and roundtrips ALP (F64/F32 with exceptions), FSST strings, Zstd, fastlanes.delta, and fastlanes.rle writers" do
    with_checked_pool do |pool|
      n = 1_500
      schema = Arrow::Schema.new([
        Arrow::Field.new("ts", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("price_f64", Arrow::DataType.float64, nullable: true),
        Arrow::Field.new("temp_f32", Arrow::DataType.float32, nullable: true),
        Arrow::Field.new("url", Arrow::DataType.utf8_view, nullable: true),
        Arrow::Field.new("nullable_runs", Arrow::DataType.int32, nullable: true),
      ])

      ts_vals = Array(Int64).new(n) { |i| 1_700_000_000_000_000_000_i64 + i.to_i64 * 1_000_000_i64 + (i % 7).to_i64 }
      f64_vals = Array(Float64?).new(n) do |i|
        case i
        when  5 then nil
        when 10 then Float64::INFINITY
        when 11 then -0.0_f64
        when 12 then Math::PI
        else         (1000 + (i % 500)).to_f64 / 100.0_f64
        end
      end
      f32_vals = Array(Float32?).new(n) do |i|
        if i == 7
          nil
        elsif i == 20
          Float32::INFINITY
        else
          (200 + (i % 300)).to_f32 / 10.0_f32
        end
      end
      url_vals = Array(String?).new(n) do |i|
        i == 3 ? nil : "https://telemetry.observability.internal/v2/traces/service-#{i % 13}/span-#{i}/attributes"
      end
      rle_vals = Array(Int32?).new(n) do |i|
        if i % 250 == 0
          nil
        else
          (i // 100) * 10
        end
      end

      batch = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values(ts_vals, pool: pool),
        Arrow::Float64Array.from_nullable(f64_vals, pool: pool),
        Arrow::Float32Array.from_nullable(f32_vals, pool: pool),
        Arrow::Utf8ViewArray.from_nullable(url_vals, pool: pool),
        Arrow::Int32Array.from_nullable(rle_vals, pool: pool),
      ] of Arrow::ColumnArray)

      auto_io = IO::Memory.new
      canon_io = IO::Memory.new
      begin
        Arrow::Vortex::Writer.write_batches(schema, [batch], auto_io, Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Auto), pool: pool)
        Arrow::Vortex::Writer.write_batches(schema, [batch], canon_io, Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Canonical), pool: pool)
      ensure
        batch.release
      end

      auto_io.size.should be < (canon_io.size // 2)

      auto_io.rewind
      meta = Arrow::Vortex::Reader.read_metadata(auto_io)
      meta.footer.array_specs.should contain(Arrow::Vortex::ENC_FL_DELTA)
      meta.footer.array_specs.should contain(Arrow::Vortex::ENC_ALP)
      meta.footer.array_specs.should contain(Arrow::Vortex::ENC_FSST)
      meta.footer.array_specs.should contain(Arrow::Vortex::ENC_FL_RLE)

      decoded = Arrow::Vortex::Reader.read_chunk(auto_io, meta, 0, [0, 1, 2, 3, 4], pool)
      begin
        decoded["ts"].as(Arrow::Int64Array).to_a.should eq(ts_vals)
        dec_f64 = decoded["price_f64"].as(Arrow::Float64Array)
        n.times do |i|
          expected = f64_vals[i]
          if expected.nil?
            dec_f64.null?(i).should be_true
          else
            dec_f64.null?(i).should be_false
            dec_f64.raw_value(i).unsafe_as(UInt64).should eq(expected.unsafe_as(UInt64))
          end
        end
        dec_f32 = decoded["temp_f32"].as(Arrow::Float32Array)
        n.times do |i|
          expected = f32_vals[i]
          if expected.nil?
            dec_f32.null?(i).should be_true
          else
            dec_f32.null?(i).should be_false
            dec_f32.raw_value(i).unsafe_as(UInt32).should eq(expected.unsafe_as(UInt32))
          end
        end
        decoded["url"].as(Arrow::Utf8ViewArray).to_a.should eq(url_vals)
        decoded["nullable_runs"].as(Arrow::Int32Array).to_a.should eq(rle_vals)
      ensure
        decoded.release
      end

      # Direct Zstd writer round-trip
      z_reg = Arrow::Vortex::EncodingRegistry.new
      z_bufs = [] of Arrow::Vortex::BufferEntry
      z_str_col = Arrow::Utf8ViewArray.from_nullable(url_vals.first(200), pool: pool)
      z_prim_col = Arrow::Int64Array.from_nullable([1_i64, nil, 3_i64, 4_i64, nil, 6_i64], pool: pool)
      begin
        z_str_node = Arrow::Vortex::Codec.encode_zstd(z_str_col, Arrow::Vortex::DType.utf8(true), z_reg, z_bufs)
        z_str_seg = Arrow::Vortex::ArraySegmentCodec.pack(z_str_node, z_bufs)
        z_str_dec = Arrow::Vortex::Codec.decode_segment(z_str_seg, Arrow::Vortex::DType.utf8(true), 200, z_reg, pool).as(Arrow::Utf8ViewArray)
        begin
          z_str_dec.to_a.should eq(url_vals.first(200))
        ensure
          z_str_dec.release
        end

        z_bufs2 = [] of Arrow::Vortex::BufferEntry
        z_prim_node = Arrow::Vortex::Codec.encode_zstd(z_prim_col, Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, true), z_reg, z_bufs2)
        z_prim_seg = Arrow::Vortex::ArraySegmentCodec.pack(z_prim_node, z_bufs2)
        z_prim_dec = Arrow::Vortex::Codec.decode_segment(z_prim_seg, Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, true), 6, z_reg, pool).as(Arrow::Int64Array)
        begin
          z_prim_dec.to_a.should eq([1_i64, nil, 3_i64, 4_i64, nil, 6_i64])
        ensure
          z_prim_dec.release
        end
      ensure
        z_str_col.release
        z_prim_col.release
      end
    end
  end

  it "enforces official FSST symbol length ordering, 3-child fastlanes.rle validity on indices, and nullable fastlanes.delta preservation" do
    with_checked_pool do |pool|
      strs = Array(String?).new(128) { |i| i % 17 == 0 ? nil : "https://api.example.dev/v2/clusters/prod/shard-#{i}" }
      str_col = Arrow::Utf8ViewArray.from_nullable(strs, pool: pool)
      begin
        _syms, sym_lens, _comp, _ul, _co = Arrow::Vortex::Fsst.train_and_compress(str_col)
        expected_min = 2_u8
        sym_lens.each do |l|
          l.should be >= 1_u8
          l.should be <= 8_u8
          if expected_min == 1_u8
            l.should eq(1_u8)
          else
            if l == 1_u8
              expected_min = 1_u8
            else
              l.should be >= expected_min
              expected_min = l
            end
          end
        end
      ensure
        str_col.release
      end

      rle_vals = Array(Int64?).new(1024) { |i| i % 37 == 0 ? nil : ((i // 128) * 500 + 100).to_i64 }
      rle_col = Arrow::Int64Array.from_nullable(rle_vals, pool: pool)
      begin
        reg = Arrow::Vortex::EncodingRegistry.new
        bufs = [] of Arrow::Vortex::BufferEntry
        node = Arrow::Vortex::Codec.encode_fl_rle(rle_col, Int64, Arrow::Vortex::PType::I64, Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, true), reg, bufs, pool: pool)
        node.children.size.should eq(3)
        seg = Arrow::Vortex::ArraySegmentCodec.pack(node, bufs)
        dec = Arrow::Vortex::Codec.decode_segment(seg, Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, true), 1024, reg, pool).as(Arrow::Int64Array)
        begin
          dec.to_a.should eq(rle_vals)
        ensure
          dec.release
        end
      ensure
        rle_col.release
      end

      delta_vals = Array(Int64?).new(1024) do |i|
        if i % 19 == 0
          nil
        elsif i == 1
          Int64::MIN
        elsif i == 2
          Int64::MAX
        else
          1_000_000_000_i64 + i.to_i64 * 17_i64
        end
      end
      delta_col = Arrow::Int64Array.from_nullable(delta_vals, pool: pool)
      begin
        reg = Arrow::Vortex::EncodingRegistry.new
        bufs = [] of Arrow::Vortex::BufferEntry
        node = Arrow::Vortex::Codec.encode_fl_delta(delta_col, Int64, UInt64, Arrow::Vortex::PType::I64, Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, true), reg, bufs, pool: pool)
        seg = Arrow::Vortex::ArraySegmentCodec.pack(node, bufs)
        dec = Arrow::Vortex::Codec.decode_segment(seg, Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, true), 1024, reg, pool).as(Arrow::Int64Array)
        begin
          dec.to_a.should eq(delta_vals)
        ensure
          dec.release
        end
      ensure
        delta_col.release
      end
    end
  end

  it "supports fused FSST equality/substring evaluation, DecodeTableCache LRU, and parallel multi-chunk writes" do
    with_checked_pool do |pool|
      lru = Arrow::Vortex::Fsst::DecodeTableCache.new(max_entries: 2)
      t_a = Arrow::Vortex::Fsst.train_table(["alpha-service-endpoint-001".to_slice, "alpha-service-endpoint-002".to_slice])
      t_b = Arrow::Vortex::Fsst.train_table(["bravo-worker-cluster-001".to_slice, "bravo-worker-cluster-002".to_slice])
      t_c = Arrow::Vortex::Fsst.train_table(["charlie-gateway-node-001".to_slice, "charlie-gateway-node-002".to_slice])

      d_a1 = lru.get_or_prepare(t_a.symbols, t_a.symbol_lengths)
      d_b1 = lru.get_or_prepare(t_b.symbols, t_b.symbol_lengths)
      lru.size.should eq(2)
      lru.misses.should eq(2_i64)
      lru.hits.should eq(0_i64)

      d_a2 = lru.get_or_prepare(t_a.symbols, t_a.symbol_lengths)
      d_a2.should be(d_a1)
      lru.hits.should eq(1_i64)

      lru.get_or_prepare(t_c.symbols, t_c.symbol_lengths)
      lru.size.should eq(2)
      lru.evictions.should eq(1_i64)

      lru.get_or_prepare(t_a.symbols, t_a.symbol_lengths).should be(d_a1)
      lru.hits.should eq(2_i64)
      d_b2 = lru.get_or_prepare(t_b.symbols, t_b.symbol_lengths)
      d_b2.should_not be(d_b1)
      lru.evictions.should eq(2_i64)

      n = 1_200
      schema = Arrow::Schema.new([
        Arrow::Field.new("trace_id", Arrow::DataType.utf8_view, nullable: false),
        Arrow::Field.new("payload", Arrow::DataType.utf8_view, nullable: false),
      ])
      target_str = sprintf("trace-%024x", 150)
      tids = Array(String).new(n) { |i| (600...604).includes?(i) ? target_str : sprintf("trace-%024x", i + 10_000) }
      pays = Array(String).new(n) { |i| "request-path=/api/v1/orders/#{i}/status=ok-node-#{i % 17}" }

      batch = Arrow::RecordBatch.new(schema, [
        Arrow::Utf8ViewArray.from_values(tids, pool: pool),
        Arrow::Utf8ViewArray.from_values(pays, pool: pool),
      ] of Arrow::ColumnArray)

      io = IO::Memory.new
      begin
        Arrow::Vortex::Writer.write_batches(schema, [batch], io, Arrow::Vortex::WriterOptions.new(chunk_rows: 400), pool: pool)
      ensure
        batch.release
      end

      store = ObjectStore::MemoryObjectStore.new
      store.put("fsst_cache.vortex", io.to_slice)
      meta = Arrow::Vortex::Reader.read_metadata(store, "fsst_cache.vortex")
      meta.num_chunks.should eq(3)

      cache = Arrow::Vortex::Fsst.decode_table_cache
      cache.clear

      target = sprintf("trace-%024x", 150).to_slice
      2.times do |iter|
        hits_before = cache.hits
        misses_before = cache.misses
        matched_rows = Arrow::Vortex::Reader.with_store_io(store, "fsst_cache.vortex") do |rio|
          Arrow::Vortex::Reader.eval_range_eq_utf8_rows(rio, meta, 400_i64, 800_i64, 0, target, pool)
        end
        matched_rows.should eq([200_u32, 201_u32, 202_u32, 203_u32])
        if iter == 0
          (cache.misses - misses_before).should be > 0_i64
        else
          (cache.misses - misses_before).should eq(0_i64)
          (cache.hits - hits_before).should be > 0_i64
        end
      end

      res = Arrow::Vortex::Reader.with_store_io(store, "fsst_cache.vortex") do |rio|
        Arrow::Vortex::Reader.eval_range_contains_utf8_rows(rio, meta, 400_i64, 800_i64, 1, "/orders/500/".to_slice, 0, 10, pool)
      end
      res.should_not be_nil
      m_rows, m_col, _next_local = res.not_nil!
      begin
        m_rows.should eq([100_u32])
        m_col.to_a.should eq([pays[500]])
      ensure
        m_col.release
      end
    end
  end

  it "decodes ENC_DICT UTF-8 columns directly into DictionaryArray with full parity for nulls, slicing, and take_rows" do
    with_checked_pool do |pool|
      n = 1500
      services = ["checkout-service-prod-us-east-1", "payments-api-prod-eu-west-1", "auth-gateway-edge-ap-south-1", "short"]
      raw_services = Array(String?).new(n) { |i| i % 11 == 0 ? nil : services[i % services.size] }
      raw_nonnull = Array(String).new(n) { |i| services[i % services.size] }
      raw_ids = Array(Int64).new(n) { |i| i.to_i64 }

      col_nullable = Arrow::Utf8ViewArray.from_nullable(raw_services, pool: pool)
      reg = Arrow::Vortex::EncodingRegistry.new
      dtype = Arrow::Vortex::DType.utf8(nullable: true)
      seg = begin
        Arrow::Vortex::Codec.encode_segment(col_nullable, dtype, reg, Arrow::Vortex::CompressionStrategy::Auto, pool)
      ensure
        col_nullable.release
      end

      dict_arr = Arrow::Vortex::Codec.decode_segment_dict_preserving(seg, dtype, n, reg, pool)
      plain_arr = Arrow::Vortex::Codec.decode_segment(seg, dtype, n, reg, pool)
      begin
        dict_arr.should be_a(Arrow::DictionaryArray)
        da = dict_arr.as(Arrow::DictionaryArray)
        da.length.should eq(n)
        da.dictionary_size.should eq(services.size)
        da.values.should be_a(Arrow::Utf8ViewArray)

        pa = plain_arr.as(Arrow::Utf8ViewArray)
        n.times do |i|
          da.null?(i).should eq(pa.null?(i))
          da.value_string_at?(i).should eq(raw_services[i])
        end

        decoded = da.decode_utf8(pool)
        begin
          decoded.to_a.should eq(raw_services)
        ensure
          decoded.release
        end

        sliced = da.slice(17, 120)
        begin
          sliced.should be_a(Arrow::DictionaryArray)
          sliced.length.should eq(120)
          120.times { |i| sliced.value_string_at?(i).should eq(raw_services[17 + i]) }
        ensure
          sliced.release
        end
      ensure
        dict_arr.release
        plain_arr.release
      end

      prefix_arr = Arrow::Vortex::Codec.decode_segment_dict_preserving(seg, dtype, n, reg, pool, max_rows: 75)
      begin
        prefix_arr.should be_a(Arrow::DictionaryArray)
        pda = prefix_arr.as(Arrow::DictionaryArray)
        pda.length.should eq(75)
        75.times { |i| pda.value_string_at?(i).should eq(raw_services[i]) }
      ensure
        prefix_arr.release
      end

      schema = Arrow::Schema.new([
        Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("service", Arrow::DataType.utf8_view, nullable: true),
        Arrow::Field.new("env_service", Arrow::DataType.utf8_view, nullable: false),
      ])
      batch = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values(raw_ids, pool: pool),
        Arrow::Utf8ViewArray.from_nullable(raw_services, pool: pool),
        Arrow::Utf8ViewArray.from_values(raw_nonnull, pool: pool),
      ] of Arrow::ColumnArray)

      io = IO::Memory.new
      writer = Arrow::Vortex::Writer.new(io, schema, Arrow::Vortex::WriterOptions.new(chunk_rows: 500))
      begin
        writer.write_batch(batch, pool)
        writer.finish(pool)
      ensure
        batch.release
      end
      store = ObjectStore::MemoryObjectStore.new
      store.put("dict_out.vortex", io.to_slice)
      meta = Arrow::Vortex::Reader.read_metadata(store, "dict_out.vortex")

      sl_dict = Arrow::Vortex::Reader.with_store_io(store, "dict_out.vortex") do |rio|
        Arrow::Vortex::Reader.read_slice(rio, meta, 450_i64, 150_i64, pool, preserve_dictionary: true)
      end
      begin
        sl_dict["service"].should be_a(Arrow::DictionaryArray)
        sl_dict["env_service"].should be_a(Arrow::DictionaryArray)
        sl_dict.schema[1].data_type.dictionary?.should be_true
        svc = sl_dict["service"].as(Arrow::DictionaryArray)
        env_svc = sl_dict["env_service"].as(Arrow::DictionaryArray)
        150.times do |i|
          svc.value_string_at?(i).should eq(raw_services[450 + i])
          env_svc.value_string_at(i).should eq(raw_nonnull[450 + i])
        end
      ensure
        sl_dict.release
      end

      pick = [0_i64, 11_i64, 499_i64, 500_i64, 1001_i64, 1499_i64]
      taken = Arrow::Vortex::Reader.with_store_io(store, "dict_out.vortex") do |rio|
        Arrow::Vortex::Reader.take_rows(rio, meta, pick, pool, preserve_dictionary: true)
      end
      begin
        taken["service"].should be_a(Arrow::DictionaryArray)
        svc = taken["service"].as(Arrow::DictionaryArray)
        pick.each_with_index do |r, i|
          svc.value_string_at?(i).should eq(raw_services[r.to_i32])
        end
      ensure
        taken.release
      end
    end
  end

  it "reads Vortex files zero-copy through LocalObjectStore(use_mmap: true) with zero MemoryPool leaks" do
    tmp_dir = File.tempname("arrow_vortex_mmap")
    Dir.mkdir_p(tmp_dir)
    local = ObjectStore::LocalObjectStore.new(
      tmp_dir,
      durable: false,
      use_mmap: true,
      max_mmap_entries: 16,
      min_mmap_size: 4096_i64,
    )
    begin
      with_checked_pool do |pool|
        n = 2000
        schema = Arrow::Schema.new([
          Arrow::Field.new("trace_id", Arrow::DataType.utf8_view, nullable: false),
          Arrow::Field.new("service", Arrow::DataType.utf8_view, nullable: false),
          Arrow::Field.new("duration_ns", Arrow::DataType.int64, nullable: false),
        ])
        svcs = ["api-gateway", "billing-worker", "search-indexer", "auth-service"]
        tids = Array(String).new(n) { |i| sprintf("%032x", i // 4) }
        services = Array(String).new(n) { |i| svcs[i % svcs.size] }
        durs = Array(Int64).new(n) { |i| 500_i64 + i.to_i64 * 11_i64 }

        batch = Arrow::RecordBatch.new(schema, [
          Arrow::Utf8ViewArray.from_values(tids, pool: pool),
          Arrow::Utf8ViewArray.from_values(services, pool: pool),
          Arrow::Int64Array.from_values(durs, pool: pool),
        ] of Arrow::ColumnArray)

        local.open_write("traces/spans.vortex") do |io|
          writer = Arrow::Vortex::Writer.new(io, schema, Arrow::Vortex::WriterOptions.new(chunk_rows: 500))
          begin
            writer.write_batch(batch, pool)
            writer.finish(pool)
          ensure
            batch.release
          end
        end

        local.head_size("traces/spans.vortex").should be >= 4096_i64

        meta = Arrow::Vortex::Reader.read_metadata(local, "traces/spans.vortex")
        {% if flag?(:unix) %}
          local.mmap_cache_size.should eq(1)
        {% end %}

        sl = Arrow::Vortex::Reader.with_store_io(local, "traces/spans.vortex") do |io|
          Arrow::Vortex::Reader.read_slice(io, meta, 995_i64, 10_i64, pool, preserve_dictionary: true)
        end
        begin
          sl["service"].should be_a(Arrow::DictionaryArray)
          sl["duration_ns"].as(Arrow::Int64Array).to_a.should eq(
            (995...1005).map { |i| 500_i64 + i.to_i64 * 11_i64 }
          )
        ensure
          sl.release
        end

        tk = Arrow::Vortex::Reader.with_store_io(local, "traces/spans.vortex") do |io|
          Arrow::Vortex::Reader.take_rows(io, meta, [0_i64, 500_i64, 1999_i64], pool)
        end
        begin
          tk["duration_ns"].as(Arrow::Int64Array).to_a.should eq(
            [500_i64, 500_i64 + 500_i64 * 11_i64, 500_i64 + 1999_i64 * 11_i64]
          )
        ensure
          tk.release
        end

        {% if flag?(:unix) %}
          local.mmap_hit_count.should be >= 2_i64
        {% end %}

        # Overwriting the Vortex file invalidates stale mmap and serves updated data
        new_durs = Array(Int64).new(n) { |i| 9_000_000_i64 + i.to_i64 }
        batch2 = Arrow::RecordBatch.new(schema, [
          Arrow::Utf8ViewArray.from_values(tids, pool: pool),
          Arrow::Utf8ViewArray.from_values(services, pool: pool),
          Arrow::Int64Array.from_values(new_durs, pool: pool),
        ] of Arrow::ColumnArray)
        local.open_write("traces/spans.vortex") do |io|
          writer = Arrow::Vortex::Writer.new(io, schema, Arrow::Vortex::WriterOptions.new(chunk_rows: 500))
          begin
            writer.write_batch(batch2, pool)
            writer.finish(pool)
          ensure
            batch2.release
          end
        end

        meta2 = Arrow::Vortex::Reader.read_metadata(local, "traces/spans.vortex")
        tk2 = Arrow::Vortex::Reader.with_store_io(local, "traces/spans.vortex") do |io|
          Arrow::Vortex::Reader.take_rows(io, meta2, [0_i64, 1999_i64], pool)
        end
        begin
          tk2["duration_ns"].as(Arrow::Int64Array).to_a.should eq([9_000_000_i64, 9_001_999_i64])
        ensure
          tk2.release
        end
      end
    ensure
      local.close
      local.mmap_cache_size.should eq(0)
      FileUtils.rm_rf(tmp_dir)
    end
  end

  it "encodes UTF-8 and primitive dictionaries with off-GC flat hash tables (edge cases, resizes, early aborts, zero leaks)" do
    with_checked_pool do |pool|
      vocab = Array(String).new(300) do |i|
        case i
        when 0 then ""
        when 1 then "a"
        when 2 then "ab"
        when 3 then "xyz"
        when 4 then "abcd"
        when 5 then "12345678"
        when 6 then "123456789012"
        when 7 then "1234567890123"
        else
          i.even? ? "svc-#{i}" : "production-service-cluster-us-east-1-node-#{i}"
        end
      end
      n_utf8 = 2400
      expected_utf8 = Array(String?).new(n_utf8) do |i|
        if i % 17 == 0
          nil
        else
          idx = i < 300 ? i : (i % 5 == 0 ? (i * 13) % 300 : i % 16)
          vocab[idx]
        end
      end
      utf8_col = Arrow::Utf8ViewArray.from_nullable(expected_utf8, pool: pool)
      begin
        reg = Arrow::Vortex::EncodingRegistry.new
        bufs = [] of Arrow::Vortex::BufferEntry
        dt = Arrow::Vortex::DType.utf8(nullable: true)
        node = Arrow::Vortex::Codec.encode_node(utf8_col, dt, reg, bufs, Arrow::Vortex::CompressionStrategy::Auto, 0, pool)
        reg.resolve(node.encoding_idx).should eq(Arrow::Vortex::ENC_DICT)

        raw_bufs = bufs.map(&.data)
        dec = Arrow::Vortex::Codec.decode_node(node, dt, n_utf8, reg, raw_bufs, pool).as(Arrow::Utf8ViewArray)
        begin
          dec.length.should eq(n_utf8)
          dec.null_count.should eq(utf8_col.null_count)
          n_utf8.times { |i| dec[i].should eq(expected_utf8[i]) }
        ensure
          dec.release
        end
      ensure
        utf8_col.release
      end

      hc_sample = Arrow::Utf8ViewArray.from_values(Array(String).new(512) { |i| "unique-trace-id-#{i}-abcdef" }, pool: pool)
      begin
        reg = Arrow::Vortex::EncodingRegistry.new
        bufs = [] of Arrow::Vortex::BufferEntry
        dt = Arrow::Vortex::DType.utf8(nullable: false)
        node = Arrow::Vortex::Codec.encode_node(hc_sample, dt, reg, bufs, Arrow::Vortex::CompressionStrategy::Auto, 0, pool)
        reg.resolve(node.encoding_idx).should_not eq(Arrow::Vortex::ENC_DICT)
      ensure
        hc_sample.release
      end

      hc_main_vals = Array(String).new(100) { |i| i < 65 ? "distinct-val-#{i}-long-suffix" : "dup-#{i % 3}" }
      hc_main = Arrow::Utf8ViewArray.from_values(hc_main_vals, pool: pool)
      begin
        reg = Arrow::Vortex::EncodingRegistry.new
        bufs = [] of Arrow::Vortex::BufferEntry
        dt = Arrow::Vortex::DType.utf8(nullable: false)
        node = Arrow::Vortex::Codec.encode_node(hc_main, dt, reg, bufs, Arrow::Vortex::CompressionStrategy::Auto, 0, pool)
        reg.resolve(node.encoding_idx).should_not eq(Arrow::Vortex::ENC_DICT)
        dec = Arrow::Vortex::Codec.decode_node(node, dt, 100, reg, bufs.map(&.data), pool).as(Arrow::Utf8ViewArray)
        begin
          100.times { |i| dec[i].should eq(hc_main_vals[i]) }
        ensure
          dec.release
        end
      ensure
        hc_main.release
      end

      n_prim = 3200
      i32_vocab = Array(Int32).new(300) { |i| i == 0 ? 0 : (i == 1 ? Int32::MIN : (i == 2 ? Int32::MAX : (i - 150) * 997)) }
      i32_expected = Array(Int32).new(n_prim) { |i| i < 300 ? i32_vocab[i] : i32_vocab[i % 8 == 0 ? (i * 7) % 300 : i % 12] }
      i32_col = Arrow::Int32Array.from_values(i32_expected, pool: pool)
      begin
        reg = Arrow::Vortex::EncodingRegistry.new
        bufs = [] of Arrow::Vortex::BufferEntry
        dt = Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I32, nullable: false)
        node = Arrow::Vortex::Codec.encode_node(i32_col, dt, reg, bufs, Arrow::Vortex::CompressionStrategy::Auto, 0, pool)
        reg.resolve(node.encoding_idx).should eq(Arrow::Vortex::ENC_DICT)
        dec = Arrow::Vortex::Codec.decode_node(node, dt, n_prim, reg, bufs.map(&.data), pool).as(Arrow::Int32Array)
        begin
          dec.to_a.should eq(i32_expected)
        ensure
          dec.release
        end
      ensure
        i32_col.release
      end

      i64_vocab = Array(Int64).new(300) { |i| i == 0 ? 0_i64 : (i == 1 ? Int64::MIN : (i == 2 ? Int64::MAX : (i.to_i64 - 150_i64) * 1_000_000_007_i64)) }
      i64_expected = Array(Int64).new(n_prim) { |i| i < 300 ? i64_vocab[i] : i64_vocab[i % 8 == 0 ? (i * 11) % 300 : i % 12] }
      i64_col = Arrow::Int64Array.from_values(i64_expected, pool: pool)
      begin
        reg = Arrow::Vortex::EncodingRegistry.new
        bufs = [] of Arrow::Vortex::BufferEntry
        dt = Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, nullable: false)
        node = Arrow::Vortex::Codec.encode_node(i64_col, dt, reg, bufs, Arrow::Vortex::CompressionStrategy::Auto, 0, pool)
        reg.resolve(node.encoding_idx).should eq(Arrow::Vortex::ENC_DICT)
        dec = Arrow::Vortex::Codec.decode_node(node, dt, n_prim, reg, bufs.map(&.data), pool).as(Arrow::Int64Array)
        begin
          dec.to_a.should eq(i64_expected)
        ensure
          dec.release
        end
      ensure
        i64_col.release
      end

      u32_vocab = Array(UInt32).new(300) { |i| i == 0 ? 0_u32 : (i == 1 ? UInt32::MAX : i.to_u32 * 65537_u32) }
      u32_expected = Array(UInt32).new(n_prim) { |i| i < 300 ? u32_vocab[i] : u32_vocab[i % 8 == 0 ? (i * 13) % 300 : i % 12] }
      u32_col = Arrow::UInt32Array.from_values(u32_expected, pool: pool)
      begin
        reg = Arrow::Vortex::EncodingRegistry.new
        bufs = [] of Arrow::Vortex::BufferEntry
        dt = Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::U32, nullable: false)
        node = Arrow::Vortex::Codec.encode_node(u32_col, dt, reg, bufs, Arrow::Vortex::CompressionStrategy::Auto, 0, pool)
        reg.resolve(node.encoding_idx).should eq(Arrow::Vortex::ENC_DICT)
        dec = Arrow::Vortex::Codec.decode_node(node, dt, n_prim, reg, bufs.map(&.data), pool).as(Arrow::UInt32Array)
        begin
          dec.to_a.should eq(u32_expected)
        ensure
          dec.release
        end
      ensure
        u32_col.release
      end

      f64_vocab = [0.0, -0.0, 1.5, -2.75, Float64::INFINITY, -Float64::INFINITY, 1.0e-300, 1.0e300]
      f64_expected = Array(Float64).new(1000) { |i| f64_vocab[i % f64_vocab.size] }
      f64_col = Arrow::Float64Array.from_values(f64_expected, pool: pool)
      begin
        reg = Arrow::Vortex::EncodingRegistry.new
        bufs = [] of Arrow::Vortex::BufferEntry
        dt = Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::F64, nullable: false)
        node = Arrow::Vortex::Codec.encode_node(f64_col, dt, reg, bufs, Arrow::Vortex::CompressionStrategy::Auto, 0, pool)
        reg.resolve(node.encoding_idx).should eq(Arrow::Vortex::ENC_DICT)
        dec = Arrow::Vortex::Codec.decode_node(node, dt, 1000, reg, bufs.map(&.data), pool).as(Arrow::Float64Array)
        begin
          1000.times do |i|
            dec.raw_value(i).unsafe_as(UInt64).should eq(f64_expected[i].unsafe_as(UInt64))
          end
        ensure
          dec.release
        end
      ensure
        f64_col.release
      end

      [100, 256].each do |sz|
        nan_vals = Array(Float64).new(sz) { |i| (i == 0 && sz == 256) || (i == sz - 1 && sz == 100) ? Float64::NAN : (i % 4).to_f64 }
        nan_col = Arrow::Float64Array.from_values(nan_vals, pool: pool)
        begin
          reg = Arrow::Vortex::EncodingRegistry.new
          bufs = [] of Arrow::Vortex::BufferEntry
          dt = Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::F64, nullable: false)
          node = Arrow::Vortex::Codec.encode_node(nan_col, dt, reg, bufs, Arrow::Vortex::CompressionStrategy::Auto, 0, pool)
          reg.resolve(node.encoding_idx).should_not eq(Arrow::Vortex::ENC_DICT)
          dec = Arrow::Vortex::Codec.decode_node(node, dt, sz, reg, bufs.map(&.data), pool).as(Arrow::Float64Array)
          begin
            sz.times do |i|
              if nan_vals[i].nan?
                dec.raw_value(i).nan?.should be_true
              else
                dec.raw_value(i).should eq(nan_vals[i])
              end
            end
          ensure
            dec.release
          end
        ensure
          nan_col.release
        end
      end

      hc_prim_vals = Array(Int64).new(100) { |i| i < 40 ? i.to_i64 * 1000_i64 : (i % 3).to_i64 }
      hc_prim = Arrow::Int64Array.from_values(hc_prim_vals, pool: pool)
      begin
        reg = Arrow::Vortex::EncodingRegistry.new
        bufs = [] of Arrow::Vortex::BufferEntry
        dt = Arrow::Vortex::DType.primitive(Arrow::Vortex::PType::I64, nullable: false)
        node = Arrow::Vortex::Codec.encode_node(hc_prim, dt, reg, bufs, Arrow::Vortex::CompressionStrategy::Auto, 0, pool)
        reg.resolve(node.encoding_idx).should_not eq(Arrow::Vortex::ENC_DICT)
        dec = Arrow::Vortex::Codec.decode_node(node, dt, 100, reg, bufs.map(&.data), pool).as(Arrow::Int64Array)
        begin
          dec.to_a.should eq(hc_prim_vals)
        ensure
          dec.release
        end
      ensure
        hc_prim.release
      end

      pool.used_bytes.should eq(0_i64)
    end
  end

  it "implements Arrow::File::Format & Arrow::File::Metadata via Arrow::File::Registry with projection, Arrow::Predicate pushdown, limits, metrics, and zero pool leaks" do
    with_checked_pool do |pool|
      vortex_fmt = Arrow::Vortex::Format.new(
        Arrow::Vortex::WriterOptions.new(chunk_rows: 3, strategy: Arrow::Vortex::CompressionStrategy::Auto)
      )
      reg = Arrow::File::Registry.new
      reg.register(vortex_fmt)

      reg.names.should eq(["vortex"])
      reg.for_name?("vortex").should eq(vortex_fmt)
      reg.for_name?("VORTEX").should eq(vortex_fmt)
      reg.for_path?("/data/events.vortex").should eq(vortex_fmt)
      reg.for_path?("s3://bucket/part-0.vtx?versionId=1").should eq(vortex_fmt)

      fmt : Arrow::File::Format = reg.for_path?("table/part-0.vortex").not_nil!

      schema = Arrow::Schema.new([
        Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("score", Arrow::DataType.float64, nullable: true),
        Arrow::Field.new("tag", Arrow::DataType.utf8_view, nullable: true),
      ])

      # 3 chunks of 3 rows each:
      # chunk 0: id=[1,2,3],   score=[10.0, 20.0, 30.0],   tag=[nil, nil, nil]
      # chunk 1: id=[4,5,6],   score=[100.0, 150.0, 200.0], tag=["a", nil, "b"]
      # chunk 2: id=[7,8,9],   score=[500.0, 600.0, 700.0], tag=["x", "y", "z"]
      b0 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([1_i64, 2_i64, 3_i64], pool: pool),
        Arrow::Float64Array.from_nullable([10.0, 20.0, 30.0], pool: pool),
        Arrow::Utf8ViewArray.from_nullable([nil, nil, nil], pool: pool),
      ] of Arrow::ColumnArray)
      b1 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([4_i64, 5_i64, 6_i64], pool: pool),
        Arrow::Float64Array.from_nullable([100.0, 150.0, 200.0], pool: pool),
        Arrow::Utf8ViewArray.from_nullable(["a", nil, "b"], pool: pool),
      ] of Arrow::ColumnArray)
      b2 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([7_i64, 8_i64, 9_i64], pool: pool),
        Arrow::Float64Array.from_nullable([500.0, 600.0, 700.0], pool: pool),
        Arrow::Utf8ViewArray.from_nullable(["x", "y", "z"], pool: pool),
      ] of Arrow::ColumnArray)

      io = IO::Memory.new
      written = fmt.write_stream(io, Arrow::ArrayBatchStream.new(schema, [b0, b1, b2]))
      written.should eq(9_i64)
      pool.used_bytes.should eq(0_i64)

      meta : Arrow::File::Metadata = fmt.read_metadata(io)
      meta.schema.column_names.should eq(["id", "score", "tag"])
      meta.row_count.should eq(9_i64)
      meta.row_group_count.should eq(3)

      # 1. Projection + Arrow::Predicate range pushdown + ReadMetrics
      metrics = Arrow::Stats::ReadMetrics.new
      opts = Arrow::File::ReadOptions.new(
        projection: [0, 2],
        predicates: [Arrow::Predicate.gt("score", 250.0)],
        pool: pool,
        metrics: metrics,
      )
      batches = fmt.read_all(io, opts)
      begin
        batches.size.should eq(1)
        batches[0].schema.column_names.should eq(["id", "tag"])
        batches[0]["id"].as(Arrow::Int64Array).to_a.should eq([7_i64, 8_i64, 9_i64])
        batches[0]["tag"].as(Arrow::Utf8ViewArray).to_a.should eq(["x", "y", "z"])
        metrics.files_read.should eq(1_i64)
        metrics.row_groups_pruned.should eq(2_i64)
        metrics.row_groups_read.should eq(1_i64)
        metrics.rows_read.should eq(3_i64)
      ensure
        batches.each(&.release)
      end

      # 2. Arrow::Predicate::Kind::IsNotNull and NOT(IsNotNull) pushdown
      nn_metrics = Arrow::Stats::ReadMetrics.new
      nn_batches = fmt.read_all(io, Arrow::File::ReadOptions.new(
        projection: [0],
        predicates: [Arrow::Predicate.is_not_null("tag")],
        pool: pool,
        metrics: nn_metrics,
      ))
      begin
        nn_metrics.row_groups_pruned.should eq(1_i64)
        nn_batches.size.should eq(2)
        nn_batches[0]["id"].as(Arrow::Int64Array).to_a.should eq([4_i64, 5_i64, 6_i64])
        nn_batches[1]["id"].as(Arrow::Int64Array).to_a.should eq([7_i64, 8_i64, 9_i64])
      ensure
        nn_batches.each(&.release)
      end

      not_nn_metrics = Arrow::Stats::ReadMetrics.new
      not_nn_batches = fmt.read_all(io, Arrow::File::ReadOptions.new(
        projection: [0],
        predicates: [Arrow::Predicate.not(Arrow::Predicate.is_not_null("tag"))],
        pool: pool,
        metrics: not_nn_metrics,
      ))
      begin
        not_nn_metrics.row_groups_pruned.should eq(1_i64)
        not_nn_batches.size.should eq(2)
        not_nn_batches[0]["id"].as(Arrow::Int64Array).to_a.should eq([1_i64, 2_i64, 3_i64])
        not_nn_batches[1]["id"].as(Arrow::Int64Array).to_a.should eq([4_i64, 5_i64, 6_i64])
      ensure
        not_nn_batches.each(&.release)
      end

      # 3. Limit + streaming via open_stream
      lim_batches = fmt.read_all(io, Arrow::File::ReadOptions.new(
        projection: [0],
        limit: 4_i64,
        pool: pool,
      ))
      begin
        ids = [] of Int64?
        lim_batches.each { |b| ids.concat(b["id"].as(Arrow::Int64Array).to_a) }
        ids.should eq([1_i64, 2_i64, 3_i64, 4_i64])
      ensure
        lim_batches.each(&.release)
      end

      # 4. AlwaysFalse predicate returns EmptyBatchStream
      af_stream = fmt.open_stream(io, Arrow::File::ReadOptions.new(
        projection: [1],
        predicates: [Arrow::Predicate.always_false],
        pool: pool,
      ))
      af_stream.schema.column_names.should eq(["score"])
      af_stream.collect_batches.should be_empty

      # 5. CancellationToken
      token = Arrow::CancellationToken.new
      token.cancel("aborted")
      expect_raises(Arrow::CancelledError) do
        fmt.open_stream(io, Arrow::File::ReadOptions.new(pool: pool, cancellation: token))
      end

      # 6. write_batches roundtrip & Lz4Codec delegation check
      b_single = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([42_i64], pool: pool),
        Arrow::Float64Array.from_nullable([3.14], pool: pool),
        Arrow::Utf8ViewArray.from_nullable(["ok"], pool: pool),
      ] of Arrow::ColumnArray)
      io2 = IO::Memory.new
      begin
        fmt.write_batches(io2, schema, [b_single])
      ensure
        b_single.release
      end
      round = fmt.read_all(io2, Arrow::File::ReadOptions.new(pool: pool))
      begin
        round.size.should eq(1)
        round[0]["id"].as(Arrow::Int64Array).to_a.should eq([42_i64])
      ensure
        round.each(&.release)
      end

      lz4_sample = ("vortex-lz4-delegation-check-" * 16).to_slice
      lz4_comp = Arrow::Vortex::Lz4Codec.compress_size_prepended(lz4_sample)
      Arrow::Vortex::Lz4Codec.decompress_size_prepended(lz4_comp).should eq(lz4_sample)
    end
  end
end

private class RangeOnlyVortexStore
  include ::ObjectStore

  getter full_get_calls = 0
  getter range_get_calls = 0
  getter range_bytes_read = 0_i64

  def initialize(@inner : ObjectStore::MemoryObjectStore)
  end

  def get(path : String) : Bytes
    @full_get_calls += 1
    raise "RangeOnlyVortexStore#get must NOT be called (use RangeReadIO)"
  end

  def get_range(path : String, offset : Int64, length : Int64) : Bytes
    @range_get_calls += 1
    bytes = @inner.get_range(path, offset, length)
    @range_bytes_read += bytes.size.to_i64
    bytes
  end

  def head_size(path : String) : Int64
    @inner.head_size(path)
  end

  def open_read_io(path : String) : IO
    ObjectStore::RangeReadIO.new(self, path, chunk_size: 4096)
  end

  def put(path : String, data : Bytes) : Nil
    @inner.put(path, data)
  end

  def list(prefix : String = "") : Array(String)
    @inner.list(prefix)
  end

  def exists?(path : String) : Bool
    @inner.exists?(path)
  end

  def delete(path : String) : Nil
    @inner.delete(path)
  end
end

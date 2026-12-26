require "./spec_helper"
require "./support/cells"

private alias V = Arrow::Vortex
private alias T = Arrow::DataType
private alias Z = V::ZonePredicate

# Written by `vortex.io.write` of vortex-data 0.99 with the "preview" edition from pyarrow
# columns. In all of them row `i` is null if `i % 7 == 3`, except for `run_ends`.
private OFFICIAL = "#{__DIR__}/fixtures/types/arrow-0.99.vortex"

private def rows(count : Int32, &)
  Array.new(count) { |i| i % 7 == 3 ? nil : yield i }
end

private def lists(count : Int32, size : Int32, pool : Arrow::MemoryPool) : Arrow::ColumnArray
  values = Arrow::Int32Array.from_nullable(rows(count * size) { |i| i }, pool: pool)
  builder = Arrow::FixedSizeListArrayBuilder.new(size, count, pool: pool)
  count.times { |i| i % 7 == 3 ? builder.append_null : builder.append_list }
  builder.finish(values)
end

# Views that go backwards over the elements and share some of them.
private def views(count : Int32, pool : Arrow::MemoryPool) : Arrow::ColumnArray
  values = Arrow::Utf8ViewArray.from_nullable(rows(count + 5) { |i| "element number #{i}" }, pool: pool)
  builder = Arrow::ListViewArrayBuilder.new(count, pool: pool)
  count.times { |i| i % 7 == 3 ? builder.append_null : builder.append_view(count - i, i % 5) }
  builder.finish(values)
end

private def union(count : Int32, mode : Arrow::UnionMode, pool : Arrow::MemoryPool) : Arrow::ColumnArray
  fields = [Arrow::Field.new("number", T.int64), Arrow::Field.new("text", T.utf8_view)]
  type = T.union(fields, mode, [5_i8, 9_i8])
  builder = Arrow::UnionArrayBuilder.new(type, count, pool: pool)
  count.times { |i| builder.append(i % 3 == 0 ? 9_i8 : 5_i8) }
  numbers, texts = mode.sparse? ? {count, count} : {count - (count + 2) // 3, (count + 2) // 3}
  builder.finish([
    Arrow::Int64Array.from_nullable(rows(numbers, &.to_i64), pool: pool),
    Arrow::Utf8ViewArray.from_nullable(rows(texts) { |i| "text #{i}" }, pool: pool),
  ] of Arrow::ColumnArray)
end

private def runs(count : Int32, type : T, pool : Arrow::MemoryPool) : Arrow::ColumnArray
  builder = Arrow::RunEndEncodedArrayBuilder.new(type, count, pool: pool)
  parts = (count + 8) // 9
  parts.times { |i| builder.append_run(Math.min(9, count - i * 9)) }
  builder.finish(Arrow::Float64Array.from_nullable(rows(parts) { |i| i / 4 }, pool: pool))
end

# Columns of all types that Vortex has no array of the same shape for, or that share the array
# class of a plain number.
private COLUMNS = {
  "decimal256"   => ->(n : Int32, pool : Arrow::MemoryPool) { Arrow::Int256Array.from_nullable(rows(n) { |i| Arrow::Int256.pow10(60) * Arrow::Int256.new(i - 150) }, pool: pool, data_type: T.decimal256(76, 4)).as(Arrow::ColumnArray) },
  "decimal32"    => ->(n : Int32, pool : Arrow::MemoryPool) { Arrow::Int32Array.from_nullable(rows(n) { |i| i * 1000 - 7 }, pool: pool, data_type: T.decimal32(9, 2)).as(Arrow::ColumnArray) },
  "decimal64"    => ->(n : Int32, pool : Arrow::MemoryPool) { Arrow::Int64Array.from_nullable(rows(n) { |i| i.to_i64 * 1_000_000_000 - 7 }, pool: pool, data_type: T.decimal64(18, -3)).as(Arrow::ColumnArray) },
  "time32"       => ->(n : Int32, pool : Arrow::MemoryPool) { Arrow::Int32Array.from_nullable(rows(n) { |i| i * 60 }, pool: pool, data_type: T.time32(Arrow::TimeUnit::Second)).as(Arrow::ColumnArray) },
  "time64"       => ->(n : Int32, pool : Arrow::MemoryPool) { Arrow::Int64Array.from_nullable(rows(n) { |i| i.to_i64 * 60_000_000 }, pool: pool, data_type: T.time64(Arrow::TimeUnit::Microsecond)).as(Arrow::ColumnArray) },
  "date64"       => ->(n : Int32, pool : Arrow::MemoryPool) { Arrow::Int64Array.from_nullable(rows(n) { |i| (i - 100).to_i64 * 86_400_000 }, pool: pool, data_type: T.date64).as(Arrow::ColumnArray) },
  "float16"      => ->(n : Int32, pool : Arrow::MemoryPool) { Arrow::Float16Array.from_nullable(rows(n) { |i| Arrow::Float16.new((i - 100) / 4) }, pool: pool).as(Arrow::ColumnArray) },
  "fixed_list"   => ->(n : Int32, pool : Arrow::MemoryPool) { lists(n, 3, pool) },
  "fixed_binary" => ->(n : Int32, pool : Arrow::MemoryPool) { Arrow::FixedSizeBinaryArray.from_nullable(rows(n) { |i| Bytes.new(16) { |k| (i >> (k // 8 * 8)).to_u8! } }, 16, pool: pool).as(Arrow::ColumnArray) },
  "list_view"    => ->(n : Int32, pool : Arrow::MemoryPool) { views(n, pool) },
  "sparse_union" => ->(n : Int32, pool : Arrow::MemoryPool) { union(n, Arrow::UnionMode::Sparse, pool) },
  "dense_union"  => ->(n : Int32, pool : Arrow::MemoryPool) { union(n, Arrow::UnionMode::Dense, pool) },
  "run_ends16"   => ->(n : Int32, pool : Arrow::MemoryPool) { runs(n, T.int16, pool) },
  "run_ends64"   => ->(n : Int32, pool : Arrow::MemoryPool) { runs(n, T.int64, pool) },
}

# The type that a column of a type comes back with, where that is another one.
private def type_read(type : T) : T
  case type.kind
  when .decimal32?, .decimal64? then T.decimal128(type.decimal_precision, type.decimal_scale)
  when .list_view?              then T.list(type.child_fields.not_nil![0])
  when .run_end_encoded?        then type.child_types.not_nil![1]
  when .union?                  then T.union(type.child_fields.not_nil!, Arrow::UnionMode::Sparse, type.union_type_ids.not_nil!)
  else                               type
  end
end

private def write(column : Arrow::ColumnArray, pool : Arrow::MemoryPool, options = V::WriterOptions.new, field = Arrow::Field.new("c", column.data_type)) : IO::Memory
  schema = Arrow::Schema.new([field])
  batch = Arrow::RecordBatch.new(schema, [column.retain] of Arrow::ColumnArray)
  io = IO::Memory.new
  begin
    V::Writer.write_batches(schema, [batch], io, options, pool)
  ensure
    batch.release
  end
  io.rewind
end

private def read(io : IO, pool : Arrow::MemoryPool, & : Arrow::ColumnArray ->) : Nil
  meta = V::Reader.read_metadata(io)
  batch = V::Reader.read_slice(io, meta, 0_i64, meta.num_rows, pool)
  begin
    batch[0].validate!(values: true)
    yield batch[0]
  ensure
    batch.release
  end
end

# Like `read` for a column, which is released.
private def round_trip(column : Arrow::ColumnArray, pool : Arrow::MemoryPool, options = V::WriterOptions.new, & : Arrow::ColumnArray ->) : Nil
  io = begin
    write(column, pool, options)
  ensure
    column.release
  end
  read(io, pool) { |back| yield back }
end

private def kept(io : IO, predicate : Z, pool : Arrow::MemoryPool) : Array(Int64)
  meta = V::Reader.read_metadata(io)
  maps = V::Reader.load_zone_maps(io, meta, [0], pool)
  begin
    maps.has_key?(0).should be_true
    cached = maps.transform_values(&.to_cached)
    meta.chunk_ranges.reject { |from, to| V::ZonePruner.can_prune_range?(from, to, cached, meta.schema, [predicate]) }.map(&.first)
  ensure
    maps.each_value(&.release)
  end
end

private ZONES = V::WriterOptions.new(chunk_rows: 100)

describe "Arrow::Vortex columns of all Arrow types" do
  COLUMNS.each do |name, build|
    it "writes and reads #{name}" do
      with_checked_pool do |pool|
        column = build.call(300, pool)
        begin
          expected = Cells.render(column)
          V::CompressionStrategy.values.each do |strategy|
            [65_536, 128].each do |chunk_rows|
              io = write(column, pool, V::WriterOptions.new(chunk_rows: chunk_rows, strategy: strategy))
              read(io, pool) do |back|
                back.data_type.should eq(type_read(column.data_type))
                Cells.render(back).should eq(expected)
              end
              meta = V::Reader.read_metadata(io)
              part = V::Reader.read_slice(io, meta, 120_i64, 60_i64, pool)
              Cells.render(part[0]).should eq(expected[120, 60])
              part.release
              taken = V::Reader.take_rows(io, meta, [299_i64, 0_i64, 129_i64, 0_i64], pool)
              Cells.render(taken[0]).should eq([expected[299], expected[0], expected[129], expected[0]])
              taken.release
            end
          end

          # Only what a slice covers is written.
          part = column.slice(140, 30)
          begin
            read(write(part, pool), pool) { |back| Cells.render(back).should eq(expected[140, 30]) }
          ensure
            part.release
          end
        ensure
          column.release
        end
      end
    end

    it "writes and reads #{name} below lists, structs and dictionaries" do
      next if name.starts_with?("run_ends")
      with_checked_pool do |pool|
        column = build.call(60, pool)
        expected = Cells.render(column)
        list = Arrow::ListArrayBuilder.new(20, pool: pool)
        20.times { list.append_list(3) }
        nested = list.finish(Arrow::StructArray.new(["x"], [column.retain] of Arrow::ColumnArray, 60))
        round_trip(nested, pool) do |back|
          Cells.render(back).should eq(expected.each_slice(3).map { |cells| "[#{cells.join(",")}]" }.to_a)
        end

        if name.includes?("union")
          column.release
        else
          keys = Arrow::Int32Array.from_nullable(rows(200) { |i| i * 7 % 60 }, pool: pool)
          round_trip(Arrow::DictionaryArray.new(keys, column), pool) do |back|
            Cells.render(back).should eq(Array.new(200) { |i| i % 7 == 3 ? "null" : expected[i * 7 % 60] })
          end
        end
      end
    end
  end

  it "reads the types of the official writer" do
    with_checked_pool do |pool|
      File.open(OFFICIAL) do |io|
        meta = V::Reader.read_metadata(io)
        types = {
          "decimal256" => T.decimal256(61, 4), "decimal128" => T.decimal128(38, 4), "decimal64" => T.decimal128(18, 4),
          "decimal32" => T.decimal128(9, 4), "time32_s" => T.time32(Arrow::TimeUnit::Second), "time32_ms" => T.time32(Arrow::TimeUnit::Millisecond),
          "time64_us" => T.time64(Arrow::TimeUnit::Microsecond), "time64_ns" => T.time64(Arrow::TimeUnit::Nanosecond),
          "date64" => T.date64, "float16" => T.float16, "fixed_list" => T.fixed_size_list(T.int32, 3),
          "fixed_binary" => T.fixed_size_binary(16), "list_view" => T.list(T.int64), "run_ends" => T.int16,
        }
        meta.schema.fields.map { |field| {field.name, field.data_type} }.to_h.should eq(types)
        big = ->(exponent : Int32) { Arrow::Int256.pow10(exponent) + Arrow::Int256.new(7) }
        value = {
          "decimal256"   => ->(i : Int32) { (big.call(57) * Arrow::Int256.new(i - 150)).to_s },
          "decimal128"   => ->(i : Int32) { (big.call(30) * Arrow::Int256.new(i - 150)).to_s },
          "decimal64"    => ->(i : Int32) { (big.call(13) * Arrow::Int256.new(i - 150)).to_s },
          "decimal32"    => ->(i : Int32) { (big.call(6) * Arrow::Int256.new(i - 150)).to_s },
          "date64"       => ->(i : Int32) { ((i - 150).to_i64 * 86_400_000).to_s },
          "float16"      => ->(i : Int32) { ((i - 150) / 8).to_f32.to_s },
          "fixed_list"   => ->(i : Int32) { "[#{i},null,#{i * 3}]" },
          "fixed_binary" => ->(i : Int32) { Bytes[i.to_u8!, (i >> 8).to_u8!].hexstring * 8 },
          "list_view"    => ->(i : Int32) { "[#{(0...i % 4).join(",")}]" },
        }
        batch = V::Reader.read_slice(io, meta, 0_i64, meta.num_rows, pool)
        begin
          batch.columns.each_with_index do |column, c|
            name = meta.schema[c].name
            cells = Array.new(300) do |i|
              next (i // 10 % 7 == 3 ? "null" : (i // 10).to_s) if name == "run_ends"
              i % 7 == 3 ? "null" : (value[name]? || ->(k : Int32) { (k * 11).to_s }).call(i)
            end
            Cells.render(column).should eq(cells)
          end
        ensure
          batch.release
        end
      end
    end
  end

  it "keeps the sign of zero in half-precision columns" do
    with_checked_pool do |pool|
      round_trip(Arrow::Float16Array.from_values([0.0, -0.0].map { |v| Arrow::Float16.new(v) }, pool: pool), pool) do |back|
        back.as(Arrow::Float16Array).values_ptr.to_slice(2).map(&.bits).should eq(Slice[0_u16, 0x8000_u16])
      end
    end
  end

  it "keeps the selected variant of a union that only has nulls" do
    with_checked_pool do |pool|
      builder = Arrow::UnionArrayBuilder.new(T.union([Arrow::Field.new("a", T.int64), Arrow::Field.new("b", T.boolean)], Arrow::UnionMode::Sparse), 8, pool: pool)
      40.times { |i| builder.append((i % 2).to_i8) }
      children = [Arrow::Int64Array.from_nullable(Array(Int64?).new(40, nil), pool: pool), Arrow::BooleanArray.from_nullable(Array(Bool?).new(40, nil), pool: pool)] of Arrow::ColumnArray
      round_trip(builder.finish(children), pool) do |back|
        Array.new(40) { |i| back.as(Arrow::UnionArray).type_id(i) }.should eq(Array.new(40) { |i| i % 2 })
      end
    end
  end

  it "gives decimals as many digits as their scale" do
    with_checked_pool do |pool|
      column = Arrow::Int32Array.from_values([12, -34], pool: pool, data_type: T.decimal32(2, 5))
      round_trip(column, pool) do |back|
        back.data_type.should eq(T.decimal128(5, 5))
        Cells.render(back).should eq(["12", "-34"])
      end
      column = Arrow::Int32Array.from_values([12], pool: pool, data_type: T.decimal32(2, 77))
      expect_raises(Arrow::UnsupportedError, /scale/) { round_trip(column, pool) { } }
    end
  end

  it "writes only the elements that list views use" do
    with_checked_pool do |pool|
      values = Arrow::Int64Array.from_values((0...100_000).map { |i| i.to_i64 &* 0x9E3779B97F4A7C15_u64.to_i64! }, pool: pool)
      builder = Arrow::ListViewArrayBuilder.new(2, pool: pool)
      builder.append_view(99_990, 2)
      builder.append_view(10, 3)
      column = builder.finish(values)
      expected = Cells.render(column)
      io = write(column, pool)
      column.release
      io.size.should be < 4096
      read(io, pool) { |back| Cells.render(back).should eq(expected) }
    end
  end

  # Readers of the official library reject files that do not.
  it "aligns fixed-size binaries to their size" do
    with_checked_pool do |pool|
      column = Arrow::FixedSizeBinaryArray.from_values([Bytes.new(128, 1), Bytes.new(128, 2)], 128, pool: pool)
      io = write(column, pool, V::WriterOptions.new(alignment_exponent: 0_u8, strategy: V::CompressionStrategy::Canonical))
      column.release
      V::Reader.read_metadata(io).footer.segment_specs.max_of(&.alignment_exponent).should eq(7)
      bytes = io.to_slice
      (0..bytes.size - 256).select { |at| bytes[at, 128].all?(1) && bytes[at + 128, 128].all?(2) }.map(&.% 128).uniq!.should eq([0])
    end
  end

  it "writes columns with the metadata of UUIDs as such" do
    with_checked_pool do |pool|
      ids = [Bytes.new(16) { |i| i.to_u8 }, nil, Bytes.new(16, 255)]
      column = Arrow::FixedSizeBinaryArray.from_nullable(ids, 16, pool: pool)
      io = write(column, pool, field: Arrow::Field.new("c", column.data_type, metadata: V::ARROW_UUID))
      column.release
      meta = V::Reader.read_metadata(io)
      meta.dtype.field_dtypes[0].ext_id.should eq(V::EXT_UUID)
      meta.schema[0].metadata.should eq(V::ARROW_UUID)
      read(io, pool) { |back| Cells.render(back).should eq(ids.map { |id| id ? id.hexstring : "null" }) }
    end
  end

  it "hides the null entry of a dictionary that only null parents select" do
    pool = Arrow::MemoryPool.new
    V::CompressionStrategy.each do |strategy|
      keys = Arrow::Int32Array.from_values([0, 1, 2, 0], pool: pool)
      words = Arrow::DictionaryArray.new(keys, Arrow::Utf8ViewArray.from_nullable(["a", "b", nil], pool: pool))
      type = T.struct_type([Arrow::Field.new("word", words.data_type, nullable: false)])
      validity = Arrow::ValidityBitmap.from_bools([true, true, false, true], pool: pool)
      parents = Arrow::StructArray.new(["word"], [words] of Arrow::ColumnArray, 4, validity, type)
      batch = Arrow::RecordBatch.new(Arrow::Schema.new([Arrow::Field.new("s", type)]), [parents] of Arrow::ColumnArray)
      io = IO::Memory.new
      V::Writer.write_batches(batch.schema, [batch], io, V::WriterOptions.new(strategy: strategy), pool)
      metadata = V::Reader.read_metadata(io)
      read = V::Reader.read_range(io, metadata, 0_i64, 4_i64, [0], pool)
      read[0].null?(2).should be_true
      Cells.render(read[0]).should eq(Cells.render(batch[0]))
      read.release
      batch.release
    end
    pool.live_allocations.should eq(0)
  end

  it "leaves out nulls of children that a null parent hides, but no others" do
    with_checked_pool do |pool|
      build = ->(validity : Array(Bool)) do
        type = T.struct_type([Arrow::Field.new("n", T.int64, nullable: false)])
        child = Arrow::Int64Array.from_nullable([1_i64, nil, 3_i64], pool: pool)
        Arrow::StructArray.new(["n"], [child] of Arrow::ColumnArray, 3, Arrow::ValidityBitmap.from_bools(validity, pool: pool), type)
      end
      round_trip(build.call([true, false, true]), pool) do |back|
        back.data_type.child_fields.not_nil![0].nullable?.should be_false
        back.as(Arrow::StructArray).child(0).null_count.should eq(0)
        Cells.render(back).should eq(["1", "null", "3"])
      end
      expect_raises(Arrow::SchemaError, /not nullable/) { round_trip(build.call([true, true, false]), pool) { } }
    end
  end
end

describe "Arrow::Vortex zone maps of all Arrow types" do
  it "prunes by bounds of decimals, times, dates, half floats and fixed-size binaries" do
    literals = {
      "decimal32" => ->(i : Int32) { (i * 1000 - 7).to_i128.as(Arrow::PredicateValue) },
      "decimal64" => ->(i : Int32) { (i.to_i64 * 1_000_000_000 - 7).to_i128.as(Arrow::PredicateValue) },
      "time32"    => ->(i : Int32) { (i * 60).as(Arrow::PredicateValue) },
      "time64"    => ->(i : Int32) { (i.to_i64 * 60_000_000).as(Arrow::PredicateValue) },
      "date64"    => ->(i : Int32) { ((i - 100).to_i64 * 86_400_000).as(Arrow::PredicateValue) },
      "float16"   => ->(i : Int32) { ((i - 100) / 4).as(Arrow::PredicateValue) },
    }
    with_checked_pool do |pool|
      literals.each do |name, literal|
        column = COLUMNS[name].call(300, pool)
        io = write(column, pool, ZONES)
        column.release
        kept(io, Z.eq("c", literal.call(150)), pool).should eq([100])
        kept(io, Z.gt("c", literal.call(250)), pool).should eq([200])
        kept(io, Z.lt("c", literal.call(50)), pool).should eq([0])
        kept(io, Z.gt("c", literal.call(299)), pool).should be_empty
        kept(io, Z.is_null("c"), pool).should eq([0, 100, 200])
      end

      column = Arrow::FixedSizeBinaryArray.from_values((0...300).map { |i| Bytes[0xF0, (i >> 8).to_u8!, i.to_u8!] }, 3, pool: pool)
      io = write(column, pool, ZONES)
      column.release
      kept(io, Z.eq("c", Bytes[0xF0, 0, 150]), pool).should eq([100])
      kept(io, Z.gt("c", Bytes[0xF0, 0, 210]), pool).should eq([200])
      kept(io, Z.is_null("c"), pool).should be_empty
    end
  end

  # Bounds beyond 128 bits have no counterpart among the literals, but are above or below all.
  it "keeps the order of 256-bit bounds next to 128-bit literals" do
    with_checked_pool do |pool|
      values = Array.new(300) { |i| i < 100 ? Arrow::Int256.new(i) : Arrow::Int256.pow10(50) * Arrow::Int256.new(i < 200 ? i : -i) }
      column = Arrow::Int256Array.from_values(values, pool: pool, data_type: T.decimal256(60, 0))
      io = write(column, pool, ZONES)
      column.release
      kept(io, Z.eq("c", 5_i128), pool).should contain(0)
      kept(io, Z.gt("c", 98_i128), pool).should contain(0)
      kept(io, Z.gt("c", 98_i128), pool).should contain(100)
      kept(io, Z.gt("c", Int128::MAX), pool).should contain(100)
      kept(io, Z.lt("c", 0_i128), pool).should contain(200)
      kept(io, Z.lt("c", Int128::MIN), pool).should contain(200)
    end
  end

  it "counts the nulls of dictionary values" do
    with_checked_pool do |pool|
      values = Arrow::Int64Array.from_nullable([1_i64, nil, 3_i64], pool: pool)
      keys = Arrow::Int32Array.from_values(Array.new(300) { |i| i < 100 ? 0 : i < 200 ? 1 : 2 }, pool: pool)
      column = Arrow::DictionaryArray.new(keys, values)
      io = write(column, pool, ZONES)
      column.release
      kept(io, Z.is_null("c"), pool).should eq([100])
      kept(io, Z.is_not_null("c"), pool).should eq([0, 200])
    end
  end

  # Vortex counts rows that select no variant, Arrow those whose variant is null.
  it "does not prune unions by nulls" do
    with_checked_pool do |pool|
      column = COLUMNS["sparse_union"].call(300, pool)
      io = write(column, pool, ZONES)
      column.release
      meta = V::Reader.read_metadata(io)
      maps = V::Reader.load_zone_maps(io, meta, [0], pool)
      cached = maps.transform_values(&.to_cached)
      maps.each_value(&.release)
      V::ZonePruner.can_prune_range?(0_i64, 100_i64, cached, meta.schema, [Z.is_null("c")]).should be_false
      V::ZonePruner.can_prune_range?(0_i64, 100_i64, cached, meta.schema, [Z.is_not_null("c")]).should be_false
    end
  end

  # The bounds are unscaled, a plain number is not.
  it "does not compare the bounds of official decimals to plain numbers" do
    with_checked_pool do |pool|
      File.open(OFFICIAL) do |io|
        meta = V::Reader.read_metadata(io)
        maps = V::Reader.load_zone_maps(io, meta, [0, 1, 3], pool)
        cached = maps.transform_values(&.to_cached)
        maps.each_value(&.release)
        cached.size.should eq(3)
        ["decimal256", "decimal128", "decimal32"].each do |name|
          [Z.eq(name, 0), Z.lt(name, -14_000.0), Z.gt(name, 14_000_i64)].each do |predicate|
            V::ZonePruner.can_prune_range?(0_i64, meta.num_rows, cached, meta.schema, [predicate]).should be_false
          end
        end
        V::ZonePruner.can_prune_range?(0_i64, meta.num_rows, cached, meta.schema, [Z.gt("decimal32", 200_000_000_i128)]).should be_true
      end
    end
  end
end

describe Arrow::Vortex::BasicTypes do
  it "returns the types of earlier versions" do
    expected = {
      "time32"       => T.int32,
      "time64"       => T.duration(Arrow::TimeUnit::Microsecond),
      "date64"       => T.int64,
      "float16"      => T.float32,
      "fixed_list"   => T.list(T.int32),
      "fixed_binary" => T.binary_view,
    }
    with_checked_pool do |pool|
      expected.each do |name, type|
        column = COLUMNS[name].call(50, pool)
        basic = V::BasicTypes.convert(column, pool)
        begin
          basic.data_type.should eq(type)
          basic.validate!(values: true)
          Cells.render(basic).should eq(Cells.render(column))
        ensure
          basic.release
          column.release
        end
      end
    end
  end

  it "turns unions into structs and leaves other columns alone" do
    with_checked_pool do |pool|
      columns = [COLUMNS["dense_union"].call(6, pool), Arrow::Int64Array.from_values((0_i64...6).to_a, pool: pool)] of Arrow::ColumnArray
      schema = Arrow::Schema.new([Arrow::Field.new("u", columns[0].data_type), Arrow::Field.new("n", T.int64, nullable: false)])
      batch = Arrow::RecordBatch.new(schema, columns)
      basic = V::BasicTypes.convert(batch, pool)
      begin
        basic.schema[0].data_type.child_names.should eq(["type_id", "number", "text"])
        basic.schema[1].should eq(schema[1])
        Cells.render(basic[0]).should eq(["9,null,#{"text 0".to_slice.hexstring}", "5,0,null", "5,1,null", "9,null,#{"text 1".to_slice.hexstring}", "5,2,null", "5,null,null"])
      ensure
        basic.release
        batch.release
      end
    end
  end
end

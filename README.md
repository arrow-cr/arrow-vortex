# arrow-vortex

[Vortex](https://vortex.dev) wire-compatible columnar file format reader and writer for Crystal Arrow (`Arrow::Vortex`)—the Crystal counterpart to the Rust `vortex` / `vortex-file` crates. Implements the uniform `Arrow::File::Format` interface with cascading BtrBlocks-style encodings, zone-map statistics pruning, column projection pushdown, and fast random-access slicing.

## Features

- **Uniform `Arrow::File::Format` integration:** `Arrow::Vortex::Format` registers with `Arrow::File::Registry` (`.vortex`, `.vtx`), loads tail metadata as `Arrow::Vortex::FileMetadata` (`Arrow::File::Metadata`), and streams chunks lazily through `Arrow::Vortex::FileBatchStream` with projection, zone-map pruning, row limits, cancellation, and `Arrow::Stats::ReadMetrics`.
- **Vortex `VTXF` wire compatibility:** Reads the files of official writers up to 0.99, in all their editions, and writes files that official readers from 0.76 on understand. Layouts: `vortex.flat`, `vortex.struct`, `vortex.chunked`, `vortex.dict`, `vortex.zoned` (all versions), `vortex.stats`, `vortex.indexed`, `vortex.list`, and `vortex.variant`.
- **Cascading BtrBlocks-style encodings:** Supports `Constant`, FastLanes `FOR+BitPacked`, `Delta`, & `RLE`, `RunEnd`, `Dictionary`, `VarBinView`, `Primitive`, `Bool`, `List`/`ListView`, `Struct`, `Sequence`, `Sparse`, `DateTimeParts`, `Zstd`, `FSST`, `ALP`, `ALPRD`, and `Pco` (Pcodec), configurable via `Arrow::Vortex::CompressionStrategy` (`Auto`, `Canonical`, `Compact`; only `Compact` writes `Pco`). `WriterOptions.new(onpair: true)` adds `OnPair` strings, which need Vortex 0.99 or newer to read.
- **Everything 0.99 added:** Reads `OnPair`, `PivCo`, `Binned`, the second versions of `BitPacked`, `FOR` and `DecimalByteParts`, `Patched`, `Widen`, `Unary`, `EliasFano`, `PiecewiseSequence`, `Map`, `Union`, `FixedSizeBinary`, and shredded `Variant` columns. Variants become structs of `metadata` and `value` in the Parquet variant encoding.
- **All Arrow types, both ways:** Decimals of up to 76 digits (`Decimal32`, `64`, `128` and `256`), `Float16`, `Date32`/`Date64`, `Time32`/`Time64`, timestamps with time zones, fixed-size binaries and lists, `arrow.uuid`, list views, maps, unions, dictionaries and run-end encoded arrays, nested in each other, with the nullability of each child. Statistics and zone maps cover every type that has an order.
- **Zone-map statistics pruning:** Evaluates `Arrow::Vortex::ZonePredicate` (aliasing `Arrow::Predicate`: `=`, `!=`, `<`, `<=`, `>`, `>=`, `IN`, `NOT IN`, `IS NULL`, `IS NOT NULL`, `AND`, `OR`, `NOT`, `AlwaysFalse`) against cached per-zone min/max/null_count/nan_count statistics via `Arrow::Vortex::ZonePruner` and `Arrow::Stats::Pruner`.
- **Random-access & projection pushdown:** Streams only projected columns via `ObjectStore` range reads, merged into few large requests that run at the same time and never load more than a quarter (or 1 MiB) in vain to close gaps, or zero-copy `mmap` (`Reader.with_store_io`) and supports fast contiguous row slicing (`Reader.read_slice`) and sparse point lookups (`Reader.take_rows`). With metadata at hand, `Reader.with_store_io(store, path, size: meta.file_size)` saves the request for the size of an HTTP or S3 object.
- **Modular shard stack:** Built on `paddor/flint.cr` (LZ4), `Qard/flatbuffers.cr` (FlatBuffers), `Qard/protobuf.cr` (Protobuf), `compress-cr/zstd` (pooled `libzstd`), `arrow-cr/arrow-stats`, and `arrow-cr/arrow-file`.

## Compatibility Limits

Files using anything outside the list above raise `Arrow::UnsupportedError` instead of returning partial data. In particular:

- Vortex has one decimal type, one list type and no dictionary or run-end types: `Decimal32` and `Decimal64` are read back as `Decimal128` (`Decimal256` above 38 digits), list views as lists, dictionaries (unless asked for) and run-end encoded arrays as their values, dense unions as sparse ones. Decimals with a scale above their precision get the precision of their scale; a scale above 76 raises.
- A null in a child that its type declares not nullable raises `Arrow::SchemaError` when written, and so does a column whose type is not the one that the schema of the writer declares.
- A chunk with a column of more than `WriterOptions#chunk_bytes` (128 MiB before encoding) is cut into smaller ones, down to single rows. A single segment may have up to 2 GiB.
- `WriterOptions#alignment_exponent` may be at most 16, as official readers refuse segments aligned to more than 64 KiB.
- Zone bounds of strings and bytes longer than 64 bytes are cut to that length (`vortex.bounded_min`, `vortex.bounded_max`), like those of official writers. Fixed-size binaries wider than 1024 bytes have no bounds.
- After `Writer#write_batch` failed the file may lack rows: the writer refuses to write more or to finish it.
- Vortex counts only the nulls of a union itself, Arrow only those of its variants, so unions have no null count to prune with. Official readers up to 0.99 cannot join the chunks of a union column themselves.
- Null rows in the root struct (a `RecordBatch` has no row validity) are rejected.
- A chunk of more than 8,388,608 rows is returned as several ones, so that a constant column of any length can be scanned in bounded memory.
- Pco and most other encodings carry no checksum: a flipped bit in a file mostly yields other values, not an error.
- `Arrow::File::ReadOptions#predicates` prune chunks; rows of the remaining chunks still have to be filtered by the caller.

### Types of earlier versions

Earlier versions read `Float16` as `Float32`, `Date64` and `Time32` as integers, `Time64` as `Duration`, fixed-size lists as lists, fixed-size binaries and UUIDs as `BinaryView`, and unions as structs of a `type_id` and one column per variant. `Arrow::Vortex::BasicTypes` still makes these:

```crystal
basic = Arrow::Vortex::BasicTypes.convert(batch, pool) # release both batches
schema_field = Arrow::Vortex::BasicTypes.field(meta.schema[0])
```

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  arrow-vortex:
    github: arrow-cr/arrow-vortex
    version: ~> 1.0.0
```

**Native prerequisites:**
- `libzstd-dev`, `libssl-dev` and `pkg-config` (Zstd compression via `compress-cr/zstd`, TLS for `object-store`).

Everything else, Pco and OnPair included, is plain Crystal; no Rust toolchain or build step is needed.

## Quick Example

```crystal
require "arrow-vortex"

pool = Arrow::MemoryPool.new
schema = Arrow::Schema.new([
  Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
  Arrow::Field.new("service", Arrow::DataType.utf8_view, nullable: true),
])

batch = Arrow::RecordBatch.new(schema, [
  Arrow::Int64Array.from_values([1_i64, 2_i64, 3_i64], pool: pool),
  Arrow::Utf8ViewArray.from_nullable(["api", "billing", nil], pool: pool),
] of Arrow::ColumnArray)

store = ObjectStore::MemoryObjectStore.new
begin
  store.open_write("metrics.vortex") do |io|
    Arrow::Vortex::Writer.write_batches(schema, [batch], io, pool: pool)
  end
ensure
  batch.release
end

# Direct random-access slice
meta = Arrow::Vortex::Reader.read_metadata(store, "metrics.vortex")
sliced = Arrow::Vortex::Reader.with_store_io(store, "metrics.vortex") do |io|
  Arrow::Vortex::Reader.read_slice(io, meta, 0_i64, 2_i64, pool)
end
begin
  puts "Sliced #{sliced.row_count} rows"
ensure
  sliced.release
end

# Or stream via the uniform Arrow::File::Format interface with zone-map pruning
format = Arrow::Vortex::Format.new
read_opts = Arrow::File::ReadOptions.new(
  projection: [0, 1],
  predicates: [Arrow::Predicate.gte("id", 2_i64)],
  pool: pool,
)
batches = Arrow::Vortex::Reader.with_store_io(store, "metrics.vortex") do |io|
  format.read_all(io, read_opts)
end
begin
  puts "Streamed #{batches.sum(&.row_count)} rows"
ensure
  batches.each(&.release)
end
```

## Testing

```bash
crystal spec
crystal spec -Dexecution_context
crystal run --release -Dexecution_context bench/benchmark.cr
crystal spec --release -Darrow_gc_stress # finds buffers used after they were garbage-collected
```

## License

MIT

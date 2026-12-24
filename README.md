# arrow-vortex

Vortex 0.76.0 ([vortex.dev](https://vortex.dev)) wire-compatible columnar file format reader and writer for Crystal Arrow (`Arrow::Vortex`)—the Crystal counterpart to the Rust `vortex` / `vortex-file` crates. Implements the uniform `Arrow::File::Format` interface with cascading BtrBlocks-style encodings, zone-map statistics pruning, column projection pushdown, and fast random-access slicing.

## Features

- **Uniform `Arrow::File::Format` integration:** `Arrow::Vortex::Format` registers with `Arrow::File::Registry` (`.vortex`, `.vtx`), loads tail metadata as `Arrow::Vortex::FileMetadata` (`Arrow::File::Metadata`), and streams chunks lazily through `Arrow::Vortex::FileBatchStream` with projection, zone-map pruning, row limits, cancellation, and `Arrow::Stats::ReadMetrics`.
- **Vortex `VTXF` wire compatibility:** Reads and writes Vortex 0.76.0 `VTXF` files with FlatBuffers Postscript, Footer, `DType`, and `LayoutNode` (`vortex.flat`, `vortex.struct`, `vortex.chunked`, `vortex.dict`, `vortex.zoned`, `vortex.stats`) metadata.
- **Cascading BtrBlocks-style encodings:** Supports `Constant`, FastLanes `FOR+BitPacked`, `Delta`, & `RLE`, `RunEnd`, `Dictionary`, `VarBinView`, `Primitive`, `Bool`, `List`/`ListView`, `Struct`, `Sequence`, `Sparse`, `DateTimeParts`, `Zstd`, `FSST`, `ALP`, `ALPRD`, and `Pco` (Pcodec), configurable via `Arrow::Vortex::CompressionStrategy` (`Auto`, `Canonical`, `Compact`).
- **Zone-map statistics pruning:** Evaluates `Arrow::Vortex::ZonePredicate` (aliasing `Arrow::Predicate`: `=`, `!=`, `<`, `<=`, `>`, `>=`, `IN`, `NOT IN`, `IS NULL`, `IS NOT NULL`, `AND`, `OR`, `NOT`, `AlwaysFalse`) against cached per-zone min/max/null_count statistics via `Arrow::Vortex::ZonePruner` and `Arrow::Stats::Pruner`.
- **Random-access & projection pushdown:** Streams only projected columns via `ObjectStore` range reads or zero-copy `mmap` (`Reader.with_store_io`) and supports fast contiguous row slicing (`Reader.read_slice`) and sparse point lookups (`Reader.take_rows`).
- **Modular shard stack:** Built on `paddor/flint.cr` (LZ4), `Qard/flatbuffers.cr` (FlatBuffers), `Qard/protobuf.cr` (Protobuf), `compress-cr/zstd` (pooled `libzstd`), `arrow-cr/arrow-stats`, and `arrow-cr/arrow-file`.

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  arrow-vortex:
    github: arrow-cr/arrow-vortex
    version: ~> 1.0.0
```

**Native prerequisites:**
- `libzstd-dev` and `pkg-config` (Zstd compression via `compress-cr/zstd`).
- Rust toolchain (`cargo` and `rustc`) to compile the bundled `native/pco_shim` static library (`libvortex_pco_shim.a`) for Pco decompression. When installed as a dependency, `shard.yml`'s `postinstall` hook automatically runs `make -C native`; when working directly in this shard repository, run `make -C native` before `crystal spec`.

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
make -C native
crystal spec
crystal spec -Dexecution_context
crystal run --release -Dexecution_context bench/benchmark.cr
```

## License

MIT

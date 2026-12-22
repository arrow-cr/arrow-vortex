# arrow-vortex

Vortex 0.76.0 ([vortex.dev](https://vortex.dev)) wire-compatible columnar file format reader and writer for Crystal Arrow (`Arrow::Vortex`)—the Crystal counterpart to the Rust `vortex` / `vortex-file` crates. Supports cascading BtrBlocks-style encodings, zone-map statistics pruning, column projection pushdown, and fast random-access slicing.

## Features

- **Vortex `VTXF` wire compatibility:** Reads and writes Vortex 0.76.0 `VTXF` files with FlatBuffers Postscript, Footer, `DType`, and `LayoutNode` (`vortex.flat`, `vortex.struct`, `vortex.chunked`, `vortex.dict`, `vortex.zoned`, `vortex.stats`) metadata.
- **Cascading BtrBlocks-style encodings:** Supports `Constant`, FastLanes `FOR+BitPacked`, `Delta`, & `RLE`, `RunEnd`, `Dictionary`, `VarBinView`, `Primitive`, `Bool`, `List`/`ListView`, `Struct`, `Sequence`, `Sparse`, `DateTimeParts`, `Zstd`, `FSST`, `ALP`, `ALPRD`, and `Pco` (Pcodec).
- **Zone-map statistics pruning:** Evaluates standalone `Arrow::Vortex::ZonePredicate` expressions (`=`, `!=`, `<`, `<=`, `>`, `>=`, `IN`, `NOT IN`, `IS NULL`, `IS NOT NULL`, `AND`, `OR`, `NOT`) against per-zone min/max/null_count statistics via `Arrow::Vortex::ZonePruner`.
- **Random-access & projection pushdown:** Streams only projected columns via `ObjectStore` range reads / zero-copy `mmap` and supports fast contiguous row slicing (`Reader.read_slice`) and sparse point lookups (`Reader.take_rows`).

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  arrow-vortex:
    github: arrow-cr/arrow-vortex
    branch: main
```

**Native prerequisites:**
- `libzstd-dev` and `pkg-config` (Zstd compression)
- Rust toolchain (`cargo` and `rustc`) to compile the bundled `native/pco_shim` static library (`libvortex_pco_shim.a`). When installed as a dependency, `shard.yml`'s `postinstall` hook automatically runs `make -C native`; when working directly in this shard repository, run `make -C native` before `crystal spec`.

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
store.open_write("metrics.vortex") do |io|
  Arrow::Vortex::Writer.write_batches(schema, [batch], io, pool: pool)
end
batch.release

meta = Arrow::Vortex::Reader.read_metadata(store, "metrics.vortex")
sliced = Arrow::Vortex::Reader.with_store_io(store, "metrics.vortex") do |io|
  Arrow::Vortex::Reader.read_slice(io, meta, 0_i64, 2_i64, pool)
end
puts "Read #{sliced.row_count} rows"
sliced.release
```

## Testing & Benchmarking

```bash
make -C native
crystal spec
crystal spec -Dexecution_context
crystal run --release -Dexecution_context bench/benchmark.cr
```

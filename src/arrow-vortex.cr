require "flint"
require "zstd"
require "flatbuffers"
require "protobuf"
require "arrow-array"
require "arrow-predicate"
require "arrow-stats"
require "arrow-file"
require "arrow-select"
require "object-store"

require "./arrow/vortex/proto"
require "./arrow/vortex/native"
require "./arrow/vortex/dtype"
require "./arrow/vortex/basic_types"
require "./arrow/vortex/pco"
require "./arrow/vortex/pco_encoder"
require "./arrow/vortex/fastlanes"
require "./arrow/vortex/encodings"
require "./arrow/vortex/extended_encodings"
require "./arrow/vortex/onpair_encoder"
require "./arrow/vortex/layout"
require "./arrow/vortex/file"
require "./arrow/vortex/range_blocks"

# Apache Arrow for Crystal namespace.
module Arrow
  # Vortex wire-compatible columnar file format reader, writer,
  # cascading BtrBlocks-style codec suite, and `Arrow::File::Format`
  # implementation for Crystal Arrow.
  #
  # ```
  # require "arrow-vortex"
  #
  # pool = Arrow::MemoryPool.new
  # schema = Arrow::Schema.new([
  #   Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
  #   Arrow::Field.new("service", Arrow::DataType.utf8_view, nullable: true),
  # ])
  # batch = Arrow::RecordBatch.new(schema, [
  #   Arrow::Int64Array.from_values([1_i64, 2_i64, 3_i64], pool: pool),
  #   Arrow::Utf8ViewArray.from_nullable(["api", "billing", nil], pool: pool),
  # ] of Arrow::ColumnArray)
  #
  # io = IO::Memory.new
  # begin
  #   Arrow::Vortex::Writer.write_batches(schema, [batch], io, pool: pool)
  # ensure
  #   batch.release
  # end
  #
  # meta = Arrow::Vortex::Reader.read_metadata(io)
  # sliced = Arrow::Vortex::Reader.read_slice(io, meta, 0_i64, 2_i64, pool)
  # begin
  #   sliced.row_count # => 2
  # ensure
  #   sliced.release
  # end
  # ```
  module Vortex
    # Semantic version of the `arrow-vortex` shard.
    VERSION = "1.0.1"
  end
end

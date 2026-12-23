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
require "./arrow/vortex/fastlanes"
require "./arrow/vortex/encodings"
require "./arrow/vortex/layout"
require "./arrow/vortex/file"

module Arrow
  module Vortex
    VERSION = "0.1.0"
  end
end

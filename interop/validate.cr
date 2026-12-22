require "json"
require "file_utils"
require "../src/arrow-vortex"

# Self-contained bidirectional external interoperability validation suite between
# `arrow-vortex` and upstream Rust `vortex` / `vortex-file` (0.77.0).
#
# Run from arrow-vortex:
#   crystal run -Dexecution_context interop/validate.cr

VORTEX_RS_DIR = File.expand_path("rs", __DIR__)
RUST_BIN      = File.join(VORTEX_RS_DIR, "target", "release", "vortex_rs_interop")

class InteropRunner
  getter passed = 0
  getter failed = 0
  getter failures = [] of String

  def section(name : String, &block)
    print "  [RUN ] #{name} ... "
    STDOUT.flush
    t0 = Time.instant
    begin
      yield
      elapsed_ms = (Time.instant - t0).total_milliseconds.round(1)
      @passed += 1
      puts "PASS (#{elapsed_ms}ms)"
    rescue ex
      elapsed_ms = (Time.instant - t0).total_milliseconds.round(1)
      @failed += 1
      msg = "#{name}: #{ex.class}: #{ex.message}"
      @failures << msg
      puts "FAIL (#{elapsed_ms}ms)"
      puts "         #{ex.class}: #{ex.message}"
      if bt = ex.backtrace?
        bt.first(6).each { |line| puts "           #{line}" }
      end
    end
  end

  def assert(cond : Bool, msg : String)
    raise "Assertion failed: #{msg}" unless cond
  end

  def assert_eq(actual, expected, msg : String = "")
    unless actual == expected
      prefix = msg.empty? ? "" : "#{msg}: "
      raise "Assertion failed: #{prefix}expected #{expected.inspect}, got #{actual.inspect}"
    end
  end
end

def clean_env : Hash(String, String)
  env = {} of String => String
  ENV.each { |k, v| env[k] = v }
  if p = env["PATH"]?
    env["PATH"] = p.split(':').reject(&.includes?("swiftly")).join(':')
  end
  env
end

def run_cmd(cmd : String, args : Array(String), chdir : String? = nil) : String
  out_io = IO::Memory.new
  err_io = IO::Memory.new
  status = Process.run(
    cmd,
    args,
    env: clean_env,
    chdir: chdir,
    output: out_io,
    error: err_io,
  )
  unless status.success?
    raise "Command failed (#{status.exit_code}): #{cmd} #{args.join(" ")}\nSTDOUT:\n#{out_io}\nSTDERR:\n#{err_io}"
  end
  out_io.to_s
end

def cell_to_json_any(col : Arrow::ColumnArray, row : Int32) : JSON::Any
  return JSON::Any.new(nil) if col.null?(row)
  case col
  when Arrow::BooleanArray
    JSON::Any.new(col.raw_value(row))
  when Arrow::Int8Array
    JSON::Any.new(col.raw_value(row).to_i64)
  when Arrow::Int16Array
    JSON::Any.new(col.raw_value(row).to_i64)
  when Arrow::Int32Array
    JSON::Any.new(col.raw_value(row).to_i64)
  when Arrow::Int64Array
    JSON::Any.new(col.raw_value(row))
  when Arrow::UInt8Array
    JSON::Any.new(col.raw_value(row).to_i64)
  when Arrow::UInt16Array
    JSON::Any.new(col.raw_value(row).to_i64)
  when Arrow::UInt32Array
    JSON::Any.new(col.raw_value(row).to_i64)
  when Arrow::UInt64Array
    # Match Rust CLI convention: UInt64 serialized as decimal string to avoid Int64 overflow
    JSON::Any.new(col.raw_value(row).to_s)
  when Arrow::Float32Array
    JSON::Any.new(col.raw_value(row).to_f64)
  when Arrow::Float64Array
    JSON::Any.new(col.raw_value(row))
  when Arrow::Utf8ViewArray
    JSON::Any.new(col[row].not_nil!)
  when Arrow::StructArray
    h = {} of String => JSON::Any
    col.field_names.each_with_index do |fname, fi|
      h[fname] = cell_to_json_any(col.children[fi], row)
    end
    JSON::Any.new(h)
  when Arrow::ListArray
    sub = col.list_slice(row)
    begin
      items = Array(JSON::Any).new(sub.length) { |i| cell_to_json_any(sub, i) }
      JSON::Any.new(items)
    ensure
      sub.release
    end
  else
    raise "Unsupported ColumnArray class for JSON comparison: #{col.class}"
  end
end

def json_values_match?(actual : JSON::Any, expected : JSON::Any, col_type : String) : Bool
  a = actual.raw
  b = expected.raw
  return true if a.nil? && b.nil?
  return false if a.nil? || b.nil?

  case {a, b}
  when {Bool, Bool}
    a == b
  when {String, String}
    a == b
  when {Int64, Int64}
    a == b
  when {Float64, Float64}
    if col_type == "float32"
      fa = a.to_f32
      fb = b.to_f32
      fa == fb || (fa - fb).abs <= 1e-6_f32 * Math.max(fb.abs, 1.0_f32)
    else
      a == b || (a - b).abs <= 1e-12 * Math.max(b.abs, 1.0)
    end
  when {Float64, Int64}
    json_values_match?(actual, JSON::Any.new(b.to_f64), col_type)
  when {Int64, Float64}
    json_values_match?(JSON::Any.new(a.to_f64), expected, col_type)
  when {String, Int64}
    col_type == "uint64" && a == b.to_s
  when {Int64, String}
    col_type == "uint64" && a.to_s == b
  when {Array(JSON::Any), Array(JSON::Any)}
    return false unless a.size == b.size
    a.each_with_index do |ai, idx|
      return false unless json_values_match?(ai, b[idx], "elem")
    end
    true
  when {Hash(String, JSON::Any), Hash(String, JSON::Any)}
    return false unless a.size == b.size
    b.each do |k, vb|
      va = a[k]?
      return false unless va
      return false unless json_values_match?(va, vb, "field")
    end
    true
  else
    a == b
  end
end

def verify_batch_matches_expected(
  batch : Arrow::RecordBatch,
  expected : JSON::Any,
  context : String,
) : Nil
  exp_cols = expected["columns"].as_a
  exp_rows = expected["rows"].as_a
  exp_row_count = expected["row_count"].as_i

  unless batch.column_count == exp_cols.size
    raise "#{context}: column count mismatch: got #{batch.column_count}, expected #{exp_cols.size}"
  end
  exp_cols.each_with_index do |ec, ci|
    actual_name = batch.schema[ci].name
    exp_name = ec["name"].as_s
    unless actual_name == exp_name
      raise "#{context}: column ##{ci} name mismatch: got #{actual_name.inspect}, expected #{exp_name.inspect}"
    end
  end
  unless batch.row_count == exp_row_count
    raise "#{context}: row count mismatch: got #{batch.row_count}, expected #{exp_row_count}"
  end

  col_types = exp_cols.map { |ec| ec["type"].as_s }
  exp_rows.each_with_index do |exp_row_any, r|
    exp_row = exp_row_any.as_a
    batch.column_count.times do |c|
      actual_val = cell_to_json_any(batch[c], r)
      exp_val = exp_row[c]
      unless json_values_match?(actual_val, exp_val, col_types[c])
        raise "#{context}: cell mismatch at row=#{r}, col=#{exp_cols[c]["name"].as_s} (#{col_types[c]}): got #{actual_val.to_json}, expected #{exp_val.to_json}"
      end
    end
  end
end

def dtype_tag(dt : Arrow::DataType) : String
  case dt.kind
  when .null?        then "null"
  when .boolean?     then "boolean"
  when .int8?        then "int8"
  when .int16?       then "int16"
  when .int32?       then "int32"
  when .int64?       then "int64"
  when .uint8?       then "uint8"
  when .uint16?      then "uint16"
  when .uint32?      then "uint32"
  when .uint64?      then "uint64"
  when .float32?     then "float32"
  when .float64?     then "float64"
  when .utf8_view?   then "utf8"
  when .binary_view? then "binary"
  when .date32?      then "date32"
  when .timestamp?
    case (dt.time_unit || Arrow::TimeUnit::Nanosecond)
    when .second?      then "timestamp_s"
    when .millisecond? then "timestamp_ms"
    when .microsecond? then "timestamp_us"
    else                    "timestamp_ns"
    end
  when .struct? then "struct"
  when .list?   then "list"
  else               dt.kind.to_s.downcase
  end
end

def write_expected_json(
  path : String,
  name : String,
  schema : Arrow::Schema,
  batches : Array(Arrow::RecordBatch),
  filter_checks : Array(Hash(String, JSON::Any)) = [] of Hash(String, JSON::Any),
) : Nil
  total_rows = batches.sum(&.row_count)
  File.open(path, "w") do |io|
    JSON.build(io) do |jb|
      jb.object do
        jb.field "name", name
        jb.field "row_count", total_rows
        jb.field "columns" do
          jb.array do
            schema.fields.each do |f|
              jb.object do
                jb.field "name", f.name
                jb.field "type", dtype_tag(f.data_type)
              end
            end
          end
        end
        jb.field "rows" do
          jb.array do
            batches.each do |b|
              b.row_count.times do |r|
                jb.array do
                  b.column_count.times do |c|
                    cell_to_json_any(b[c], r).to_json(jb)
                  end
                end
              end
            end
          end
        end
        jb.field "filter_checks" do
          jb.array do
            filter_checks.each(&.to_json(jb))
          end
        end
      end
    end
  end
end

# Deterministic PRNG matching the Rust side
struct DetRng
  @state : UInt64

  def initialize(@state : UInt64)
  end

  def next_u64 : UInt64
    x = @state
    x ^= x >> 12
    x ^= x << 25
    x ^= x >> 27
    @state = x
    x &* 0x2545F4914F6CDD1D_u64
  end
end

def with_checked_pool(&block : Arrow::MemoryPool ->)
  pool = Arrow::MemoryPool.new
  begin
    yield pool
    if pool.used_bytes != 0_i64
      raise "MemoryPool leak detected: pool.used_bytes = #{pool.used_bytes} (expected 0)"
    end
    if pool.live_allocations != 0_i64
      raise "MemoryPool leak detected: pool.live_allocations = #{pool.live_allocations} (expected 0)"
    end
  ensure
    pool.trim_cache
  end
end

def build_q_primitives_batch(n : Int32, pool : Arrow::MemoryPool) : {Arrow::Schema, Arrow::RecordBatch}
  rng = DetRng.new(0xBEEF_CAFE_0001_u64)
  ts_dt = Arrow::DataType.timestamp(Arrow::TimeUnit::Microsecond, nil)
  d32_dt = Arrow::DataType.date32

  schema = Arrow::Schema.new([
    Arrow::Field.new("i8_col", Arrow::DataType.int8, nullable: true),
    Arrow::Field.new("i16_col", Arrow::DataType.int16, nullable: true),
    Arrow::Field.new("i32_col", Arrow::DataType.int32, nullable: true),
    Arrow::Field.new("i64_col", Arrow::DataType.int64, nullable: true),
    Arrow::Field.new("u8_col", Arrow::DataType.uint8, nullable: true),
    Arrow::Field.new("u16_col", Arrow::DataType.uint16, nullable: true),
    Arrow::Field.new("u32_col", Arrow::DataType.uint32, nullable: true),
    Arrow::Field.new("u64_col", Arrow::DataType.uint64, nullable: true),
    Arrow::Field.new("f32_col", Arrow::DataType.float32, nullable: true),
    Arrow::Field.new("f64_col", Arrow::DataType.float64, nullable: true),
    Arrow::Field.new("bool_col", Arrow::DataType.boolean, nullable: true),
    Arrow::Field.new("str_col", Arrow::DataType.utf8_view, nullable: true),
    Arrow::Field.new("ts_col", ts_dt, nullable: true),
    Arrow::Field.new("date_col", d32_dt, nullable: true),
  ])

  i8s = Array(Int8?).new(n) { |i| i % 13 == 0 ? nil : ((i % 200) - 100).to_i8 }
  i16s = Array(Int16?).new(n) { |i| i % 17 == 0 ? nil : ((i % 20000) - 10000).to_i16 }
  i32s = Array(Int32?).new(n) { |i| i % 11 == 0 ? nil : (i == 1 ? Int32::MIN : (i == 2 ? Int32::MAX : ((rng.next_u64 % 500_000).to_i32 - 250_000))) }
  i64s = Array(Int64?).new(n) { |i| i % 19 == 0 ? nil : (i == 1 ? Int64::MIN : (i == 2 ? Int64::MAX : (1_000_000_000_i64 + i.to_i64 * 17))) }
  u8s = Array(UInt8?).new(n) { |i| i % 23 == 0 ? nil : (i % 256).to_u8 }
  u16s = Array(UInt16?).new(n) { |i| i % 29 == 0 ? nil : ((i * 13) % 65536).to_u16 }
  u32s = Array(UInt32?).new(n) { |i| i % 31 == 0 ? nil : (i == 1 ? UInt32::MAX : (i.to_u32 * 997_u32)) }
  u64s = Array(UInt64?).new(n) { |i| i % 37 == 0 ? nil : (i == 1 ? 0_u64 : (i == 2 ? UInt64::MAX : (i == 3 ? Int64::MAX.to_u64 + 77_u64 : rng.next_u64))) }
  f32s = Array(Float32?).new(n) { |i| i % 15 == 0 ? nil : ((i.to_f32 * 0.25_f32) - 50.5_f32) }
  f64s = Array(Float64?).new(n) { |i| i % 14 == 0 ? nil : (((i % 10000) - 5000).to_f64 / 100.0) }
  bools = Array(Bool?).new(n) { |i| i % 9 == 0 ? nil : (i % 3 != 0) }
  strs = Array(String?).new(n) do |i|
    if i % 12 == 0
      nil
    elsif i % 25 == 0
      ""
    elsif i % 7 == 0
      "long-out-of-line-utf8-string-🚀-#{i}"
    else
      "k_#{i % 40}"
    end
  end
  tss = Array(Int64?).new(n) { |i| i % 21 == 0 ? nil : (1_700_000_000_000_000_i64 + i.to_i64 * 1000_i64) }
  dates = Array(Int32?).new(n) { |i| i % 27 == 0 ? nil : (19_000 + (i % 365)) }

  ts_arr = Arrow::Int64Array.from_nullable(tss, pool: pool, data_type: ts_dt)
  d32_arr = Arrow::Int32Array.from_nullable(dates, pool: pool, data_type: d32_dt)

  batch = Arrow::RecordBatch.new(schema, [
    Arrow::Int8Array.from_nullable(i8s, pool: pool),
    Arrow::Int16Array.from_nullable(i16s, pool: pool),
    Arrow::Int32Array.from_nullable(i32s, pool: pool),
    Arrow::Int64Array.from_nullable(i64s, pool: pool),
    Arrow::UInt8Array.from_nullable(u8s, pool: pool),
    Arrow::UInt16Array.from_nullable(u16s, pool: pool),
    Arrow::UInt32Array.from_nullable(u32s, pool: pool),
    Arrow::UInt64Array.from_nullable(u64s, pool: pool),
    Arrow::Float32Array.from_nullable(f32s, pool: pool),
    Arrow::Float64Array.from_nullable(f64s, pool: pool),
    Arrow::BooleanArray.from_nullable(bools, pool: pool),
    Arrow::Utf8ViewArray.from_nullable(strs, pool: pool),
    ts_arr,
    d32_arr,
  ] of Arrow::ColumnArray)

  {schema, batch}
end

# Dataset engineered to trigger EVERY encoder in arrow-vortex:
# Constant, FOR+BitPacked, Delta, FastLanes RLE, RunEnd, Dict, ALP, FSST, Zstd
def build_q_all_codecs_batch(n : Int32, pool : Arrow::MemoryPool) : {Arrow::Schema, Arrow::RecordBatch}
  rng = DetRng.new(0xC0DE_C500_0042_u64)
  schema = Arrow::Schema.new([
    Arrow::Field.new("const_i64", Arrow::DataType.int64, nullable: false),
    Arrow::Field.new("const_null", Arrow::DataType.int32, nullable: true),
    Arrow::Field.new("for_bp_i64", Arrow::DataType.int64, nullable: false),
    Arrow::Field.new("for_bp_null", Arrow::DataType.int64, nullable: true),
    Arrow::Field.new("delta_u32", Arrow::DataType.uint32, nullable: false),
    Arrow::Field.new("runend_i32", Arrow::DataType.int32, nullable: false),
    Arrow::Field.new("fl_rle_i64", Arrow::DataType.int64, nullable: true),
    Arrow::Field.new("runend_bool", Arrow::DataType.boolean, nullable: false),
    Arrow::Field.new("alp_f64", Arrow::DataType.float64, nullable: true),
    Arrow::Field.new("alp_f32", Arrow::DataType.float32, nullable: false),
    Arrow::Field.new("dict_str", Arrow::DataType.utf8_view, nullable: true),
    Arrow::Field.new("fsst_str", Arrow::DataType.utf8_view, nullable: true),
    Arrow::Field.new("zstd_str", Arrow::DataType.utf8_view, nullable: true),
  ])

  const_i64 = Array(Int64).new(n, 987_654_321_i64)
  const_null = Array(Int32?).new(n, nil)

  # FOR + BitPacked: narrow range around huge base (non-monotonic so Delta won't beat FOR)
  for_bp_i64 = Array(Int64).new(n) { 5_000_000_000_i64 + (rng.next_u64 % 256_u64).to_i64 }
  for_bp_null = Array(Int64?).new(n) { |i| i % 23 == 0 ? nil : (8_000_000_000_i64 + (rng.next_u64 % 64_u64).to_i64) }

  # Delta: strictly monotonic with large overall span (so FOR needs many bits, Delta needs ~4 bits!)
  cur_d = 1000_u32
  delta_u32 = Array(UInt32).new(n) do
    cur_d += (1_u32 + (rng.next_u64 % 12_u64).to_u32)
    cur_d
  end

  # RunEnd (non-null): long runs of 256 identical values
  runend_i32 = Array(Int32).new(n) { |i| (i // 256) * 1000 - 4000 }

  # FastLanes RLE (nullable!): long runs of 128 identical values with sparse nulls
  fl_rle_i64 = Array(Int64?).new(n) do |i|
    if i % 67 == 0
      nil
    else
      ((i // 128) * 5000 + 100).to_i64
    end
  end

  # RunEnd bool
  runend_bool = Array(Bool).new(n) { |i| ((i // 300) % 2) == 0 }

  # ALP f64 & f32 (2-decimal numbers)
  alp_f64 = Array(Float64?).new(n) do |i|
    if i % 31 == 0
      nil
    else
      ((rng.next_u64 % 500_000_u64).to_i64 - 250_000_i64).to_f64 / 100.0
    end
  end
  alp_f32 = Array(Float32).new(n) do
    ((rng.next_u64 % 50_000_u64).to_i32 - 25_000).to_f32 / 100.0_f32
  end

  # Low-cardinality dict string
  regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-south-1", "sa-east-1"]
  dict_str = Array(String?).new(n) { |i| i % 17 == 0 ? nil : regions[i % regions.size] }

  # High-cardinality repetitive structured strings -> FSST
  fsst_str = Array(String?).new(n) do |i|
    if i % 43 == 0
      nil
    else
      "https://telemetry.example.dev/v1/org-#{i % 997}/service-payment-gateway/trace-#{i}-span-#{rng.next_u64 % 999999}"
    end
  end

  # Very long compressible JSON-like strings with high distinctness -> Zstd (in Compact if FSST skipped, or FSST)
  # Also test high-entropy-prefix + long repetitive tail to trigger Zstd in Compact!
  zstd_str = Array(String?).new(n) do |i|
    if i % 51 == 0
      nil
    else
      "rec_#{i}_#{rng.next_u64.to_s(16)}_payload_" + ("abcdef0123456789" * 6)
    end
  end

  batch = Arrow::RecordBatch.new(schema, [
    Arrow::Int64Array.from_values(const_i64, pool: pool),
    Arrow::Int32Array.from_nullable(const_null, pool: pool),
    Arrow::Int64Array.from_values(for_bp_i64, pool: pool),
    Arrow::Int64Array.from_nullable(for_bp_null, pool: pool),
    Arrow::UInt32Array.from_values(delta_u32, pool: pool),
    Arrow::Int32Array.from_values(runend_i32, pool: pool),
    Arrow::Int64Array.from_nullable(fl_rle_i64, pool: pool),
    Arrow::BooleanArray.from_values(runend_bool, pool: pool),
    Arrow::Float64Array.from_nullable(alp_f64, pool: pool),
    Arrow::Float32Array.from_values(alp_f32, pool: pool),
    Arrow::Utf8ViewArray.from_nullable(dict_str, pool: pool),
    Arrow::Utf8ViewArray.from_nullable(fsst_str, pool: pool),
    Arrow::Utf8ViewArray.from_nullable(zstd_str, pool: pool),
  ] of Arrow::ColumnArray)

  {schema, batch}
end

def build_q_nested_batch(n : Int32, pool : Arrow::MemoryPool) : {Arrow::Schema, Arrow::RecordBatch}
  struct_dt = Arrow::DataType.struct_type([
    {"code", Arrow::DataType.int32},
    {"label", Arrow::DataType.utf8_view},
  ])
  schema = Arrow::Schema.new([
    Arrow::Field.new("id", Arrow::DataType.int32, nullable: false),
    Arrow::Field.new("meta", struct_dt, nullable: true),
    Arrow::Field.new("nums", Arrow::DataType.list(Arrow::DataType.int64), nullable: true),
    Arrow::Field.new("tags", Arrow::DataType.list(Arrow::DataType.utf8_view), nullable: true),
  ])

  ids = Array(Int32).new(n) { |i| i }
  codes = Array(Int32?).new(n) { |i| (i % 7 == 0 || i % 5 == 0) ? nil : (200 + (i % 300)) }
  labels = Array(String?).new(n) { |i| (i % 7 == 0 || i % 11 == 0) ? nil : "lbl_#{i % 13}" }
  s_valid = Array(Bool).new(n) { |i| i % 7 != 0 }
  s_bmp = Arrow::ValidityBitmap.from_bools(s_valid, pool: pool)
  s_arr = Arrow::StructArray.new(
    ["code", "label"],
    [
      Arrow::Int32Array.from_nullable(codes, pool: pool),
      Arrow::Utf8ViewArray.from_nullable(labels, pool: pool),
    ] of Arrow::ColumnArray,
    n,
    s_bmp,
    struct_dt,
  )

  num_lists = Array(Array(Int64)?).new(n) do |i|
    if i % 8 == 0
      nil
    elsif i % 6 == 0
      [] of Int64
    else
      Array(Int64).new((i % 4) + 1) { |k| i.to_i64 * 100_i64 + k.to_i64 }
    end
  end

  tag_lists = Array(Array(String)?).new(n) do |i|
    if i % 9 == 0
      nil
    elsif i % 5 == 0
      [] of String
    else
      Array(String).new((i % 3) + 1) { |k| "t#{i % 7}_#{k}" }
    end
  end

  batch = Arrow::RecordBatch.new(schema, [
    Arrow::Int32Array.from_values(ids, pool: pool),
    s_arr,
    Arrow::ListArray.from_int64_lists(num_lists, pool: pool),
    Arrow::ListArray.from_utf8_lists(tag_lists, pool: pool),
  ] of Arrow::ColumnArray)

  {schema, batch}
end

def build_q_zoned_batches(chunk_sizes : Array(Int32), pool : Arrow::MemoryPool) : {Arrow::Schema, Array(Arrow::RecordBatch)}
  schema = Arrow::Schema.new([
    Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
    Arrow::Field.new("bucket", Arrow::DataType.utf8_view, nullable: false),
    Arrow::Field.new("score", Arrow::DataType.float64, nullable: false),
    Arrow::Field.new("opt_val", Arrow::DataType.int32, nullable: true),
  ])

  batches = [] of Arrow::RecordBatch
  row_offset = 0_i64
  chunk_sizes.each_with_index do |sz, ci|
    ids = Array(Int64).new(sz) { |j| row_offset + j.to_i64 }
    buckets = Array(String).new(sz, "chunk_#{ci}")
    scores = Array(Float64).new(sz) { |j| ci.to_f64 * 100.0 + (j % 50).to_f64 }
    opts = Array(Int32?).new(sz) do |j|
      if ci == 0
        nil
      elsif ci == 1
        (row_offset + j).to_i32
      else
        j % 3 == 0 ? nil : (row_offset + j).to_i32
      end
    end
    batches << Arrow::RecordBatch.new(schema, [
      Arrow::Int64Array.from_values(ids, pool: pool),
      Arrow::Utf8ViewArray.from_values(buckets, pool: pool),
      Arrow::Float64Array.from_values(scores, pool: pool),
      Arrow::Int32Array.from_nullable(opts, pool: pool),
    ] of Arrow::ColumnArray)
    row_offset += sz.to_i64
  end

  {schema, batches}
end

runner = InteropRunner.new
tmp_root = "/tmp/arrow_vortex_interop_#{Process.pid}"
from_rs_dir = File.join(tmp_root, "from_rs")
from_cr_dir = File.join(tmp_root, "from_cr")
Dir.mkdir_p(from_rs_dir)
Dir.mkdir_p(from_cr_dir)

begin
  puts "=== Arrow-Vortex <-> Upstream vortex-rs (0.77.0) Bidirectional Interop ==="
  puts ""

  runner.section("Build upstream vortex-rs Rust helper (cargo build --release)") do
    run_cmd("cargo", ["build", "--release"], chdir: VORTEX_RS_DIR)
    runner.assert(File.exists?(RUST_BIN), "Rust binary missing at #{RUST_BIN}")
  end

  puts ""
  puts "--- Direction 1: upstream vortex-rs -> arrow-vortex ---"

  runner.section("vortex-rs generate diverse .vortex test corpus") do
    cmd_out = run_cmd(RUST_BIN, ["generate", from_rs_dir])
    puts ""
    print cmd_out
    print "         "
  end

  rs_files = Dir.glob(File.join(from_rs_dir, "*.vortex")).sort
  runner.assert(rs_files.size >= 10, "Expected >= 10 generated vortex files, found #{rs_files.size}")

  rs_decoded_encodings = Set(String).new
  rs_decoded_layouts = Set(String).new

  rs_files.each do |vtx_path|
    base = File.basename(vtx_path, ".vortex")
    expected_path = File.join(from_rs_dir, "#{base}.expected.json")
    expected = JSON.parse(File.read(expected_path))

    runner.section("Read #{base}.vortex via Reader (full, projected, slice, take)") do
      with_checked_pool do |pool|
        # 1. Low-level Reader full scan
        File.open(vtx_path, "rb") do |io|
          meta = Arrow::Vortex::Reader.read_metadata(io)
          meta.footer.array_specs.each { |e| rs_decoded_encodings << e }
          meta.footer.layout_specs.each { |l| rs_decoded_layouts << l }
          runner.assert_eq(meta.num_rows, expected["row_count"].as_i64, "footer num_rows")
          all_cols = (0...meta.schema.size).to_a
          batch = Arrow::Vortex::Reader.read_range(io, meta, 0_i64, meta.num_rows, all_cols, pool)
          begin
            verify_batch_matches_expected(batch, expected, "Reader.read_range(#{base})")
          ensure
            batch.release
          end
        end

        # 2. LocalObjectStore Reader (projected scan, slice, take)
        store = ObjectStore::LocalObjectStore.new(from_rs_dir)
        meta = Arrow::Vortex::Reader.read_metadata(store, "#{base}.vortex")

        # Projected scan (first & last column)
        if meta.schema.size >= 2
          proj = [0, meta.schema.size - 1]
          proj_batch = Arrow::Vortex::Reader.with_store_io(store, "#{base}.vortex") do |io|
            Arrow::Vortex::Reader.read_range(io, meta, 0_i64, meta.num_rows, proj, pool)
          end
          begin
            runner.assert_eq(proj_batch.row_count, expected["row_count"].as_i, "projected row count")
            runner.assert_eq(proj_batch.column_count, 2, "projected column count")
          ensure
            proj_batch.release
          end
        end

        # Random-access slice + point lookup
        rc = expected["row_count"].as_i
        if rc >= 20
          slice_start = rc // 3
          slice_len = 13
          sl = Arrow::Vortex::Reader.with_store_io(store, "#{base}.vortex") do |io|
            Arrow::Vortex::Reader.read_slice(io, meta, slice_start.to_i64, slice_len.to_i64, pool)
          end
          begin
            runner.assert_eq(sl.row_count, slice_len, "read_slice row_count")
            exp_cols = expected["columns"].as_a
            exp_rows = expected["rows"].as_a
            slice_len.times do |j|
              exp_row = exp_rows[slice_start + j].as_a
              sl.column_count.times do |c|
                av = cell_to_json_any(sl[c], j)
                ev = exp_row[c]
                unless json_values_match?(av, ev, exp_cols[c]["type"].as_s)
                  raise "read_slice mismatch at row=#{slice_start + j}, col=#{exp_cols[c]["name"].as_s}: got #{av.to_json}, expected #{ev.to_json}"
                end
              end
            end
          ensure
            sl.release
          end

          pick = [0_i64, (rc // 2).to_i64, (rc - 1).to_i64]
          tk = Arrow::Vortex::Reader.with_store_io(store, "#{base}.vortex") do |io|
            Arrow::Vortex::Reader.take_rows(io, meta, pick, pool)
          end
          begin
            runner.assert_eq(tk.row_count, pick.size, "take_rows row_count")
            exp_cols = expected["columns"].as_a
            exp_rows = expected["rows"].as_a
            pick.each_with_index do |orig_r, j|
              exp_row = exp_rows[orig_r.to_i].as_a
              tk.column_count.times do |c|
                av = cell_to_json_any(tk[c], j)
                ev = exp_row[c]
                unless json_values_match?(av, ev, exp_cols[c]["type"].as_s)
                  raise "take_rows mismatch at row=#{orig_r}, col=#{exp_cols[c]["name"].as_s}: got #{av.to_json}, expected #{ev.to_json}"
                end
              end
            end
          ensure
            tk.release
          end
        end
      end
    end
  end

  # Explicit zone-map filter pruning verification on vortex-rs's zoned multichunk file!
  runner.section("Zone-map pruning on vortex-rs 10_zoned_multichunk.vortex (>, <, IS NULL, IS NOT NULL)") do
    with_checked_pool do |pool|
      store = ObjectStore::LocalObjectStore.new(from_rs_dir)
      path = "10_zoned_multichunk.vortex"
      meta = Arrow::Vortex::Reader.read_metadata(store, path)

      runner.assert(meta.footer.layout_specs.includes?(Arrow::Vortex::LAYOUT_ZONED),
        "Expected vortex.zoned in vortex-rs layout_specs: #{meta.footer.layout_specs.inspect}")
      runner.assert(meta.num_chunks >= 8,
        "Expected >= 8 chunks in 10_zoned_multichunk, got #{meta.num_chunks}")

      # Query 1: id > 3583 -> only zone 7 (rows 3584..4095, 512 rows), 7 chunks pruned!
      active1, pruned1 = Arrow::Vortex::Reader.prune_chunks_cached(store, path, meta, meta.schema, [Arrow::Vortex::ZonePredicate.gt("id", 3583_i64)], pool)
      runner.assert_eq(pruned1, 7, "Expected pruned=7 for id > 3583")
      runner.assert_eq(active1.size, 1, "Expected 1 active chunk for id > 3583")

      # Query 2: score < 100.0 -> only zone 0 (512 rows), 7 chunks pruned!
      active2, pruned2 = Arrow::Vortex::Reader.prune_chunks_cached(store, path, meta, meta.schema, [Arrow::Vortex::ZonePredicate.lt("score", 100.0)], pool)
      runner.assert_eq(pruned2, 7, "Expected pruned=7 for score < 100.0")
      runner.assert_eq(active2.size, 1, "Expected 1 active chunk for score < 100.0")

      # Query 3: opt_val IS NULL -> zones 1 and 5 have 0 nulls and MUST be pruned!
      active3, pruned3 = Arrow::Vortex::Reader.prune_chunks_cached(store, path, meta, meta.schema, [Arrow::Vortex::ZonePredicate.is_null("opt_val")], pool)
      runner.assert_eq(pruned3, 2, "Expected pruned=2 for opt_val IS NULL")
      runner.assert_eq(active3.size, 6, "Expected 6 active chunks for opt_val IS NULL")

      # Query 4: opt_val IS NOT NULL -> zones 0 and 4 are all-null and MUST be pruned!
      active4, pruned4 = Arrow::Vortex::Reader.prune_chunks_cached(store, path, meta, meta.schema, [Arrow::Vortex::ZonePredicate.is_not_null("opt_val")], pool)
      runner.assert_eq(pruned4, 2, "Expected pruned=2 for opt_val IS NOT NULL")
      runner.assert_eq(active4.size, 6, "Expected 6 active chunks for opt_val IS NOT NULL")
    end
  end

  puts ""
  puts "--- Direction 2: arrow-vortex -> upstream vortex-rs ---"

  exercised_encodings = Set(String).new
  exercised_layouts = Set(String).new

  write_and_verify = ->(name : String, schema : Arrow::Schema, batches : Array(Arrow::RecordBatch), opts : Arrow::Vortex::WriterOptions, filter_checks : Array(Hash(String, JSON::Any)), pool : Arrow::MemoryPool) {
    vtx_path = File.join(from_cr_dir, "#{name}.vortex")
    json_path = File.join(from_cr_dir, "#{name}.expected.json")

    write_expected_json(json_path, name, schema, batches, filter_checks)

    File.open(vtx_path, "wb") do |io|
      Arrow::Vortex::Writer.write_batches(schema, batches, io, opts, pool: pool)
    end

    # Inspect metadata emitted by arrow-vortex
    File.open(vtx_path, "rb") do |io|
      meta = Arrow::Vortex::Reader.read_metadata(io)
      meta.footer.array_specs.each { |e| exercised_encodings << e }
      meta.footer.layout_specs.each { |l| exercised_layouts << l }
    end

    # Verify with upstream vortex-rs!
    verify_out = run_cmd(RUST_BIN, ["verify", vtx_path, json_path])
    verify_out.strip
  }

  runner.section("Write & verify q_01_primitives_canonical (Canonical + zone maps)") do
    with_checked_pool do |pool|
      schema, batch = build_q_primitives_batch(512, pool)
      begin
        opts = Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Canonical, write_zone_maps: true)
        write_and_verify.call("q_01_primitives_canonical", schema, [batch], opts, [] of Hash(String, JSON::Any), pool)
      ensure
        batch.release
      end
    end
  end

  runner.section("Write & verify q_02_primitives_auto (Auto + zone maps)") do
    with_checked_pool do |pool|
      schema, batch = build_q_primitives_batch(1024, pool)
      begin
        opts = Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Auto, write_zone_maps: true)
        write_and_verify.call("q_02_primitives_auto", schema, [batch], opts, [] of Hash(String, JSON::Any), pool)
      ensure
        batch.release
      end
    end
  end

  runner.section("Write & verify q_03_all_codecs_auto (Auto cascading codecs)") do
    with_checked_pool do |pool|
      schema, batch = build_q_all_codecs_batch(2048, pool)
      begin
        opts = Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Auto, write_zone_maps: true)
        write_and_verify.call("q_03_all_codecs_auto", schema, [batch], opts, [] of Hash(String, JSON::Any), pool)
      ensure
        batch.release
      end
    end
  end

  runner.section("Write & verify q_04_all_codecs_compact (Compact cascading codecs + Zstd)") do
    with_checked_pool do |pool|
      schema, batch = build_q_all_codecs_batch(4096, pool)
      begin
        opts = Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Compact, write_zone_maps: true)
        write_and_verify.call("q_04_all_codecs_compact", schema, [batch], opts, [] of Hash(String, JSON::Any), pool)
      ensure
        batch.release
      end
    end
  end

  runner.section("Write & verify q_05_nested_struct_list_canonical (Struct + List Canonical)") do
    with_checked_pool do |pool|
      schema, batch = build_q_nested_batch(256, pool)
      begin
        opts = Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Canonical, write_zone_maps: true)
        write_and_verify.call("q_05_nested_struct_list_canonical", schema, [batch], opts, [] of Hash(String, JSON::Any), pool)
      ensure
        batch.release
      end
    end
  end

  runner.section("Write & verify q_06_nested_struct_list_auto (Struct + List Auto)") do
    with_checked_pool do |pool|
      schema, batch = build_q_nested_batch(512, pool)
      begin
        opts = Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Auto, write_zone_maps: true)
        write_and_verify.call("q_06_nested_struct_list_auto", schema, [batch], opts, [] of Hash(String, JSON::Any), pool)
      ensure
        batch.release
      end
    end
  end

  runner.section("Write & verify q_07_zoned_multichunk_auto (4x512 chunks + vortex.zoned + RS filter checks)") do
    with_checked_pool do |pool|
      schema, batches = build_q_zoned_batches([512, 512, 512, 512], pool)
      begin
        opts = Arrow::Vortex::WriterOptions.new(chunk_rows: 512, strategy: Arrow::Vortex::CompressionStrategy::Auto, write_zone_maps: true)
        fchecks = [
          {"col" => JSON::Any.new("id"), "op" => JSON::Any.new("gt"), "value" => JSON::Any.new(1535_i64), "expected_rows" => JSON::Any.new(512_i64)},
          {"col" => JSON::Any.new("score"), "op" => JSON::Any.new("lt"), "value" => JSON::Any.new(100.0), "expected_rows" => JSON::Any.new(512_i64)},
        ]
        write_and_verify.call("q_07_zoned_multichunk_auto", schema, batches, opts, fchecks, pool)
      ensure
        batches.each(&.release)
      end
    end
  end

  runner.section("Write & verify q_08_zoned_non_uniform_compact (Non-uniform 300/500/200 chunks + Compact)") do
    with_checked_pool do |pool|
      schema, batches = build_q_zoned_batches([300, 500, 200], pool)
      begin
        opts = Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Compact, write_zone_maps: true)
        fchecks = [
          {"col" => JSON::Any.new("id"), "op" => JSON::Any.new("gt"), "value" => JSON::Any.new(799_i64), "expected_rows" => JSON::Any.new(200_i64)},
        ]
        write_and_verify.call("q_08_zoned_non_uniform_compact", schema, batches, opts, fchecks, pool)
      ensure
        batches.each(&.release)
      end
    end
  end

  runner.section("Write & verify q_09_no_zonemaps_canonical (write_zone_maps=false)") do
    with_checked_pool do |pool|
      schema, batch = build_q_primitives_batch(128, pool)
      begin
        opts = Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Canonical, write_zone_maps: false)
        write_and_verify.call("q_09_no_zonemaps_canonical", schema, [batch], opts, [] of Hash(String, JSON::Any), pool)
      ensure
        batch.release
      end
    end
  end

  # Dedicated Zstd-strings test (high-entropy strings that FSST rejects, forcing Compact -> Zstd)
  runner.section("Write & verify q_10_zstd_strings_compact (Force vortex.zstd encoding)") do
    with_checked_pool do |pool|
      rng = DetRng.new(0x7777_8888_9999_AAAA_u64)
      n = 1024
      # Mix of 200+ distinct bytes / long structured JSON records so FSST doesn't compress as much or triggers Zstd
      schema = Arrow::Schema.new([
        Arrow::Field.new("doc", Arrow::DataType.utf8_view, nullable: true),
      ])
      # Long strings with repeating blocks separated by unique IDs — very Zstd friendly
      docs = Array(String?).new(n) do |i|
        if i % 37 == 0
          nil
        else
          String.build do |s|
            s << "{\"id\":" << i << ",\"nonce\":" << rng.next_u64 << ",\"data\":\""
            64.times { |k| s << ((33 + ((i + k) % 90)).chr) }
            s << "\"}"
          end
        end
      end
      batch = Arrow::RecordBatch.new(schema, [
        Arrow::Utf8ViewArray.from_nullable(docs, pool: pool),
      ] of Arrow::ColumnArray)
      begin
        opts = Arrow::Vortex::WriterOptions.new(strategy: Arrow::Vortex::CompressionStrategy::Compact, write_zone_maps: true)
        write_and_verify.call("q_10_zstd_strings_compact", schema, [batch], opts, [] of Hash(String, JSON::Any), pool)
      ensure
        batch.release
      end
    end
  end

  puts ""
  puts "Direction 1 decoded layouts  : #{rs_decoded_layouts.to_a.sort.join(", ")}"
  puts "Direction 1 decoded encodings: #{rs_decoded_encodings.to_a.sort.join(", ")}"
  puts "Direction 2 emitted layouts  : #{exercised_layouts.to_a.sort.join(", ")}"
  puts "Direction 2 emitted encodings: #{exercised_encodings.to_a.sort.join(", ")}"
  puts ""
  puts "=== SUMMARY: #{runner.passed} PASSED, #{runner.failed} FAILED ==="
  unless runner.failures.empty?
    puts "Failures:"
    runner.failures.each { |f| puts "  - #{f}" }
  end
ensure
  FileUtils.rm_rf(tmp_root) if Dir.exists?(tmp_root)
end

exit(runner.failed == 0 ? 0 : 1)

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use arrow_array::builder::{
    BooleanBuilder, Float32Builder, Float64Builder, Int32Builder, Int64Builder, ListBuilder,
    StringBuilder, StructBuilder, TimestampMicrosecondBuilder, UInt64Builder,
};
use arrow_array::{
    Array, ArrayRef as ArrowArrayRef, BooleanArray, Date32Array, Float32Array, Float64Array,
    Int16Array, Int32Array, Int64Array, Int8Array, LargeListArray, LargeStringArray, ListArray,
    RecordBatch, StringArray, StringViewArray, StructArray as ArrowStructArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray, UInt16Array, UInt32Array, UInt64Array, UInt8Array,
};
use arrow_schema::{DataType, Field, Fields, Schema, TimeUnit};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use vortex::array::arrow::ArrowSessionExt;
use vortex::array::expr::{get_item, gt, lit, lt, root};
use vortex::array::stream::ArrayStreamExt;
use vortex::array::{ArrayRef, VortexSessionExecute};
use vortex::file::{OpenOptionsSessionExt, WriteOptionsSessionExt, WriteStrategyBuilder};
use vortex::session::VortexSession;
use vortex::VortexSessionDefault;
use vortex_btrblocks::BtrBlocksCompressorBuilder;

#[derive(Debug, Serialize, Deserialize)]
struct ColumnSpec {
    name: String,
    #[serde(rename = "type")]
    col_type: String,
}

#[derive(Debug, Serialize, Deserialize, Default)]
struct FilterCheck {
    col: String,
    op: String,
    value: Value,
    expected_rows: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct ExpectedDataset {
    name: String,
    row_count: usize,
    columns: Vec<ColumnSpec>,
    rows: Vec<Vec<Value>>,
    #[serde(default)]
    filter_checks: Vec<FilterCheck>,
}

// Deterministic PRNG (xorshift64*) so generated datasets are 100% reproducible.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
}

fn arrow_type_tag(dt: &DataType) -> String {
    match dt {
        DataType::Null => "null".to_string(),
        DataType::Boolean => "boolean".to_string(),
        DataType::Int8 => "int8".to_string(),
        DataType::Int16 => "int16".to_string(),
        DataType::Int32 => "int32".to_string(),
        DataType::Int64 => "int64".to_string(),
        DataType::UInt8 => "uint8".to_string(),
        DataType::UInt16 => "uint16".to_string(),
        DataType::UInt32 => "uint32".to_string(),
        DataType::UInt64 => "uint64".to_string(),
        DataType::Float32 => "float32".to_string(),
        DataType::Float64 => "float64".to_string(),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => "utf8".to_string(),
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => "binary".to_string(),
        DataType::Date32 => "date32".to_string(),
        DataType::Timestamp(TimeUnit::Second, _) => "timestamp_s".to_string(),
        DataType::Timestamp(TimeUnit::Millisecond, _) => "timestamp_ms".to_string(),
        DataType::Timestamp(TimeUnit::Microsecond, _) => "timestamp_us".to_string(),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => "timestamp_ns".to_string(),
        DataType::Struct(_) => "struct".to_string(),
        DataType::List(_) | DataType::LargeList(_) | DataType::ListView(_) | DataType::LargeListView(_) => {
            "list".to_string()
        }
        other => format!("{other:?}"),
    }
}

fn arrow_cell_to_json(arr: &dyn Array, row: usize) -> Result<Value> {
    if arr.is_null(row) {
        return Ok(Value::Null);
    }
    match arr.data_type() {
        DataType::Null => Ok(Value::Null),
        DataType::Boolean => {
            let a = arr.as_any().downcast_ref::<BooleanArray>().unwrap();
            Ok(Value::Bool(a.value(row)))
        }
        DataType::Int8 => {
            let a = arr.as_any().downcast_ref::<Int8Array>().unwrap();
            Ok(json!(a.value(row)))
        }
        DataType::Int16 => {
            let a = arr.as_any().downcast_ref::<Int16Array>().unwrap();
            Ok(json!(a.value(row)))
        }
        DataType::Int32 => {
            let a = arr.as_any().downcast_ref::<Int32Array>().unwrap();
            Ok(json!(a.value(row)))
        }
        DataType::Int64 => {
            let a = arr.as_any().downcast_ref::<Int64Array>().unwrap();
            Ok(json!(a.value(row)))
        }
        DataType::UInt8 => {
            let a = arr.as_any().downcast_ref::<UInt8Array>().unwrap();
            Ok(json!(a.value(row)))
        }
        DataType::UInt16 => {
            let a = arr.as_any().downcast_ref::<UInt16Array>().unwrap();
            Ok(json!(a.value(row)))
        }
        DataType::UInt32 => {
            let a = arr.as_any().downcast_ref::<UInt32Array>().unwrap();
            Ok(json!(a.value(row)))
        }
        DataType::UInt64 => {
            // Serialize UInt64 as decimal string to avoid Int64 overflow in JSON parsers.
            let a = arr.as_any().downcast_ref::<UInt64Array>().unwrap();
            Ok(Value::String(a.value(row).to_string()))
        }
        DataType::Float32 => {
            let a = arr.as_any().downcast_ref::<Float32Array>().unwrap();
            let v = a.value(row);
            Ok(json!(v as f64))
        }
        DataType::Float64 => {
            let a = arr.as_any().downcast_ref::<Float64Array>().unwrap();
            Ok(json!(a.value(row)))
        }
        DataType::Utf8 => {
            let a = arr.as_any().downcast_ref::<StringArray>().unwrap();
            Ok(Value::String(a.value(row).to_string()))
        }
        DataType::LargeUtf8 => {
            let a = arr.as_any().downcast_ref::<LargeStringArray>().unwrap();
            Ok(Value::String(a.value(row).to_string()))
        }
        DataType::Utf8View => {
            let a = arr.as_any().downcast_ref::<StringViewArray>().unwrap();
            Ok(Value::String(a.value(row).to_string()))
        }
        DataType::Date32 => {
            let a = arr.as_any().downcast_ref::<Date32Array>().unwrap();
            Ok(json!(a.value(row)))
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            let a = arr.as_any().downcast_ref::<TimestampSecondArray>().unwrap();
            Ok(json!(a.value(row)))
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            let a = arr.as_any().downcast_ref::<TimestampMillisecondArray>().unwrap();
            Ok(json!(a.value(row)))
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            let a = arr.as_any().downcast_ref::<TimestampMicrosecondArray>().unwrap();
            Ok(json!(a.value(row)))
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            let a = arr.as_any().downcast_ref::<TimestampNanosecondArray>().unwrap();
            Ok(json!(a.value(row)))
        }
        DataType::Struct(fields) => {
            let a = arr.as_any().downcast_ref::<ArrowStructArray>().unwrap();
            let mut map = serde_json::Map::new();
            for (fi, field) in fields.iter().enumerate() {
                let val = arrow_cell_to_json(a.column(fi).as_ref(), row)?;
                map.insert(field.name().clone(), val);
            }
            Ok(Value::Object(map))
        }
        DataType::List(_) => {
            let a = arr.as_any().downcast_ref::<ListArray>().unwrap();
            let sub = a.value(row);
            let mut items = Vec::with_capacity(sub.len());
            for i in 0..sub.len() {
                items.push(arrow_cell_to_json(sub.as_ref(), i)?);
            }
            Ok(Value::Array(items))
        }
        DataType::LargeList(_) => {
            let a = arr.as_any().downcast_ref::<LargeListArray>().unwrap();
            let sub = a.value(row);
            let mut items = Vec::with_capacity(sub.len());
            for i in 0..sub.len() {
                items.push(arrow_cell_to_json(sub.as_ref(), i)?);
            }
            Ok(Value::Array(items))
        }
        DataType::ListView(_) => {
            let a = arr
                .as_any()
                .downcast_ref::<arrow_array::ListViewArray>()
                .unwrap();
            let sub = a.value(row);
            let mut items = Vec::with_capacity(sub.len());
            for i in 0..sub.len() {
                items.push(arrow_cell_to_json(sub.as_ref(), i)?);
            }
            Ok(Value::Array(items))
        }
        DataType::LargeListView(_) => {
            let a = arr
                .as_any()
                .downcast_ref::<arrow_array::LargeListViewArray>()
                .unwrap();
            let sub = a.value(row);
            let mut items = Vec::with_capacity(sub.len());
            for i in 0..sub.len() {
                items.push(arrow_cell_to_json(sub.as_ref(), i)?);
            }
            Ok(Value::Array(items))
        }
        other => bail!("Unsupported Arrow data type in JSON conversion: {other:?}"),
    }
}

fn batch_to_expected(name: &str, batch: &RecordBatch, filter_checks: Vec<FilterCheck>) -> Result<ExpectedDataset> {
    let schema = batch.schema();
    let columns: Vec<ColumnSpec> = schema
        .fields()
        .iter()
        .map(|f| ColumnSpec {
            name: f.name().clone(),
            col_type: arrow_type_tag(f.data_type()),
        })
        .collect();

    let mut rows = Vec::with_capacity(batch.num_rows());
    for r in 0..batch.num_rows() {
        let mut row = Vec::with_capacity(batch.num_columns());
        for c in 0..batch.num_columns() {
            row.push(arrow_cell_to_json(batch.column(c).as_ref(), r)?);
        }
        rows.push(row);
    }

    Ok(ExpectedDataset {
        name: name.to_string(),
        row_count: batch.num_rows(),
        columns,
        rows,
        filter_checks,
    })
}

async fn write_vortex_file(
    session: &VortexSession,
    dir: &Path,
    name: &str,
    batch: RecordBatch,
    compact: bool,
    row_block_size: Option<usize>,
    filter_checks: Vec<FilterCheck>,
) -> Result<()> {
    let expected = batch_to_expected(name, &batch, filter_checks)?;
    let schema = batch.schema();
    let vtx_array = session.arrow().from_arrow_record_batch(batch, schema.as_ref())?;

    let mut builder = WriteStrategyBuilder::default();
    if compact {
        builder = builder.with_btrblocks_builder(BtrBlocksCompressorBuilder::default().with_compact());
    }
    if let Some(rbs) = row_block_size {
        builder = builder.with_row_block_size(rbs);
    }

    let vtx_path = dir.join(format!("{name}.vortex"));
    let json_path = dir.join(format!("{name}.expected.json"));

    let mut file = tokio::fs::File::create(&vtx_path).await?;
    session
        .write_options()
        .with_strategy(builder.build())
        .write(&mut file, vtx_array.to_array_stream())
        .await?;

    let json_bytes = serde_json::to_vec(&expected)?;
    fs::write(&json_path, json_bytes)?;

    let opened = session.open_options().open_path(&vtx_path).await?;
    println!(
        "  [GEN] {:30} rows={:<5} bytes={:<7} segments={} root_layout={}",
        name,
        expected.row_count,
        fs::metadata(&vtx_path)?.len(),
        opened.footer().segment_map().len(),
        opened.footer().layout().encoding_id()
    );
    Ok(())
}

fn build_primitives_batch(n: usize, seed: u64) -> Result<RecordBatch> {
    let mut rng = Rng::new(seed);
    let mut i32_b = Int32Builder::with_capacity(n);
    let mut i64_b = Int64Builder::with_capacity(n);
    let mut u64_b = UInt64Builder::with_capacity(n);
    let mut f32_b = Float32Builder::with_capacity(n);
    let mut f64_b = Float64Builder::with_capacity(n);

    for i in 0..n {
        if i % 11 == 0 {
            i32_b.append_null();
        } else {
            let v = match i {
                1 => i32::MIN,
                2 => i32::MAX,
                3 => 0,
                4 => -1,
                _ => ((rng.next_u64() % 200_000) as i32) - 100_000,
            };
            i32_b.append_value(v);
        }

        if i % 13 == 0 {
            i64_b.append_null();
        } else {
            let v = match i {
                1 => i64::MIN,
                2 => i64::MAX,
                3 => 0,
                _ => (rng.next_u64() as i64) / 1000,
            };
            i64_b.append_value(v);
        }

        if i % 17 == 0 {
            u64_b.append_null();
        } else {
            let v = match i {
                1 => 0u64,
                2 => u64::MAX,
                3 => (i64::MAX as u64) + 42,
                _ => rng.next_u64(),
            };
            u64_b.append_value(v);
        }

        if i % 19 == 0 {
            f32_b.append_null();
        } else {
            let v = ((i as f32) * 0.25) - 125.5;
            f32_b.append_value(v);
        }

        if i % 23 == 0 {
            f64_b.append_null();
        } else {
            let v = ((rng.next_u64() % 1_000_000) as f64) / 1000.0 - 500.0;
            f64_b.append_value(v);
        }
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("i32_col", DataType::Int32, true),
        Field::new("i64_col", DataType::Int64, true),
        Field::new("u64_col", DataType::UInt64, true),
        Field::new("f32_col", DataType::Float32, true),
        Field::new("f64_col", DataType::Float64, true),
    ]));
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(i32_b.finish()),
            Arc::new(i64_b.finish()),
            Arc::new(u64_b.finish()),
            Arc::new(f32_b.finish()),
            Arc::new(f64_b.finish()),
        ],
    )?)
}

fn build_monotonic_batch(n: usize) -> Result<RecordBatch> {
    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
    let mut ts_b = TimestampMicrosecondBuilder::with_capacity(n);
    let mut seq_b = Int64Builder::with_capacity(n);
    let mut for_b = Int64Builder::with_capacity(n);
    let mut delta_b = Int32Builder::with_capacity(n);
    let mut zz_b = Int32Builder::with_capacity(n);

    let base_ts: i64 = 1_700_000_000_000_000;
    let mut cur_ts = base_ts;
    let mut cur_delta: i32 = 10_000;

    for i in 0..n {
        // Strictly monotonic timestamps (with occasional nulls)
        cur_ts += 1_000 + (rng.next_u64() % 500) as i64;
        if i % 97 == 0 {
            ts_b.append_null();
        } else {
            ts_b.append_value(cur_ts);
        }

        // Exact arithmetic sequence -> Sequence / FOR+BitPacked
        seq_b.append_value(1_000_000 + (i as i64) * 7);

        // Narrow positive range around large base -> FOR + BitPacked
        if i % 41 == 0 {
            for_b.append_null();
        } else {
            for_b.append_value(5_000_000_000 + (rng.next_u64() % 128) as i64);
        }

        // Monotonic small step -> Delta
        cur_delta += (rng.next_u64() % 15) as i32;
        delta_b.append_value(cur_delta);

        // Small signed values centered around 0 -> ZigZag + BitPacked
        if i % 31 == 0 {
            zz_b.append_null();
        } else {
            zz_b.append_value(((rng.next_u64() % 61) as i32) - 30);
        }
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("ts_us", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        Field::new("seq_i64", DataType::Int64, false),
        Field::new("for_i64", DataType::Int64, true),
        Field::new("delta_i32", DataType::Int32, false),
        Field::new("zigzag_i32", DataType::Int32, true),
    ]));
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(ts_b.finish()),
            Arc::new(seq_b.finish()),
            Arc::new(for_b.finish()),
            Arc::new(delta_b.finish()),
            Arc::new(zz_b.finish()),
        ],
    )?)
}

fn build_strings_batch(n: usize) -> Result<RecordBatch> {
    let mut rng = Rng::new(0xCAFE_BABE_1337_0001);
    let mut dict_b = StringBuilder::with_capacity(n, n * 12);
    let mut fsst_b = StringBuilder::with_capacity(n, n * 48);
    let mut entropy_b = StringBuilder::with_capacity(n, n * 32);

    let dict_vals = ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1", "", "日本語-utf8-🚀"];
    let prefixes = [
        "https://api.example.internal/v2/clusters/prod-east/partitions/",
        "https://api.example.internal/v2/clusters/prod-west/partitions/",
        "https://api.example.internal/v2/clusters/staging-eu/partitions/",
    ];
    let alphabet: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_";

    for i in 0..n {
        if i % 15 == 0 {
            dict_b.append_null();
        } else {
            dict_b.append_value(dict_vals[i % dict_vals.len()]);
        }

        if i % 29 == 0 {
            fsst_b.append_null();
        } else {
            let p = prefixes[i % prefixes.len()];
            fsst_b.append_value(format!("{p}shard-{:04}/segment-{:06}.vortex", i % 64, i));
        }

        if i % 37 == 0 {
            entropy_b.append_null();
        } else if i % 53 == 0 {
            entropy_b.append_value("");
        } else {
            let len = 8 + (rng.next_u64() % 28) as usize;
            let mut s = String::with_capacity(len);
            for _ in 0..len {
                let idx = (rng.next_u64() as usize) % alphabet.len();
                s.push(alphabet[idx] as char);
            }
            entropy_b.append_value(&s);
        }
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("low_card", DataType::Utf8, true),
        Field::new("fsst_urls", DataType::Utf8, true),
        Field::new("high_entropy", DataType::Utf8, true),
    ]));
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(dict_b.finish()),
            Arc::new(fsst_b.finish()),
            Arc::new(entropy_b.finish()),
        ],
    )?)
}

fn build_floats_batch(n: usize) -> Result<RecordBatch> {
    let mut rng = Rng::new(0xF10A_7000_0000_0007);
    let mut alp_f64_b = Float64Builder::with_capacity(n);
    let mut alp_f32_b = Float32Builder::with_capacity(n);
    let mut alprd_f64_b = Float64Builder::with_capacity(n);
    let mut sparse_f64_b = Float64Builder::with_capacity(n);

    for i in 0..n {
        // 2-decimal prices -> ALP
        if i % 25 == 0 {
            alp_f64_b.append_null();
        } else {
            let cents = (rng.next_u64() % 100_000) as i64 - 50_000;
            alp_f64_b.append_value((cents as f64) / 100.0);
        }

        // 2-decimal f32 -> ALP f32
        if i % 27 == 0 {
            alp_f32_b.append_null();
        } else {
            let cents = (rng.next_u64() % 20_000) as i32 - 10_000;
            alp_f32_b.append_value((cents as f32) / 100.0);
        }

        // High-precision non-decimal scientific floats -> ALPRD / Pco
        if i % 33 == 0 {
            alprd_f64_b.append_null();
        } else {
            let base = 100.0 + ((i as f64) * 0.001);
            let noise = ((rng.next_u64() as f64) / (u64::MAX as f64)) * 1e-6;
            alprd_f64_b.append_value(base + noise);
        }

        // Mostly-null sparse floats -> Sparse
        if i % 40 == 0 {
            sparse_f64_b.append_value((i as f64) * 1.125);
        } else {
            sparse_f64_b.append_null();
        }
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("alp_f64", DataType::Float64, true),
        Field::new("alp_f32", DataType::Float32, true),
        Field::new("alprd_f64", DataType::Float64, true),
        Field::new("sparse_f64", DataType::Float64, true),
    ]));
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(alp_f64_b.finish()),
            Arc::new(alp_f32_b.finish()),
            Arc::new(alprd_f64_b.finish()),
            Arc::new(sparse_f64_b.finish()),
        ],
    )?)
}

fn build_bools_const_runend_batch(n: usize) -> Result<RecordBatch> {
    let mut bool_b = BooleanBuilder::with_capacity(n);
    let mut const_i64_b = Int64Builder::with_capacity(n);
    let mut const_str_b = StringBuilder::with_capacity(n, n * 8);
    let mut all_null_b = Int32Builder::with_capacity(n);
    let mut rle_i32_b = Int32Builder::with_capacity(n);
    let mut rle_bool_b = BooleanBuilder::with_capacity(n);

    for i in 0..n {
        if i % 9 == 0 {
            bool_b.append_null();
        } else {
            bool_b.append_value((i % 3) != 0);
        }

        const_i64_b.append_value(424242);
        const_str_b.append_value("constant_tag");
        all_null_b.append_null();

        // Long runs of 128 identical values -> RunEnd / FastLanes RLE
        let run_idx = i / 128;
        if run_idx % 7 == 3 {
            rle_i32_b.append_null();
        } else {
            rle_i32_b.append_value((run_idx as i32) * 100 - 500);
        }
        rle_bool_b.append_value((i / 256) % 2 == 0);
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("bool_col", DataType::Boolean, true),
        Field::new("const_i64", DataType::Int64, false),
        Field::new("const_str", DataType::Utf8, false),
        Field::new("all_null_i32", DataType::Int32, true),
        Field::new("runend_i32", DataType::Int32, true),
        Field::new("runend_bool", DataType::Boolean, false),
    ]));
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(bool_b.finish()),
            Arc::new(const_i64_b.finish()),
            Arc::new(const_str_b.finish()),
            Arc::new(all_null_b.finish()),
            Arc::new(rle_i32_b.finish()),
            Arc::new(rle_bool_b.finish()),
        ],
    )?)
}

fn build_nested_batch(n: usize) -> Result<RecordBatch> {
    let mut id_b = Int32Builder::with_capacity(n);

    let struct_fields = Fields::from(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("label", DataType::Utf8, true),
    ]);
    let mut struct_b = StructBuilder::new(
        struct_fields.clone(),
        vec![
            Box::new(Int32Builder::with_capacity(n)),
            Box::new(StringBuilder::with_capacity(n, n * 10)),
        ],
    );

    let mut list_i64_b = ListBuilder::new(Int64Builder::new());
    let mut list_str_b = ListBuilder::new(StringBuilder::new());

    for i in 0..n {
        id_b.append_value(i as i32);

        if i % 7 == 0 {
            struct_b.field_builder::<Int32Builder>(0).unwrap().append_null();
            struct_b.field_builder::<StringBuilder>(1).unwrap().append_null();
            struct_b.append_null();
        } else {
            let x_b = struct_b.field_builder::<Int32Builder>(0).unwrap();
            if i % 5 == 0 {
                x_b.append_null();
            } else {
                x_b.append_value((i as i32) * 3 - 100);
            }
            let l_b = struct_b.field_builder::<StringBuilder>(1).unwrap();
            if i % 11 == 0 {
                l_b.append_null();
            } else {
                l_b.append_value(format!("item_{}", i % 19));
            }
            struct_b.append(true);
        }

        if i % 8 == 0 {
            list_i64_b.append_null();
        } else if i % 6 == 0 {
            // Empty list
            list_i64_b.append(true);
        } else {
            let len = (i % 4) + 1;
            for k in 0..len {
                if (i + k) % 9 == 0 {
                    list_i64_b.values().append_null();
                } else {
                    list_i64_b.values().append_value((i as i64) * 10 + (k as i64));
                }
            }
            list_i64_b.append(true);
        }

        if i % 10 == 0 {
            list_str_b.append_null();
        } else if i % 4 == 0 {
            list_str_b.append(true);
        } else {
            let len = (i % 3) + 1;
            for k in 0..len {
                list_str_b.values().append_value(format!("tag_{}_{}", i % 5, k));
            }
            list_str_b.append(true);
        }
    }

    let list_i64_arr = list_i64_b.finish();
    let list_str_arr = list_str_b.finish();
    let struct_arr = struct_b.finish();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("meta", struct_arr.data_type().clone(), true),
        Field::new("nums", list_i64_arr.data_type().clone(), true),
        Field::new("tags", list_str_arr.data_type().clone(), true),
    ]));

    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(id_b.finish()),
            Arc::new(struct_arr),
            Arc::new(list_i64_arr),
            Arc::new(list_str_arr),
        ],
    )?)
}

fn build_zoned_multichunk_batch(zones: usize, zone_size: usize) -> Result<RecordBatch> {
    let n = zones * zone_size;
    let mut id_b = Int64Builder::with_capacity(n);
    let mut bucket_b = StringBuilder::with_capacity(n, n * 8);
    let mut score_b = Float64Builder::with_capacity(n);
    let mut opt_b = Int32Builder::with_capacity(n);

    for z in 0..zones {
        for j in 0..zone_size {
            let row = z * zone_size + j;
            id_b.append_value(row as i64);
            bucket_b.append_value(format!("zone_{z:02}"));
            score_b.append_value((z as f64) * 100.0 + ((j % 50) as f64) * 1.5);
            match z % 4 {
                0 => opt_b.append_null(),                                 // all-null zone
                1 => opt_b.append_value((row as i32) * 2),                // zero-null zone
                _ => {
                    if j % 3 == 0 {
                        opt_b.append_null();
                    } else {
                        opt_b.append_value(row as i32);
                    }
                }
            }
        }
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("bucket", DataType::Utf8, false),
        Field::new("score", DataType::Float64, false),
        Field::new("opt_val", DataType::Int32, true),
    ]));

    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(id_b.finish()),
            Arc::new(bucket_b.finish()),
            Arc::new(score_b.finish()),
            Arc::new(opt_b.finish()),
        ],
    )?)
}

async fn cmd_generate(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)?;
    let session = VortexSession::default();

    write_vortex_file(
        &session,
        dir,
        "01_primitives_default",
        build_primitives_batch(2048, 0xA11CE_0001)?,
        false,
        None,
        vec![],
    )
    .await?;

    write_vortex_file(
        &session,
        dir,
        "02_primitives_compact",
        build_primitives_batch(4096, 0xA11CE_0002)?,
        true,
        None,
        vec![],
    )
    .await?;

    write_vortex_file(
        &session,
        dir,
        "03_monotonic_delta_for",
        build_monotonic_batch(4096)?,
        false,
        None,
        vec![],
    )
    .await?;

    write_vortex_file(
        &session,
        dir,
        "04_strings_default",
        build_strings_batch(3000)?,
        false,
        None,
        vec![],
    )
    .await?;

    write_vortex_file(
        &session,
        dir,
        "05_strings_compact",
        build_strings_batch(4096)?,
        true,
        None,
        vec![],
    )
    .await?;

    write_vortex_file(
        &session,
        dir,
        "06_floats_alp_default",
        build_floats_batch(4096)?,
        false,
        None,
        vec![],
    )
    .await?;

    write_vortex_file(
        &session,
        dir,
        "07_floats_pco_compact",
        build_floats_batch(4096)?,
        true,
        None,
        vec![],
    )
    .await?;

    write_vortex_file(
        &session,
        dir,
        "08_bools_const_runend",
        build_bools_const_runend_batch(4096)?,
        false,
        None,
        vec![],
    )
    .await?;

    write_vortex_file(
        &session,
        dir,
        "09_nested_struct_list",
        build_nested_batch(512)?,
        false,
        None,
        vec![],
    )
    .await?;

    write_vortex_file(
        &session,
        dir,
        "10_zoned_multichunk",
        build_zoned_multichunk_batch(8, 512)?,
        false,
        Some(512),
        vec![
            FilterCheck {
                col: "id".to_string(),
                op: "gt".to_string(),
                value: json!(3583),
                expected_rows: 512,
            },
            FilterCheck {
                col: "score".to_string(),
                op: "lt".to_string(),
                value: json!(100.0),
                expected_rows: 512,
            },
        ],
    )
    .await?;

    Ok(())
}

fn values_equal(actual: &Value, expected: &Value, col_type: &str) -> bool {
    match (actual, expected) {
        (Value::Null, Value::Null) => true,
        (Value::Null, _) | (_, Value::Null) => false,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::String(a), Value::String(b)) => a == b,
        (Value::Number(a), Value::Number(b)) => {
            if col_type == "float32" {
                let fa = a.as_f64().unwrap() as f32;
                let fb = b.as_f64().unwrap() as f32;
                (fa == fb) || (fa.is_nan() && fb.is_nan()) || ((fa - fb).abs() <= 1e-6 * fb.abs().max(1.0))
            } else if col_type == "float64" {
                let fa = a.as_f64().unwrap();
                let fb = b.as_f64().unwrap();
                (fa == fb) || (fa.is_nan() && fb.is_nan()) || ((fa - fb).abs() <= 1e-12 * fb.abs().max(1.0))
            } else {
                a.as_i64() == b.as_i64() && a.as_u64() == b.as_u64()
            }
        }
        (Value::String(a), Value::Number(b)) if col_type == "uint64" => {
            b.as_u64().map(|u| u.to_string() == *a).unwrap_or(false)
        }
        (Value::Number(a), Value::String(b)) if col_type == "uint64" => {
            a.as_u64().map(|u| u.to_string() == *b).unwrap_or(false)
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return false;
            }
            a.iter()
                .zip(b.iter())
                .all(|(x, y)| values_equal(x, y, "elem"))
        }
        (Value::Object(a), Value::Object(b)) => {
            if a.len() != b.len() {
                return false;
            }
            for (k, vb) in b {
                match a.get(k) {
                    Some(va) => {
                        if !values_equal(va, vb, "field") {
                            return false;
                        }
                    }
                    None => return false,
                }
            }
            true
        }
        _ => actual == expected,
    }
}

async fn cmd_verify(vtx_path: &Path, expected_json_path: &Path) -> Result<()> {
    let expected_raw = fs::read(expected_json_path)
        .with_context(|| format!("Failed to read {}", expected_json_path.display()))?;
    let expected: ExpectedDataset = serde_json::from_slice(&expected_raw)
        .with_context(|| format!("Failed to parse {}", expected_json_path.display()))?;

    let session = VortexSession::default();
    let vfile = session
        .open_options()
        .open_path(vtx_path)
        .await
        .with_context(|| format!("vortex-rs failed to open {}", vtx_path.display()))?;

    let root_layout = vfile.footer().layout().encoding_id().to_string();
    let num_segments = vfile.footer().segment_map().len();

    if vfile.row_count() as usize != expected.row_count {
        bail!(
            "Row count mismatch in footer: vortex-rs read {}, expected {}",
            vfile.row_count(),
            expected.row_count
        );
    }

    let array: ArrayRef = vfile
        .scan()?
        .into_array_stream()?
        .read_all()
        .await
        .with_context(|| format!("vortex-rs scan failed for {}", vtx_path.display()))?;

    let mut ctx = session.create_execution_ctx();
    let arrow_arr: ArrowArrayRef = session
        .arrow()
        .execute_arrow(array, None, &mut ctx)
        .with_context(|| format!("vortex-rs execute_arrow failed for {}", vtx_path.display()))?;

    let struct_arr = arrow_arr
        .as_any()
        .downcast_ref::<ArrowStructArray>()
        .ok_or_else(|| anyhow!("Expected top-level StructArray from Arrow export, got {:?}", arrow_arr.data_type()))?;

    let fields = match struct_arr.data_type() {
        DataType::Struct(fs) => fs,
        _ => unreachable!(),
    };

    if fields.len() != expected.columns.len() {
        bail!(
            "Column count mismatch: vortex-rs got {}, expected {}",
            fields.len(),
            expected.columns.len()
        );
    }

    for (ci, (f, exp_col)) in fields.iter().zip(expected.columns.iter()).enumerate() {
        if f.name() != &exp_col.name {
            bail!(
                "Column #{ci} name mismatch: vortex-rs got {:?}, expected {:?}",
                f.name(),
                exp_col.name
            );
        }
    }

    if struct_arr.len() != expected.row_count {
        bail!(
            "Scanned row count mismatch: vortex-rs got {}, expected {}",
            struct_arr.len(),
            expected.row_count
        );
    }

    for (r, exp_row) in expected.rows.iter().enumerate() {
        if exp_row.len() != fields.len() {
            bail!("Expected row {r} has {} cols, schema has {}", exp_row.len(), fields.len());
        }
        for c in 0..fields.len() {
            let actual = arrow_cell_to_json(struct_arr.column(c).as_ref(), r)?;
            let exp_val = &exp_row[c];
            if !values_equal(&actual, exp_val, &expected.columns[c].col_type) {
                bail!(
                    "Cell mismatch at row={r}, col={} ({}): vortex-rs got {}, expected {}",
                    expected.columns[c].name,
                    expected.columns[c].col_type,
                    actual,
                    exp_val
                );
            }
        }
    }

    // Optional filter checks using vortex-rs's own scan + zone-map pruner!
    for fc in &expected.filter_checks {
        let col_expr = get_item(fc.col.as_str(), root());
        let filter_expr = match (fc.op.as_str(), &fc.value) {
            ("gt", Value::Number(n)) if n.is_i64() => gt(col_expr, lit(n.as_i64().unwrap())),
            ("gt", Value::Number(n)) => gt(col_expr, lit(n.as_f64().unwrap())),
            ("lt", Value::Number(n)) if n.is_i64() => lt(col_expr, lit(n.as_i64().unwrap())),
            ("lt", Value::Number(n)) => lt(col_expr, lit(n.as_f64().unwrap())),
            _ => bail!("Unsupported filter check: {:?}", fc),
        };
        let filtered = vfile
            .scan()?
            .with_filter(filter_expr)
            .into_array_stream()?
            .read_all()
            .await
            .with_context(|| format!("vortex-rs filtered scan failed for {:?}", fc))?;
        if filtered.len() != fc.expected_rows {
            bail!(
                "vortex-rs filtered scan row count mismatch for {} {} {}: got {}, expected {}",
                fc.col,
                fc.op,
                fc.value,
                filtered.len(),
                fc.expected_rows
            );
        }
    }

    println!(
        "OK rows={} cols={} segments={} root_layout={} filters={}",
        expected.row_count,
        expected.columns.len(),
        num_segments,
        root_layout,
        expected.filter_checks.len()
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        bail!("Usage:\n  vortex_rs_interop generate <dir>\n  vortex_rs_interop verify <vortex_file> <expected_json>");
    }
    match args[1].as_str() {
        "generate" => {
            if args.len() != 3 {
                bail!("Usage: vortex_rs_interop generate <dir>");
            }
            cmd_generate(&PathBuf::from(&args[2])).await
        }
        "verify" => {
            if args.len() != 4 {
                bail!("Usage: vortex_rs_interop verify <vortex_file> <expected_json>");
            }
            cmd_verify(&PathBuf::from(&args[2]), &PathBuf::from(&args[3])).await
        }
        other => bail!("Unknown subcommand: {other}"),
    }
}

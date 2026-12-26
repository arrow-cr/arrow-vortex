require "json"

# Renders single cells as text, so that columns of different representations can be compared.
module Cells
  extend self

  def render(column : Arrow::ColumnArray, row : Int32) : String
    String.build { |io| render(column, row, io) }
  end

  def render(column : Arrow::ColumnArray) : Array(String)
    Array.new(column.length) { |row| render(column, row) }
  end

  def render(column : Arrow::ColumnArray, row : Int32, io : IO) : Nil
    return io << "null" if column.null?(row)
    case column
    when Arrow::BooleanArray then io << column.raw_value(row)
    when Arrow::Float16Array then float(column.values_ptr[row].to_f32, io)
    when Arrow::Float32Array then float(column.values_ptr[row], io)
    when Arrow::Float64Array then float(column.values_ptr[row], io)
    when Arrow::UInt8Array, Arrow::UInt16Array, Arrow::UInt32Array, Arrow::UInt64Array,
         Arrow::Int8Array, Arrow::Int16Array, Arrow::Int32Array, Arrow::Int64Array, Arrow::Decimal128Array, Arrow::Int256Array
      io << column.values_ptr[row]
    when Arrow::Utf8ViewArray, Arrow::BinaryViewArray, Arrow::FixedSizeBinaryArray then io << column.raw_bytes(row).hexstring
    when Arrow::DictionaryArray                                                    then render(column.values, column.key_at(row), io)
    when Arrow::ListArray                                                          then items(column.values, *column.value_range(row), io)
    when Arrow::FixedSizeListArray, Arrow::ListViewArray                           then items(column.values, *column.value_range(row), io)
    when Arrow::UnionArray
      io << column.type_id(row) << ":"
      render(*column.locate(row), io)
    when Arrow::RunEndEncodedArray then render(column.values, column.physical_index(row), io)
    when Arrow::MapArray           then items(column.entries, *column.entry_range(row), io)
    when Arrow::StructArray
      if column.field_names == ["metadata", "value"]
        variant(column, row, io)
      else
        column.children.join(io, ",") { |child| render(child, row, io) }
      end
    else raise "Cannot render #{column.class}"
    end
  end

  private def items(values, from, to, io) : Nil
    io << "["
    (from...to).join(io, ",") { |k| render(values, k.to_i32, io) }
    io << "]"
  end

  # NaN payloads differ between the paths of the official writer.
  private def float(value, io) : Nil
    value.nan? ? io << "NaN" : io << value
  end

  # A JSON text in the form in which variants are rendered.
  def json(text : Bytes) : String
    String.build { |io| json(JSON.parse(String.new(text)), io) }
  end

  private def json(value : JSON::Any, io : IO) : Nil
    case raw = value.raw
    when Array then io << "["; raw.each { |item| json(item, io); io << "," }; io << "]"
    when Hash
      io << "{"
      raw.to_a.sort_by!(&.[0]).each { |key, item| key.inspect(io); io << ":"; json(item, io); io << "," }
      io << "}"
    when Nil then io << "null"
    else          raw.inspect(io)
    end
  end

  private def variant(column : Arrow::StructArray, row : Int32, io : IO) : Nil
    metadata, value = column.children.map(&.as(Arrow::BinaryViewArray).raw_bytes(row))
    variant(metadata, value, io)
  end

  # Little-endian integer of `width` bytes, sign-extended.
  private def signed(bytes : Bytes, at : Int32, width : Int32) : Int64
    (unsigned(bytes, at, width) << (64 - 8 * width)) >> (64 - 8 * width)
  end

  private def unsigned(bytes : Bytes, at : Int32, width : Int32) : Int64
    (0...width).sum(0_u64) { |k| bytes[at + k].to_u64 << (8 * k) }.to_i64!
  end

  # Parses the Parquet variant encoding, as far as JSON documents use it.
  private def variant(metadata : Bytes, value : Bytes, io : IO) : Nil
    head = value[0] >> 2
    case value[0] & 3
    when 1 then String.new(value[1, head]).inspect(io)
    when 2
      offset_width = (head & 3).to_i + 1
      id_width = ((head >> 2) & 3).to_i + 1
      count_width = head.bit(4) == 1 ? 4 : 1
      count = unsigned(value, 1, count_width).to_i
      ids = 1 + count_width
      offsets = ids + count * id_width
      data = offsets + (count + 1) * offset_width
      io << "{"
      count.times do |k|
        key(metadata, unsigned(value, ids + k * id_width, id_width).to_i).inspect(io)
        io << ":"
        variant(metadata, value + (data + unsigned(value, offsets + k * offset_width, offset_width)), io)
        io << ","
      end
      io << "}"
    when 3
      offset_width = (head & 3).to_i + 1
      count_width = head.bit(2) == 1 ? 4 : 1
      count = unsigned(value, 1, count_width).to_i
      data = 1 + count_width + (count + 1) * offset_width
      io << "["
      count.times do |k|
        variant(metadata, value + (data + unsigned(value, 1 + count_width + k * offset_width, offset_width)), io)
        io << ","
      end
      io << "]"
    else
      case head
      when 0     then io << "null"
      when 1, 2  then io << (head == 1)
      when 3..6  then io << signed(value, 1, 1 << (head - 3))
      when 7     then io << IO::ByteFormat::LittleEndian.decode(Float64, value[1, 8])
      when 8..10 then io << signed(value, 2, Math.min(8, 4 << (head - 8))) / 10.0 ** value[1]
      when 16    then String.new(value[5, unsigned(value, 1, 4)]).inspect(io)
      else            raise "Cannot render variant type #{head}"
      end
    end
  end

  private def key(metadata : Bytes, id : Int32) : String
    width = (metadata[0] >> 6).to_i + 1
    count = unsigned(metadata, 1, width).to_i
    from = unsigned(metadata, 1 + width * (1 + id), width).to_i
    to = unsigned(metadata, 1 + width * (2 + id), width).to_i
    String.new(metadata[1 + width * (count + 2) + from, to - from])
  end
end

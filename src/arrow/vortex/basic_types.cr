module Arrow
  module Vortex
    # Rewrites columns to the types this library returned before it had arrays for all Arrow
    # types, for consumers that do not know those yet:
    #
    # | Vortex | Arrow type | basic type |
    # |---|---|---|
    # | `f16` | `Float16` | `Float32` |
    # | fixed-size list | `FixedSizeList` | `List` |
    # | fixed-size binary, UUID | `FixedSizeBinary` | `BinaryView` |
    # | union | `SparseUnion` | `Struct` of `type_id` and one column per variant |
    # | `vortex.time` | `Time64`, `Time32` | `Duration`, `Int32` |
    # | `vortex.date` in milliseconds | `Date64` | `Int64` |
    #
    # ```
    # batch = Arrow::Vortex::Reader.read_slice(io, meta, 0_i64, 100_i64, pool)
    # basic = Arrow::Vortex::BasicTypes.convert(batch, pool)
    # batch.release
    # ```
    #
    # Buffers are shared where the layout is the same. All other types, also those below
    # lists, structs and maps, stay what they are.
    module BasicTypes
      extend self

      # The type that stands for `type`.
      def type(type : Arrow::DataType) : Arrow::DataType
        case type.kind
        when .float16?           then Arrow::DataType.float32
        when .fixed_size_binary? then Arrow::DataType.binary_view
        when .time32?            then Arrow::DataType.int32
        when .date64?            then Arrow::DataType.int64
        when .time64?            then Arrow::DataType.duration(type.time_unit || Arrow::TimeUnit::Nanosecond)
        when .list?, .fixed_size_list?
          Arrow::DataType.list(field(type.child_fields.not_nil![0]))
        when .struct?
          Arrow::DataType.struct_type(type.child_fields.not_nil!.map { |child| field(child) })
        when .map?
          key, value = type.child_fields.not_nil!
          Arrow::DataType.map(field(key), field(value), keys_sorted: type.keys_sorted?)
        when .union?
          fields = [Arrow::Field.new("type_id", Arrow::DataType.uint8, nullable: false)]
          type.child_fields.not_nil!.each do |child|
            fields << Arrow::Field.new(child.name, type(child.data_type), nullable: true, metadata: child.metadata)
          end
          Arrow::DataType.struct_type(fields)
        else
          type
        end
      end

      # The field that stands for `field`.
      def field(field : Arrow::Field) : Arrow::Field
        basic = type(field.data_type)
        return field if basic == field.data_type
        Arrow::Field.new(field.name, basic, nullable: field.nullable?, metadata: field.metadata)
      end

      # Returns `batch` with basic types. The caller releases both batches.
      def convert(batch : Arrow::RecordBatch, pool : Arrow::MemoryPool = Arrow::MemoryPool.default) : Arrow::RecordBatch
        columns = Array(Arrow::ColumnArray).new(batch.column_count)
        begin
          batch.columns.each { |column| columns << convert(column, pool) }
          schema = Arrow::Schema.new(batch.schema.fields.map { |field| field(field) }, batch.schema.metadata)
          Arrow::RecordBatch.new(schema, columns, batch.row_count, batch.selection.try(&.retain))
        rescue ex
          columns.each(&.release)
          raise ex
        end
      end

      # Returns `array` with its basic type. The caller releases both arrays.
      def convert(array : Arrow::ColumnArray, pool : Arrow::MemoryPool = Arrow::MemoryPool.default) : Arrow::ColumnArray
        type = type(array.data_type)
        return array.retain if type == array.data_type
        return views(array, pool) if array.is_a?(Arrow::FixedSizeBinaryArray)
        len = array.length
        Arrow::Handles.collect do |handles|
          child = ->(values : Arrow::ColumnArray) { handles.add(convert(values, pool)).as(Arrow::ColumnArray) }
          validity = array.validity.try { |bitmap| handles.add(bitmap.retain) } unless array.is_a?(Arrow::UnionArray)
          case array
          when Arrow::Float16Array
            values = handles.add(Arrow::AlignedBuffer.allocate(len.to_i64 * 4, pool: pool, zero: false))
            dst = values.as_ptr(Float32)
            len.times { |i| dst[i] = array.values_ptr[i].to_f32 }
            Arrow::Float32Array.new(values, len, validity)
          when Arrow::Int32Array
            Arrow::Int32Array.new(handles.add(array.values.retain), len, validity, type)
          when Arrow::Int64Array
            Arrow::Int64Array.new(handles.add(array.values.retain), len, validity, type)
          when Arrow::FixedSizeListArray
            offsets = handles.add(Arrow::AlignedBuffer.allocate((len.to_i64 + 1) * 4, pool: pool, zero: false))
            dst = offsets.as_ptr(Int32)
            (0..len).each { |i| dst[i] = i * array.list_size }
            Arrow::ListArray.new(offsets, child.call(array.values), len, validity, 0, type)
          when Arrow::ListArray
            Arrow::ListArray.new(handles.add(array.offsets.retain), child.call(array.values), len, validity, array.offset, type)
          when Arrow::MapArray
            Arrow::MapArray.new(handles.add(array.offsets.retain), child.call(array.entries).as(Arrow::StructArray), len, validity, array.offset, type)
          when Arrow::StructArray
            Arrow::StructArray.new(array.field_names, array.children.map { |column| child.call(column) }, len, validity, type)
          when Arrow::UnionArray
            variants(array, type, handles, child, pool)
          else
            raise UnsupportedError.new("#{array.class} has no basic type")
          end
        end
      ensure
        Arrow.keep_alive(array)
      end

      private def views(array : Arrow::FixedSizeBinaryArray, pool : Arrow::MemoryPool) : Arrow::BinaryViewArray
        builder = Arrow::BinaryViewArrayBuilder.new(array.length, pool: pool)
        begin
          array.length.times { |i| array.null?(i) ? builder.append_null : builder.append(array.raw_bytes(i)) }
          builder.finish
        rescue ex
          builder.release
          raise ex
        end
      ensure
        Arrow.keep_alive(array)
      end

      private def variants(array : Arrow::UnionArray, type : Arrow::DataType, handles : Arrow::Handles, child : Arrow::ColumnArray -> Arrow::ColumnArray, pool : Arrow::MemoryPool) : Arrow::StructArray
        ids = Array(UInt8).new(array.length) { |i| array.type_id(i).to_u8! }
        columns = [handles.add(Arrow::UInt8Array.from_values(ids, pool: pool)).as(Arrow::ColumnArray)]
        parts = Codec.split_union(array, pool)
        begin
          parts.each { |part| columns << child.call(part) }
        ensure
          parts.each(&.release)
        end
        Arrow::StructArray.new(["type_id"] + array.data_type.child_names.not_nil!, columns, array.length, nil, type)
      end
    end
  end
end

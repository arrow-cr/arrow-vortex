require "./spec_helper"
require "./support/cells"

private alias V = Arrow::Vortex

private FILES = "#{__DIR__}/fixtures/official-0.99"

private def text(column : Arrow::ColumnArray, reference : Arrow::ColumnArray) : {Array(String), Array(String)}
  # Variant columns come with the JSON documents they were made of.
  if column.is_a?(Arrow::StructArray) && reference.is_a?(Arrow::Utf8ViewArray)
    documents = Array.new(reference.length) { |i| reference.null?(i) ? "null" : Cells.json(reference.raw_bytes(i)) }
    {Cells.render(column), documents}
  elsif column.is_a?(Arrow::UnionArray) && reference.is_a?(Arrow::StructArray)
    # The reference has the type id, and the value of every variant.
    rows = Array.new(reference.length) do |i|
      id = Cells.render(reference.child(0), i)
      id == "null" ? id : "#{id}:#{Cells.render(reference.child(1 + column.child_index(i)), i)}"
    end
    {Cells.render(column), rows}
  elsif column.is_a?(Arrow::FixedSizeBinaryArray) && reference.is_a?(Arrow::FixedSizeListArray)
    # The reference is the storage of UUIDs.
    bytes = reference.values.as(Arrow::UInt8Array)
    rows = Array.new(reference.length) { |i| reference.null?(i) ? "null" : bytes.to_slice[i * 16, 16].hexstring }
    {Cells.render(column), rows}
  else
    {Cells.render(column), Cells.render(reference)}
  end
end

private def each_pair(file : String, pool : Arrow::MemoryPool, & : IO, V::FileMetadata ->) : Nil
  File.open(File.join(FILES, file)) { |io| yield io, V::Reader.read_metadata(io) }
end

# Files of the official Rust library, version 0.99. Column `a` uses the encoding that names the
# file, column `r` holds the same values in their plain encoding.
describe "Arrow::Vortex files of the official 0.99 writer" do
  Dir.children(FILES).sort.each do |file|
    it "reads #{file.rchop(".vortex")}" do
      with_checked_pool do |pool|
        each_pair(file, pool) do |io, meta|
          rows = meta.num_rows
          rows.should be > 0
          whole = V::Reader.read_range(io, meta, 0_i64, rows, [0, 1], pool)
          values, expected = begin
            text(whole[0], whole[1])
          ensure
            whole.release
          end
          values.should eq(expected)

          from, to = rows // 3, rows - rows // 5
          part = V::Reader.read_range(io, meta, from, to, [0, 1], pool)
          begin
            text(part[0], part[1])[0].should eq(expected[from...to])
          ensure
            part.release
          end

          picks = [rows - 1, 0_i64, rows // 2, rows // 2, rows // 7]
          taken = V::Reader.take_rows(io, meta, picks, pool)
          begin
            text(taken[0], taken[1])[0].should eq(picks.map { |i| expected[i] })
          ensure
            taken.release
          end
        end
      end
    end
  end
end

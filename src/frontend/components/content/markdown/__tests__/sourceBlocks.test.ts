// Markdown source cut into its editable blocks, one block replaced, and the sort order of table cells.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { sourceBlocks, withBlock } from "@/components/content/markdown/sourceBlocks"
import { compareCells } from "@/components/content/markdown/SortableTable"

const texts = (source: string) => sourceBlocks(source).map(({ from, to }) => source.slice(from, to))

describe("sourceBlocks", () => {
  it("cuts the source into its top-level blocks", () => {
    expect(texts("# A\n\ntext\n\n- x\n  - y\n\n$$\na\n$$\n")).toEqual(["# A", "text", "- x\n  - y", "$$\na\n$$"])
  })
  it("keeps a toggle with everything inside as one block", () => {
    const toggle = "<details>\n<summary>S</summary>\n\nbody\n\n- x\n\n</details>"
    expect(texts(`a\n\n${toggle}\n\nb`)).toEqual(["a", toggle, "b"])
  })
  it("keeps the blocks of an unchanged source and parses a changed one", () => {
    const kept = sourceBlocks("a\n\nb")
    expect(sourceBlocks("a\n\nb")).toBe(kept)
    expect(texts("a\n\nlonger")).toEqual(["a", "longer"])
  })
  it("offers nothing where positions are not exact", () => {
    expect(sourceBlocks("a\n\n\\[x\\]")).toEqual([])
  })
})

describe("withBlock", () => {
  it("replaces a block, and removes an emptied one with its blank lines", () => {
    const source = "a\n\nb\n\nc\n"
    const block = sourceBlocks(source)[1]
    expect(withBlock(source, block, "B")).toBe("a\n\nB\n\nc\n")
    expect(withBlock(source, block, " ")).toBe("a\n\nc\n")
  })
})

describe("compareCells", () => {
  const sorted = (cells: string[], descending = false) => [...cells].sort((a, b) => compareCells(a, b, descending))
  it("orders numbers by value and leaves empty cells last", () => {
    expect(sorted(["1,200 ms", "", "90 ms", "−3"])).toEqual(["−3", "90 ms", "1,200 ms", ""])
    expect(sorted(["2", "", "10"], true)).toEqual(["10", "2", ""])
  })
})

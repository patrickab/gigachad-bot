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
  it.each(["area", "base", "embed", "link", "meta", "track"])("ends no block at the void tag <%s>, which shows as text", (tag) => {
    const html = `<div><${tag} title="x"></div>`
    expect(texts(`a\n\n${html}\n\nb`)).toEqual(["a", html, "b"])
    expect(texts(`a\n\n<${tag} title="x">\n\nb\n\nc`)).toEqual(["a", "b", "c"])
  })
  it("leaves out a comment, which renders no element", () => {
    expect(texts("a\n\n<!-- note -->\n\nb")).toEqual(["a", "b"])
  })
  it("keeps the blocks of an unchanged source and parses a changed one", () => {
    const kept = sourceBlocks("a\n\nb")
    expect(sourceBlocks("a\n\nb")).toBe(kept)
    expect(texts("a\n\nlonger")).toEqual(["a", "longer"])
  })
  it.each([
    ["a display formula over several lines", ["a", "\\[\nx^2\n\\]", "b \\(y\\) c", "- d"]],
    ["a display formula in one line", ["\\[x\\]", "b"]],
    ["inline formulas at both ends of a block", ["\\(x\\) a \\(y\\)", "\\(z\\)", "# b \\(x\\)", "c"]],
    ["formulas between prices and code", ["costs $5 or \\(x\\)", "```\n\\(no\\)\n```", "`\\(no\\)` \\(y\\)", "$10"]],
    ["formulas in a table and a toggle", ["| \\(a\\) | b |\n|---|---|\n| 1 | \\(c\\) |", "<details>\n<summary>\\(S\\)</summary>\n\nbody \\(x\\)\n\n</details>", "end"]],
  ])("cuts blocks as written around %s", (_, blocks) => {
    expect(texts(blocks.join("\n\n"))).toEqual(blocks)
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

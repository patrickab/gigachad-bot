// Finding tables in markdown source, and edits of their cells, rows and columns written back to it.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { cellToText, sourceTables, textToCell, withCell, withColumnAdded, withoutEmptyLine, withRowAdded } from "@/components/content/markdown/markdownTables"

const QUOTED = "before\n\n> | a | b |\n> |---|:-:|\n> | 1 | 2 |\n\nafter"
const at = (row: number, column: number) => ({ table: 0, row, column })

describe("sourceTables", () => {
  it("skips fences and finds tables in quotes and lists", () => {
    const source = "```\n| no |\n|---|\n```\n\n" + QUOTED + "\n\n- | c |\n  |---|\n  | 3 |"
    expect(sourceTables(source).map((table) => table.rows.map((row) => row.cells))).toEqual([[["a", "b"], ["1", "2"]], [["c"], ["3"]]])
  })
  it("is empty beside raw HTML tables", () => {
    expect(sourceTables("<table><tr><td>x</td></tr></table>\n\n" + QUOTED)).toEqual([])
  })
})

describe("cell text", () => {
  it.each([
    ["a|b", "a\\|b"],
    ["a\nb", "a<br>b"],
    ["$5 | $10", "$5 \\| $10"],
    ["$\\|x\\|$", "$\\|x\\|$"],
    ["$x$ costs $5 | $10", "$x$ costs $5 \\| $10"],
    ['"$HOME|$PATH"', '"$HOME\\|$PATH"'],
    ["$a\\$|b", "$a\\$\\|b"],
  ])("round-trips %j", (text, cell) => {
    expect(textToCell(text)).toBe(cell)
    expect(cellToText(cell)).toBe(text)
  })
  it.each([
    ["$|x|$", "$\\vert x\\vert $"],
    ["$5 | $x|$", "$5 \\| $x\\vert $"],
  ])("writes a bare pipe in the math of %j as LaTeX", (text, cell) => {
    expect(textToCell(text)).toBe(cell)
  })
  it("reads no math across a blank line", () => {
    expect(textToCell("$a\n\n|b$")).toBe("$a<br><br>\\|b$")
  })
})

describe("table edits", () => {
  const [table] = sourceTables(QUOTED)
  it("changes one row only", () => {
    expect(withCell(QUOTED, table, at(1, 0), "x|y")).toBe(QUOTED.replace("| 1 | 2 |", "| x\\|y | 2 |"))
    expect(withCell(QUOTED, table, at(1, 0), "1")).toBe(QUOTED)
  })
  it("adds and removes a row", () => {
    const added = withRowAdded(QUOTED, table)
    expect(added).toBe(QUOTED.replace("| 1 | 2 |", "| 1 | 2 |\n> |  |  |"))
    expect(withoutEmptyLine(added, sourceTables(added)[0], at(2, 0))).toBe(QUOTED)
  })
  it("adds and removes a column, keeping alignment", () => {
    const added = withColumnAdded(QUOTED, table)
    expect(added).toContain("> | a | b |  |\n> | --- | :---: | --- |\n> | 1 | 2 |  |")
    expect(sourceTables(added)[0].rows[1].cells).toEqual(["1", "2", ""])
    expect(withoutEmptyLine(added, sourceTables(added)[0], at(1, 2))).toBe(QUOTED.replace("|---|:-:|", "| --- | :---: |"))
  })
  it("keeps rows and columns that hold text", () => {
    expect(withoutEmptyLine(QUOTED, table, at(1, 0))).toBeNull()
  })
  it("adds a row under a table without a body", () => {
    expect(withRowAdded("| a |\n|---|", sourceTables("| a |\n|---|")[0])).toBe("| a |\n|---|\n|  |")
  })
})

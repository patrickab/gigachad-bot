// The plain text form of a notebook that Neovim edits, written from the model and applied to it.
// @vitest-environment node
import { describe, expect, it, vi } from "vitest"
import type { JsonObject, NotebookCellContent, NotebookContent } from "../notebookSync"
import { applyNotebookText, cellAtLine, modelText, notebookToText, parseNotebookText } from "../notebookText"
import { FakeNotebook } from "./fakeNotebook"
import sharedCases from "../../../../../tests/support/notebook_text_cases.json"

const stream = (text: string): JsonObject => ({ output_type: "stream", name: "stdout", text })
const code = (id: string, source: string, output?: string): NotebookCellContent => ({
  cell_type: "code", id, source, metadata: { tag: id }, outputs: output ? [stream(output)] : [], execution_count: output ? 1 : null,
})
const markdown = (id: string, source: string): NotebookCellContent => ({ cell_type: "markdown", id, source, metadata: {} })
const raw = (id: string, source: string): NotebookCellContent => ({ cell_type: "raw", id, source, metadata: {} })
const notebook = (cells: NotebookCellContent[], minor = 5): NotebookContent => ({ cells, metadata: {}, nbformat: 4, nbformat_minor: minor })

describe("percent text", () => {
  it("writes every kind of cell", () => {
    const text = notebookToText([code("a", "import numpy as np"), markdown("b", "# Title\n\nSome *text*"), raw("c", "raw text"), code("d", "")])
    expect(text).toBe("# %%\nimport numpy as np\n\n# %% [markdown]\n# # Title\n#\n# Some *text*\n\n# %% [raw]\n# raw text\n\n# %%\n")
  })

  it("round trips cells with empty lines", () => {
    const cells = [code("a", "x = 1\n\ny = 2"), markdown("b", "one\n\n  two"), raw("c", ""), code("d", "")]
    expect(parseNotebookText(notebookToText(cells))).toEqual(cells.map(({ cell_type, source }) => ({ cell_type, source })))
  })

  it("is empty for an empty notebook", () => {
    expect(notebookToText([])).toBe("")
    expect(parseNotebookText("")).toEqual([])
    expect(parseNotebookText("\n\n")).toEqual([])
  })

  it("makes text before the first marker a code cell, titles and [md] aside", () => {
    expect(parseNotebookText("import os\n\n# %% Load the data\nx\n# %% [md] Notes\n#text\nplain\n")).toEqual([
      { cell_type: "code", source: "import os" },
      { cell_type: "code", source: "x" },
      { cell_type: "markdown", source: "text\nplain" },
    ])
  })

  it.each(sharedCases.cellMarkers)("starts a cell at $line: $startsCell, as Neovim does", ({ line, startsCell }) => {
    expect(parseNotebookText(`# %%\nx\n${line}\ny\n`)).toHaveLength(startsCell ? 2 : 1)
  })

  it("finds the cell of a line", () => {
    const text = "# %%\na\n\n# %% [markdown]\n# b\n"
    expect([1, 2, 3, 4, 5, 9].map((line) => cellAtLine(text, line))).toEqual([0, 0, 0, 1, 1, 1])
    expect(cellAtLine("lead\n# %%\nx\n", 1)).toBe(0)
    expect(cellAtLine("lead\n# %%\nx\n", 3)).toBe(1)
    expect(cellAtLine("\n# %%\nx\n", 1)).toBe(0)
    expect(cellAtLine("", 1)).toBeNull()
  })

  it("keeps a markdown or raw line starting with %% inside its cell", () => {
    const cells = [markdown("m", "```mermaid\n%% note\ngraph\n```\n%%"), raw("r", "%%")]
    const text = notebookToText(cells)
    expect(text).toBe("# %% [markdown]\n# ```mermaid\n#%% note\n# graph\n# ```\n#%%\n\n# %% [raw]\n#%%\n")
    expect(parseNotebookText(text)).toEqual(cells.map(({ cell_type, source }) => ({ cell_type, source })))
  })
})

describe("applying the text to the model", () => {
  const cells = () => [code("a", "a = 1", "A"), markdown("m", "# Doc"), code("b", "b = 2", "B"), code("c", "c = 3", "C")]

  it.each([5, 4])("leaves the ids of all cells to the model, nbformat 4.%i", (minor) => {
    const model = new FakeNotebook(notebook(cells(), minor))
    const idsBefore = model.cells.map((cell) => cell.id)
    const insertCell = vi.spyOn(model, "insertCell")
    applyNotebookText(model, modelText(model).replace("# %%\nb = 2", "# %%\nfresh()\n\n# %%\nb = 2"))
    expect(insertCell.mock.calls.map(([, cell]) => "id" in cell)).toEqual([false])
    expect(model.cells.filter((_, index) => index !== 2).map((cell) => cell.id)).toEqual(idsBefore)
  })

  for (const minor of [5, 4]) {
    describe(`nbformat 4.${minor}`, () => {
      const edited = (edit: (text: string) => string) => {
        const model = new FakeNotebook(notebook(cells(), minor))
        applyNotebookText(model, edit(modelText(model)))
        return model
      }
      const outputsOf = (model: FakeNotebook) => model.cells.map((cell) => (cell.cell_type === "code" ? cell.outputs.map((output) => output.text).join("") : "-"))

      it("keeps the outputs of an edited cell", () => {
        const model = edited((text) => text.replace("b = 2", "b = 20"))
        expect(model.cells.map((cell) => cell.source)).toEqual(["a = 1", "# Doc", "b = 20", "c = 3"])
        expect(outputsOf(model)).toEqual(["A", "-", "B", "C"])
        expect(model.cells[2].metadata).toEqual({ tag: "b" })
        expect(model.cells[2].execution_count).toBe(1)
      })

      it("keeps the neighbours' outputs around an inserted cell", () => {
        const model = edited((text) => text.replace("# %% [markdown]", "# %%\nnew = 0\n\n# %% [markdown]"))
        expect(model.cells.map((cell) => cell.source)).toEqual(["a = 1", "new = 0", "# Doc", "b = 2", "c = 3"])
        expect(outputsOf(model)).toEqual(["A", "", "-", "B", "C"])
        expect(model.cells[1].execution_count).toBeNull()
      })

      it("deletes a cell", () => {
        const model = edited((text) => text.replace("# %%\nb = 2\n\n", ""))
        expect(model.cells.map((cell) => cell.source)).toEqual(["a = 1", "# Doc", "c = 3"])
        expect(outputsOf(model)).toEqual(["A", "-", "C"])
      })

      it("tells an edited cell from an inserted one in the same gap", () => {
        const model = edited((text) => text.replace("# %%\nb = 2", "# %%\nfresh()\n\n# %%\nb = 2\nprint(b)"))
        expect(model.cells.map((cell) => cell.source)).toEqual(["a = 1", "# Doc", "fresh()", "b = 2\nprint(b)", "c = 3"])
        expect(outputsOf(model)).toEqual(["A", "-", "", "B", "C"])
      })

      it("replaces a cell whose type changed", () => {
        const model = edited((text) => text.replace("# %%\nb = 2", "# %% [markdown]\n# b = 2"))
        expect(model.cells.map((cell) => cell.cell_type)).toEqual(["code", "markdown", "markdown", "code"])
        expect(model.cells[2].source).toBe("b = 2")
        expect(outputsOf(model)).toEqual(["A", "-", "-", "C"])
      })

      it("keeps a markdown cell with a %% line one cell on a save", () => {
        const model = new FakeNotebook(notebook([markdown("m", "a\n%% mermaid comment\n%%"), code("a", "a = 1", "A")], minor))
        applyNotebookText(model, modelText(model).replace("a = 1", "a = 2"))
        expect(model.cells.map((cell) => [cell.cell_type, cell.source])).toEqual([["markdown", "a\n%% mermaid comment\n%%"], ["code", "a = 2"]])
      })

      it("splits a code cell at a marker line once, the outputs on the first part", () => {
        const model = new FakeNotebook(notebook([code("x", "x = 1\n# %%\ny = 2", "X"), code("y", "y = 2", "Y")], minor))
        const save = () => {
          applyNotebookText(model, modelText(model))
          return model.cells.map((cell) => cell.toJSON())
        }
        const once = save()
        expect(model.cells.map((cell) => cell.source)).toEqual(["x = 1", "y = 2", "y = 2"])
        expect(outputsOf(model)).toEqual(["X", "", "Y"])
        expect(save()).toEqual(once)
      })

      const reordered = (from: NotebookCellContent[], order: number[]) => {
        const model = new FakeNotebook(notebook(from, minor))
        const ids = model.cells.map((cell) => cell.id)
        applyNotebookText(model, notebookToText(order.map((index) => from[index])))
        // Below 4.5 the cells of the file have no id, their metadata tells them apart
        expect(model.cells.map((cell) => cell.metadata.tag)).toEqual(order.map((index) => from[index].metadata.tag))
        if (minor === 5) expect(model.cells.map((cell) => cell.id)).toEqual(order.map((index) => ids[index]))
        return outputsOf(model)
      }

      it("keeps a moved cell", () => {
        expect(reordered(cells(), [1, 2, 3, 0])).toEqual(["-", "B", "C", "A"])
      })

      it("keeps two swapped cells", () => {
        expect(reordered(cells(), [3, 1, 2, 0])).toEqual(["C", "-", "B", "A"])
      })

      it("keeps two swapped cells that resemble the one between them", () => {
        const alike = ["a", "b", "c"].map((id) => code(id, `import x\n${id}`, id))
        expect(reordered(alike, [2, 1, 0])).toEqual(["c", "b", "a"])
      })

      it("keeps the exact source of cells the text did not change", () => {
        const model = new FakeNotebook(notebook([code("x", "x\n", "X"), code("y", "y = 1\n\n\n"), code("a", "a = 1")], minor))
        const text = modelText(model)
        applyNotebookText(model, text)
        expect(model.cells.map((cell) => cell.source)).toEqual(["x\n", "y = 1\n\n\n", "a = 1"])
        applyNotebookText(model, text.replace("a = 1", "a = 2"))
        expect(model.cells.map((cell) => cell.source)).toEqual(["x\n", "y = 1\n\n\n", "a = 2"])
        expect(model.cells[0].updates).toEqual([])
        expect(model.cells[1].updates).toEqual([])
      })
    })
  }
})

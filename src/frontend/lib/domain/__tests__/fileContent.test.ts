import { describe, expect, it } from "vitest"
import { fileContentOf, withoutToolHeading, type FileContent } from "../fileContent"

const FIGURE = '{"data": [{"y": [1, 2]}], "layout": {}}'
const MINDMAP = "```markmap\n# Root\n```\n"
const DIAGRAM = "# Mermaid diagram\n\n```mermaid\ngraph TD\n```\n"
const NOTE_WITH_DIAGRAM = "# Notes\n\n```mermaid\ngraph TD\n```\n"

describe("fileContentOf", () => {
  it.each<[string, string, FileContent["kind"]]>([
    ["plot.plot.json", "{}", "plot"],
    ["figure.json", FIGURE, "plot"],
    ["settings.json", '{"data": 1, "layout": 2}', "source"],
    ["broken.plot.json", "{", "brokenPlot"],
    ["map.md", MINDMAP, "diagram"],
    ["diagram.md", DIAGRAM, "diagram"],
    ["notes.markdown", NOTE_WITH_DIAGRAM, "markdown"],
    ["script.ts", MINDMAP, "source"],
    ["page.html", "<p>Hi</p>", "html"],
    ["data.xyz", "# Title", "source"],
  ])("reads %s holding %j as %s", (path, text, kind) => {
    expect(fileContentOf(path, text).kind).toBe(kind)
  })

  it("answers the figure of a plot", () => {
    expect(fileContentOf("figure.json", FIGURE)).toEqual({ kind: "plot", figure: JSON.parse(FIGURE) })
  })

  it("answers a notebook's cells and outputs as Markdown", () => {
    const outputs = [
      { output_type: "stream", text: ["one\n", "two\n"] },
      { output_type: "display_data", data: { "image/png": "AA\nAA\n", "image/svg+xml": "<svg/>", "text/plain": "<Figure>" } },
      { output_type: "display_data", data: { "image/svg+xml": "<svg/>", "text/plain": "<SVG>" } },
      { output_type: "error", traceback: ["\u001b[31mValueError\u001b[0m: no"] },
    ]
    const notebook = {
      cells: [{ cell_type: "markdown", source: ["# Title\n", "Text"] }, { cell_type: "code", source: "print(1)", outputs }],
      metadata: { language_info: { name: "python" } },
    }

    expect(fileContentOf("/repo/a.ipynb", JSON.stringify(notebook))).toEqual({
      kind: "notebook",
      markdown: [
        "# Title\nText",
        "```python\nprint(1)\n```",
        "```text\none\ntwo\n```",
        "![output](data:image/png;base64,AAAA)",
        "[SVG image not shown]",
        "```text\nValueError: no\n```",
      ].join("\n\n"),
    })
  })

  it.each(["{", '{"cells": [{"cell_type": "code"}]}'])("reads the broken notebook %j as source", (text) => {
    expect(fileContentOf("/repo/a.ipynb", text).kind).toBe("source")
  })
})

describe("withoutToolHeading", () => {
  it("drops only the heading the diagram tool wrote", () => {
    expect(withoutToolHeading(DIAGRAM)).toBe("```mermaid\ngraph TD\n```\n")
    expect(withoutToolHeading(NOTE_WITH_DIAGRAM)).toBe(NOTE_WITH_DIAGRAM)
  })
})

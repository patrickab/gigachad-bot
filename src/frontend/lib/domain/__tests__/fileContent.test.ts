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
})

describe("withoutToolHeading", () => {
  it("drops only the heading the diagram tool wrote", () => {
    expect(withoutToolHeading(DIAGRAM)).toBe("```mermaid\ngraph TD\n```\n")
    expect(withoutToolHeading(NOTE_WITH_DIAGRAM)).toBe(NOTE_WITH_DIAGRAM)
  })
})

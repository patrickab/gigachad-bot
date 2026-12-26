// What kind of content a file's text is, decided from its path and text alone, so every view shows a file as the same thing.
// - How a kind is drawn is each view's choice: the file picker shows HTML as source
// - Images and PDFs are told apart by path before any text is read: `kindOf` of `lib/paths`
import { extOf, kindOf } from "@/lib/paths"
import { isRecord } from "@/lib/utils"
import { isPlotFigure, type PlotFigure } from "./types"

const PLOT_DOCUMENT_SUFFIX = ".plot.json"
const HTML_EXTENSIONS: ReadonlySet<string> = new Set(["html", "htm"])

export type FileContent =
  | { kind: "plot"; figure: PlotFigure }
  /** A `.plot.json` file that holds no figure. */
  | { kind: "brokenPlot" }
  /** A Markdown document the diagram or mind map tool wrote. */
  | { kind: "diagram" }
  | { kind: "html" }
  | { kind: "markdown" }
  | { kind: "source" }

/**
 * The figure a `.json` document holds, null when it holds none.
 *
 * - `.plot.json` (the plot tool's documents): any JSON object, Plotly validates the interior
 * - Any other `.json`: only what `fig.to_json()` writes, a `data` array of traces beside a `layout` object
 */
function plotFigureOf(path: string, text: string): PlotFigure | null {
  const isPlotTool = path.endsWith(PLOT_DOCUMENT_SUFFIX)
  // Cheap guards first: a large unrelated JSON file is edited per keystroke and must not be parsed each time.
  if (!isPlotTool && (!path.endsWith(".json") || !text.includes('"data"') || !text.includes('"layout"'))) return null
  try {
    const parsed: unknown = JSON.parse(text)
    if (!isPlotFigure(parsed)) return null
    if (isPlotTool) return parsed
    return Array.isArray(parsed.data) && parsed.data.every(isRecord) && isRecord(parsed.layout) ? parsed : null
  } catch {
    return null
  }
}

/** What the diagram tool writes above its diagram. */
const TOOL_HEADING = /^# Mermaid diagram\s+(?=```mermaid\b)/

/** A diagram tool's document without its heading, for a view that has no room for it. */
export function withoutToolHeading(text: string): string {
  return text.replace(TOOL_HEADING, "")
}

/** A markmap fence, or the diagram tool's header plus a mermaid fence: a note that merely contains a mermaid block is ordinary Markdown. */
function isDiagramDocument(text: string): boolean {
  return /```markmap\b/i.test(text) || TOOL_HEADING.test(text)
}

export function fileContentOf(path: string, text: string): FileContent {
  const figure = plotFigureOf(path, text)
  if (figure) return { kind: "plot", figure }
  if (path.endsWith(PLOT_DOCUMENT_SUFFIX)) return { kind: "brokenPlot" }
  if (HTML_EXTENSIONS.has(extOf(path))) return { kind: "html" }
  if (kindOf(path) !== "markdown") return { kind: "source" }
  return isDiagramDocument(text) ? { kind: "diagram" } : { kind: "markdown" }
}

// Decides from a text file's path and content what kind of content it is, so that every view treats a file alike.
// A readable notebook comes with its cells and outputs as Markdown.
import { fenceCode } from "@gigachad/chat-ui/fenceCode"
import { extOf, kindOf } from "@/lib/paths"
import { isRecord } from "@/lib/utils"
import { isPlotFigure, type PlotFigure } from "./types"

const HTML_EXTENSIONS: ReadonlySet<string> = new Set(["html", "htm"])

export function isHtmlPath(path: string): boolean {
  return HTML_EXTENSIONS.has(extOf(path))
}

export type FileContent =
  | { kind: "plot"; figure: PlotFigure }
  /** A `.plot.json` file that holds no figure. */
  | { kind: "brokenPlot" }
  /** A Markdown document the diagram or mind map tool wrote. */
  | { kind: "diagram" }
  | { kind: "html" }
  | { kind: "markdown" }
  /** A readable `.ipynb` file; `markdown` holds its output images as data addresses. */
  | { kind: "notebook"; markdown: string }
  | { kind: "source" }

/**
 * The figure a `.json` document holds, null when it holds none.
 *
 * - `.plot.json` (the plot tool's documents): any JSON object
 * - Any other `.json`: only what `fig.to_json()` writes, a `data` array of traces beside a `layout` object
 */
function plotFigureOf(path: string, text: string): PlotFigure | null {
  const isPlotTool = kindOf(path) === "plot"
  // Cheap guards first: a large unrelated JSON file must not be parsed on every keystroke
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

// A note that merely contains a mermaid block is ordinary Markdown
function isDiagramDocument(text: string): boolean {
  return /```markmap\b/i.test(text) || TOOL_HEADING.test(text)
}

const SHOWN_IMAGE_MIMES = ["image/png", "image/jpeg", "image/gif", "image/webp"]
/** The colour codes kernels write into tracebacks and printed text. */
const TERMINAL_CODES = /\x1b\[[\d;?]*[A-Za-z]/g

/** nbformat writes multi-line text as one string or a list of lines; null for anything else. */
function joinedText(value: unknown): string | null {
  if (typeof value === "string") return value
  const isLines = Array.isArray(value) && value.every((line) => typeof line === "string")
  return isLines ? value.join("") : null
}

function plainBlock(text: string): string {
  return fenceCode("text", text.replace(TERMINAL_CODES, ""))
}

/** A `display_data` or `execute_result` bundle: its image, else its plain text, else a note of what is left out. */
function dataMarkdown(data: Record<string, unknown>): string {
  const imageMime = SHOWN_IMAGE_MIMES.find((mime) => mime in data)
  if (imageMime) return `![output](data:${imageMime};base64,${joinedText(data[imageMime])?.replace(/\s/g, "")})`
  const mimes = Object.keys(data)
  const unshownImage = mimes.find((mime) => mime.startsWith("image/"))
  const plainText = joinedText(data["text/plain"])
  if (!unshownImage && plainText !== null) return plainBlock(plainText)
  const unshown = unshownImage ?? mimes[0]
  if (!unshown) return ""
  const format = unshown.split("/")[1]?.split("+")[0].toUpperCase()
  return `[${format} ${unshownImage ? "image" : "output"} not shown]`
}

function outputMarkdown(output: unknown): string {
  if (!isRecord(output)) return ""
  if (output.output_type === "stream") return plainBlock(joinedText(output.text) ?? "")
  if (output.output_type === "error") {
    const traceback = Array.isArray(output.traceback) ? output.traceback.join("\n") : ""
    return plainBlock(traceback || `${output.ename}: ${output.evalue}`)
  }
  return isRecord(output.data) ? dataMarkdown(output.data) : ""
}

function notebookLanguage(metadata: unknown): string {
  if (!isRecord(metadata)) return ""
  const { language_info: languageInfo, kernelspec } = metadata
  if (isRecord(languageInfo) && typeof languageInfo.name === "string") return languageInfo.name
  return isRecord(kernelspec) && typeof kernelspec.language === "string" ? kernelspec.language : ""
}

/** The notebook's cells and outputs as one Markdown text, null when `text` is no readable notebook. */
function notebookMarkdownOf(text: string): string | null {
  let notebook: unknown
  try {
    notebook = JSON.parse(text)
  } catch {
    return null
  }
  if (!isRecord(notebook) || !Array.isArray(notebook.cells)) return null
  const language = notebookLanguage(notebook.metadata)
  const blocks: string[] = []
  for (const cell of notebook.cells) {
    if (!isRecord(cell)) return null
    const source = joinedText(cell.source)
    if (source === null) return null
    if (cell.cell_type === "markdown") blocks.push(source)
    else if (source) blocks.push(fenceCode(cell.cell_type === "code" ? language : "", source))
    if (Array.isArray(cell.outputs)) blocks.push(...cell.outputs.map(outputMarkdown))
  }
  return blocks.filter(Boolean).join("\n\n")
}

export function fileContentOf(path: string, text: string): FileContent {
  const notebookMarkdown = path.endsWith(".ipynb") ? notebookMarkdownOf(text) : null
  if (notebookMarkdown !== null) return { kind: "notebook", markdown: notebookMarkdown }
  const figure = plotFigureOf(path, text)
  if (figure) return { kind: "plot", figure }
  if (kindOf(path) === "plot") return { kind: "brokenPlot" }
  if (isHtmlPath(path)) return { kind: "html" }
  if (kindOf(path) !== "markdown") return { kind: "source" }
  return isDiagramDocument(text) ? { kind: "diagram" } : { kind: "markdown" }
}

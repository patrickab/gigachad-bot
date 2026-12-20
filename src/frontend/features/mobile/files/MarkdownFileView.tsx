// The phone's read-only view of a document file (contract mobile-ui): markdown with math and diagrams through
// `LaTeXMarkdown`, or a `.plot.json` document (the plot tool's output) as its Plotly figure.
// - Used by `/m/file` for a canvas's document window and by `/m/document` for a workbench document; takes only a path
// - Relative image links resolve against the document's folder
"use client"

import { loadFileViewerText } from "@/lib/client"
import { plotFigureOf, type PlotFigure } from "@/lib/domain/types"
import { dirName } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { useLoaded } from "@/hooks/useLoaded"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { PlotElement } from "@/components/content/PlotElement"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"

const PLOT_DOCUMENT_SUFFIX = ".plot.json"

type DocumentContent =
  | { kind: "markdown"; text: string }
  | { kind: "plot"; figure: PlotFigure }

async function loadDocument(path: string): Promise<DocumentContent> {
  const text = await loadFileViewerText(path)
  if (!path.endsWith(PLOT_DOCUMENT_SUFFIX)) return { kind: "markdown", text }
  const figure = plotFigureOf(path, text)
  if (!figure) throw new Error("Malformed plot document")
  return { kind: "plot", figure }
}

/** A document at full width: rendered markdown, or the figure of a plot document. */
export function MarkdownFileView({ path }: { path: string }) {
  const { value: document, error } = useLoaded(path, loadDocument)
  if (error) return <p role="alert" className="px-4 py-6 text-center text-sm text-ink-faint">{errorMessage(error, "Could not load the document")}</p>
  if (!document) return <LoadingPlaceholder />
  if (document.kind === "plot") return <div className="px-2 py-3"><PlotElement figure={document.figure} /></div>
  return (
    <article className="px-4 py-3">
      <LaTeXMarkdown content={document.text} imageDirectory={dirName(path)} />
    </article>
  )
}

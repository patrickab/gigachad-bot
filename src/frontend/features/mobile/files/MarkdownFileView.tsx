// The phone's read-only view of a document file (contract mobile-ui): markdown with math and diagrams through
// `LaTeXMarkdown`, or a plot (`fileContentOf`, such as the plot tool's `.plot.json`) as its Plotly figure.
// - Used by `/m/file` for a canvas's document window and by `/m/document` for a workbench document; takes only a path
// - Follows the file: a change is read behind the shown content and replaces it in place, so the reader's scroll position
//   stays; unmounting the content meanwhile would send the page to its top
// - Relative image links resolve against the document's folder
"use client"

import { useCallback, useEffect, useState } from "react"
import { loadFileViewerText } from "@/lib/client"
import { fileContentOf } from "@/lib/domain/fileContent"
import type { PlotFigure } from "@/lib/domain/types"
import { cancelInteraction } from "@/lib/perf"
import { dirName } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import { useLoaded } from "@/hooks/useLoaded"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import "@/components/content/markdown/MarkdownRenderer"
import { PlotElement } from "@/components/content/PlotElement"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { useFilePainted } from "../ui"

type DocumentContent =
  | { kind: "markdown"; text: string }
  | { kind: "plot"; figure: PlotFigure }

async function loadDocument(path: string): Promise<DocumentContent> {
  const text = await loadFileViewerText(path)
  const content = fileContentOf(path, text)
  if (content.kind === "brokenPlot") throw new Error("Malformed plot document")
  return content.kind === "plot" ? content : { kind: "markdown", text }
}

/** The document at `path`, read again on every change of the file. The last content read stays until the next one arrives,
 *  also when a read fails; null before the first. */
function useFollowedDocument(path: string): { document: DocumentContent | null; error: unknown } {
  const [revision, setRevision] = useState(0)
  useFollowFiles([path], () => setRevision((current) => current + 1))

  const [latest, setLatest] = useState<{ path: string; document: DocumentContent } | null>(null)
  const load = useCallback(() => loadDocument(path), [path])
  const { value, error } = useLoaded(revision, load)
  useResetOnChange(value, (document) => {
    if (document) setLatest({ path, document })
  })
  return { document: latest?.path === path ? latest.document : null, error }
}

/** A document at full width: rendered markdown, or the figure of a plot document. */
export function MarkdownFileView({ path }: { path: string }) {
  const { document, error } = useFollowedDocument(path)
  useFilePainted(document !== null)
  const isUnreadable = document === null && error !== null
  useEffect(() => {
    if (isUnreadable) cancelInteraction("open_file")
  }, [isUnreadable])
  return (
    <>
      {error !== null && <p role="alert" className="px-4 py-6 text-center text-sm text-ink-faint">{errorMessage(error, "Could not load the document")}</p>}
      {document ? <DocumentBody document={document} path={path} /> : error === null && <LoadingPlaceholder />}
    </>
  )
}

function DocumentBody({ document, path }: { document: DocumentContent; path: string }) {
  if (document.kind === "plot") return <div className="px-2 py-3"><PlotElement figure={document.figure} /></div>
  return (
    <article className="px-4 py-3">
      <LaTeXMarkdown content={document.text} imageDirectory={dirName(path)} />
    </article>
  )
}

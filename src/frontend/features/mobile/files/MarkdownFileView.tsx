// The phone's read-only view of a document file, rendered markdown or a plot. It follows the file, keeping the scroll position.
"use client"

import { useCallback, useEffect, useState } from "react"
import { loadFileViewerText } from "@/lib/client"
import { fileContentOf } from "@/lib/domain/fileContent"
import type { PlotFigure } from "@/lib/domain/types"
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

// The last content stays until the next arrives, also when a read fails: unmounting it would scroll the page to its top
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

export function MarkdownFileView({ path }: { path: string }) {
  const { document, error } = useFollowedDocument(path)
  useFilePainted(document !== null, document === null && error !== null)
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

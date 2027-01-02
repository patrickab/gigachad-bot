// The phone's read-only view of a document file, rendered markdown or a plot. It follows the file, keeping the scroll position.
"use client"

import { dirName } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { loadRenderedDocument, useFollowedFile, type RenderedDocument } from "@/hooks/useFollowedFile"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import "@/components/content/markdown/MarkdownRenderer"
import { PlotElement } from "@/components/content/PlotElement"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { AlertNote, useFilePainted } from "../ui"

export function MarkdownFileView({ path }: { path: string }) {
  // The last content stays when a read fails: unmounting it would scroll the page to its top
  const { latest: document, error } = useFollowedFile(path, loadRenderedDocument)
  useFilePainted(document !== null, document === null && error !== null)
  return (
    <>
      {error !== null && <AlertNote>{errorMessage(error, "Could not load the document")}</AlertNote>}
      {document ? <DocumentBody document={document} path={path} /> : error === null && <LoadingPlaceholder />}
    </>
  )
}

function DocumentBody({ document, path }: { document: RenderedDocument; path: string }) {
  if (document.kind === "plot") return <div className="px-2 py-3"><PlotElement figure={document.figure} /></div>
  return (
    <article className="px-4 py-3">
      <LaTeXMarkdown content={document.text} imageDirectory={dirName(path)} />
    </article>
  )
}

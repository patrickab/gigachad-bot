// The phone's view of a PDF file: the shared viewer over the whole screen, which also ends the measured opening of the file.
"use client"

import { useState } from "react"
import { fileViewerRawUrl } from "@/lib/client"
import { LazyPdfViewer } from "@/components/content/LazyPdfViewer"
import { useFilePainted } from "../ui"

/** `documentKey` names the document when its `path` changes with its content: page and zoom are kept. */
export function PdfFileView({ path, documentKey = path }: { path: string; documentKey?: string }) {
  const [hasDrawnPage, setDrawnPage] = useState(false)
  useFilePainted(hasDrawnPage)
  return <LazyPdfViewer url={fileViewerRawUrl(path)} documentKey={documentKey} onPageRenderSettled={() => setDrawnPage(true)} />
}

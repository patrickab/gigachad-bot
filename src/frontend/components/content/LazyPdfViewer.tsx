// The PDF viewer and the small PDF preview, loaded in the browser on first use. A host that knows a PDF is coming can
// load the viewer ahead.
"use client"

import { useState, type ComponentProps } from "react"
import dynamic from "next/dynamic"
import { PDF_WORKER_URL } from "@/lib/paths"
import type { PdfViewer } from "./PdfViewer"

// Import both only from here: one static import puts react-pdf and pdf.js back into the importer's bundle
const importViewer = () => import("./PdfViewer").then((m) => ({ default: m.PdfViewer }))
const DynamicPdfViewer = dynamic(importViewer, { ssr: false })

let preloadedViewer: typeof PdfViewer | null = null

/** Loads the viewer's code and fills the HTTP cache with pdf.js's worker. What fails here is loaded again by the viewer. */
export function preloadPdfViewer(): void {
  if (preloadedViewer) return
  importViewer().then((m) => { preloadedViewer = m.default }, () => {})
  // Read to the end, else the answer may not be cached
  fetch(PDF_WORKER_URL).then((response) => response.blob()).catch(() => {})
}

export function LazyPdfViewer(props: ComponentProps<typeof PdfViewer>) {
  // A preloaded viewer is rendered directly: React reveals a suspended one 300 ms late even when its code is there.
  // Chosen once, as a change of component would remount the document
  const [Viewer] = useState(() => preloadedViewer ?? DynamicPdfViewer)
  return <Viewer {...props} />
}

export const LazyPdfPages = dynamic(
  () => import("./pdf/PdfPages").then((m) => ({ default: m.PdfPages })),
  { ssr: false },
)

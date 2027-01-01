// The PDF viewer and the small PDF preview, loaded in the browser on first use. A host that knows a PDF is coming can
// load the viewer ahead.
"use client"

import dynamic from "next/dynamic"
import { lazyView } from "@/hooks/lazyView"
import { PDF_WORKER_URL } from "@/lib/paths"

// Import both only from here: one static import puts react-pdf and pdf.js back into the importer's bundle
export const LazyPdfViewer = lazyView(() => import("./PdfViewer").then((m) => m.PdfViewer))

let workerDownload: Promise<void> | null = null

async function downloadPdfWorker(): Promise<void> {
  const response = await fetch(PDF_WORKER_URL)
  if (!response.ok) throw new Error(`Fetching the pdf.js worker failed with status ${response.status}`)
  // Read to the end, else the answer may not be cached
  await response.blob()
}

/** Loads the viewer's code and fills the HTTP cache with pdf.js's worker. What fails here is loaded again by the viewer. */
export function preloadPdfViewer(): void {
  LazyPdfViewer.preload()
  // Once: the worker is served `no-cache`, so every further fetch would ask the server again
  workerDownload ??= downloadPdfWorker().catch(() => { workerDownload = null })
}

export const LazyPdfPages = dynamic(
  () => import("./pdf/PdfPages").then((m) => ({ default: m.PdfPages })),
  { ssr: false },
)

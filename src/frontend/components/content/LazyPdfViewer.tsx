// The PDF viewer and the small PDF preview, loaded in the browser on first use.
"use client"

import dynamic from "next/dynamic"

// Import both only from here: one static import puts react-pdf and pdf.js back into the importer's bundle
export const LazyPdfViewer = dynamic(
  () => import("./PdfViewer").then((m) => ({ default: m.PdfViewer })),
  { ssr: false },
)

export const LazyPdfPages = dynamic(
  () => import("./pdf/PdfPages").then((m) => ({ default: m.PdfPages })),
  { ssr: false },
)

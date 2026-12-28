// Own module: a static import would pull react-pdf and pdf.js into every importer's bundle.
"use client"

import dynamic from "next/dynamic"

export const LazyAnnotatedPdfViewer = dynamic(
  () => import("./AnnotatedPdfViewer").then((m) => ({ default: m.AnnotatedPdfViewer })),
  { ssr: false },
)

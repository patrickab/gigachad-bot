"use client"

import dynamic from "next/dynamic"

// Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's bundle.
export const LazyPdfAssistant = dynamic(
  () => import("./PdfAssistant").then((m) => ({ default: m.PdfAssistant })),
  { ssr: false },
)

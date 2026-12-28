// Own module: a static import would put the PDF assistant and its chat in the start page's bundle.
"use client"

import dynamic from "next/dynamic"

export const LazyPdfAssistant = dynamic(
  () => import("./PdfAssistant").then((m) => ({ default: m.PdfAssistant })),
  { ssr: false },
)

"use client"

import dynamic from "next/dynamic"

// Own module, like LazyAnnotatedPdfViewer: a static import would put every document viewer and editor in the start page's bundle.
export const LazyDocumentEditor = dynamic(
  () => import("./DocumentEditor").then((m) => ({ default: m.DocumentEditor })),
  { ssr: false },
)

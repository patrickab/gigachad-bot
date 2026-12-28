// Loads the document editor on demand, so its viewers and editors stay out of the start page's bundle.
"use client"

import dynamic from "next/dynamic"

export const LazyDocumentEditor = dynamic(
  () => import("./DocumentEditor").then((m) => ({ default: m.DocumentEditor })),
  { ssr: false },
)

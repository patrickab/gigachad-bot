"use client"

import dynamic from "next/dynamic"

// Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surface in the start page's bundle.
export const LazyDiffViewer = dynamic(
  () => import("./DiffViewer").then((m) => ({ default: m.DiffViewer })),
  { ssr: false },
)

// The client-only entry points of the code review views, each loaded on first render.
"use client"

import dynamic from "next/dynamic"

// Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surfaces in the start page's bundle.
export const LazyDiffViewer = dynamic(
  () => import("./DiffViewer").then((m) => ({ default: m.DiffViewer })),
  { ssr: false },
)

export const LazyBranchDiff = dynamic(
  () => import("./BranchDiff").then((m) => ({ default: m.BranchDiff })),
  { ssr: false },
)

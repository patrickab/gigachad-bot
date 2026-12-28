// Own module: a static import would put the diff and review views in the start page's bundle.
"use client"

import dynamic from "next/dynamic"

export const LazyDiffViewer = dynamic(
  () => import("./DiffViewer").then((m) => ({ default: m.DiffViewer })),
  { ssr: false },
)

export const LazyBranchDiff = dynamic(
  () => import("./BranchDiff").then((m) => ({ default: m.BranchDiff })),
  { ssr: false },
)

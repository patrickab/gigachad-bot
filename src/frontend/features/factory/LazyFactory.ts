"use client"

import dynamic from "next/dynamic"

// Own module, like LazyAnnotatedPdfViewer: a static import would put the board, task view and dialogs in the start page's bundle.
export const LazyFactorySurface = dynamic(
  () => import("./FactorySurface").then((m) => ({ default: m.FactorySurface })),
  { ssr: false },
)

export const LazyTaskBriefWindow = dynamic(
  () => import("./TaskBriefWindow").then((m) => ({ default: m.TaskBriefWindow })),
  { ssr: false },
)

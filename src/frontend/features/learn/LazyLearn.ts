"use client"

import dynamic from "next/dynamic"

// Own module, like LazyAnnotatedPdfViewer: only a learn tab shows these, a static import would put them in the start page's bundle.
export const LazyLearnSurface = dynamic(
  () => import("./LearnSurface").then((m) => ({ default: m.LearnSurface })),
  { ssr: false },
)

export const LazyLearnModelSelector = dynamic(
  () => import("./LearnModel").then((m) => ({ default: m.LearnModelSelector })),
  { ssr: false },
)

export const LazyLearnReasoningSelector = dynamic(
  () => import("./LearnModel").then((m) => ({ default: m.LearnReasoningSelector })),
  { ssr: false },
)

export const LazyLearnPlanButton = dynamic(
  () => import("./LearnPlanButton").then((m) => ({ default: m.LearnPlanButton })),
  { ssr: false },
)

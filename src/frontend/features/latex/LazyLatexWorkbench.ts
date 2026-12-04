"use client"

import dynamic from "next/dynamic"

// Own module, like LazyAnnotatedPdfViewer: a static import would put the LaTeX workbench in the start page's bundle.
export const LazyLatexWorkbench = dynamic(
  () => import("./LatexWorkbench").then((m) => ({ default: m.LatexWorkbench })),
  { ssr: false },
)

// Loads the LaTeX workbench on demand, to keep it out of the start page's bundle.
"use client"

import dynamic from "next/dynamic"

export const LazyLatexWorkbench = dynamic(
  () => import("./LatexWorkbench").then((m) => ({ default: m.LatexWorkbench })),
  { ssr: false },
)

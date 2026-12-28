// Own module: a static import would put the OCR panel in the start page's bundle.
"use client"

import dynamic from "next/dynamic"

export const LazyOCRPanel = dynamic(
  () => import("./OCRPanel").then((m) => ({ default: m.OCRPanel })),
  { ssr: false },
)

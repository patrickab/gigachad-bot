"use client"

import dynamic from "next/dynamic"

// Own module, like LazyAnnotatedPdfViewer: the OCR panel opens only after an OCR drawing, a static import would put it in the start page's bundle.
export const LazyOCRPanel = dynamic(
  () => import("./OCRPanel").then((m) => ({ default: m.OCRPanel })),
  { ssr: false },
)

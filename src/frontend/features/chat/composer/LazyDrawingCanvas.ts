"use client"

import dynamic from "next/dynamic"

// Own module, like LazyAnnotatedPdfViewer: the drawing canvas opens on demand, a static import would put it in the start page's bundle.
export const LazyDrawingCanvas = dynamic(
  () => import("./DrawingCanvas").then((m) => ({ default: m.DrawingCanvas })),
  { ssr: false },
)

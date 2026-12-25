// The message box's drawing canvas, loaded when a drawing is first opened.
// - Own module, like `LazyAnnotatedPdfViewer`: a static import of `DrawingCanvas` would put it in the start page's bundle
"use client"

import dynamic from "next/dynamic"

export const LazyDrawingCanvas = dynamic(
  () => import("./DrawingCanvas").then((m) => ({ default: m.DrawingCanvas })),
  { ssr: false },
)

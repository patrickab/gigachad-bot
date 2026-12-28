// The message box's drawing canvas, loaded on demand to keep it out of the start page's bundle.
"use client"

import dynamic from "next/dynamic"

export const LazyDrawingCanvas = dynamic(
  () => import("./DrawingCanvas").then((m) => ({ default: m.DrawingCanvas })),
  { ssr: false },
)

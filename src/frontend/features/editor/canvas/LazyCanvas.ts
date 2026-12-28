// The canvas views, loaded on demand so that no importer bundles the canvas editor.
"use client"

import { createContext } from "react"
import dynamic from "next/dynamic"

/** Receives every canvas screenshot as a PNG, e.g. to attach it to a chat. Here, so that its provider stays out of the canvas bundle. */
export const CanvasCaptureContext = createContext<((png: File) => void) | null>(null)

export const LazyCompanionCanvas = dynamic(
  () => import("./CompanionCanvas").then((m) => ({ default: m.CompanionCanvas })),
  { ssr: false },
)

export const LazyCanvasDocumentEditor = dynamic(
  () => import("./CanvasDocumentEditor").then((m) => ({ default: m.CanvasDocumentEditor })),
  { ssr: false },
)

export const LazyFileCanvasEditor = dynamic(
  () => import("./FileCanvasEditor").then((m) => ({ default: m.FileCanvasEditor })),
  { ssr: false },
)

export const LazySharedCanvas = dynamic(
  () => import("./SharedCanvas").then((m) => ({ default: m.SharedCanvas })),
  { ssr: false },
)

// The canvas views, loaded on demand so that no importer bundles the canvas editor.
"use client"

import { createContext } from "react"
import { lazyView } from "@/hooks/lazyView"

/** Receives every canvas screenshot as a PNG, e.g. to attach it to a chat. Here, so that its provider stays out of the canvas bundle. */
export const CanvasCaptureContext = createContext<((png: File) => void) | null>(null)

export const LazyCompanionCanvas = lazyView(() => import("./CompanionCanvas").then((m) => m.CompanionCanvas))

export const LazyCanvasDocumentEditor = lazyView(() => import("./CanvasDocumentEditor").then((m) => m.CanvasDocumentEditor))

export const LazyFileCanvasEditor = lazyView(() => import("./FileCanvasEditor").then((m) => m.FileCanvasEditor))

export const LazySharedCanvas = lazyView(() => import("./SharedCanvas").then((m) => m.SharedCanvas))

// Loads one canvas for the phone's read-only viewer. A stored canvas is kept current while shown; a disk canvas, whose key
// starts with `/`, is read once. Mount once per key.
"use client"

import { useCallback, useEffect, useState } from "react"
import { useCollaborativeCanvas } from "@/features/editor/canvas/useCollaborativeCanvas"
import { canvasEndpoint, loadFileViewerText } from "@/lib/client"
import { parseCanvasDoc, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { describeError } from "@/lib/utils"

export interface CanvasLoad {
  /** Null until loaded. */
  document: CanvasDocument | null
  /** Set only while there is no document to show. */
  error: string | null
  retry: () => void
}

export function isDiskCanvas(canvasKey: string): boolean {
  return canvasKey.startsWith("/")
}

export function useStoredCanvas(canvasKey: string): CanvasLoad {
  const { document, failureMessage, retry } = useCollaborativeCanvas(canvasEndpoint(canvasKey))
  return { document, error: document ? null : failureMessage ?? null, retry }
}

export function useDiskCanvas(path: string): CanvasLoad {
  const [document, setDocument] = useState<CanvasDocument | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let isActive = true
    loadFileViewerText(path)
      .then((text) => { if (isActive) setDocument(parseCanvasDoc(text)) })
      .catch((cause: unknown) => { if (isActive) setError(describeError(cause)) })
    return () => { isActive = false }
  }, [path, attempt])

  const retry = useCallback(() => {
    setError(null)
    setAttempt((count) => count + 1)
  }, [])

  return { document, error, retry }
}

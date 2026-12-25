// Loads one canvas for the phone's read-only viewer and keeps it current while shown.
// - A key starting with `/` is a disk canvas: read once as text and parsed, no live updates
// - Any other key is a stored canvas: the snapshot, then the gapless mutation stream after its revision; the stream's
//   connection state reaches the screen header through the data layer's aggregate state. A stream that asks for a resync
//   is replaced: snapshot again, then a new stream from its revision
// - Read-only: never sends mutations, so the desktop's collaboration overlay (pending, in-flight) is not needed here
"use client"

import { useCallback, useEffect, useState } from "react"
import { canvasEndpoint, loadCanvasSnapshot, loadFileViewerText, subscribeToCanvasMutationBatches } from "@/lib/client"
import { applyCanvasMutations, parseCanvasDoc, type CanvasDocument, type CanvasMutation } from "@/lib/domain/canvasDocument"
import { describeError } from "@/lib/utils"

interface CanvasLoad {
  document: CanvasDocument | null
  error: string | null
  retry: () => void
}

export function isDiskCanvas(canvasKey: string): boolean {
  return canvasKey.startsWith("/")
}

/** Canvas `canvasKey` as stored now, null until loaded; mount it once per key. */
export function useCanvasDocument(canvasKey: string): CanvasLoad {
  const [document, setDocument] = useState<CanvasDocument | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let isActive = true
    let stopStream = () => {}
    const show = (loaded: CanvasDocument) => { if (isActive) setDocument(loaded) }
    const fail = (cause: unknown) => { if (isActive) setError(describeError(cause)) }

    if (isDiskCanvas(canvasKey)) {
      loadFileViewerText(canvasKey).then((text) => show(parseCanvasDoc(text))).catch(fail)
    } else {
      const endpoint = canvasEndpoint(canvasKey)
      const follow = () => {
        loadCanvasSnapshot(endpoint).then(({ revision, document: snapshot }) => {
          if (!isActive) return
          let current = snapshot
          show(current)
          const followBatch = ({ mutations }: { mutations: CanvasMutation[] }) => {
            current = applyCanvasMutations(current, mutations)
            show(current)
          }
          stopStream = subscribeToCanvasMutationBatches(endpoint, revision, followBatch, () => {}, follow)
        }, fail)
      }
      follow()
    }
    return () => {
      isActive = false
      stopStream()
    }
  }, [canvasKey, attempt])

  const retry = useCallback(() => {
    setError(null)
    setAttempt((count) => count + 1)
  }, [])

  return { document, error, retry }
}

// Prepares a workbench file on disk before it opens, asking the backend once per item.
"use client"

import { useEffect, useEffectEvent, useState } from "react"
import { prepareWorkbench, type PreparedWorkbench } from "@/lib/client"
import { errorMessage } from "@/lib/utils"

// Kept across double effects and remounts. A moved document's stored key stays until a mounted item takes the move, so it is not lost
const preparing = new Map<string, Promise<PreparedWorkbench>>()

function prepareOnce(path: string): Promise<PreparedWorkbench> {
  const known = preparing.get(path)
  if (known) return known
  const request = prepareWorkbench(path)
  preparing.set(path, request)
  request.then(
    (result) => { if (result.path !== path) preparing.set(result.path, request) },
    () => { if (preparing.get(path) === request) preparing.delete(path) },
  )
  return request
}

/**
 * A stored document moves to disk, its new path goes to `onMoved`.
 * Other paths of the same `sessionKey`, a rename or a LaTeX buffer switch, stay ready.
 */
export function usePreparedWorkbench(path: string, onMoved: (path: string) => void, sessionKey?: string) {
  const [prepared, setPrepared] = useState<{ path: string; session: string } | null>(null)
  const [failure, setFailure] = useState<string | null>(null)
  const [requestedPath, setRequestedPath] = useState(path)
  const [attempt, setAttempt] = useState(0)
  const session = sessionKey ?? path
  const ready = prepared !== null && (prepared.path === path || prepared.path === sessionKey || prepared.session === session)
  const reportMoved = useEffectEvent(onMoved)

  // An earlier path's failure must not hide this path's answer.
  if (requestedPath !== path) {
    setRequestedPath(path)
    setFailure(null)
  }

  useEffect(() => {
    if (ready) return
    let cancelled = false
    prepareOnce(path).then(
      (result) => {
        if (cancelled) return
        setPrepared({ path: result.path, session })
        if (result.path === path) return
        // The stored key is gone, a new document of that name must prepare on its own.
        preparing.delete(path)
        reportMoved(result.path)
      },
      (cause: unknown) => { if (!cancelled) setFailure(errorMessage(cause, "Could not open this file in the workbench")) },
    )
    return () => { cancelled = true }
  }, [path, session, ready, attempt])

  const retry = () => {
    setFailure(null)
    setAttempt((count) => count + 1)
  }
  return { ready, error: ready ? null : failure, retry }
}

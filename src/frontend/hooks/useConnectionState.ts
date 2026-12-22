// The data layer's connection health for React: what the ambient indicators show and composers block on.
"use client"

import { useEffect, useState, useSyncExternalStore } from "react"
import { connectionState, isBackendReachable, subscribeConnectionState, type ConnectionState } from "@/lib/client"

/** Pause between two reachability checks while a stream is down. */
const RECHECK_MS = 2_000

/** The aggregate state of the data layer's streams; `open` on the server and before hydration. */
export function useConnectionState(): ConnectionState {
  return useSyncExternalStore(subscribeConnectionState, connectionState, () => "open" as const)
}

/**
 * Whether the backend itself is down, not just one stream.
 *
 * The aggregate state is the worst of all streams, so a single failing one only triggers the check: the backend counts
 * as down when it also leaves a request unanswered. Nothing is polled while every stream is up.
 */
export function useIsBackendDown(): boolean {
  const state = useConnectionState()
  // `connecting` is a page still loading, not an outage.
  const isStreamDown = state === "reconnecting" || state === "offline"
  const [isUnreachable, setIsUnreachable] = useState(false)

  useEffect(() => {
    if (!isStreamDown) return
    let isStopped = false
    let timer: ReturnType<typeof setTimeout> | undefined
    async function check() {
      const isReachable = await isBackendReachable()
      if (isStopped) return
      setIsUnreachable(!isReachable)
      timer = setTimeout(check, RECHECK_MS)
    }
    void check()
    return () => {
      isStopped = true
      clearTimeout(timer)
      setIsUnreachable(false)
    }
  }, [isStreamDown])

  return isStreamDown && isUnreachable
}

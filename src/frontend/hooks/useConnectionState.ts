// The health of the backend connection, as React state.
"use client"

import { useEffect, useState, useSyncExternalStore } from "react"
import { connectionState, isBackendReachable, subscribeConnectionState, type ConnectionState } from "@/lib/client"

const RECHECK_MS = 2_000

/** The aggregate state of the data layer's streams; `open` on the server and before hydration. */
export function useConnectionState(): ConnectionState {
  return useSyncExternalStore(subscribeConnectionState, connectionState, () => "open" as const)
}

/** Whether the backend itself is down: a stream has dropped and a request goes unanswered too. Nothing is polled while every stream is up. */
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

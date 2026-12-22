// The data layer's aggregate connection state for React: what the ambient indicators show and composers block on.
"use client"

import { useSyncExternalStore } from "react"
import { connectionState, subscribeConnectionState, type ConnectionState } from "@/lib/client"

/** The aggregate state of the data layer's streams; `open` on the server and before hydration. */
export function useConnectionState(): ConnectionState {
  return useSyncExternalStore(subscribeConnectionState, connectionState, () => "open" as const)
}

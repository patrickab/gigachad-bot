// The connection to the backend as a small status line: dot and word, nothing while it is open.
"use client"

import { StatusDot } from "@/components/ui/StatusDot"
import { useConnectionState } from "@/hooks/useConnectionState"
import type { ConnectionState } from "@/lib/client"
import { cn } from "@/lib/utils"

const LABEL: Record<Exclude<ConnectionState, "open">, string> = {
  connecting: "Connecting",
  reconnecting: "Reconnecting",
  offline: "Offline",
}

export function ConnectionStatus({ className }: { className?: string }) {
  const state = useConnectionState()
  if (state === "open") return null
  return (
    <span role="status" className={cn("flex shrink-0 items-center gap-1.5 text-xs text-ink-subtle", className)}>
      <StatusDot tone={state === "offline" ? "error" : "active"} />
      {LABEL[state]}
    </span>
  )
}

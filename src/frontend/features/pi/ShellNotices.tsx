// Shows that a background session of pi-interactive-shell ended: one line with its name, outcome and duration.
// Importing this module registers it.
"use client"

import { isRecord } from "@/lib/utils"
import { registerMessageRenderer } from "./renderers"
import type { CustomMessage } from "./types"

const detailsOf = (message: CustomMessage): Record<string, unknown> => (isRecord(message.details) ? message.details : {})

/** The session ended well: the notice is for the agent only, the transcript leaves it out. */
export function isSilentShellNotice(message: CustomMessage): boolean {
  if (message.customType !== "interactive-shell-transfer") return false
  const details = detailsOf(message)
  return typeof details.sessionId === "string" && details.exitCode === 0
}

registerMessageRenderer("interactive-shell-transfer", (message, next) => {
  const details = detailsOf(message)
  if (typeof details.sessionId !== "string" || !details.sessionId) return next()
  const failed = typeof details.exitCode === "number" && details.exitCode !== 0
  const outcome = failed ? `failed (exit ${details.exitCode})` : "finished"
  const duration = typeof details.duration === "string" && details.duration ? ` · ${details.duration}` : ""
  return (
    <p className={`my-1 truncate text-xs ${failed ? "text-danger" : "text-ink-muted"}`}>
      {details.sessionId} {outcome}{duration}
    </p>
  )
})

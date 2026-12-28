// What a button shows of its last action, such as a copy: succeeded or failed for a moment, then idle again.
// - Pair the icon with an alert beside the button: the icon says nothing to a screen reader
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { Check, CircleAlert, Copy } from "lucide-react"

export type ActionOutcome = "idle" | "succeeded" | "failed"

const SHOWN_MS = { succeeded: 1500, failed: 4000 }

/** The icon of a copy button after each outcome. */
export const COPY_ICONS = { idle: Copy, succeeded: Check, failed: CircleAlert }

/** Runs an action and reports its outcome for a moment once it has settled; a rejection counts as failed. */
export function useActionFeedback(): { outcome: ActionOutcome; run: (action: () => Promise<void>) => void } {
  const [outcome, setOutcome] = useState<ActionOutcome>("idle")
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => () => clearTimeout(timer.current), [])
  const run = useCallback((action: () => Promise<void>) => {
    const show = (settled: "succeeded" | "failed") => {
      setOutcome(settled)
      clearTimeout(timer.current)
      timer.current = setTimeout(() => setOutcome("idle"), SHOWN_MS[settled])
    }
    action().then(() => show("succeeded"), () => show("failed"))
  }, [])
  return { outcome, run }
}

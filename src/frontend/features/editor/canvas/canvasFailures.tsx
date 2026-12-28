// Failed user actions on the canvas: the one failure shown, the place it belongs to, and the line that shows it.
"use client"

import { useRef, useState } from "react"
import { X } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { cn, errorMessage } from "@/lib/utils"

export type CanvasActionPlace = "canvas" | "add-menu" | { attachmentId: string }

export interface CanvasFailure {
  place: CanvasActionPlace
  message: string
}

interface CanvasActionReport {
  succeeded: () => void
  failed: (whatFailed: string, cause: unknown) => void
}

export type BeginCanvasAction = (place: CanvasActionPlace) => CanvasActionReport

/** The latest failure of a canvas's actions, until it is dismissed or an action started after it succeeds. */
export function useCanvasFailures() {
  const [failure, setFailure] = useState<CanvasFailure | null>(null)
  const latestFailure = useRef<CanvasFailure | null>(null)
  const show = (next: CanvasFailure | null) => {
    latestFailure.current = next
    setFailure(next)
  }

  const beginAction: BeginCanvasAction = (place) => {
    const failureAtStart = latestFailure.current
    return {
      // A failure told while this action ran stays: the user may not have read it yet
      succeeded: () => { if (latestFailure.current === failureAtStart) show(null) },
      failed: (whatFailed, cause) => show({ place, message: `${whatFailed}: ${errorMessage(cause, "unknown reason")}` }),
    }
  }
  const dismiss = () => show(null)

  return { failure, beginAction, dismiss }
}

export function CanvasFailureLine({ failure, onDismiss, className }: { failure: CanvasFailure; onDismiss: () => void; className?: string }) {
  return (
    <div className={cn("flex items-start gap-2 bg-surface px-3 py-1.5 font-sans", className)} onPointerDown={(e) => e.stopPropagation()}>
      <ErrorText className="min-w-0 flex-1 text-[11px] wrap-anywhere">{failure.message}</ErrorText>
      <IconButton icon={X} label="Dismiss error" onClick={onDismiss} className="pointer-events-auto h-auto w-auto rounded p-0.5 text-ink-faint hover:bg-transparent [&>svg]:size-3" />
    </div>
  )
}

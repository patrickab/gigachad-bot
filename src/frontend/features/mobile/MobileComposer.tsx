// The phone composer (contract mobile-ui): a growing text field with Send, Stop while a run streams, and, where the
// session allows sending into a run, the user's pick of steer (into the running turn) or follow-up (after it).
// - Send is a button, never Enter: the phone keyboard's Enter writes a new line
// - The draft stays until `onSend` resolves; a rejection keeps it and shows the reason
// - Texts `onInterrupt` hands back (held follow-ups) go in front of the draft
// - Used by the thread session (`thread/ThreadConversation`) and by the chat session
"use client"

import { useState, type FormEvent, type ReactNode } from "react"
import { ArrowUp, Square } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { cn, describeError } from "@/lib/utils"

/** `prompt` while idle; while running the user's pick: `steer` into the turn or `followUp` after it. */
export type ComposerSendMode = "prompt" | "steer" | "followUp"
type QueueMode = Exclude<ComposerSendMode, "prompt">

const QUEUE_MODES: { mode: QueueMode; label: string }[] = [
  { mode: "steer", label: "Steer" },
  { mode: "followUp", label: "Follow up" },
]
const MAX_ROWS = 6

export interface MobileComposerProps {
  isRunning: boolean
  /** Nothing can be sent or stopped yet, e.g. before the session is read. */
  disabled?: boolean
  /** Rejects to keep the draft; the rejection's message is shown. */
  onSend: (text: string, mode: ComposerSendMode) => Promise<void>
  /** Stops the run; resolves texts to put back into the draft. */
  onInterrupt: () => Promise<string[]>
  /** While running, offer steer or follow-up; absent, sending waits until the run ends. */
  canSendWhileRunning?: boolean
  /** Messages held for after the run, oldest first, listed above the field. */
  queued?: readonly string[]
  /** Why the oldest queued message did not go out, with a button that takes them all back into the draft. */
  waiting?: string | null
  /** While a queued message is being sent, none can be taken back. */
  isSendingQueued?: boolean
  /** Controls at the start of the action row, e.g. a model picker. */
  controls?: ReactNode
  placeholder?: string
}

export function MobileComposer({
  isRunning, disabled = false, onSend, onInterrupt, canSendWhileRunning = false, queued = [], waiting = null, isSendingQueued = false, controls, placeholder = "Message",
}: MobileComposerProps) {
  const [draft, setDraft] = useState("")
  const [queueMode, setQueueMode] = useState<QueueMode>("steer")
  const [isSending, setIsSending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const isSendBlockedByRun = isRunning && !canSendWhileRunning
  const canSend = !disabled && !isSending && !isSendBlockedByRun && draft.trim().length > 0
  const rows = Math.min(MAX_ROWS, draft.split("\n").length)

  const send = async (event: FormEvent) => {
    event.preventDefault()
    if (!canSend) return
    setIsSending(true)
    setError(null)
    try {
      await onSend(draft.trim(), isRunning ? queueMode : "prompt")
      setDraft("")
    } catch (reason) {
      setError(describeError(reason))
    } finally {
      setIsSending(false)
    }
  }

  const interrupt = async () => {
    setError(null)
    try {
      const restored = await onInterrupt()
      if (restored.length > 0) setDraft((current) => [...restored, current].filter(Boolean).join("\n\n"))
    } catch (reason) {
      setError(describeError(reason))
    }
  }

  return (
    <form onSubmit={(event) => void send(event)} className="flex flex-col gap-1.5 border-t border-divider px-3 pt-2 pb-[max(0.5rem,env(safe-area-inset-bottom))]">
      {queued.length > 0 && (
        <ul aria-label="Queued follow-ups" className="flex flex-col gap-1">
          {queued.map((text, index) => (
            <li key={`${index}:${text}`} className="truncate rounded-md bg-hover px-2 py-1 text-xs text-ink-subtle">{text}</li>
          ))}
        </ul>
      )}
      {waiting && (
        <p role="status" className="flex items-center justify-between gap-2 text-xs text-ink-muted">
          {waiting}
          <button type="button" className="shrink-0 underline disabled:opacity-50" disabled={isSendingQueued} onClick={() => void interrupt()}>Take back</button>
        </p>
      )}
      {isRunning && canSendWhileRunning && (
        <div role="radiogroup" aria-label="While running" className="flex gap-1">
          {QUEUE_MODES.map(({ mode, label }) => (
            <button
              key={mode}
              type="button"
              role="radio"
              aria-checked={queueMode === mode}
              onClick={() => setQueueMode(mode)}
              className={cn("min-h-11 flex-1 rounded-md text-sm", queueMode === mode ? "bg-surface-elevated font-medium text-ink" : "text-ink-subtle active:bg-hover")}
            >
              {label}
            </button>
          ))}
        </div>
      )}
      <textarea
        aria-label="Message"
        rows={rows}
        value={draft}
        placeholder={placeholder}
        disabled={disabled}
        onChange={(event) => setDraft(event.target.value)}
        className="w-full resize-none rounded-lg border border-divider bg-paper px-3 py-2.5 text-base text-ink outline-none placeholder:text-ink-faint focus:border-divider-strong"
      />
      <ErrorText>{error}</ErrorText>
      <div className="flex items-center gap-1">
        <div className="flex min-w-0 flex-1 items-center gap-1">{controls}</div>
        {isRunning && (
          <button type="button" aria-label="Stop" disabled={disabled} onClick={() => void interrupt()}
            className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full border border-divider text-ink active:bg-hover disabled:opacity-40">
            <Square className="h-4 w-4" aria-hidden="true" />
          </button>
        )}
        <button type="submit" aria-label="Send" disabled={!canSend}
          className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full bg-ink text-paper disabled:opacity-40">
          <ArrowUp className="h-5 w-5" aria-hidden="true" />
        </button>
      </div>
    </form>
  )
}

// The messages an agent has not read yet, above a composer: the steers it takes next as one block, then the follow-ups in
// the order they run, each to change, drop or (a follow-up) give to the running turn. Used by the Pi tab and the phone.
// - Changing takes a message off the queue and hands its content to the composer (`onEdit`), so nothing goes out while
//   it is being changed; one the agent took meanwhile cannot be changed any more, and says so
// - `held` are texts the browser still holds because the engine could not take them; they are shown only
"use client"

import { useEffect, useState } from "react"
import { CornerDownRight, Pencil, X, type LucideIcon } from "lucide-react"
import type { LiveThreadState, PendingMessage, TakenBackMessage } from "@/lib/client"
import { cn, describeError } from "@/lib/utils"
import { typedPrompt } from "./skillText"
import { useThreadActions, useThreadSelector } from "./useThread"

interface PendingMessagesProps {
  threadId: string
  held?: readonly string[]
  /** Take the content of a message to change into the composer. */
  onEdit: (message: TakenBackMessage) => void
  /** Finger-sized buttons. */
  touch?: boolean
}

/** The rows are gone by then, so nothing else would take the line away. */
const REFUSAL_SHOWN_MS = 6_000
const ALREADY_READ = "The agent has already taken this message"
const selectPending = (state: LiveThreadState) => state.thread.pending

export function PendingMessages({ threadId, held = [], onEdit, touch = false }: PendingMessagesProps) {
  const pending = useThreadSelector(threadId, selectPending)
  const { takeBack, steerNow } = useThreadActions(threadId)
  const [busyId, setBusyId] = useState<string | null>(null)
  const [refusal, setRefusal] = useState<string | null>(null)
  useEffect(() => {
    if (refusal === null) return
    const timer = setTimeout(() => setRefusal(null), REFUSAL_SHOWN_MS)
    return () => clearTimeout(timer)
  }, [refusal])
  const steers = pending.filter(({ delivery }) => delivery === "steer")
  const followUps = pending.filter(({ delivery }) => delivery === "queue")
  if (pending.length === 0 && held.length === 0 && refusal === null) return null

  /** Runs `change` on a message; `isDone` false or null: the agent was faster. */
  const change = async (message: PendingMessage, run: () => Promise<unknown>) => {
    setBusyId(message.id)
    setRefusal(null)
    try {
      const outcome = await run()
      if (outcome === null || outcome === false) setRefusal(ALREADY_READ)
    } catch (reason) {
      setRefusal(describeError(reason))
    } finally {
      setBusyId(null)
    }
  }
  const edit = async (message: PendingMessage) => {
    const taken = await takeBack(message.id)
    if (taken) onEdit(taken)
    return taken
  }

  const row = (message: PendingMessage) => (
    <li key={message.id} className="group flex items-start gap-1">
      <span className="line-clamp-2 min-w-0 flex-1 whitespace-pre-wrap break-words py-0.5 text-ink-subtle">{typedPrompt(message.text) || "Image"}</span>
      {message.delivery === "queue" && (
        <RowButton icon={CornerDownRight} label="Send now, into the running turn" touch={touch} disabled={busyId !== null} onClick={() => void change(message, () => steerNow(message.id))} />
      )}
      <RowButton icon={Pencil} label="Edit" touch={touch} disabled={busyId !== null} onClick={() => void change(message, () => edit(message))} />
      <RowButton icon={X} label="Remove" touch={touch} disabled={busyId !== null} onClick={() => void change(message, () => takeBack(message.id))} />
    </li>
  )

  return (
    <div className="flex max-h-48 flex-col gap-1.5 overflow-y-auto text-xs">
      {steers.length > 0 && (
        <section aria-label="Steering" className="border-l-2 border-divider-strong pl-2">
          <h3 className="text-ink-faint">Steering, read after the current step</h3>
          <ul>{steers.map(row)}</ul>
        </section>
      )}
      {followUps.length + held.length > 0 && (
        <section aria-label="Follow-ups" className="border-l-2 border-divider pl-2">
          <h3 className="text-ink-faint">Next, when this turn ends</h3>
          <ul>
            {held.map((text, index) => <li key={`held-${index}`} className="line-clamp-2 py-0.5 text-ink-subtle">{typedPrompt(text)}</li>)}
            {followUps.map(row)}
          </ul>
        </section>
      )}
      {refusal && <p role="status" className="text-ink-muted">{refusal}</p>}
    </div>
  )
}

function RowButton({ icon: Icon, label, touch, disabled, onClick }: { icon: LucideIcon; label: string; touch: boolean; disabled: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={disabled}
      onClick={onClick}
      className={cn(
        "flex shrink-0 items-center justify-center rounded text-ink-faint hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 disabled:opacity-50",
        touch ? "h-11 w-11" : "h-6 w-6",
      )}
    >
      <Icon size={touch ? 16 : 13} aria-hidden="true" />
    </button>
  )
}

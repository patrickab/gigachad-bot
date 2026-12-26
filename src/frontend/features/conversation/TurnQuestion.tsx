// A turn's question and answer regions with their actions, shared by the chat and the thread view (`features/pi/ThreadTranscript`).
// - An edit that drops later turns confirms in a portalled dialog; `TurnEditsPaused` withholds the edit while a reply streams
// - `laterTurns` is a getter read when an action is confirmed: a settled turn's props must not change with every send
"use client"

import { createContext, useContext, useState, type ReactNode } from "react"
import { Pencil } from "lucide-react"
import { CopyAction, ForkAction, TurnAction, TurnRegion } from "@gigachad/chat-ui"
import { ConfirmDialog } from "@/components/ui/Dialog"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"

/**
 * True while a reply streams in the conversation: no turn offers its edit then, in the chat as in Pi. A context, not
 * props: a settled turn's props stay as they were when a send starts or ends, only its actions change.
 */
export const TurnEditsPaused = createContext(false)

function turnCount(count: number): string {
  return count === 1 ? "1 later turn" : `${count} later turns`
}

/** The prompt in a textarea, focused with the caret at its end: Enter submits, Shift+Enter is a newline, Escape cancels. */
function QuestionEditor({ initial, paused, onSubmit, onCancel }: { initial: string; paused: boolean; onSubmit: (text: string) => void; onCancel: () => void }) {
  const [draft, setDraft] = useState(initial)
  // Below an open confirmation, whose own layer takes Escape
  useEscapeLayer(onCancel, !paused)
  return (
    <textarea
      aria-label="Edit question"
      autoFocus
      value={draft}
      onFocus={(event) => event.currentTarget.setSelectionRange(event.currentTarget.value.length, event.currentTarget.value.length)}
      onChange={(event) => setDraft(event.target.value)}
      onKeyDown={(event) => {
        if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return
        event.preventDefault()
        onSubmit(draft)
      }}
      className="block w-full resize-none rounded-md bg-transparent text-sm leading-6 text-ink outline-none ring-1 ring-divider focus-visible:ring-divider-strong [field-sizing:content]"
    />
  )
}

/**
 * A turn's question, the same in the chat and in Pi: its content, and its actions while the turn is settled.
 *
 * - Its one action is edit, with `onEdit`: a `live` turn and a read-only column have none
 * - Edit turns the question into a textarea holding `text`, focused. Enter confirms, Escape cancels, Shift+Enter is a newline;
 *   an unchanged or empty text cancels. When `laterTurns` counts any, the edit asks first, naming how many later turns go
 * - Inside `TurnEditsPaused` no edit is offered, and an open editor or confirmation closes
 * - The editor's draft lives in this component, which the column keys by the turn's key: a removed turn's draft goes with it
 */
export function TurnQuestion({ text, live = false, onEdit: edit, laterTurns, icon, onCollapse, children }: {
  /** The prompt the editor starts from. */
  text: string
  live?: boolean
  /** Runs once the edit is confirmed, with the new text. */
  onEdit?: (text: string) => void
  /** Counts the turns after this one, removed by an edit; called when the edit is submitted. A getter: the count changes with
   *  every send, a settled turn's props must not. */
  laterTurns?: () => number
  icon?: ReactNode
  onCollapse?: () => void
  children: ReactNode
}) {
  const paused = useContext(TurnEditsPaused)
  const onEdit = paused ? undefined : edit
  const [editing, setEditing] = useState(false)
  const [pendingEdit, setPendingEdit] = useState<{ draft: string; later: number } | null>(null)
  if (paused && (editing || pendingEdit !== null)) {
    setEditing(false)
    setPendingEdit(null)
  }

  const submit = (draft: string) => {
    if (!draft.trim() || draft.trim() === text.trim()) return setEditing(false)
    const later = laterTurns?.() ?? 0
    if (later > 0) return setPendingEdit({ draft, later })
    setEditing(false)
    onEdit?.(draft)
  }
  const confirmEdit = () => {
    const pending = pendingEdit
    setPendingEdit(null)
    setEditing(false)
    if (pending !== null) onEdit?.(pending.draft)
  }
  const canEdit = onEdit !== undefined && !live && !editing

  return (
    <>
      <TurnRegion role="question" icon={icon} onCollapse={onCollapse} actions={canEdit && <TurnAction label="Edit message" icon={<Pencil size={14} aria-hidden="true" />} onClick={() => setEditing(true)} />}>
        {editing && onEdit ? <QuestionEditor initial={text} paused={pendingEdit !== null} onSubmit={submit} onCancel={() => setEditing(false)} /> : children}
      </TurnRegion>
      {onEdit && (
        <ConfirmDialog
          open={pendingEdit !== null}
          icon={Pencil}
          title="Edit this turn?"
          body={`The edit also removes the ${turnCount(pendingEdit?.later ?? 0)}.`}
          confirmLabel="Edit"
          onConfirm={confirmEdit}
          onCancel={() => setPendingEdit(null)}
        />
      )}
    </>
  )
}

/**
 * A turn's answer region with its actions while the turn is settled: copy (when there is `text`) and branch with `onBranch`.
 * A live turn has none.
 */
export function TurnAnswer({ text, live = false, onBranch, branchLabel, tail, children }: {
  /** What copy copies. */
  text: string
  live?: boolean
  onBranch?: () => void
  /** The branch action's name, e.g. "Branch session from this point". */
  branchLabel: string
  tail?: "text" | "activity"
  children: ReactNode
}) {
  const actions = live ? [] : [
    text && <CopyAction key="copy" text={text} label="Copy message" />,
    onBranch && <ForkAction key="branch" label={branchLabel} onFork={onBranch} />,
  ].filter(Boolean)
  return (
    <TurnRegion role="answer" tail={tail} actions={actions.length > 0 ? actions : undefined}>
      {children}
    </TurnRegion>
  )
}

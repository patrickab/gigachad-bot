// A turn's question and answer regions with their actions, shared by the chat and the thread view (`features/pi/ThreadTranscript`).
// - Edit and delete confirm in a portalled dialog; `TurnEditsPaused` withholds them while a reply streams
// - `laterTurns` is a getter read when an action is confirmed: a settled turn's props must not change with every send
// - Only a caller whose delete drops the later turns (`deleteDropsLaterTurns`, a thread) names them in the delete dialog; the
//   chat deletes one question-and-answer pair
"use client"

import { createContext, useContext, useRef, useState, type ElementType, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { Pencil, Trash2 } from "lucide-react"
import { CopyAction, ForkAction, TurnAction, TurnRegion } from "@gigachad/chat-ui"
import { Dialog } from "@/components/ui/Dialog"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"

const QUIET_BUTTON_CLASS = "rounded-full px-3 py-1.5 text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
const CONFIRM_BUTTON_CLASS = "rounded-full border border-divider bg-surface-elevated px-3 py-1.5 text-xs font-medium text-danger transition-colors focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-ink-muted"

/**
 * True while a reply streams in the conversation: no turn offers edit or delete then, in the chat as in Pi. A context, not
 * props: a settled turn's props stay as they were when a send starts or ends, only its actions change.
 */
export const TurnEditsPaused = createContext(false)

function turnCount(count: number): string {
  return count === 1 ? "1 later turn" : `${count} later turns`
}

/**
 * A yes/no question in the shared `Dialog`: Enter confirms (unless on Cancel), Escape and the backdrop cancel.
 * In a portal: a turn card's `backdrop-filter` would hold a fixed overlay inside the card.
 */
function ConfirmDialog({ open, icon, title, body, confirmLabel, onConfirm, onCancel }: {
  open: boolean
  icon: ElementType
  title: string
  body: string
  confirmLabel: string
  onConfirm: () => void
  onCancel: () => void
}) {
  const confirmRef = useRef<HTMLButtonElement>(null)
  if (typeof document === "undefined") return null
  return createPortal(
    <Dialog open={open} onClose={onCancel} icon={icon} title={title} initialFocusRef={confirmRef}>
      <div
        className="px-5 pb-5"
        onKeyDown={(event) => {
          if (event.key !== "Enter" || (event.target as HTMLElement).dataset.cancel !== undefined) return
          event.preventDefault()
          onConfirm()
        }}
      >
        <p className="text-sm text-ink-muted">{body}</p>
        <div className="flex items-center justify-end gap-2 pt-4">
          <button type="button" data-cancel onClick={onCancel} className={QUIET_BUTTON_CLASS}>Cancel</button>
          <button type="button" ref={confirmRef} onClick={onConfirm} className={CONFIRM_BUTTON_CLASS}>{confirmLabel}</button>
        </div>
      </div>
    </Dialog>,
    document.body,
  )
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
 * - `live`: no actions. Otherwise copy (when there is `text`), edit with `onEdit`, delete with `onDelete`: a read-only column
 *   passes neither and gets copy only
 * - Edit turns the question into a textarea holding `text`, focused. Enter confirms, Escape cancels, Shift+Enter is a newline;
 *   an unchanged or empty text cancels. When `laterTurns` counts any, the edit asks first, naming how many later turns go
 * - Delete asks first; with `deleteDropsLaterTurns` it names the later turns `laterTurns` counts when Delete is clicked
 * - Inside `TurnEditsPaused` neither edit nor delete is offered, and an open editor or confirmation closes
 * - The editor's draft lives in this component, which the column keys by the turn's key: a deleted turn's draft goes with it
 */
export function TurnQuestion({ text, live = false, onEdit: edit, onDelete: remove, laterTurns, deleteDropsLaterTurns = false, icon, onCollapse, children }: {
  /** The prompt: what copy copies and the editor starts from. */
  text: string
  live?: boolean
  /** Runs once the edit is confirmed, with the new text. */
  onEdit?: (text: string) => void
  /** Runs once the delete is confirmed. */
  onDelete?: () => void
  /** Counts the turns after this one, removed by an edit; called when the edit is submitted. A getter: the count changes with
   *  every send and delete, a settled turn's props must not. */
  laterTurns?: () => number
  /** The delete drops the later turns too (a thread), not only this turn's question and answer (the chat). */
  deleteDropsLaterTurns?: boolean
  icon?: ReactNode
  onCollapse?: () => void
  children: ReactNode
}) {
  const paused = useContext(TurnEditsPaused)
  const onEdit = paused ? undefined : edit
  const onDelete = paused ? undefined : remove
  const [editing, setEditing] = useState(false)
  const [pendingEdit, setPendingEdit] = useState<{ draft: string; later: number } | null>(null)
  // The later turns a confirming delete drops; null while no delete asks
  const [pendingDelete, setPendingDelete] = useState<{ later: number } | null>(null)
  if (paused && (editing || pendingEdit !== null || pendingDelete !== null)) {
    setEditing(false)
    setPendingEdit(null)
    setPendingDelete(null)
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
  const askDelete = () => setPendingDelete({ later: deleteDropsLaterTurns ? laterTurns?.() ?? 0 : 0 })
  const laterDeleted = pendingDelete?.later ?? 0
  const deleteBody = laterDeleted > 0
    ? `Its question and answer are deleted for good, with the ${turnCount(laterDeleted)}.`
    : "Its question and answer are deleted for good."
  const confirmDelete = () => {
    setPendingDelete(null)
    onDelete?.()
  }

  const actions = live || editing ? [] : [
    text && <CopyAction key="copy" text={text} label="Copy message" />,
    onEdit && <TurnAction key="edit" label="Edit message" icon={<Pencil size={14} aria-hidden="true" />} onClick={() => setEditing(true)} />,
    onDelete && <TurnAction key="delete" tone="danger" label="Delete turn" icon={<Trash2 size={14} aria-hidden="true" />} onClick={askDelete} />,
  ].filter(Boolean)

  return (
    <>
      <TurnRegion role="question" icon={icon} onCollapse={onCollapse} actions={actions.length > 0 ? actions : undefined}>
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
      {onDelete && (
        <ConfirmDialog
          open={pendingDelete !== null}
          icon={Trash2}
          title="Delete this turn?"
          body={deleteBody}
          confirmLabel="Delete"
          onConfirm={confirmDelete}
          onCancel={() => setPendingDelete(null)}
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

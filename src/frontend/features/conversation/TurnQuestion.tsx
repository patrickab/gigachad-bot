// A turn's question and answer with their actions.
"use client"

import { createContext, useContext, useEffect, useState, type ReactNode } from "react"
import { Pencil, Undo2 } from "lucide-react"
import { CopyAction, ForkAction, TurnAction, TurnRegion } from "@gigachad/chat-ui"
import { ConfirmDialog } from "@/components/ui/Dialog"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"

// True while no turn may offer its edit, e.g. as a reply streams. A context: a settled turn's props stay as they are
// when a send starts or ends
export const TurnEditsPaused = createContext(false)

/** Keeps the card of the turn around it open until the returned release, so that a new turn does not collapse a question being edited. */
export const HoldTurnOpen = createContext<() => () => void>(() => () => {})

function turnCount(count: number): string {
  return count === 1 ? "1 later turn" : `${count} later turns`
}

function QuestionEditor({ initial, paused, onSubmit, onCancel }: { initial: string; paused: boolean; onSubmit: (text: string) => void; onCancel: () => void }) {
  const [draft, setDraft] = useState(initial)
  const holdTurnOpen = useContext(HoldTurnOpen)
  useEffect(() => holdTurnOpen(), [holdTurnOpen])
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
 * A turn's question with its edit action, offered with `onEdit` while the turn is not `live`.
 * An edit that removes later turns asks first; an unchanged or empty text cancels it.
 */
export function TurnQuestion({ text, live = false, onEdit: edit, laterTurns, icon, onCollapse, children }: {
  /** The prompt the editor starts from. */
  text: string
  live?: boolean
  /** Runs once the edit is confirmed, with the new text. */
  onEdit?: (text: string) => void
  /** Counts the turns an edit removes. A getter: the count changes with every send, a settled turn's props must not. */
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
    if (pendingEdit === null) return
    // Another device may have added turns since the question was asked: the count the user agrees to has to hold
    const later = laterTurns?.() ?? 0
    if (later > pendingEdit.later) return setPendingEdit({ ...pendingEdit, later })
    setPendingEdit(null)
    setEditing(false)
    onEdit?.(pendingEdit.draft)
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

/** Asks before it removes the turns after its own; not offered while edits are paused. */
function RemoveLaterAction({ laterTurns, onRemove }: { laterTurns: () => number; onRemove: () => void }) {
  const isPaused = useContext(TurnEditsPaused)
  const [pendingCount, setPendingCount] = useState<number | null>(null)
  if (isPaused && pendingCount !== null) setPendingCount(null)
  if (isPaused) return null

  const confirmRemoval = () => {
    setPendingCount(null)
    onRemove()
  }
  return (
    <>
      <TurnAction label="Go back to this point" icon={<Undo2 size={14} aria-hidden="true" />} onClick={() => setPendingCount(laterTurns())} />
      <ConfirmDialog
        open={pendingCount !== null}
        icon={Undo2}
        title="Go back to this point?"
        body={`This removes the ${turnCount(pendingCount ?? 0)} from this session. Changed files stay as they are.`}
        confirmLabel="Remove"
        onConfirm={confirmRemoval}
        onCancel={() => setPendingCount(null)}
      />
    </>
  )
}

/** A turn's answer with copy and, when given, branch and go-back actions; a `live` turn has none. */
export function TurnAnswer({ text, live = false, onBranch, branchLabel = "Branch from this point", onRemoveLater, laterTurns, tail, children }: {
  /** What copy copies. */
  text: string
  live?: boolean
  onBranch?: () => void
  /** The branch action's name. */
  branchLabel?: string
  /** Runs once the user confirmed to remove the `laterTurns()` turns after this one. */
  onRemoveLater?: () => void
  laterTurns?: () => number
  tail?: "text" | "activity"
  children: ReactNode
}) {
  const actions = live ? [] : [
    text && <CopyAction key="copy" text={text} label="Copy message" />,
    onBranch && <ForkAction key="branch" label={branchLabel} onFork={onBranch} />,
    onRemoveLater && laterTurns && <RemoveLaterAction key="go-back" laterTurns={laterTurns} onRemove={onRemoveLater} />,
  ].filter(Boolean)
  return (
    <TurnRegion role="answer" tail={tail} actions={actions.length > 0 ? actions : undefined}>
      {children}
    </TurnRegion>
  )
}

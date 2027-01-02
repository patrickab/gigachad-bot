// The editable pieces of the brainstorm's records that the factory's tree and pages share.
// An editor never overwrites a text that someone else wrote while it was open: it then saves on the `seq` it was opened at, which the
// factory refuses until the editor is reopened. A change of other fields only does not stand in its way.
"use client"

import { useState, type KeyboardEvent, type ReactNode } from "react"
import { Archive, ArchiveRestore, Pencil, Square, Trash2, X } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ConfirmDialog } from "@/components/ui/Dialog"
import { ErrorText } from "@/components/ui/ErrorText"
import { TreeActionButton } from "@/components/ui/file-tree/FileTree"
import { InlineText } from "@/components/ui/InlineText"
import type { RowAction } from "@/components/ui/ListRow"
import { Switch } from "@/components/ui/Switch"
import {
  EDITABLE_FIELDS, type BrainstormFields, type BrainstormItem, type EditableRecordKind,
} from "@/lib/domain/brainstorm"
import { dropSentDraft, textDrafts, useDraftValue } from "@/lib/draftStore"
import { cn } from "@/lib/utils"
import { AgentLine } from "./AgentLine"
import { useAgentWindow } from "./agentWindow"
import { NEEDS_YOU_LOOK, type AgentEntry, type OverviewCard, type PlanCard, type QuestionLine, type TaskLine } from "./brainstormOverview"
import { StateDot } from "./planGraph/StateDot"
import { LOOK_BY_STATUS } from "./planStatus"
import type { BrainstormData } from "./useBrainstorm"

export interface OverviewActions {
  brainstorm: BrainstormData
  /** Answers whether `action` succeeded; a failure shows on the card these actions belong to. */
  run: (action: () => Promise<unknown>) => Promise<boolean>
  /** Opens the page of a plan, idea, goal or task. */
  onOpenItem: (id: string, title: string) => void
}

export type RecordEntry = { [R in EditableRecordKind]: { record: R; item: BrainstormItem<R> } }[EditableRecordKind]
type AnyChanges = Partial<BrainstormFields[EditableRecordKind]>
type TextField = { field: PropertyKey; label: string; isLines: boolean }

export const ROW_CLASS = "group/row flex min-w-0 items-center gap-1.5"
/** Without width until shown, so that a narrow card keeps it for the title. */
const HOVER_ACTIONS_CLASS = "flex w-0 shrink-0 items-center overflow-hidden opacity-0 transition-opacity focus-within:w-auto focus-within:opacity-100 group-hover/row:w-auto group-hover/row:opacity-100 pointer-coarse:w-auto pointer-coarse:opacity-100"
const LINK_CLASS = "min-w-0 rounded text-left break-words text-ink-muted underline-offset-2 hover:text-ink hover:underline"
export const FAINT_CLASS = "shrink-0 text-ink-faint"
const TEXT_BUTTON_CLASS = "shrink-0 rounded px-1 text-ink-muted hover:bg-hover hover:text-ink"
export const OUTLINED_BUTTON_CLASS = `${TEXT_BUTTON_CLASS} text-xs ring-1 ring-ink-muted/40`

// SAFETY: record items are plain JSON objects; callers pass a field name taken from EDITABLE_FIELDS of the item's own record.
const fieldOf = (entry: RecordEntry, field: PropertyKey) => (entry.item as unknown as Record<PropertyKey, unknown>)[field]

/** A field as its editor shows it: a lines field one entry per line, a missing field empty. */
function textOf(entry: RecordEntry, field: PropertyKey): string {
  const value = fieldOf(entry, field) ?? ""
  return Array.isArray(value) ? value.join("\n") : String(value)
}

const titleOf = (entry: RecordEntry) => textOf(entry, EDITABLE_FIELDS[entry.record].title)

export const recordOf = (card: OverviewCard): RecordEntry =>
  card.kind === "idea" ? { record: "idea", item: card.idea } : { record: "plan", item: card.plan }

const edit = (entry: RecordEntry, changes: AnyChanges, actions: OverviewActions, reason?: string) =>
  actions.run(() => actions.brainstorm.edit(entry.record, entry.item, changes, reason))

interface TextSave {
  /** The record as shown now. */
  entry: RecordEntry
  /** The record as it was when the editor opened. */
  opened: RecordEntry
  field: PropertyKey
  isLines: boolean
  actions: OverviewActions
}

/** Saves a typed text; a lines field gets one entry per non-blank line, trimmed. */
function saveText({ entry, opened, field, isLines, actions }: TextSave, typed: string, reason: string) {
  const lines = typed.split("\n").map((line) => line.trim()).filter((line) => line !== "")
  const isFieldChangedSinceOpened = textOf(entry, field) !== textOf(opened, field)
  // The factory refuses an edit based on an older seq than the item's
  const basis = isFieldChangedSinceOpened ? opened : entry
  return edit(basis, { [field]: isLines ? lines : typed } as AnyChanges, actions, reason)
}

interface RecordEditing {
  /** Replaces the record's row while it is renamed, else false. */
  editor: ReactNode
  /** Asks before a plan is stopped or deleted; belongs beside the row. */
  dialog: ReactNode
  /** What the record's state allows: a plan being built is stopped, any other record deleted. */
  rowActions: RowAction[]
}

/** `plan`: the card of a plan's record. */
export function useRecordEditing(entry: RecordEntry, actions: OverviewActions, plan?: PlanCard): RecordEditing {
  const [renameOpened, setRenameOpened] = useState<RecordEntry | null>(null)
  const editor = renameOpened !== null && (
    <InlineText startEditing withReason label="Rename" value={titleOf(entry)} className="block"
      onSave={(typed, reason) => saveText({ entry, opened: renameOpened, field: EDITABLE_FIELDS[entry.record].title, isLines: false, actions }, typed, reason)}
      onDone={() => setRenameOpened(null)} />
  )
  // Null until first asked: a mounted dialog per card makes opening a long list slow. Then it stays, to close animated
  const [isAsking, setIsAsking] = useState<boolean | null>(null)
  const isBuilding = plan?.isBuilding === true
  const remove = () => void actions.run(() => isBuilding ? actions.brainstorm.stop(plan.id) : actions.brainstorm.purge(entry.record, entry.item.id))
  const removal = isBuilding ? { icon: Square, label: "Stop" } : { icon: Trash2, label: "Delete" }
  const dialog = plan !== undefined && isAsking !== null && (
    <ConfirmDialog open={isAsking} icon={removal.icon} title={`${removal.label} ${plan.title}?`} confirmLabel={removal.label}
      body={isBuilding ? "Running work ends and the plan moves back to Next. Finished work is kept." : "The plan and its goals are deleted for good. Code already built stays."}
      onConfirm={() => { setIsAsking(false); remove() }} onCancel={() => setIsAsking(false)} />
  )
  const canRename = plan?.hasStarted !== true
  const rowActions = actions.brainstorm.isReadOnly ? [] : [
    ...(canRename ? [{ icon: Pencil, label: "Rename", onClick: () => setRenameOpened(entry) }] : []),
    { ...removal, onClick: plan === undefined ? remove : () => setIsAsking(true) },
  ]
  return { editor, dialog, rowActions }
}

/** A record's row, with buttons to rename and delete it on hover; `plan` as in `useRecordEditing`. */
export function RecordRow({ entry, plan, actions, extraButtons, className, children }: {
  entry: RecordEntry
  plan?: PlanCard
  actions: OverviewActions
  extraButtons?: ReactNode
  className?: string
  children: ReactNode
}) {
  const { editor, dialog, rowActions } = useRecordEditing(entry, actions, plan)
  if (editor) return editor
  return (
    <div className={cn(ROW_CLASS, className)}>
      {children}
      {!actions.brainstorm.isReadOnly && <div className={HOVER_ACTIONS_CLASS}>
        {extraButtons}
        {rowActions.map((action) => <TreeActionButton key={action.label} {...action} danger={action.label !== "Rename"} />)}
      </div>}
      {dialog}
    </div>
  )
}

const markdownValue = (value: string) => <LaTeXMarkdown content={value} compact />

function TextEditor({ entry, text, isLabelled, actions }: { entry: RecordEntry; text: TextField; isLabelled: boolean; actions: OverviewActions }) {
  const [opened, setOpened] = useState(entry)
  const value = textOf(entry, text.field)
  const save = (typed: string, reason: string) =>
    saveText({ entry, opened, field: text.field, isLines: text.isLines, actions }, typed, reason)
  return (
    <div className="flex min-w-0 items-baseline gap-2">
      {isLabelled && <span className="w-20 shrink-0 text-ink-faint">{text.label}</span>}
      {actions.brainstorm.isReadOnly
        ? <div className="min-w-0 flex-1">{markdownValue(value)}</div>
        : <InlineText multiline withReason label={text.label} value={value} onOpen={() => setOpened(entry)} onSave={save} renderValue={markdownValue} className="min-w-0 flex-1" />}
    </div>
  )
}

/** A record's text fields, edited in place. */
export function RecordTexts({ entry, actions }: { entry: RecordEntry; actions: OverviewActions }) {
  const texts: readonly TextField[] = EDITABLE_FIELDS[entry.record].texts
  const isLabelled = texts.length > 1
  return texts.map((text) => (
    <TextEditor key={String(text.field)} entry={entry} text={text} isLabelled={isLabelled} actions={actions} />
  ))
}

/** A field of several lines as a list, edited in place as one text. */
export function LinesField({ entry, field, label, actions }: { entry: RecordEntry; field: PropertyKey; label: string; actions: OverviewActions }) {
  const [opened, setOpened] = useState<RecordEntry | null>(null)
  const lines = (fieldOf(entry, field) as string[] | undefined) ?? []
  if (opened !== null) {
    return (
      <InlineText startEditing multiline withReason label={label} value={textOf(entry, field)} className="block"
        onSave={(typed, reason) => saveText({ entry, opened, field, isLines: true, actions }, typed, reason)} onDone={() => setOpened(null)} />
    )
  }
  return (
    <div className="group/row flex min-w-0 items-start gap-1.5">
      {lines.length === 0
        ? <span className="flex-1 text-ink-faint">None</span>
        : <ul className="min-w-0 flex-1 list-disc pl-4">
          {lines.map((line, index) => <li key={index} className="break-words"><LaTeXMarkdown content={line} compact /></li>)}
        </ul>}
      {!actions.brainstorm.isReadOnly && <div className={HOVER_ACTIONS_CLASS}>
        <TreeActionButton icon={Pencil} label={`Edit ${label}`} onClick={() => setOpened(entry)} />
      </div>}
    </div>
  )
}

export function ItemLink({ id, title, actions }: { id: string; title: string; actions: OverviewActions }) {
  return <button type="button" className={LINK_CLASS} onClick={() => actions.onOpenItem(id, title)}>{title}</button>
}

/** The answer's first non-blank line as title, the rest as text; null for a blank answer. */
function answerDecision(answer: string): { title: string; text: string } | null {
  const lines = answer.split("\n")
  const titleIndex = lines.findIndex((line) => line.trim() !== "")
  if (titleIndex === -1) return null
  return { title: lines[titleIndex].trim(), text: lines.slice(titleIndex + 1).join("\n").trim() }
}

/** Records `answer` to the open question as one decision from the question and its ideas; false for a blank or refused answer. */
export function answerQuestion(line: QuestionLine, actions: Pick<OverviewActions, "brainstorm" | "run">, answer: string): Promise<boolean> {
  const decision = answerDecision(answer)
  if (decision === null) return Promise.resolve(false)
  const from = [line.question.id, ...line.ideaIds]
  return actions.run(() => actions.brainstorm.add("decision", { ...decision, from }))
}

/** Where the unsent answer to the question of `line` is kept; null while its repository is unknown, as two number their questions alike. */
export function answerDraftKey(line: QuestionLine, { brainstorm }: BrainstormData): string | null {
  return brainstorm && `question:${brainstorm.repo}:${line.question.id}`
}

/**
 * Enter sends the draft of `draftKey`, Esc clears it, leaving or closing keeps it; it clears once `onSend` answers true.
 * Each letter of `choices` is a button that sends `(<letter>)`, followed by the draft when there is one.
 */
export function AnswerField({ draftKey, onSend, label = "Answer", hasSendButton = false, choices = [] }: {
  /** Null keeps the draft only while the field is shown. */
  draftKey: string | null
  onSend: (answer: string) => Promise<boolean>
  label?: string
  hasSendButton?: boolean
  choices?: readonly string[]
}) {
  const { key, value: draft } = useDraftValue(textDrafts, draftKey)
  const [isSending, setIsSending] = useState(false)
  const sendText = async (answer: string) => {
    if (answer.trim() === "" || isSending) return
    setIsSending(true)
    const isSent = await onSend(answer)
    setIsSending(false)
    if (isSent) dropSentDraft(textDrafts, key, draft)
  }
  const send = () => sendText(draft)
  const choose = (letter: string) => sendText(draft.trim() === "" ? `(${letter})` : `(${letter}) ${draft.trim()}`)
  const handleKey = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Escape") {
      event.preventDefault()
      event.stopPropagation()
      textDrafts.write(key, "")
      event.currentTarget.blur()
      return
    }
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return
    event.preventDefault()
    void send()
  }
  const field = (
    <textarea aria-label={label} placeholder={label} value={draft} readOnly={isSending} aria-busy={isSending}
      rows={Math.max(draft.split("\n").length, 1)} onChange={(event) => textDrafts.write(key, event.target.value)} onKeyDown={handleKey}
      className="w-full min-w-0 resize-none rounded bg-surface-elevated px-1 text-xs text-ink outline-none ring-1 ring-divider placeholder:text-ink-faint focus:ring-divider-strong aria-busy:opacity-60" />
  )
  if (hasSendButton) {
    return (
      <div className="flex min-w-0 items-start gap-1">
        {field}
        <button type="button" disabled={draft.trim() === "" || isSending} onClick={() => void send()}
          className={cn(OUTLINED_BUTTON_CLASS, "disabled:opacity-60")}>Send</button>
      </div>
    )
  }
  if (choices.length === 0) return field
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <div className="flex flex-wrap items-center gap-1">
        {choices.map((letter) => (
          <button key={letter} type="button" disabled={isSending} onClick={() => void choose(letter)}
            className={OUTLINED_BUTTON_CLASS}>({letter})</button>
        ))}
      </div>
      {field}
    </div>
  )
}

export function OpenQuestion({ line, isWaitingOnOwner, actions }: { line: QuestionLine; isWaitingOnOwner: boolean; actions: OverviewActions }) {
  const entry: RecordEntry = { record: "question", item: line.question }
  return (
    <div className="min-w-0">
      <RecordRow entry={entry} actions={actions}>
        <StateDot {...(isWaitingOnOwner ? NEEDS_YOU_LOOK : LOOK_BY_STATUS.waiting)} />
        <span className="min-w-0 flex-1 break-words text-ink">{line.question.title}</span>
      </RecordRow>
      <div className="flex min-w-0 flex-col gap-1 pl-3">
        <RecordTexts entry={entry} actions={actions} />
        {!actions.brainstorm.isReadOnly && <AnswerField draftKey={answerDraftKey(line, actions.brainstorm)} onSend={(answer) => answerQuestion(line, actions, answer)} />}
      </div>
    </div>
  )
}

/** Nothing where no agent page can open. */
function AgentRows({ agents }: { agents: readonly AgentEntry[] }) {
  const openAgentWindow = useAgentWindow()
  if (openAgentWindow === null) return null
  return agents.map(({ handle, ...agent }) => <AgentLine key={handle} {...agent} onOpen={() => openAgentWindow(handle)} />)
}

/** The task's agents, or the task itself while it has none. */
export function TaskLineView({ task }: { task: TaskLine }) {
  if (task.agents.length > 0) return <AgentRows agents={task.agents} />
  return (
    <div className={ROW_CLASS}>
      <StateDot {...task.look} />
      <span className="min-w-0 break-words">{task.title}</span>
    </div>
  )
}

/** Shown where the factory can be read but not changed (`BrainstormData.isReadOnly`). */
export const READ_ONLY_HINT = "Send a first message in this chat to approve, answer or edit here."

/** An idea can always be parked or unparked, a plan where the factory offers it. */
export function parkActionOf(card: OverviewCard, actions: OverviewActions): RowAction | null {
  const ideaAction = card.kind === "idea" && card.idea.parked === "yes" ? "unpark" : "park"
  const parkAction = card.kind === "idea" ? ideaAction : card.parkAction
  if (parkAction === null || actions.brainstorm.isReadOnly) return null
  const isUnpark = parkAction === "unpark"
  return {
    icon: isUnpark ? ArchiveRestore : Archive, label: isUnpark ? "Unpark" : "Park",
    onClick: () => void edit(recordOf(card), { parked: isUnpark ? "no" : "yes" }, actions),
  }
}

export function ParkToggle({ card, actions }: { card: OverviewCard; actions: OverviewActions }) {
  const action = parkActionOf(card, actions)
  return action && <TreeActionButton {...action} />
}

/** The architect switch and approval button of a plan not started yet; approval fixes the switch. */
export function ApprovalControls({ card, actions }: { card: PlanCard; actions: OverviewActions }) {
  const { plan, isApproved, isParked } = card
  const entry: RecordEntry = { record: "plan", item: plan }
  const isArchitectAsked = plan.architect === "yes"
  const toggleArchitect = () => edit(entry, { architect: isArchitectAsked ? "no" : "yes" }, actions)
  const toggleApproval = () => edit(entry, { approved: isApproved ? "no" : "yes" }, actions)
  if (isParked || actions.brainstorm.isReadOnly) return null
  return (
    <>
      <span aria-hidden className={FAINT_CLASS}>architect</span>
      <Switch label="architect" checked={isArchitectAsked} disabled={isApproved} onToggle={() => void toggleArchitect()} />
      <button type="button" className={TEXT_BUTTON_CLASS} onClick={() => void toggleApproval()}>
        {isApproved ? "Withdraw approval" : "Approve"}
      </button>
    </>
  )
}

export function RefusalNotice({ refusal, onDismiss }: { refusal: string; onDismiss: () => void }) {
  return (
    <div className="flex min-w-0 items-start gap-1">
      <ErrorText className="min-w-0 flex-1 whitespace-pre-wrap break-words text-[11px]">{refusal}</ErrorText>
      <TreeActionButton icon={X} label="Dismiss" onClick={onDismiss} />
    </div>
  )
}

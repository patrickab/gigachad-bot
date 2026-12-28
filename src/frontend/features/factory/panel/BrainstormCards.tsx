// The cards of ideas, plans and fast-lane tasks in the factory overview, and the editable record pieces they share with a document.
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
import { StatusCard, StatusCardHead, type RowAction } from "@/components/ui/ListRow"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { Switch } from "@/components/ui/Switch"
import {
  EDITABLE_FIELDS, type BrainstormFields, type BrainstormIdea, type BrainstormItem, type BrainstormSpecification, type EditableRecordKind,
} from "@/lib/domain/brainstorm"
import { cn } from "@/lib/utils"
import { OVERVIEW_TAB, type DocumentTarget } from "./brainstormDocument"
import { AgentLine, BUTTON_SIZE_CLASS, FIELD_SIZE_CLASS, type ControlSize } from "./AgentLine"
import { useAgentWindow } from "./agentWindow"
import { questionDecisionId } from "./decideInbox"
import type { FastLaneCard } from "./fastLaneCards"
import type {
  AgentEntry, IdeaCard, OverviewCard, OverviewDot, PlanCard, QuestionLine, SpecificationLine, TaskLine,
} from "./brainstormOverview"
import { ConventionalTitle, PlanTree, useTreeViewAction } from "./PlanTree"
import { formatCost } from "@/lib/domain/factory"
import { UnloadedPlan } from "./UnloadedPlan"
import type { BrainstormData } from "./useBrainstorm"

export interface OverviewActions {
  brainstorm: BrainstormData
  /** Answers whether `action` succeeded; a failure shows on the card these actions belong to. */
  run: (action: () => Promise<unknown>) => Promise<boolean>
  onOpenPlanDetail: (store: string) => void
  onOpenDocument: (target: DocumentTarget) => void
  /** Expands the Decide inbox's item `decisionId` and scrolls it into view. */
  onShowDecision: (decisionId: string) => void
}

export type RecordEntry = { [R in EditableRecordKind]: { record: R; item: BrainstormItem<R> } }[EditableRecordKind]
type AnyChanges = Partial<BrainstormFields[EditableRecordKind]>
type TextField = { field: PropertyKey; label: string; isLines: boolean }

const DOT_TONE: Record<OverviewDot, StatusTone> = { done: "done", notYet: "idle", working: "active", landing: "landing", blocked: "error", needsYou: "attention" }
export const DOT_LABEL: Record<OverviewDot, string> = {
  done: "done", notYet: "not yet", working: "working", landing: "in review or merging", blocked: "blocked", needsYou: "needs you",
}

export const ROW_CLASS = "group/row flex min-w-0 items-center gap-1.5"
/** Without width until shown, so that a narrow card keeps it for the title. */
const HOVER_ACTIONS_CLASS = "flex w-0 shrink-0 items-center overflow-hidden opacity-0 transition-opacity focus-within:w-auto focus-within:opacity-100 group-hover/row:w-auto group-hover/row:opacity-100 pointer-coarse:w-auto pointer-coarse:opacity-100"
const OPEN_CLASS = "flex min-w-0 flex-1 items-center gap-1 rounded text-left hover:text-ink hover:underline underline-offset-2"
const LINK_CLASS = "min-w-0 rounded text-left break-words text-ink-muted underline-offset-2 hover:text-ink hover:underline"
export const FAINT_CLASS = "shrink-0 text-ink-faint"
const TEXT_BUTTON_CLASS = "shrink-0 rounded px-1 text-ink-muted hover:bg-hover hover:text-ink"
export const OUTLINED_BUTTON_CLASS = `${TEXT_BUTTON_CLASS} text-xs ring-1 ring-ink-muted/40`

const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? "" : "s"}`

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

export function Dot({ dot, className }: { dot: OverviewDot; className?: string }) {
  return (
    <span className={cn("flex shrink-0 items-center", className)}>
      <StatusDot label={DOT_LABEL[dot]} tone={DOT_TONE[dot]} />
    </span>
  )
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
function useRecordEditing(entry: RecordEntry, actions: OverviewActions, plan?: PlanCard): RecordEditing {
  const [renameOpened, setRenameOpened] = useState<RecordEntry | null>(null)
  const editor = renameOpened !== null && (
    <InlineText startEditing withReason label="Rename" value={titleOf(entry)} className="block"
      onSave={(typed, reason) => saveText({ entry, opened: renameOpened, field: EDITABLE_FIELDS[entry.record].title, isLines: false, actions }, typed, reason)}
      onDone={() => setRenameOpened(null)} />
  )
  const [isAsking, setIsAsking] = useState(false)
  const isBuilding = plan?.isBuilding === true
  const remove = () => void actions.run(() => isBuilding ? actions.brainstorm.stop(plan.id) : actions.brainstorm.purge(entry.record, entry.item.id))
  const removal = isBuilding ? { icon: Square, label: "Stop" } : { icon: Trash2, label: "Delete" }
  const dialog = plan !== undefined && (
    <ConfirmDialog open={isAsking} icon={removal.icon} title={`${removal.label} ${plan.title}?`} confirmLabel={removal.label}
      body={isBuilding ? "Running work ends and the plan moves back to Planning. Finished work is kept." : "The plan and its specifications are deleted for good. Code already built stays."}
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

export function DocumentLink({ target, title, actions }: { target: DocumentTarget; title: string; actions: OverviewActions }) {
  return <button type="button" className={LINK_CLASS} onClick={() => actions.onOpenDocument(target)}>{title}</button>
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

/**
 * Enter sends the draft, Esc clears it, leaving keeps it; it clears once `onSend` answers true.
 * Each letter of `choices` is a button that sends `(<letter>)`, followed by the draft when there is one.
 */
export function AnswerField({ onSend, label = "Answer", hasSendButton = false, choices = [], size = "dense" }: {
  onSend: (answer: string) => Promise<boolean>
  label?: string
  hasSendButton?: boolean
  choices?: readonly string[]
  size?: ControlSize
}) {
  const [draft, setDraft] = useState("")
  const [isSending, setIsSending] = useState(false)
  const sendText = async (answer: string) => {
    if (answer.trim() === "" || isSending) return
    setIsSending(true)
    const isSent = await onSend(answer)
    setIsSending(false)
    if (isSent) setDraft("")
  }
  const send = () => sendText(draft)
  const choose = (letter: string) => sendText(draft.trim() === "" ? `(${letter})` : `(${letter}) ${draft.trim()}`)
  const handleKey = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Escape") {
      event.preventDefault()
      event.stopPropagation()
      setDraft("")
      event.currentTarget.blur()
      return
    }
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return
    event.preventDefault()
    void send()
  }
  const field = (
    <textarea aria-label={label} placeholder={label} value={draft} readOnly={isSending} aria-busy={isSending}
      rows={Math.max(draft.split("\n").length, 1)} onChange={(event) => setDraft(event.target.value)} onKeyDown={handleKey}
      className={cn("w-full min-w-0 resize-none rounded bg-surface-elevated px-1 text-xs text-ink outline-none ring-1 ring-divider placeholder:text-ink-faint focus:ring-divider-strong aria-busy:opacity-60", FIELD_SIZE_CLASS[size])} />
  )
  if (hasSendButton) {
    return (
      <div className="flex min-w-0 items-start gap-1">
        {field}
        <button type="button" disabled={draft.trim() === "" || isSending} onClick={() => void send()}
          className={cn(OUTLINED_BUTTON_CLASS, "disabled:opacity-60", BUTTON_SIZE_CLASS[size])}>Send</button>
      </div>
    )
  }
  if (choices.length === 0) return field
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <div className="flex flex-wrap items-center gap-1">
        {choices.map((letter) => (
          <button key={letter} type="button" disabled={isSending} onClick={() => void choose(letter)}
            className={cn(OUTLINED_BUTTON_CLASS, BUTTON_SIZE_CLASS[size])}>({letter})</button>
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
        <Dot dot={isWaitingOnOwner ? "needsYou" : "notYet"} />
        <span className="min-w-0 flex-1 break-words text-ink">{line.question.title}</span>
      </RecordRow>
      <div className="flex min-w-0 flex-col gap-1 pl-3">
        <RecordTexts entry={entry} actions={actions} />
        {!actions.brainstorm.isReadOnly && <AnswerField onSend={(answer) => answerQuestion(line, actions, answer)} />}
      </div>
    </div>
  )
}

/** The stage, which opens the plan's detail once the plan started; nothing without a stage. */
export function SpecificationStage({ line, actions }: { line: SpecificationLine; actions: OverviewActions }) {
  const { detailStore, stage } = line
  if (stage === "") return null
  const stageClass = line.dot === "blocked" ? "text-danger" : "text-ink-faint"
  if (detailStore === null) return <span className={cn("shrink-0", stageClass)}>{stage}</span>
  return (
    <button type="button" className={cn("shrink-0 rounded hover:text-ink hover:underline", stageClass)}
      onClick={() => actions.onOpenPlanDetail(detailStore)}>{stage}</button>
  )
}

/** A line whose title opens the specification's tab in the document of its plan `planId`. */
export function SpecificationLineView({ line, planId, actions }: { line: SpecificationLine; planId: string; actions: OverviewActions }) {
  const entry: RecordEntry = { record: "specification", item: line.specification }
  const openTab = () => actions.onOpenDocument({ documentId: planId, tab: line.specification.id })
  return (
    <RecordRow entry={entry} actions={actions}>
      <Dot dot={line.dot} />
      <button type="button" className={OPEN_CLASS} onClick={openTab}>
        <span className="min-w-0 break-words">{line.specification.title}</span>
      </button>
      <SpecificationStage line={line} actions={actions} />
      <span className={FAINT_CLASS}>{line.repo}</span>
    </RecordRow>
  )
}

/** Nothing where no agent page can open. */
export function AgentRows({ agents }: { agents: readonly AgentEntry[] }) {
  const openAgentWindow = useAgentWindow()
  if (openAgentWindow === null) return null
  return agents.map(({ handle, ...agent }) => <AgentLine key={handle} {...agent} onOpen={() => openAgentWindow(handle)} />)
}

/** The task's agents, or the task itself while it has none. */
export function TaskLineView({ task }: { task: TaskLine }) {
  if (task.agents.length > 0) return <AgentRows agents={task.agents} />
  return (
    <div className={ROW_CLASS}>
      <Dot dot={task.dot} />
      <span className="min-w-0 break-words">{task.title}</span>
    </div>
  )
}

function ideaFacts(card: IdeaCard): string {
  const decidedCount = card.answeredQuestions.length + card.decisions.length
  const openCount = card.openQuestions.length
  return [decidedCount > 0 && `${decidedCount} decided`, openCount > 0 && `${openCount} open`].filter(Boolean).join(" · ")
}

function planFacts(card: PlanCard): string {
  const total = card.specifications.length
  const startedProgress = card.isCancelled ? "cancelled" : `${card.landedCount}/${total} landed`
  const progress = card.hasStarted ? startedProgress : plural(total, "specification")
  const { openPoints: openPointCount, cost } = card.tree.summary
  return [progress, openPointCount > 0 && `${openPointCount} open ${openPointCount === 1 ? "point" : "points"}`, cost !== null && cost > 0 && formatCost(cost)]
    .filter(Boolean).join(" · ")
}

const cardFacts = (card: OverviewCard) => card.kind === "idea" ? ideaFacts(card) : planFacts(card)

export function CardFacts({ card }: { card: OverviewCard }) {
  const facts = cardFacts(card)
  return facts ? <span className={cn(FAINT_CLASS, "tabular-nums")}>{facts}</span> : null
}

/** Shown where the factory can be read but not changed (`BrainstormData.isReadOnly`). */
export const READ_ONLY_HINT = "Send a first message in this chat to approve, answer or edit here."

/** An idea can always be parked or unparked, a plan where the factory offers it. */
function parkActionOf(card: OverviewCard, actions: OverviewActions): RowAction | null {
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

function PlanApprovalLine({ card, actions }: { card: PlanCard; actions: OverviewActions }) {
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 pl-[18px]">
      <CardFacts card={card} />
      <ApprovalControls card={card} actions={actions} />
    </div>
  )
}

function IdeaFactsLine({ card, actions }: { card: IdeaCard; actions: OverviewActions }) {
  if (ideaFacts(card) === "" && card.plans.length === 0) return null
  return (
    <div className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-0.5 pl-3">
      <CardFacts card={card} />
      {card.plans.map((plan) => (
        <DocumentLink key={plan.id} target={{ documentId: plan.id, tab: OVERVIEW_TAB }} title={plan.title} actions={actions} />
      ))}
    </div>
  )
}

function DecideLink({ label, onShow }: { label: string; onShow: () => void }) {
  return (
    <div className={ROW_CLASS}>
      <Dot dot="needsYou" className="w-3 justify-center" />
      <button type="button" className={LINK_CLASS} onClick={onShow}>{label}</button>
    </div>
  )
}

/** One idea or plan; its title opens its document, its open questions lead to the Decide inbox. */
export function OverviewCardView({ card, isShown, refusal, onDismissRefusal, actions }: {
  card: OverviewCard
  /** Its document is on screen beside the list. */
  isShown: boolean
  /** The core's message for the card's last failed action; null when none or dismissed. */
  refusal: string | null
  onDismissRefusal: () => void
  actions: OverviewActions
}) {
  const view = card.kind === "plan" && card.hasStarted ? "work" : "details"
  const openDocument = () => actions.onOpenDocument({ documentId: card.id, tab: OVERVIEW_TAB, view })
  const openSpecification = (specification: BrainstormSpecification) => actions.onOpenDocument({ documentId: card.id, tab: specification.id, view })
  const hasOpenQuestions = card.dot === "needsYou" && card.openQuestions.length > 0
  const { editor, dialog, rowActions } = useRecordEditing(recordOf(card), actions, card.kind === "plan" ? card : undefined)
  const viewAction = useTreeViewAction()
  const parkAction = parkActionOf(card, actions)
  const titleRow = {
    title: card.title, label: card.title, mark: <Dot dot={card.dot} />, isShown, onOpen: openDocument,
    meta: card.kind === "plan" && card.hasStarted && cardFacts(card),
    actions: [
      ...(card.kind === "plan" && viewAction ? [viewAction] : []), ...(parkAction ? [parkAction] : []),
      ...rowActions,
    ],
  }
  const isUnstartedPlan = card.kind === "plan" && !card.hasStarted
  const belowTitle = (
    <>
      {isUnstartedPlan && <PlanApprovalLine card={card} actions={actions} />}
      {refusal !== null && <RefusalNotice refusal={refusal} onDismiss={onDismissRefusal} />}
      {hasOpenQuestions && (
        <DecideLink label={`${plural(card.openQuestions.length, "open question")} · Decide`}
          onShow={() => actions.onShowDecision(questionDecisionId(card.openQuestions[0].question.id))} />
      )}
    </>
  )
  const hasBelowTitle = isUnstartedPlan || refusal !== null || hasOpenQuestions
  return (
    <StatusCard name={card.title}>
      {card.kind === "plan"
        ? <PlanTree tree={card.tree} unloadedPart={card.isLoaded ? undefined : <UnloadedPlan planId={card.id} loadPlan={actions.brainstorm.loadPlan} />} planTitle={card.title} planHeader={titleRow} planHeaderEditor={editor || undefined} belowPlanRow={hasBelowTitle ? belowTitle : undefined}
          onOpenSpecification={openSpecification} />
        : <>{editor || <StatusCardHead {...titleRow} />}<IdeaFactsLine card={card} actions={actions} />{belowTitle}<AgentRows agents={card.agents} /></>}
      {dialog}
    </StatusCard>
  )
}

/** A fast-lane task, drawn like a plan. A coder's question is the supervisor's, so nothing here leads to the Decide inbox. */
export function FastLaneCardView({ card }: { card: FastLaneCard }) {
  const viewAction = useTreeViewAction()
  const header = {
    title: <ConventionalTitle title={card.title} />, mark: <Dot dot={card.dot} />, actions: viewAction ? [viewAction] : [],
    meta: ["fast lane", card.stateLabel, card.cost !== null && card.cost > 0 && formatCost(card.cost)].filter(Boolean).join(" · "),
  }
  return (
    <StatusCard name={card.title}>
      <PlanTree tree={card.tree} planTitle={card.title} planHeader={header} />
    </StatusCard>
  )
}

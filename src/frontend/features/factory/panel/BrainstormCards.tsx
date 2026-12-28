// The Brainstorm tab's flat cards (contract brainstorm-overview) and the record pieces its documents (BrainstormDocument.tsx) reuse.
// - A card is its title row, its refusal, a one-line link to its open questions in the Decide inbox (./DecideInbox.tsx, the
//   questions' only full showing in the list) and, for a plan, its PlanTree
//   (the plan's title row is the tree's root row, its dot in a 12 px box the tree's guide starts from; refusal and link sit below it);
//   deeper content (texts, decisions, points, feedback, the chain) lives in the document only (contract brainstorm-document)
// - A card's title opens its document, a specification branch's title in the tree its plan's document on that specification's tab, an idea's plan
//   reference the plan's document (`onOpenDocument`); nothing opens in place
// - Every record row edits in place: texts with a reason (InlineText), rename (the core moves a plan's specifications), delete at once,
//   without a confirm; the accent dot is only the model's `needsYou`
// - An in-place editor never overwrites a text written while it was open: when its field changed since it was opened, it saves on the
//   seq of the item as opened, which the factory refuses, again on every retry until it is reopened. A change of other fields only
//   saves on the current seq (`saveText`)
// - Every open question line, wherever drawn (a document, the Decide inbox), has its Answer field (contract brainstorm-owner-actions):
//   Enter records the answer as one `add` of a decision from the question and its `ideaIds`; Shift+Enter a newline, Esc clears,
//   blur keeps the draft. Not InlineText, which saves on blur and would record a decision when focus merely leaves.
//   `AnswerField` itself only sends
// - A plan not yet started shows its approval controls on the title row, never behind hover (contract brainstorm-owner-actions):
//   the architect switch (fixed once approved) and Approve / Withdraw approval; a parked plan shows neither
// - `actions.run` is bound to the card by the caller, so every action of a card or its document reports a refusal to that card id;
//   `RefusalNotice` draws it with a Dismiss
// - A text field an old item lacks edits as empty
// - A plan that is not loaded shows its figures; opening its tree loads it (./UnloadedPlan)
// - An idea's agents show as AgentLine rows below its lines, a document task line's in place of a link; a plan's agents are rows of its
//   PlanTree. Rows open the agent's page by handle (contract agent-window); nothing here opens the factory task page.
//   Without a window host (`useAgentWindow` null) AgentLine rows do not show and tree rows are inert
// Consumes the cards of ./brainstormOverview, EDITABLE_FIELDS of lib/domain/brainstorm.ts, the edits of `useBrainstorm`, ./agentWindow.
"use client"

import { useState, type KeyboardEvent, type ReactNode } from "react"
import { Archive, ArchiveRestore, Pencil, Trash2, X } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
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

/** What a card reaches: the brainstorm and its edits, `run` (shows a failed edit on this card, answers success), plan details, documents. */
export interface OverviewActions {
  brainstorm: BrainstormData
  run: (action: () => Promise<unknown>) => Promise<boolean>
  onOpenPlanDetail: (store: string) => void
  /** Shows the document `target` in place of the list. */
  onOpenDocument: (target: DocumentTarget) => void
  /** Expands the Decide inbox's item `decisionId` and scrolls it into view. */
  onShowDecision: (decisionId: string) => void
}

/** A record a card, document or line edits. */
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

/** What an editor saves: `entry` as shown now and `opened` as it was when the editor opened. */
interface TextSave {
  entry: RecordEntry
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

/** Rename and delete of a record: `editor` replaces its row while it is renamed; delete acts at once. */
function useRecordEditing(entry: RecordEntry, actions: OverviewActions): { editor: ReactNode; rename: () => void; purge: () => void } {
  const [renameOpened, setRenameOpened] = useState<RecordEntry | null>(null)
  const editor = renameOpened !== null && (
    <InlineText startEditing withReason label="Rename" value={titleOf(entry)} className="block"
      onSave={(typed, reason) => saveText({ entry, opened: renameOpened, field: EDITABLE_FIELDS[entry.record].title, isLines: false, actions }, typed, reason)}
      onDone={() => setRenameOpened(null)} />
  )
  return { editor, rename: () => setRenameOpened(entry), purge: () => void actions.run(() => actions.brainstorm.purge(entry.record, entry.item.id)) }
}

/** A record's row with its hover buttons (`extraButtons` first, then rename and delete). */
export function RecordRow({ entry, actions, extraButtons, className, children }: {
  entry: RecordEntry
  actions: OverviewActions
  extraButtons?: ReactNode
  className?: string
  children: ReactNode
}) {
  const { editor, rename, purge } = useRecordEditing(entry, actions)
  if (editor) return editor
  return (
    <div className={cn(ROW_CLASS, className)}>
      {children}
      {!actions.brainstorm.isReadOnly && <div className={HOVER_ACTIONS_CLASS}>
        {extraButtons}
        <TreeActionButton icon={Pencil} label="Rename" onClick={rename} />
        <TreeActionButton icon={Trash2} label="Delete" onClick={purge} danger />
      </div>}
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

/** A record's text fields, edited in place; a specification's carry their labels (Today, Requirements, Constraints). */
export function RecordTexts({ entry, actions }: { entry: RecordEntry; actions: OverviewActions }) {
  const texts: readonly TextField[] = EDITABLE_FIELDS[entry.record].texts
  const isLabelled = texts.length > 1
  return texts.map((text) => (
    <TextEditor key={String(text.field)} entry={entry} text={text} isLabelled={isLabelled} actions={actions} />
  ))
}

/** A lines field (a specification's today, requirements, constraints) as a list; its Edit button edits it in place with a reason. */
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

/** A link to the document `target`. */
export function DocumentLink({ target, title, actions }: { target: DocumentTarget; title: string; actions: OverviewActions }) {
  return <button type="button" className={LINK_CLASS} onClick={() => actions.onOpenDocument(target)}>{title}</button>
}

/** Splits an answer into a decision's title (first non-blank line) and text (the rest); null for a blank answer. */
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
 * An answer field: Enter sends the draft, Esc clears it, leaving keeps it; the draft clears once `onSend` answers true.
 * `choices`: option letters drawn as one-click buttons sending `(<letter>)`, followed by the draft when there is one.
 */
export function AnswerField({ onSend, choices = [], size = "dense" }: {
  onSend: (answer: string) => Promise<boolean>; choices?: readonly string[]; size?: ControlSize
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
    <textarea aria-label="Answer" placeholder="Answer" value={draft} readOnly={isSending} aria-busy={isSending}
      rows={Math.max(draft.split("\n").length, 1)} onChange={(event) => setDraft(event.target.value)} onKeyDown={handleKey}
      className={cn("w-full min-w-0 resize-none rounded bg-surface-elevated px-1 text-xs text-ink outline-none ring-1 ring-divider placeholder:text-ink-faint focus:ring-divider-strong aria-busy:opacity-60", FIELD_SIZE_CLASS[size])} />
  )
  if (choices.length === 0) return field
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <div className="flex flex-wrap items-center gap-1">
        {choices.map((letter) => (
          <button key={letter} type="button" disabled={isSending} onClick={() => void choose(letter)}
            className={cn(TEXT_BUTTON_CLASS, "ring-1 ring-ink-muted/40", BUTTON_SIZE_CLASS[size])}>({letter})</button>
        ))}
      </div>
      {field}
    </div>
  )
}

/** An open question: its title, full text and answer field, always shown, since it waits on the owner. */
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

/** A specification's stage: a button to the plan detail once the plan started, plain text before; nothing without a stage. */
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

/** A specification line: dot, title (opening the plan `planId`'s document on its tab), stage and repository. */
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

/** One AgentLine per agent, each opening its window; nothing without a window host. */
export function AgentRows({ agents }: { agents: readonly AgentEntry[] }) {
  const openAgentWindow = useAgentWindow()
  if (openAgentWindow === null) return null
  return agents.map(({ handle, ...agent }) => <AgentLine key={handle} {...agent} onOpen={() => openAgentWindow(handle)} />)
}

/** A task: its agents' rows; its dot and title while it has none. */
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

/** A card's numbers: an idea's decided and open counts, a plan's progress, open points and cost. */
export function CardFacts({ card }: { card: OverviewCard }) {
  const facts = cardFacts(card)
  return facts ? <span className={cn(FAINT_CLASS, "tabular-nums")}>{facts}</span> : null
}

/** Shown where the factory can be read but not changed (`BrainstormData.isReadOnly`). */
export const READ_ONLY_HINT = "Send a first message in this chat to approve, answer or edit here."

/** Park or Unpark: an idea has one of them always, a plan where the factory offers it. */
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

/** A not yet started plan's architect switch and approval button; the architect is read at the start, so approval fixes it. */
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

/** The core's message for a card's last failed action, with a Dismiss. */
export function RefusalNotice({ refusal, onDismiss }: { refusal: string; onDismiss: () => void }) {
  return (
    <div className="flex min-w-0 items-start gap-1">
      <ErrorText className="min-w-0 flex-1 whitespace-pre-wrap break-words text-[11px]">{refusal}</ErrorText>
      <TreeActionButton icon={X} label="Dismiss" onClick={onDismiss} />
    </div>
  )
}

/** The wrapping line below an unstarted plan's title: its facts and approval controls, so that they never narrow its name. */
function PlanApprovalLine({ card, actions }: { card: PlanCard; actions: OverviewActions }) {
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 pl-[18px]">
      <CardFacts card={card} />
      <ApprovalControls card={card} actions={actions} />
    </div>
  )
}

/** The wrapping line below an idea's title: its facts and plan references, so that many plans never narrow the title. */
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

/** A one-line link to an item of the Decide inbox, in place of the full question on a card. */
function DecideLink({ label, onShow }: { label: string; onShow: () => void }) {
  return (
    <div className={ROW_CLASS}>
      <Dot dot="needsYou" className="w-3 justify-center" />
      <button type="button" className={LINK_CLASS} onClick={onShow}>{label}</button>
    </div>
  )
}

/** One idea or plan: its title row (the title opens its document; a plan's is its tree's root row), an unstarted plan's approval line, its refusal, a link to its open questions in the Decide inbox (below a plan's root row), a plan's tree, an idea's agents. */
export function OverviewCardView({ card, isShown, refusal, onDismissRefusal, actions }: {
  card: OverviewCard
  /** Its document is on screen beside the list. */
  isShown: boolean
  /** The core's message for the card's last failed action; null when none or dismissed. */
  refusal: string | null
  onDismissRefusal: () => void
  actions: OverviewActions
}) {
  const openDocument = () => actions.onOpenDocument({ documentId: card.id, tab: OVERVIEW_TAB })
  const openSpecification = (specification: BrainstormSpecification) => actions.onOpenDocument({ documentId: card.id, tab: specification.id })
  const hasOpenQuestions = card.dot === "needsYou" && card.openQuestions.length > 0
  const { editor, rename, purge } = useRecordEditing(recordOf(card), actions)
  const viewAction = useTreeViewAction()
  const parkAction = parkActionOf(card, actions)
  const titleRow = {
    title: card.title, label: card.title, hint: card.title, mark: <Dot dot={card.dot} />, isShown, onOpen: openDocument,
    meta: card.kind === "plan" && card.hasStarted && cardFacts(card),
    actions: [
      ...(card.kind === "plan" ? [viewAction] : []), ...(parkAction ? [parkAction] : []),
      ...(actions.brainstorm.isReadOnly ? [] : [{ icon: Pencil, label: "Rename", onClick: rename }, { icon: Trash2, label: "Delete", onClick: purge }]),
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
    </StatusCard>
  )
}

/** A fast-lane task's card, like a plan card: its title with "fast lane", state and cost, then its task as a one-agent tree (the
 * coder's row, same columns). A coder's question is the supervisor's, so the card links to no Decide row. */
export function FastLaneCardView({ card }: { card: FastLaneCard }) {
  const viewAction = useTreeViewAction()
  const header = {
    title: <ConventionalTitle title={card.title} />, hint: card.title, mark: <Dot dot={card.dot} />, actions: [viewAction],
    meta: ["fast lane", card.stateLabel, card.cost !== null && card.cost > 0 && formatCost(card.cost)].filter(Boolean).join(" · "),
  }
  return (
    <StatusCard name={card.title}>
      <PlanTree tree={card.tree} planTitle={card.title} planHeader={header} />
    </StatusCard>
  )
}

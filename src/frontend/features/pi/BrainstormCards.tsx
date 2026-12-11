// The Brainstorm tab's flat cards (contract brainstorm-overview): one card per idea or plan, its records as lines that open in place.
// - A closed card is its title row plus what waits on the owner (open questions, an unapproved plan's specifications)
// - Lines never nest deeper than one indent; a card refers to another card by a reference button (`onReveal`), never by nesting
// - Every record line or card edits in place: texts with a reason (InlineText), rename (a plan's specifications follow), delete
//   with an inline confirm; the accent dot is only the model's `needsYou`
// - Every open question line, wherever drawn, has its Answer field (contract brainstorm-owner-actions): Enter records the answer
//   as one `add` of a decision from the question and its `ideaIds`; Shift+Enter a newline, Esc clears, blur keeps the draft.
//   Not InlineText, which saves on blur and would record a decision when focus merely leaves
// - A plan not yet started shows its approval controls on the title row, never behind hover (contract brainstorm-owner-actions):
//   the architect switch (fixed once approved) and Approve / Withdraw approval
// - `actions.run` is bound to the card by the caller, so every action of a card and of its lines reports a refusal to that card;
//   the card draws the refusal (`refusal`) under its title row with a Dismiss
// - A text field an old item lacks edits as empty (`TextEditor`)
// Consumes the cards of ./brainstormOverview, EDITABLE_FIELDS of lib/domain/brainstorm.ts and the edits of `useBrainstorm`.
"use client"

import { useState, type KeyboardEvent, type ReactNode } from "react"
import { Archive, ArchiveRestore, ChevronRight, Pencil, Trash2, X } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { ElevatedContainer } from "@/components/ui/ElevatedContainer"
import { TreeActionButton } from "@/components/ui/file-tree/FileTree"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { InlineText } from "@/components/ui/InlineText"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { Disclosure } from "@/components/ui/Disclosure"
import { Switch } from "@/components/ui/Switch"
import {
  EDITABLE_FIELDS,
  type BrainstormDecision, type BrainstormFields, type BrainstormIdea, type BrainstormItem, type BrainstormPoint,
  type EditableRecordKind,
} from "@/lib/domain/brainstorm"
import { cn } from "@/lib/utils"
import type {
  ChainGroup, IdeaCard, OverviewCard, OverviewDot, OverviewSectionKey, PlanCard, QuestionLine, SpecificationLine, TaskLine,
} from "./brainstormOverview"
import { formatCost } from "./subagents"
import type { BrainstormData } from "./useBrainstorm"

/** What a card reaches: the brainstorm and its edits, `run` (shows a failed edit on this card, answers success), tasks, plan details, other cards. */
export interface OverviewActions {
  brainstorm: BrainstormData
  run: (action: () => Promise<unknown>) => Promise<boolean>
  onOpenTask: (taskId: string) => void
  onOpenPlanDetail: (store: string) => void
  /** Opens the card `cardId` in its section and scrolls it into view. */
  onReveal: (cardId: string) => void
}

/** A record a card or line edits. */
type RecordEntry = { [R in EditableRecordKind]: { record: R; item: BrainstormItem<R> } }[EditableRecordKind]
type AnyChanges = Partial<BrainstormFields[EditableRecordKind]>
type TextField = { field: PropertyKey; label: string; isLines: boolean }
type EditMode = "idle" | "renaming" | "deleting"

/** Sections whose plan cards draw the bundle they went into the factory with instead of their idea references. */
const CHAIN_SECTIONS: ReadonlySet<OverviewSectionKey> = new Set(["building", "landed"])

const DOT_TONE: Record<Exclude<OverviewDot, "needsYou">, StatusTone> = { done: "done", notYet: "idle", working: "active", blocked: "error" }
const DOT_LABEL: Record<OverviewDot, string> = {
  done: "done", notYet: "not yet", working: "working", blocked: "blocked", needsYou: "needs you",
}

const ROW_CLASS = "group/row flex min-w-0 items-center gap-1.5"
const HOVER_ACTIONS_CLASS = "flex shrink-0 items-center opacity-0 transition-opacity focus-within:opacity-100 group-hover/row:opacity-100"
const TOGGLE_CLASS = "flex min-w-0 flex-1 items-center gap-1 rounded text-left hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
const LINK_CLASS = "min-w-0 rounded text-left break-words text-ink-muted underline-offset-2 hover:text-ink hover:underline focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
const FAINT_CLASS = "shrink-0 text-ink-faint"
const TEXT_BUTTON_CLASS = "shrink-0 rounded px-1 text-ink-muted hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? "" : "s"}`

// SAFETY: record items are plain JSON objects; callers pass a field name taken from EDITABLE_FIELDS of the item's own record.
const fieldOf = (entry: RecordEntry, field: PropertyKey) => (entry.item as unknown as Record<PropertyKey, unknown>)[field]

const titleOf = (entry: RecordEntry) => String(fieldOf(entry, EDITABLE_FIELDS[entry.record].title))

const edit = (entry: RecordEntry, changes: AnyChanges, actions: OverviewActions, reason?: string) =>
  actions.run(() => actions.brainstorm.edit(entry.record, entry.item, changes, reason))

/** Renames the item; a plan's specifications belong to it by name and follow its rename. */
function rename(entry: RecordEntry, actions: OverviewActions, title: string, reason: string): Promise<boolean> {
  const { brainstorm, run } = actions
  return run(async () => {
    await brainstorm.edit(entry.record, entry.item, { [EDITABLE_FIELDS[entry.record].title]: title } as AnyChanges, reason)
    if (entry.record !== "plan") return
    const oldName = entry.item.plan_name
    const specifications = brainstorm.brainstorm?.logs.specification.items.filter((spec) => spec.plan_name === oldName) ?? []
    for (const specification of specifications) {
      await brainstorm.edit("specification", specification, { plan_name: title }, reason)
    }
  })
}

function Dot({ dot }: { dot: OverviewDot }) {
  return (
    <span role="img" aria-label={DOT_LABEL[dot]} className="flex shrink-0 items-center">
      {dot === "needsYou" ? <span aria-hidden className="h-1.5 w-1.5 rounded-full bg-warning" /> : <StatusDot tone={DOT_TONE[dot]} />}
    </span>
  )
}

const Chevron = ({ isOpen }: { isOpen: boolean }) =>
  <ChevronRight aria-hidden className={cn("h-3 w-3 shrink-0 text-ink-faint transition-transform", isOpen && "rotate-90")} />

/** A record's row with its hover buttons (`extraButtons` first, then rename and delete); renaming replaces the row, deleting asks below it. */
function RecordRow({ entry, actions, extraButtons, className, children }: {
  entry: RecordEntry
  actions: OverviewActions
  extraButtons?: ReactNode
  className?: string
  children: ReactNode
}) {
  const [mode, setMode] = useState<EditMode>("idle")
  const title = titleOf(entry)
  if (mode === "renaming") {
    return (
      <InlineText startEditing withReason label="Rename" value={title} className="block"
        onSave={(typed, reason) => rename(entry, actions, typed, reason)} onDone={() => setMode("idle")} />
    )
  }
  const purge = () => {
    setMode("idle")
    void actions.run(() => actions.brainstorm.purge(entry.record, entry.item.id))
  }
  return (
    <>
      <div className={cn(ROW_CLASS, className)}>
        {children}
        <div className={HOVER_ACTIONS_CLASS}>
          {extraButtons}
          <TreeActionButton icon={Pencil} label="Rename" onClick={() => setMode("renaming")} />
          <TreeActionButton icon={Trash2} label="Delete" onClick={() => setMode("deleting")} danger />
        </div>
      </div>
      {mode === "deleting" && <InlineConfirm question={`Delete ${title}?`} onYes={purge} onNo={() => setMode("idle")} />}
    </>
  )
}

function TextEditor({ entry, text, isLabelled, actions }: { entry: RecordEntry; text: TextField; isLabelled: boolean; actions: OverviewActions }) {
  const value = fieldOf(entry, text.field) ?? (text.isLines ? [] : "")
  const shown = text.isLines ? (value as string[]).join("\n") : (value as string)
  const save = (typed: string, reason: string) => {
    const lines = typed.split("\n").map((line) => line.trim()).filter((line) => line !== "")
    return edit(entry, { [text.field]: text.isLines ? lines : typed } as AnyChanges, actions, reason)
  }
  return (
    <div className="flex min-w-0 items-baseline gap-2">
      {isLabelled && <span className="w-20 shrink-0 text-ink-faint">{text.label}</span>}
      <InlineText multiline withReason label={text.label} value={shown} onSave={save} className="min-w-0 flex-1" />
    </div>
  )
}

/** A record's text fields, edited in place; a specification's carry their labels (Today, Requirements, Constraints). */
function RecordTexts({ entry, actions }: { entry: RecordEntry; actions: OverviewActions }) {
  const texts: readonly TextField[] = EDITABLE_FIELDS[entry.record].texts
  const isLabelled = texts.length > 1
  return texts.map((text) => (
    <TextEditor key={String(text.field)} entry={entry} text={text} isLabelled={isLabelled} actions={actions} />
  ))
}

/**
 * A line that opens its content in place; `lead` and `trailing` sit outside its toggle.
 * With `toggleLabel` the toggle is the chevron alone under that name and `label` sits beside it, e.g. a reference button.
 */
function Line({ entry, actions, lead, label, toggleLabel, trailing, children }: {
  entry: RecordEntry | null
  actions: OverviewActions
  lead?: ReactNode
  label: ReactNode
  toggleLabel?: string
  trailing?: ReactNode
  children: ReactNode
}) {
  const [isOpen, setIsOpen] = useState(false)
  const hasLabelInToggle = toggleLabel === undefined
  const toggle = (
    <button type="button" aria-expanded={isOpen} aria-label={toggleLabel} onClick={() => setIsOpen((shown) => !shown)}
      className={cn(TOGGLE_CLASS, !hasLabelInToggle && "flex-none")}>
      <Chevron isOpen={isOpen} />
      {hasLabelInToggle && <span className="min-w-0 break-words">{label}</span>}
    </button>
  )
  const row = <>{lead}{toggle}{!hasLabelInToggle && label}{trailing}</>
  return (
    <div className="min-w-0">
      {entry ? <RecordRow entry={entry} actions={actions}>{row}</RecordRow> : <div className={ROW_CLASS}>{row}</div>}
      {isOpen && <div className="flex min-w-0 flex-col gap-1 pb-1 pl-5">{children}</div>}
    </div>
  )
}

function ReferenceButton({ id, title, actions }: { id: string; title: string; actions: OverviewActions }) {
  return <button type="button" className={LINK_CLASS} onClick={() => actions.onReveal(id)}>{title}</button>
}

/** References to other cards, each with its dot. */
function References({ lead, references, actions }: { lead: string; references: IdeaCard["plans"]; actions: OverviewActions }) {
  if (references.length === 0) return null
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-0.5">
      <span className={FAINT_CLASS}>{lead}</span>
      {references.map((reference) => (
        <span key={reference.id} className="flex min-w-0 items-center gap-1">
          <Dot dot={reference.dot} />
          <ReferenceButton id={reference.id} title={reference.title} actions={actions} />
        </span>
      ))}
    </div>
  )
}

/** Splits an answer into a decision's title (first non-blank line) and text (the rest); null for a blank answer. */
function answerDecision(answer: string): { title: string; text: string } | null {
  const lines = answer.split("\n")
  const titleIndex = lines.findIndex((line) => line.trim() !== "")
  if (titleIndex === -1) return null
  return { title: lines[titleIndex].trim(), text: lines.slice(titleIndex + 1).join("\n").trim() }
}

/** An open question's answer field: Enter records the draft as a decision, Esc clears it, leaving keeps it. */
function AnswerField({ line, actions }: { line: QuestionLine; actions: OverviewActions }) {
  const [draft, setDraft] = useState("")
  const [isSending, setIsSending] = useState(false)
  const send = async () => {
    const decision = answerDecision(draft)
    if (decision === null || isSending) return
    setIsSending(true)
    const from = [line.question.id, ...line.ideaIds]
    const isRecorded = await actions.run(() => actions.brainstorm.add("decision", { ...decision, from }))
    setIsSending(false)
    if (isRecorded) setDraft("")
  }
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
  return (
    <textarea aria-label="Answer" placeholder="Answer" value={draft} readOnly={isSending} aria-busy={isSending}
      rows={Math.max(draft.split("\n").length, 1)} onChange={(event) => setDraft(event.target.value)} onKeyDown={handleKey}
      className="w-full min-w-0 resize-none rounded bg-surface-elevated px-1 text-xs text-ink outline-none ring-1 ring-ink-muted/40 placeholder:text-ink-faint focus:ring-ink-muted/70 aria-busy:opacity-60" />
  )
}

/** An open question: its title, full text and answer field, always shown, since it waits on the owner. */
function OpenQuestion({ line, isWaitingOnOwner, actions }: { line: QuestionLine; isWaitingOnOwner: boolean; actions: OverviewActions }) {
  const entry: RecordEntry = { record: "question", item: line.question }
  return (
    <div className="min-w-0">
      <RecordRow entry={entry} actions={actions}>
        <Dot dot={isWaitingOnOwner ? "needsYou" : "notYet"} />
        <span className="min-w-0 flex-1 break-words text-ink">{line.question.title}</span>
      </RecordRow>
      <div className="flex min-w-0 flex-col gap-1 pl-3">
        <RecordTexts entry={entry} actions={actions} />
        <AnswerField line={line} actions={actions} />
      </div>
    </div>
  )
}

/** A decision inside an opened line: its title row and its text. */
function DecisionDetail({ decision, prefix, actions }: { decision: BrainstormDecision; prefix: string; actions: OverviewActions }) {
  const entry: RecordEntry = { record: "decision", item: decision }
  return (
    <div className="min-w-0">
      <RecordRow entry={entry} actions={actions}><span className="min-w-0 flex-1 break-words">{prefix}{decision.title}</span></RecordRow>
      <RecordTexts entry={entry} actions={actions} />
    </div>
  )
}

/** An answered question as `question → decision`; open, the question's text and each answer's. */
function AnsweredQuestion({ line, actions }: { line: QuestionLine; actions: OverviewActions }) {
  const entry: RecordEntry = { record: "question", item: line.question }
  const answers = line.answers.map((answer) => answer.title).join(" · ")
  return (
    <Line entry={entry} actions={actions} label={`${line.question.title} → ${answers}`}>
      <RecordTexts entry={entry} actions={actions} />
      {line.answers.map((answer) => <DecisionDetail key={answer.id} decision={answer} prefix="→ " actions={actions} />)}
    </Line>
  )
}

function QuestionLineView({ line, isWaitingOnOwner, actions }: { line: QuestionLine; isWaitingOnOwner: boolean; actions: OverviewActions }) {
  if (line.answers.length === 0) return <OpenQuestion line={line} isWaitingOnOwner={isWaitingOnOwner} actions={actions} />
  return <AnsweredQuestion line={line} actions={actions} />
}

function DecisionLine({ decision, actions }: { decision: BrainstormDecision; actions: OverviewActions }) {
  const entry: RecordEntry = { record: "decision", item: decision }
  return <Line entry={entry} actions={actions} label={decision.title}><RecordTexts entry={entry} actions={actions} /></Line>
}

/** A specification line: dot, title, its stage (a button to the plan detail once the plan started) and repository. */
function SpecificationLineView({ line, actions }: { line: SpecificationLine; actions: OverviewActions }) {
  const entry: RecordEntry = { record: "specification", item: line.specification }
  const { detailStore, stage } = line
  const stageClass = line.dot === "blocked" ? "text-danger" : "text-ink-faint"
  const stageView = stage !== "" && (detailStore === null
    ? <span className={cn("shrink-0", stageClass)}>{stage}</span>
    : <button type="button" className={cn("shrink-0 rounded hover:text-ink hover:underline", stageClass)}
      onClick={() => actions.onOpenPlanDetail(detailStore)}>{stage}</button>)
  return (
    <Line entry={entry} actions={actions} lead={<Dot dot={line.dot} />} label={line.specification.title}
      trailing={<>{stageView}<span className={FAINT_CLASS}>{line.repo}</span></>}>
      <RecordTexts entry={entry} actions={actions} />
    </Line>
  )
}

function OtherSpecificationLine({ specification, actions }: { specification: BrainstormItem<"specification">; actions: OverviewActions }) {
  const entry: RecordEntry = { record: "specification", item: specification }
  return (
    <Line entry={entry} actions={actions} label={specification.title}
      trailing={<span className={FAINT_CLASS}>{specification.plan_name}</span>}>
      <RecordTexts entry={entry} actions={actions} />
    </Line>
  )
}

function TaskLineView({ task, actions }: { task: TaskLine; actions: OverviewActions }) {
  return (
    <div className={ROW_CLASS}>
      <Dot dot={task.dot} />
      <button type="button" className={LINK_CLASS} onClick={() => actions.onOpenTask(task.id)}>{task.title}</button>
    </div>
  )
}

/** A note of a plan (point, feedback): read only, its summary truncated on the line, its full text when opened. */
function NoteLine({ summary, trailing, children, actions }: { summary: string; trailing?: string; children: ReactNode; actions: OverviewActions }) {
  return (
    <Line entry={null} actions={actions} label={summary} trailing={trailing && <span className={FAINT_CLASS}>{trailing}</span>}>
      <div className="whitespace-pre-wrap break-words text-ink-muted">{children}</div>
    </Line>
  )
}

const PointLine = ({ point, actions }: { point: BrainstormPoint; actions: OverviewActions }) => (
  <NoteLine summary={`${point.kind}: ${point.text}`} trailing={point.state === "open" ? undefined : point.state} actions={actions}>
    {point.text}
    {point.why && <p className="text-ink-faint">{point.why}</p>}
  </NoteLine>
)

const FeedbackLine = ({ feedback, actions }: { feedback: BrainstormItem<"feedback">; actions: OverviewActions }) => (
  <NoteLine summary={`${feedback.kind}: ${feedback.what}`} actions={actions}>
    {feedback.what}
    {feedback.suggestion && <p className="text-ink-faint">{feedback.suggestion}</p>}
  </NoteLine>
)

/** A count line that opens to one line per entry; nothing for no entries. */
function CountLine({ summary, children }: { summary: string; children: ReactNode[] }) {
  if (children.length === 0) return null
  return (
    <Disclosure summary={summary} summaryClassName="h-6 text-[11px] text-ink-faint">
      <div className="flex min-w-0 flex-col gap-0.5 pl-5">{children}</div>
    </Disclosure>
  )
}

function pointsSummary(points: readonly BrainstormPoint[]): string {
  const openCount = points.filter((point) => point.state === "open").length
  const otherCount = points.length - openCount
  if (openCount === 0) return `${otherCount} closed ${otherCount === 1 ? "point" : "points"}`
  const openPart = `${openCount} open ${openCount === 1 ? "point" : "points"}`
  return otherCount === 0 ? openPart : `${openPart} · ${otherCount} closed`
}

/** One chain idea as a line (its title refers to its card), its records indented one level below it; the idea-less group unindented. */
function ChainGroupView({ group, actions }: { group: ChainGroup; actions: OverviewActions }) {
  const { idea } = group
  const ideaEntry: RecordEntry | null = idea && { record: "idea", item: idea }
  return (
    <>
      {idea && ideaEntry && (
        <Line entry={ideaEntry} actions={actions} toggleLabel={`Text of ${idea.title}`}
          label={<ReferenceButton id={idea.id} title={idea.title ?? ""} actions={actions} />}>
          <RecordTexts entry={ideaEntry} actions={actions} />
        </Line>
      )}
      <div className={cn("flex min-w-0 flex-col gap-0.5", idea && "pl-5")}>
        {group.questions.map((line) => <QuestionLineView key={line.question.id} line={line} isWaitingOnOwner={false} actions={actions} />)}
        {group.decisions.map((decision) => <DecisionLine key={decision.id} decision={decision} actions={actions} />)}
        {group.specifications.map((specification) => (
          <OtherSpecificationLine key={specification.id} specification={specification} actions={actions} />
        ))}
      </div>
    </>
  )
}

function Questions({ card, actions }: { card: OverviewCard; actions: OverviewActions }) {
  const isWaitingOnOwner = card.dot === "needsYou"
  return (
    <>
      {card.openQuestions.map((line) => <OpenQuestion key={line.question.id} line={line} isWaitingOnOwner={isWaitingOnOwner} actions={actions} />)}
      {card.answeredQuestions.map((line) => <AnsweredQuestion key={line.question.id} line={line} actions={actions} />)}
    </>
  )
}

function IdeaBody({ card, actions }: { card: IdeaCard; actions: OverviewActions }) {
  return (
    <>
      <RecordTexts entry={{ record: "idea", item: card.idea }} actions={actions} />
      <Questions card={card} actions={actions} />
      {card.decisions.map((decision) => <DecisionLine key={decision.id} decision={decision} actions={actions} />)}
      <References lead="→" references={card.plans} actions={actions} />
      {card.tasks.map((task) => <TaskLineView key={task.id} task={task} actions={actions} />)}
    </>
  )
}

function PlanBody({ card, section, actions }: { card: PlanCard; section: OverviewSectionKey; actions: OverviewActions }) {
  const isChainShown = CHAIN_SECTIONS.has(section)
  return (
    <>
      {isChainShown
        ? card.chain.map((group) => <ChainGroupView key={group.idea?.id ?? "no-idea"} group={group} actions={actions} />)
        : <References lead="from" references={card.ideas} actions={actions} />}
      <Questions card={card} actions={actions} />
      {card.specifications.map((line) => <SpecificationLineView key={line.specification.id} line={line} actions={actions} />)}
      <CountLine summary={pointsSummary(card.points)}>
        {card.points.map((point) => <PointLine key={point.id} point={point} actions={actions} />)}
      </CountLine>
      <CountLine summary={plural(card.factoryDecisions.length, "factory decision")}>
        {card.factoryDecisions.map((decision) => <DecisionLine key={decision.id} decision={decision} actions={actions} />)}
      </CountLine>
      <CountLine summary={`${card.feedback.length} feedback`}>
        {card.feedback.map((feedback) => <FeedbackLine key={feedback.id} feedback={feedback} actions={actions} />)}
      </CountLine>
    </>
  )
}

/** What a closed card keeps visible because it waits on the owner: open questions, an unapproved plan's specifications. */
function WaitingLines({ card, actions }: { card: OverviewCard; actions: OverviewActions }) {
  if (card.dot !== "needsYou") return null
  const isAwaitingApproval = card.kind === "plan" && !card.isApproved
  return (
    <>
      {card.openQuestions.map((line) => <OpenQuestion key={line.question.id} line={line} isWaitingOnOwner actions={actions} />)}
      {isAwaitingApproval && card.specifications.map((line) => (
        <SpecificationLineView key={line.specification.id} line={line} actions={actions} />
      ))}
    </>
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
  const openPointCount = card.points.filter((point) => point.state === "open").length
  return [progress, openPointCount > 0 && `${openPointCount} open ${openPointCount === 1 ? "point" : "points"}`].filter(Boolean).join(" · ")
}

function ParkToggle({ idea, actions }: { idea: BrainstormIdea; actions: OverviewActions }) {
  const isParked = idea.parked === "yes"
  const toggle = () => edit({ record: "idea", item: idea }, { parked: isParked ? "no" : "yes" }, actions)
  return <TreeActionButton icon={isParked ? ArchiveRestore : Archive} label={isParked ? "Unpark" : "Park"} onClick={() => void toggle()} />
}

/** A not yet started plan's architect switch and approval button; the architect is read at the start, so approval fixes it. */
function ApprovalControls({ card, actions }: { card: PlanCard; actions: OverviewActions }) {
  const { plan, isApproved } = card
  const entry: RecordEntry = { record: "plan", item: plan }
  const isArchitectAsked = plan.architect === "yes"
  const toggleArchitect = () => edit(entry, { architect: isArchitectAsked ? "no" : "yes" }, actions)
  const toggleApproval = () => edit(entry, { approved: isApproved ? "no" : "yes" }, actions)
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

/** The title row's right side: an idea's facts and plan references, a plan's facts, cost and approval controls. */
function TitleRowFacts({ card, actions }: { card: OverviewCard; actions: OverviewActions }) {
  const facts = card.kind === "idea" ? ideaFacts(card) : planFacts(card)
  return (
    <>
      {facts && <span className={cn(FAINT_CLASS, "tabular-nums")}>{facts}</span>}
      {card.kind === "idea" && card.plans.map((plan) => <ReferenceButton key={plan.id} id={plan.id} title={plan.title} actions={actions} />)}
      {card.kind === "plan" && (
        <>
          {(card.cost === null || card.cost > 0) && <span aria-label="Cost" className={cn(FAINT_CLASS, "tabular-nums")}>{formatCost(card.cost)}</span>}
          {!card.hasStarted && <ApprovalControls card={card} actions={actions} />}
        </>
      )}
    </>
  )
}

/** One idea or plan: its title row, its refusal, then while closed what waits on the owner, while open its body. */
export function OverviewCardView({ card, section, isOpen, onToggle, refusal, onDismissRefusal, actions }: {
  card: OverviewCard
  section: OverviewSectionKey
  isOpen: boolean
  onToggle: () => void
  /** The core's message for the card's last failed action; null when none or dismissed. */
  refusal: string | null
  onDismissRefusal: () => void
  actions: OverviewActions
}) {
  const entry: RecordEntry = card.kind === "idea" ? { record: "idea", item: card.idea } : { record: "plan", item: card.plan }
  return (
    <ElevatedContainer role="group" aria-label={card.title} data-card-id={card.id}
      className="flex min-w-0 flex-col gap-0.5 rounded-xl border border-divider/40 px-3 py-2 text-[11px] text-ink-muted shadow-[var(--shadow-md)]">
      <RecordRow entry={entry} actions={actions} className="items-baseline"
        extraButtons={card.kind === "idea" && <ParkToggle idea={card.idea} actions={actions} />}>
        <Dot dot={card.dot} />
        <button type="button" aria-expanded={isOpen} onClick={onToggle} className={TOGGLE_CLASS}>
          <span className="min-w-0 break-words text-xs font-semibold text-ink">{card.title}</span>
        </button>
        <TitleRowFacts card={card} actions={actions} />
      </RecordRow>
      {refusal !== null && (
        <div className="flex min-w-0 items-start gap-1">
          <ErrorText className="min-w-0 flex-1 whitespace-pre-wrap break-words text-[11px]">{refusal}</ErrorText>
          <TreeActionButton icon={X} label="Dismiss" onClick={onDismissRefusal} />
        </div>
      )}
      {!isOpen && <WaitingLines card={card} actions={actions} />}
      {isOpen && card.kind === "idea" && <IdeaBody card={card} actions={actions} />}
      {isOpen && card.kind === "plan" && <PlanBody card={card} section={section} actions={actions} />}
    </ElevatedContainer>
  )
}

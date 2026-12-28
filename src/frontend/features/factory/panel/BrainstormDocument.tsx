// One idea's or plan's document: its state and texts, edited in place, a plan's with an overview tab and one per specification.
// Drafts survive a re-read; an open editor ends with its tab. Selected text can be asked about or commented on where a chat is beside it.
"use client"

import { useId, useState, type ReactNode } from "react"
import { Check } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Passages, type AskProps } from "@/components/content/passages/Passages"
import { passageText } from "@/components/content/passages/passageText"
import { PillTabs } from "@/components/ui/PillTabs"
import type { BrainstormDecision, BrainstormPoint, BrainstormItem } from "@/lib/domain/brainstorm"
import { cn } from "@/lib/utils"
import {
  ApprovalControls, CardFacts, DOT_LABEL, Dot, DocumentLink, FAINT_CLASS, LinesField, OpenQuestion, ParkToggle, ROW_CLASS,
  RecordRow, RecordTexts, RefusalNotice, SpecificationLineView, SpecificationStage, TaskLineView, recordOf,
  type OverviewActions, type RecordEntry,
} from "./BrainstormCards"
import {
  OVERVIEW_TAB, documentHeadings, resolvedTab,
  type BrainstormDocument as BrainstormDocumentModel, type BuiltOnLine, type DocumentSectionKey, type DocumentTab, type IdeaDocument,
  type PlanDocument,
} from "./brainstormDocument"
import type { CardReference, QuestionLine, SpecificationLine, WaveLine } from "./brainstormOverview"
import { UnloadedPlan } from "./UnloadedPlan"

const OUTLINE_LINK_CLASS = "rounded text-left text-ink-muted hover:text-ink hover:underline underline-offset-2"

/** The chat a document is discussed with. */
export interface PlanDiscussion {
  /** Who gets the comments: its composer's `commentStore` recipient. */
  recipient: string
  renderAsk: (props: AskProps) => ReactNode
}

/** How the chat's agent is told of the shown page: its brainstorm tool takes the record's id. */
function pageOf({ card }: BrainstormDocumentModel, specification: SpecificationLine | null) {
  const [key, name] = specification === null
    ? [card.id, `the ${card.kind} "${card.title}" (${card.id})`]
    : [specification.specification.id, `the specification "${specification.specification.title ?? ""}" (${specification.specification.id}) of the plan "${card.title}"`]
  return { key, name, isReadable: false }
}

type SectionContents = Partial<Record<DocumentSectionKey, ReactNode>>

function DecisionEntry({ decision, prefix = "", actions }: { decision: BrainstormDecision; prefix?: string; actions: OverviewActions }) {
  const entry: RecordEntry = { record: "decision", item: decision }
  return (
    <div className="min-w-0">
      <RecordRow entry={entry} actions={actions}><span className="min-w-0 flex-1 break-words text-ink">{prefix}{decision.title}</span></RecordRow>
      <div className="pl-3"><RecordTexts entry={entry} actions={actions} /></div>
    </div>
  )
}

function AnsweredQuestion({ line, actions }: { line: QuestionLine; actions: OverviewActions }) {
  const entry: RecordEntry = { record: "question", item: line.question }
  return (
    <div className="min-w-0">
      <RecordRow entry={entry} actions={actions}><span className="min-w-0 flex-1 break-words text-ink">{line.question.title}</span></RecordRow>
      <div className="flex min-w-0 flex-col gap-1 pl-3">
        <RecordTexts entry={entry} actions={actions} />
        {line.answers.map((answer) => <DecisionEntry key={answer.id} decision={answer} prefix="→ " actions={actions} />)}
      </div>
    </div>
  )
}

function QuestionEntry({ line, isWaitingOnOwner, actions }: { line: QuestionLine; isWaitingOnOwner: boolean; actions: OverviewActions }) {
  if (line.answers.length === 0) return <OpenQuestion line={line} isWaitingOnOwner={isWaitingOnOwner} actions={actions} />
  return <AnsweredQuestion line={line} actions={actions} />
}

function DocumentLinks({ references, actions }: { references: readonly CardReference[]; actions: OverviewActions }) {
  return references.map((reference) => (
    <div key={reference.id} className={ROW_CLASS}>
      <Dot dot={reference.dot} />
      <DocumentLink target={{ documentId: reference.id, tab: OVERVIEW_TAB }} title={reference.title} actions={actions} />
    </div>
  ))
}

/** A link to the specification in its plan's document; its texts here when that plan is unknown. */
function BuiltOnEntry({ line, actions }: { line: BuiltOnLine; actions: OverviewActions }) {
  const { specification, planId } = line
  const entry: RecordEntry = { record: "specification", item: specification }
  return (
    <div className="min-w-0">
      <RecordRow entry={entry} actions={actions}>
        {planId === null
          ? <span className="min-w-0 flex-1 break-words">{specification.title}</span>
          : <DocumentLink target={{ documentId: planId, tab: specification.id }} title={specification.title ?? ""} actions={actions} />}
        <span className={FAINT_CLASS}>{specification.plan_name ?? ""}</span>
      </RecordRow>
      {planId === null && <div className="pl-3"><RecordTexts entry={entry} actions={actions} /></div>}
    </div>
  )
}

/** A read-only point or feedback; an old one may lack any of its fields. */
function Note({ kind, text, detail, state }: { kind?: string; text?: string; detail?: string; state?: string }) {
  return (
    <div className="min-w-0">
      <p className="text-ink-faint">{kind}{state && ` · ${state}`}</p>
      {text && <LaTeXMarkdown content={text} compact />}
      {detail && <div className="pl-3 opacity-80"><LaTeXMarkdown content={detail} compact /></div>}
    </div>
  )
}

const PointNote = ({ point }: { point: BrainstormPoint }) =>
  <Note kind={point.kind} text={point.text} detail={point.why} state={point.state === "open" ? undefined : point.state} />
const FeedbackNote = ({ feedback }: { feedback: BrainstormItem<"feedback"> }) =>
  <Note kind={feedback.kind} text={feedback.what} detail={feedback.suggestion} />

function WaveEntry({ wave }: { wave: WaveLine }) {
  return (
    <div className="min-w-0">
      <div className={ROW_CLASS}>
        <Dot dot={wave.dot} />
        <span className="min-w-0 flex-1 break-words text-ink">{wave.title}</span>
        {wave.stage && <span className={FAINT_CLASS}>{wave.stage}</span>}
      </div>
      <div className="flex min-w-0 flex-col gap-0.5 pl-3">
        {wave.tasks.map((task) => <TaskLineView key={task.id} task={task} />)}
      </div>
    </div>
  )
}

function planOverviewContents(document: PlanDocument, actions: OverviewActions): SectionContents {
  const { card } = document
  const isPlanWaitingOnOwner = card.dot === "needsYou"
  const ownOpenQuestionIds = new Set(card.openQuestions.map((line) => line.question.id))
  return {
    ideas: <DocumentLinks references={card.ideas} actions={actions} />,
    questions: document.questions.map((line) => (
      <QuestionEntry key={line.question.id} line={line}
        isWaitingOnOwner={isPlanWaitingOnOwner && ownOpenQuestionIds.has(line.question.id)} actions={actions} />
    )),
    decisions: document.decisions.map((decision) => <DecisionEntry key={decision.id} decision={decision} actions={actions} />),
    builtOn: document.builtOn.map((line) => <BuiltOnEntry key={line.specification.id} line={line} actions={actions} />),
    points: card.points.map((point) => <PointNote key={point.id} point={point} />),
    feedback: card.feedback.map((feedback) => <FeedbackNote key={feedback.id} feedback={feedback} />),
    specifications: card.specifications.map((line) => (
      <SpecificationLineView key={line.specification.id} line={line} planId={card.id} actions={actions} />
    )),
  }
}

function specificationContents(line: SpecificationLine, actions: OverviewActions): SectionContents {
  const entry: RecordEntry = { record: "specification", item: line.specification }
  return {
    work: line.waves.map((wave) => <WaveEntry key={wave.id} wave={wave} />),
    today: <LinesField entry={entry} field="today" label="Today" actions={actions} />,
    requirements: <LinesField entry={entry} field="requirements" label="What must hold" actions={actions} />,
    constraints: <LinesField entry={entry} field="constraints" label="Limits" actions={actions} />,
  }
}

function ideaContents(document: IdeaDocument, actions: OverviewActions): SectionContents {
  const { card } = document
  const isWaitingOnOwner = card.dot === "needsYou"
  return {
    openQuestions: card.openQuestions.map((line) => (
      <OpenQuestion key={line.question.id} line={line} isWaitingOnOwner={isWaitingOnOwner} actions={actions} />
    )),
    answeredQuestions: card.answeredQuestions.map((line) => <AnsweredQuestion key={line.question.id} line={line} actions={actions} />),
    decisions: card.decisions.map((decision) => <DecisionEntry key={decision.id} decision={decision} actions={actions} />),
    plans: <DocumentLinks references={card.plans} actions={actions} />,
    tasks: card.tasks.map((task) => <TaskLineView key={task.id} task={task} />),
  }
}

function SpecificationHead({ line, actions }: { line: SpecificationLine; actions: OverviewActions }) {
  const entry: RecordEntry = { record: "specification", item: line.specification }
  return (
    <div className="flex min-w-0 flex-col gap-0.5">
      <RecordRow entry={entry} actions={actions}>
        <span className="min-w-0 flex-1 break-words text-xs font-semibold text-ink">{line.specification.title}</span>
      </RecordRow>
      <div className={ROW_CLASS}>
        <Dot dot={line.dot} />
        <span className={FAINT_CLASS}>{DOT_LABEL[line.dot]}</span>
        <SpecificationStage line={line} actions={actions} />
        <span className={FAINT_CLASS}>{line.repo}</span>
      </div>
    </div>
  )
}

function SpecificationTabs({ document, tab, onSelectTab, idPrefix, panelId }: {
  document: PlanDocument
  tab: DocumentTab
  onSelectTab: (tab: DocumentTab) => void
  idPrefix: string
  panelId: string
}) {
  const specificationOptions = document.card.specifications.map((line) => {
    const isDone = line.dot === "done"
    return {
      value: line.specification.id,
      ariaLabel: isDone ? `${line.specification.title}, done` : undefined,
      label: <span className="flex items-center gap-1">{isDone && <Check aria-hidden className="h-3 w-3 text-diff-added" />}{line.specification.title}</span>,
    }
  })
  return (
    <PillTabs options={[{ value: OVERVIEW_TAB, label: "Overview" }, ...specificationOptions]} value={tab} onChange={onSelectTab}
      tabs={{ label: "Document tabs", idPrefix, panelId }} className="flex-wrap" />
  )
}

/** The document of an idea or plan; `actions` and `refusal` belong to its card. */
export function BrainstormDocument({ document, tab, onSelectTab, refusal, onDismissRefusal, actions, belowHeader, discussion = null, isShown = true }: {
  document: BrainstormDocumentModel
  tab: DocumentTab
  onSelectTab: (tab: DocumentTab) => void
  refusal: string | null
  onDismissRefusal: () => void
  actions: OverviewActions
  /** What is known of the record beside its texts. */
  belowHeader?: ReactNode
  discussion?: PlanDiscussion | null
  /** Whether the panel is in sight: the cards at its passages hide with it. */
  isShown?: boolean
}) {
  const [page, setPage] = useState<HTMLElement | null>(null)
  const idPrefix = useId()
  const { card } = document
  const shownTab = resolvedTab(document, tab)
  const headings = documentHeadings(document, shownTab)
  const shownSpecification = document.kind === "plan"
    ? document.card.specifications.find((line) => line.specification.id === shownTab) ?? null
    : null
  const contents = document.kind === "idea" ? ideaContents(document, actions)
    : shownSpecification === null ? planOverviewContents(document, actions)
    : specificationContents(shownSpecification, actions)
  const headingId = (key: DocumentSectionKey) => `${idPrefix}-heading-${key}`
  const panelId = `${idPrefix}-panel`
  const pageDocument = pageOf(document, shownSpecification)
  const jumpTo = (key: DocumentSectionKey) =>
    globalThis.document.getElementById(headingId(key))?.scrollIntoView({ block: "start", behavior: "smooth" })

  const sections = headings.map((heading) => (
    <section key={heading.key} aria-labelledby={headingId(heading.key)} className="flex min-w-0 flex-col gap-1">
      <h3 id={headingId(heading.key)} className="text-xs font-medium text-ink">{heading.title}</h3>
      {contents[heading.key]}
    </section>
  ))
  return (
    <article ref={setPage} aria-label={card.title} className="flex min-w-0 flex-col gap-3 px-4 text-xs text-ink-muted">
      <header className="flex min-w-0 flex-col gap-1">
        <RecordRow entry={recordOf(card)} plan={card.kind === "plan" ? card : undefined} actions={actions}
          extraButtons={<ParkToggle card={card} actions={actions} />}>
          <h2 className="min-w-0 flex-1 break-words text-sm font-semibold text-ink">{card.title}</h2>
        </RecordRow>
        <div className={cn(ROW_CLASS, "flex-wrap")}>
          <Dot dot={card.dot} />
          <span className={FAINT_CLASS}>{DOT_LABEL[card.dot]}</span>
          <CardFacts card={card} />
          {card.kind === "plan" && !card.hasStarted && <ApprovalControls card={card} actions={actions} />}
        </div>
        {refusal !== null && <RefusalNotice refusal={refusal} onDismiss={onDismissRefusal} />}
        {document.kind === "idea" && <RecordTexts entry={{ record: "idea", item: document.card.idea }} actions={actions} />}
      </header>
      {belowHeader}
      {headings.length > 0 && (
        <nav aria-label="Outline" className="flex min-w-0 flex-wrap gap-x-3 gap-y-0.5">
          {headings.map((heading) => (
            <button key={heading.key} type="button" className={OUTLINE_LINK_CLASS} onClick={() => jumpTo(heading.key)}>{heading.title}</button>
          ))}
        </nav>
      )}
      {document.kind === "plan" ? (
        <>
          <SpecificationTabs document={document} tab={shownTab} onSelectTab={onSelectTab} idPrefix={idPrefix} panelId={panelId} />
          {!document.card.isLoaded && <UnloadedPlan planId={card.id} loadPlan={actions.brainstorm.loadPlan} />}
          {/* Keyed, or an open editor's draft would be saved into the next specification */}
          <div key={shownTab} role="tabpanel" id={panelId} aria-labelledby={`${idPrefix}-${shownTab}`} className="flex min-w-0 flex-col gap-3">
            {shownSpecification !== null && <SpecificationHead line={shownSpecification} actions={actions} />}
            {sections}
          </div>
        </>
      ) : sections}
      {page && discussion && (
        <Passages key={pageDocument.key} root={page} documentKey={pageDocument.key} isShown={isShown} {...discussion} read={(range) => {
          const text = passageText(range, page)
          return text === null ? null : { text, document: pageDocument }
        }} />
      )}
    </article>
  )
}

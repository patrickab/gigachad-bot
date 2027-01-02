// The documents of an idea, a plan and a plan's goal: state and texts, edited in place, with what is seldom needed behind one "More".
// Drafts survive a re-read; an open editor ends when its goal folds. Selected text can be asked about or commented on where a chat is beside it.
"use client"

import { useId, useState, type ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Passages, type AskProps } from "@/components/content/passages/Passages"
import { passageText } from "@/components/content/passages/passageText"
import { elementOf } from "@/components/content/passages/shownText"
import { Disclosure } from "@/components/ui/Disclosure"
import { LoadFailure } from "@/components/ui/DocumentLoadState"
import type { BrainstormDecision, BrainstormPoint, BrainstormItem } from "@/lib/domain/brainstorm"
import type { WorkNode } from "agent-factory/answers"
import { useLoaded } from "@/hooks/useLoaded"
import { callFactory } from "@/lib/client"
import { describeError } from "@/lib/utils"
import {
  ApprovalControls, FAINT_CLASS, ItemLink, LinesField, OpenQuestion, ParkToggle, READ_ONLY_HINT, ROW_CLASS, RecordRow, RecordTexts,
  TaskLineView, recordOf, type OverviewActions, type RecordEntry,
} from "./BrainstormRecords"
import {
  documentHeadings,
  type BrainstormDocument as BrainstormDocumentModel, type BuiltOnLine, type DocumentHeading, type DocumentSectionKey, type IdeaDocument, type PlanDocument,
} from "./brainstormDocument"
import type { CardReference, IdeaCard, PlanCard, QuestionLine, SpecificationLine } from "./brainstormOverview"
import { NodeRow } from "./FactoryTree"
import type { TreeWork } from "./PlanTree"
import { changelogOfPlan } from "./planChangelog"
import { byLook, workLook, type Goal } from "./planGoals"
import { nodeLook, shortTitle } from "./planGraph/planGraphModel"
import { StateDot } from "./planGraph/StateDot"

/** The chat a document is discussed with. */
export interface PlanDiscussion {
  /** Who gets the comments: its composer's `commentStore` recipient. */
  recipient: string
  renderAsk: (props: AskProps) => ReactNode
}

/** How the chat's agent is told of the shown page: its brainstorm tool takes the record's id. */
function pageOf(card: IdeaCard | PlanCard, specification: SpecificationLine | null) {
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

function DocumentLinks({ references, treeWork, actions }: { references: readonly CardReference[]; treeWork: TreeWork; actions: OverviewActions }) {
  return references.map((reference) => (
    <div key={reference.id} className={ROW_CLASS}>
      <StateDot {...workLook(reference, treeWork.nodeById, treeWork.factsById)} />
      <ItemLink id={reference.id} title={reference.title} actions={actions} />
    </div>
  ))
}

/** A link to the goal's page; its texts here when its plan is unknown. */
function BuiltOnEntry({ line, actions }: { line: BuiltOnLine; actions: OverviewActions }) {
  const { specification, planId } = line
  const entry: RecordEntry = { record: "specification", item: specification }
  return (
    <div className="min-w-0">
      <RecordRow entry={entry} actions={actions}>
        {planId === null
          ? <span className="min-w-0 flex-1 break-words">{specification.title}</span>
          : <ItemLink id={specification.id} title={specification.title ?? ""} actions={actions} />}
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

function planOverviewContents(document: PlanDocument, treeWork: TreeWork, actions: OverviewActions): SectionContents {
  const { card } = document
  const isPlanWaitingOnOwner = card.look.tone === "owner"
  const ownOpenQuestionIds = new Set(card.openQuestions.map((line) => line.question.id))
  return {
    ideas: <DocumentLinks references={card.ideas} treeWork={treeWork} actions={actions} />,
    questions: document.questions.map((line) => (
      <QuestionEntry key={line.question.id} line={line}
        isWaitingOnOwner={isPlanWaitingOnOwner && ownOpenQuestionIds.has(line.question.id)} actions={actions} />
    )),
    decisions: document.decisions.map((decision) => <DecisionEntry key={decision.id} decision={decision} actions={actions} />),
    builtOn: document.builtOn.map((line) => <BuiltOnEntry key={line.specification.id} line={line} actions={actions} />),
    points: card.points.map((point) => <PointNote key={point.id} point={point} />),
    feedback: card.feedback.map((feedback) => <FeedbackNote key={feedback.id} feedback={feedback} />),
  }
}

function ideaContents(document: IdeaDocument, treeWork: TreeWork, actions: OverviewActions): SectionContents {
  const { card } = document
  const isWaitingOnOwner = card.look.tone === "owner"
  return {
    openQuestions: card.openQuestions.map((line) => (
      <OpenQuestion key={line.question.id} line={line} isWaitingOnOwner={isWaitingOnOwner} actions={actions} />
    )),
    answeredQuestions: card.answeredQuestions.map((line) => <AnsweredQuestion key={line.question.id} line={line} actions={actions} />),
    decisions: card.decisions.map((decision) => <DecisionEntry key={decision.id} decision={decision} actions={actions} />),
    plans: <DocumentLinks references={card.plans} treeWork={treeWork} actions={actions} />,
    tasks: card.tasks.map((task) => <TaskLineView key={task.id} task={task} />),
  }
}

function Sections({ headings, contents, idOf }: { headings: readonly DocumentHeading[]; contents: SectionContents; idOf: (key: DocumentSectionKey) => string }) {
  return headings.map(({ key, title }) => (
    <section key={key} aria-labelledby={idOf(key)} className="flex min-w-0 flex-col gap-1">
      <h3 id={idOf(key)} className="text-xs font-medium text-ink">{title}</h3>
      {contents[key]}
    </section>
  ))
}

/** What a goal asks for, its texts edited in place. */
function GoalField({ line, field, title, actions }: { line: SpecificationLine; field: "requirements" | "today" | "constraints"; title: string; actions: OverviewActions }) {
  return (
    <section aria-label={title} className="flex min-w-0 flex-col gap-1">
      <h3 className="text-xs font-medium text-ink">{title}</h3>
      <LinesField entry={{ record: "specification", item: line.specification }} field={field} label={title} actions={actions} />
    </section>
  )
}

const GoalRequirements = (props: { line: SpecificationLine; actions: OverviewActions }) => <GoalField {...props} field="requirements" title="What must hold" />
const GoalBackground = (props: { line: SpecificationLine; actions: OverviewActions }) => <>
  <GoalField {...props} field="today" title="Today" />
  <GoalField {...props} field="constraints" title="Limits" />
</>

/** Text about `about` that can be asked about or commented on where a chat is beside it. One inside another takes its own text. */
function Discussed({ about, discussion, isShown, className, children }: {
  about: ReturnType<typeof pageOf>
  discussion: PlanDiscussion | null
  isShown: boolean
  className?: string
  children: ReactNode
}) {
  const [page, setPage] = useState<HTMLElement | null>(null)
  return (
    <div ref={setPage} data-discussed className={className}>
      {children}
      {page && discussion && (
        <Passages key={about.key} root={page} documentKey={about.key} isShown={isShown} {...discussion} read={(range) => {
          const isOwnText = elementOf(range.commonAncestorContainer)?.closest("[data-discussed]") === page
          const text = isOwnText ? passageText(range, page) : null
          return text === null ? null : { text, document: about }
        }} />
      )}
    </div>
  )
}

/** The goals of a plan to judge: each folds out to all it asks for. */
function DraftGoals({ card, actions, discussion, isShown }: { card: PlanCard; actions: OverviewActions; discussion: PlanDiscussion | null; isShown: boolean }) {
  return (
    <section aria-label="Goals" className="flex min-w-0 flex-col">
      {card.specifications.map((line) => {
        const { id, title } = line.specification
        return (
          <RecordRow key={id} entry={{ record: "specification", item: line.specification }} actions={actions} className="items-start">
            <Disclosure className="min-w-0 flex-1" contentClassName="pb-4 pl-5 pt-1" summaryClassName="h-auto min-h-7 py-1"
              summary={<span className="min-w-0 break-words text-ink">{title}</span>}>
              <Discussed about={pageOf(card, line)} discussion={discussion} isShown={isShown} className="flex min-w-0 flex-col gap-3 text-xs text-ink-muted">
                <GoalRequirements line={line} actions={actions} />
                <GoalBackground line={line} actions={actions} />
              </Discussed>
            </Disclosure>
          </RecordRow>
        )
      })}
    </section>
  )
}

/** The rows hang outside the text column, so their dots line up with the text around them. */
const ROWS_CLASS = "-mx-2 flex min-w-0 flex-col"

function Goals({ goals, treeWork, actions }: { goals: readonly Goal[]; treeWork: TreeWork; actions: OverviewActions }) {
  return (
    <section aria-label="Goals" className={ROWS_CLASS}>
      {goals.map(({ id, title, wave, look }) => (
        <NodeRow key={id} title={title} node={wave} look={look} treeWork={treeWork} onOpen={() => actions.onOpenItem(id, title)} />
      ))}
    </section>
  )
}

const loadChangelog = (repo: string) => callFactory<{ markdown: string }>("repos.changelog", { repo })

/** What a landed plan changed for the user, its goals folded below; the goals alone where the changelog does not know it. */
function WhatChanged({ repo, planName, goals }: { repo: string; planName: string; goals: ReactNode }) {
  const { value: changelog, error, reload } = useLoaded(repo, loadChangelog)
  if (error === null && changelog === undefined) return <p className="text-ink-faint">Loading what changed…</p>
  if (changelog === undefined) return <>
    <LoadFailure message={`What changed could not be read: ${describeError(error)}`} onRetry={reload} />
    {goals}
  </>
  const entries = changelogOfPlan(changelog.markdown, planName)
  if (entries.length === 0) return goals
  return <>
    <section aria-label="What changed" className="flex min-w-0 flex-col gap-3">
      {entries.map(({ title, text }, index) => (
        <div key={index} className="min-w-0">
          <h3 className="text-xs font-medium text-ink">{title}</h3>
          {text !== "" && <LaTeXMarkdown content={text} compact />}
        </div>
      ))}
    </section>
    <Disclosure summary="Goals" contentClassName="pl-5 pt-1">{goals}</Disclosure>
  </>
}

export function More({ isOpenAtFirst = false, children }: { isOpenAtFirst?: boolean; children: ReactNode }) {
  return <Disclosure defaultOpen={isOpenAtFirst} summary="More" contentClassName="flex min-w-0 flex-col gap-4 pl-5 pt-1">{children}</Disclosure>
}

const PAGE_CLASS = "flex min-w-0 flex-col gap-4 px-4 text-xs text-ink-muted"

interface DocumentProps {
  actions: OverviewActions
  treeWork: TreeWork
  /** What the work on it is at now; null for a record without work. */
  state: ReactNode
  /** Figures, links and agents. */
  more: ReactNode
  discussion: PlanDiscussion | null
  /** Whether the panel is in sight: the cards at its passages hide with it. */
  isShown: boolean
}

/** `goals` are those of a plan. */
export function BrainstormDocument({ document, repo, goals, actions, treeWork, state, more, discussion, isShown }: DocumentProps & {
  document: BrainstormDocumentModel
  repo: string
  goals: readonly Goal[]
}) {
  const idPrefix = useId()
  const { card } = document
  const headings = documentHeadings(document)
  const contents = document.kind === "idea" ? ideaContents(document, treeWork, actions) : planOverviewContents(document, treeWork, actions)
  const idOf = (key: DocumentSectionKey) => `${idPrefix}-heading-${key}`
  const isLanded = card.kind === "plan" && card.hasStarted && !card.isBuilding && !card.isCancelled
  const goalRows = <Goals goals={goals} treeWork={treeWork} actions={actions} />
  return (
    <article aria-label={card.title}><Discussed about={pageOf(card, null)} discussion={discussion} isShown={isShown} className={PAGE_CLASS}>
      <header className="flex min-w-0 flex-col gap-2">
        <RecordRow entry={recordOf(card)} plan={card.kind === "plan" ? card : undefined} actions={actions}
          extraButtons={<ParkToggle card={card} actions={actions} />}>
          <h2 className="min-w-0 flex-1 break-words text-sm font-semibold text-ink">{card.title}</h2>
        </RecordRow>
        {state}
        {card.kind === "plan" && !card.hasStarted && card.specifications.length > 0 && (
          actions.brainstorm.isReadOnly ? <p className="text-ink-faint">{READ_ONLY_HINT}</p> : <div className={ROW_CLASS}><ApprovalControls card={card} actions={actions} /></div>
        )}
        {document.kind === "idea" && <RecordTexts entry={{ record: "idea", item: document.card.idea }} actions={actions} />}
      </header>
      {card.kind === "plan" && !card.hasStarted && <DraftGoals card={card} actions={actions} discussion={discussion} isShown={isShown} />}
      {card.kind === "plan" && card.hasStarted && (isLanded ? <WhatChanged repo={repo} planName={card.title} goals={goalRows} /> : goalRows)}
      <Sections headings={headings.main} contents={contents} idOf={idOf} />
      {(more !== null || headings.more.length > 0) && (
        <More>
          {more}
          <Sections headings={headings.more} contents={contents} idOf={idOf} />
        </More>
      )}
    </Discussed></article>
  )
}

/** A goal of the plan `card`: what must hold, then the tasks that build it. `unloadedPart` stands for tasks not loaded yet. */
export function GoalDocument({ card, goal, tasks, unloadedPart, actions, treeWork, state, more, discussion, isShown }: DocumentProps & {
  card: PlanCard
  goal: Goal
  tasks: readonly WorkNode[]
  unloadedPart: ReactNode
}) {
  const { specification } = goal
  const title = <h2 className="min-w-0 flex-1 break-words text-sm font-semibold text-ink">{goal.title}</h2>
  return (
    <article aria-label={goal.title}><Discussed about={pageOf(card, specification)} discussion={discussion} isShown={isShown} className={PAGE_CLASS}>
      <header className="flex min-w-0 flex-col gap-2">
        {specification ? <RecordRow entry={{ record: "specification", item: specification.specification }} actions={actions}>{title}</RecordRow> : title}
        {state}
      </header>
      {specification && <GoalRequirements line={specification} actions={actions} />}
      {unloadedPart}
      {tasks.length > 0 && (
        <section aria-label="Tasks" className="min-w-0">
          <h3 className="text-xs font-medium text-ink">Tasks</h3>
          <div className={ROWS_CLASS}>
            {byLook(tasks, (task) => nodeLook(task, treeWork.factsById)).map((task) => {
              const taskTitle = shortTitle(task)
              return <NodeRow key={task.id} title={taskTitle} node={task} look={nodeLook(task, treeWork.factsById)} treeWork={treeWork} onOpen={() => actions.onOpenItem(task.id, taskTitle)} />
            })}
          </div>
        </section>
      )}
      <More>
        {more}
        {specification && <GoalBackground line={specification} actions={actions} />}
      </More>
    </Discussed></article>
  )
}

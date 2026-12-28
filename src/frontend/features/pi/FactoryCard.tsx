// Draws a factory card (contract `cards`), the collapsible event of the agent factory about a task, wave or plan, as parsed by
// ./factoryCard.
// - A card's `cost` is in cents, a specification's in dollars
// - A merged wave's summary (a text) shows whole whether the card is open or not; a plan's (sections) only in the open card
// - The specification list aligns by CSS subgrid through every wrapper: an element added between list and cells breaks it
"use client"

import type { ReactNode } from "react"
import { Factory } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Disclosure, StaticRow } from "@/components/ui/Disclosure"
import { compactStateLabel, formatCost, formatDuration } from "@/lib/domain/factory"
import { SEVERITIES, cardBody, splitConventionalTitle, cardPoints, type FactoryCard as Card, type FactoryCardPoints, type FactoryCardChange, type FactoryCardFinding, type FactoryCardRow, type FactoryCardSection, type FactoryCardSpecification, type FactoryCardTask, type FindingSeverity } from "./factoryCard"
import { WaveSummary } from "./FactoryNoticeRows"

interface FactoryCardProps {
  card: Card
  /** Opens a finding's file, at its line when it names one. */
  onOpenFile?: (path: string, line?: number) => void
  /** Controls at the title row's right (`Disclosure` actions): the view switch, a decision's link. */
  actions?: ReactNode
  className?: string
}

const countLabel = (severity: FindingSeverity, count: number) => `${count} ${severity === "blocker" && count !== 1 ? "blockers" : severity}`

/** The title row's facts at its right: tag, state, `done/total`, cost, time. */
function meta(card: Card): string {
  return [
    card.tag,
    card.state && (card.kind === "task" ? compactStateLabel(card.state) : card.state),
    card.progress && `${card.progress.done}/${card.progress.total}`,
    card.cost !== undefined && formatCost(card.cost / 100),
    card.time !== undefined && formatDuration(card.time),
  ].filter(Boolean).join(" · ")
}

/** The non-null counts of a card's points, e.g. `2 fixed · 1 left · 3 open · 5 open in the plan`. */
function pointsLine({ fixed, left, open, planOpen }: FactoryCardPoints): string {
  return [
    fixed !== null && `${fixed} fixed`,
    left !== null && `${left} left`,
    `${open} open`,
    planOpen !== null && `${planOpen} open in the plan`,
  ].filter(Boolean).join(" · ")
}

function FindingItem({ finding, onOpenFile }: { finding: FactoryCardFinding; onOpenFile?: FactoryCardProps["onOpenFile"] }) {
  const { file, line } = finding
  const place = file && (line !== undefined ? `${file}:${line}` : file)
  return (
    <li className="flex min-w-0 gap-2">
      {place && (onOpenFile ? (
        <button
          type="button"
          onClick={() => onOpenFile(file, line)}
          className="shrink-0 rounded font-mono text-ink-muted underline-offset-2 hover:text-ink hover:underline"
        >
          {place}
        </button>
      ) : <span className="shrink-0 font-mono text-ink-muted">{place}</span>)}
      <span className="min-w-0 break-words">{finding.text}</span>
    </li>
  )
}

/** The findings of one severity behind a collapsed count. */
function FindingGroup({ severity, findings, onOpenFile }: { severity: FindingSeverity; findings: FactoryCardFinding[]; onOpenFile?: FactoryCardProps["onOpenFile"] }) {
  return (
    <Disclosure summary={<span>{countLabel(severity, findings.length)}</span>} summaryClassName={severity === "blocker" ? "text-warning" : undefined}>
      <ul aria-label={`${severity} findings`} className="flex flex-col gap-0.5 pb-1 pl-5 text-xs text-ink-faint">
        {findings.map((finding, index) => <FindingItem key={index} finding={finding} onOpenFile={onOpenFile} />)}
      </ul>
    </Disclosure>
  )
}

/** The old or new text of a changed part, with its line breaks, scrolling beyond a fixed height. */
function ChangeText({ label, text, ink }: { label: "old" | "new"; text: string; ink: string }) {
  return <pre aria-label={label} className={`max-h-40 overflow-auto whitespace-pre-wrap break-words font-[inherit] ${ink}`}>{text}</pre>
}

function ChangeItem({ change }: { change: FactoryCardChange }) {
  return (
    <li className="flex min-w-0 flex-col gap-0.5">
      <div className="flex min-w-0 gap-2">
        <span className="shrink-0 text-ink-faint">{change.kind}</span>
        <span className="min-w-0 break-words font-mono text-ink-muted">{change.place}</span>
      </div>
      {change.old !== undefined && <ChangeText label="old" text={change.old} ink="text-ink-faint" />}
      {change.new !== undefined && <ChangeText label="new" text={change.new} ink="text-ink-muted" />}
    </li>
  )
}

/** A title's conventional prefix and text as two grid cells; the caller's grid aligns the prefix over its list. */
export function ConventionalTitleCells({ title }: { title: string }) {
  const { prefix, text } = splitConventionalTitle(title)
  return (
    <>
      <span className="whitespace-nowrap text-ink-faint">{prefix ?? ""}</span>
      <span className="min-w-0 break-words">{text}</span>
    </>
  )
}

const COMMIT_LABEL = "commit"

/** A row as drawn, or a run of consecutive `commit` rows (older wave-merge cards) drawn as one commit list. */
type RowGroup = { row: FactoryCardRow } | { commits: string[] }

function groupCommitRows(rows: FactoryCardRow[]): RowGroup[] {
  const groups: RowGroup[] = []
  for (const row of rows) {
    const previous = groups.at(-1)
    if (row.label !== COMMIT_LABEL) groups.push({ row })
    else if (previous && "commits" in previous) previous.commits.push(row.text)
    else groups.push({ commits: [row.text] })
  }
  return groups
}

function RowItem({ group }: { group: RowGroup }) {
  if ("row" in group) {
    return (
      <div className="contents">
        <dt className="text-ink-faint">{group.row.label}</dt>
        <dd className="break-words text-ink-muted">{group.row.text}</dd>
      </div>
    )
  }
  return (
    <div className="contents">
      <dt className="text-ink-faint">commits</dt>
      <dd className="text-ink-muted">
        <ul aria-label="commits" className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-2">
          {group.commits.map((subject, index) => (
            <li key={index} className="contents"><ConventionalTitleCells title={subject} /></li>
          ))}
        </ul>
      </dd>
    </div>
  )
}

const DONE_STATE = "done"

/** A plan card's landing commit: sha, subject, target branch. */
function LandingLine({ landing }: { landing: NonNullable<Card["landing"]> }) {
  return (
    <p aria-label="landing" className="grid grid-cols-[auto_auto_minmax(0,1fr)_auto] gap-x-2 pl-5 text-xs text-ink-muted">
      <span className="font-mono text-ink-faint">{landing.sha}</span>
      <ConventionalTitleCells title={landing.subject} />
      <span className="text-ink-faint">into {landing.target}</span>
    </p>
  )
}

/** Tasks with their commits: key, sha, the commit subject (else the task title), the state unless done. */
function TaskList({ tasks }: { tasks: FactoryCardTask[] }) {
  return (
    <ul aria-label="tasks" className="grid grid-cols-[auto_auto_auto_minmax(0,1fr)_auto] gap-x-2 text-ink-muted">
      {tasks.map((task) => (
        <li key={task.key} className="contents">
          <span className="text-ink-faint">{task.key}</span>
          <span className="font-mono text-ink-faint">{task.commit?.sha ?? ""}</span>
          <ConventionalTitleCells title={task.commit?.subject ?? task.title} />
          <span className="text-ink-faint">{task.state === DONE_STATE ? "" : compactStateLabel(task.state)}</span>
        </li>
      ))}
    </ul>
  )
}

function SpecificationBody({ specification }: { specification: FactoryCardSpecification }) {
  return (
    <div className="flex flex-col gap-0.5 pb-1 pl-5">
      {specification.goal && (
        <Disclosure summary={<span>goal</span>}>
          <div className="pl-5 text-ink-muted"><LaTeXMarkdown content={specification.goal} compact /></div>
        </Disclosure>
      )}
      {specification.tasks && specification.tasks.length > 0 && <TaskList tasks={specification.tasks} />}
    </div>
  )
}

/** Subgrid classes: the row takes the list's columns, so title prefixes align over all specifications. */
const SPECIFICATION_ROW = "col-span-full grid grid-cols-subgrid"

/** A plan's specifications, each closed to its title and cost (dollars); opened, its goal and tasks. */
function SpecificationList({ specifications }: { specifications: FactoryCardSpecification[] }) {
  return (
    <ul aria-label="specifications" className="grid grid-cols-[auto_auto_minmax(0,1fr)_auto] gap-x-2">
      {specifications.map((specification) => {
        const hasBody = Boolean(specification.goal) || (specification.tasks?.length ?? 0) > 0
        const summary = (
          <>
            <ConventionalTitleCells title={specification.title} />
            <span className="tabular-nums text-ink-faint">{specification.cost !== undefined && formatCost(specification.cost)}</span>
          </>
        )
        return (
          <li key={specification.id} className={SPECIFICATION_ROW}>
            {hasBody ? (
              <Disclosure className={SPECIFICATION_ROW} summaryClassName={SPECIFICATION_ROW} contentClassName="col-span-full" summary={summary}>
                <SpecificationBody specification={specification} />
              </Disclosure>
            ) : <StaticRow className={SPECIFICATION_ROW} summaryClassName={SPECIFICATION_ROW} summary={summary} />}
          </li>
        )
      })}
    </ul>
  )
}

function PlanSummarySection({ section }: { section: FactoryCardSection }) {
  return (
    <div>
      <p className="text-ink-faint">{section.title}</p>
      <ul aria-label={section.title} className="flex flex-col pl-3 text-ink-muted">
        {section.items.map((item, index) => <li key={index}><LaTeXMarkdown content={item} compact /></li>)}
      </ul>
    </div>
  )
}

/**
 * A factory card (contract `cards`) drawn as the factory computed it: the factory icon, the title (attention in the
 * warning ink, quiet muted), tag, state, progress, cost and time at the right; opened, its rows, its findings grouped by
 * severity and collapsed to counts, open points as a counts line under the title row, a contract's changes above its rows, its text as markdown. An attention card starts open. Nothing is derived here.
 * - A plan card: its landing commit under the title row; opened, its specifications, minors and summary sections.
 * - A merged wave's card: its summary under the title row, open or closed.
 * - A card with `tasks`: its own tasks with their commits, above the rows.
 */
export function FactoryCard({ card, onOpenFile, actions, className = "my-1" }: FactoryCardProps) {
  const facts = meta(card)
  const groups = SEVERITIES
    .map((severity) => ({ severity, findings: (card.findings ?? []).filter((finding) => finding.severity === severity) }))
    .filter((group) => group.findings.length > 0)
  const { changes, rows } = cardBody(card)
  const text = card.text?.trim()
  const tasks = card.tasks ?? []
  const specifications = card.specifications ?? []
  const waveSummary = typeof card.summary === "string" ? card.summary.trim() : ""
  const summarySections = Array.isArray(card.summary) ? card.summary : []
  const hasPlanBody = tasks.length > 0 || specifications.length > 0 || card.minors !== undefined || summarySections.length > 0
  const hasBody = hasPlanBody || changes.length > 0 || rows.length > 0 || groups.length > 0 || Boolean(text)
  const summary = (
    <>
      <span className="min-w-0 flex-1 truncate">{card.title}</span>
      {facts && <span className="shrink-0 tabular-nums text-ink-faint">{facts}</span>}
    </>
  )
  const points = cardPoints(card)
  const pointsCounts = points && <p aria-label="open points" className="pl-5 text-xs text-ink-faint">{pointsLine(points)}</p>
  const headLines = (card.landing || pointsCounts || waveSummary) && (
    <>
      {card.landing && <LandingLine landing={card.landing} />}
      {pointsCounts}
      {waveSummary && <WaveSummary text={waveSummary} />}
    </>
  )
  const ink = card.tone === "attention" ? "text-warning" : undefined
  if (!hasBody) return <StaticRow className={className} icon={Factory} summary={summary} summaryClassName={ink} actions={actions} between={headLines} />
  return (
    <Disclosure className={className} icon={Factory} summary={summary} summaryClassName={ink} actions={actions} between={headLines} defaultOpen={card.tone === "attention"}>
      <div className="flex flex-col gap-1 pb-1 pl-5 text-xs">
        {tasks.length > 0 && <TaskList tasks={tasks} />}
        {specifications.length > 0 && <SpecificationList specifications={specifications} />}
        {card.minors && <p aria-label="minors" className="text-ink-faint">minors: {card.minors.fixed} fixed · {card.minors.open} open</p>}
        {summarySections.map((section, index) => <PlanSummarySection key={index} section={section} />)}
        {changes.length > 0 && (
          <ul aria-label="changes" className="flex flex-col gap-1">
            {changes.map((change, index) => <ChangeItem key={index} change={change} />)}
          </ul>
        )}
        {rows.length > 0 && (
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-0.5">
            {groupCommitRows(rows).map((group, index) => <RowItem key={index} group={group} />)}
          </dl>
        )}
        {groups.length > 0 && (
          <div>
            {groups.map((group) => <FindingGroup key={group.severity} {...group} onOpenFile={onOpenFile} />)}
          </div>
        )}
        {text && <LaTeXMarkdown content={text} compact />}
      </div>
    </Disclosure>
  )
}

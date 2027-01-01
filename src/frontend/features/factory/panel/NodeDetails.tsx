// What is known of the work on a plan, goal or task, in two parts for its page: where it stands, and the figures, links, agents and
// commits that are seldom needed.
"use client"

import { useState, type ReactElement, type ReactNode } from "react"
import { Check, Circle } from "lucide-react"
import { formatCost, formatDuration } from "@/lib/domain/factory"
import { cn } from "@/lib/utils"
import type { GraphCommit, WorkGraph, WorkNode } from "agent-factory/answers"
import { AgentLine } from "./AgentLine"
import { useAgentWindow } from "./agentWindow"
import {
  blockersOf, capitalized, nodeLook, progressLabel, relationsOf, roleLabels, shortTitle,
  type GraphRelation, type NodeFacts, type NodeIssue, type StateTone, type WorkAgent,
} from "./planGraph/planGraphModel"
import { StateDot } from "./planGraph/StateDot"

const FIRST_ROW_COUNT = 5

const FOCUS_CLASS = "focus-visible:-outline-offset-1"
const READABLE_TEXT_CLASS = "whitespace-pre-wrap break-words"

interface NodeDetailsProps {
  work: WorkGraph
  node: WorkNode
  factsById: ReadonlyMap<string, NodeFacts>
  /** Opens the page of a node. */
  onSelect: (id: string) => void
}

/** The node's state, how far it is, and what holds it up. */
export function NodeState({ work, node, factsById, onSelect }: NodeDetailsProps): ReactElement {
  const facts = factsById.get(node.id)
  const { label, tone } = nodeLook(node, factsById)
  const isUnderWay = node.state === "running" || node.state === "stuck"
  const blockers = blockersOf(work, node, factsById)
  const issuesBelow = (facts?.issues ?? []).filter((issue) => issue.node.id !== node.id)
  return (
    <div className="flex min-w-0 flex-col gap-1 text-xs leading-5 text-ink-muted">
      <p className="flex min-w-0 items-center gap-1.5 text-ink">
        <StateDot tone={tone} />
        <span className="min-w-0 break-words">{label}</span>
        {isUnderWay && facts?.progress && <span className="tabular-nums text-ink-subtle">{progressLabel(facts.progress)}</span>}
      </p>
      {blockers.length > 0 && (
        <ShortList label="Held up by" items={blockers} keyOf={(blocker) => blocker.id}
          renderItem={(blocker) => <IssueLink issue={{ node: blocker, kind: "blocked" }} onSelect={onSelect} />} />
      )}
      {node.why !== null && <p className={READABLE_TEXT_CLASS}>{capitalized(node.why)}</p>}
      {issuesBelow.length > 0 && (
        <ShortList label="Held up inside" items={issuesBelow} keyOf={(issue) => `${issue.kind} ${issue.node.id}`}
          renderItem={(issue) => <IssueLink issue={issue} onSelect={onSelect} />} />
      )}
    </div>
  )
}

/** `unloadedPart` stands for the agents and commits while the node's plan is not loaded. */
export function NodeMore({ work, node, factsById, nowMs, onSelect, unloadedPart }: NodeDetailsProps & { nowMs: number; unloadedPart: ReactNode }): ReactElement {
  const facts = factsById.get(node.id)
  return (
    <div className="flex min-w-0 flex-col gap-4 text-xs leading-5 text-ink-muted">
      {unloadedPart ?? <Agents agents={facts?.agents ?? []} />}
      <Figures node={node} facts={facts} nowMs={nowMs} />
      <Links work={work} node={node} factsById={factsById} onSelect={onSelect} />
      <Commits commits={facts?.commits ?? []} />
    </div>
  )
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="min-w-0">
      <h4 className="text-ink-subtle">{title}</h4>
      {children}
    </section>
  )
}

/** Shows the first rows and the others on demand. */
function ShortList<Item>({ label, items, keyOf, renderItem }: {
  label: string
  items: readonly Item[]
  keyOf: (item: Item) => string
  renderItem: (item: Item) => ReactNode
}) {
  const [isWhole, setIsWhole] = useState(false)
  const restCount = items.length - FIRST_ROW_COUNT
  const shownItems = isWhole ? items : items.slice(0, FIRST_ROW_COUNT)
  return (
    <>
      <ul aria-label={label} className="flex min-w-0 flex-col">
        {shownItems.map((item) => <li key={keyOf(item)} className="min-w-0">{renderItem(item)}</li>)}
      </ul>
      {restCount > 0 && (
        <button type="button" aria-expanded={isWhole} onClick={() => setIsWhole(!isWhole)}
          className={cn("-mx-2 min-h-7 rounded-md px-2 text-ink-subtle transition-colors hover:bg-hover hover:text-ink pointer-coarse:min-h-11", FOCUS_CLASS)}>
          {isWhole ? "Show fewer" : `Show ${restCount} more`}
        </button>
      )}
    </>
  )
}

// The padding hangs outside the text column, so marks line up with the text around them
function NodeLink({ node, mark, note = null, onSelect }: {
  node: WorkNode
  mark: ReactNode
  note?: string | null
  onSelect: (id: string) => void
}) {
  return (
    <button type="button" onClick={() => onSelect(node.id)}
      className={cn("-mx-2 flex min-h-7 w-[calc(100%+1rem)] min-w-0 items-start gap-2 rounded-md px-2 py-1 text-left transition-colors hover:bg-hover pointer-coarse:min-h-11 pointer-coarse:py-3", FOCUS_CLASS)}>
      <span className="flex h-5 w-3 shrink-0 items-center justify-center">{mark}</span>
      <span className="min-w-0 flex-1 break-words text-ink">
        {shortTitle(node)}
        {note !== null && <span className="block text-ink-subtle">{note}</span>}
      </span>
    </button>
  )
}

const joinedNote = (...parts: (string | null)[]): string | null => parts.filter(Boolean).join(" · ") || null

const ISSUE_LOOKS: Record<NodeIssue["kind"], { label: string; tone: StateTone }> = {
  decision: { label: "Needs your decision", tone: "owner" },
  blocked: { label: "Blocked", tone: "blocked" },
}

function IssueLink({ issue: { node, kind }, onSelect }: { issue: NodeIssue; onSelect: (id: string) => void }) {
  const { label, tone } = ISSUE_LOOKS[kind]
  const reason = kind === "blocked" ? node.why : null
  return <NodeLink node={node} mark={<StateDot tone={tone} />} note={joinedNote(label, reason)} onSelect={onSelect} />
}

const UNKNOWN = "unknown"

function Figures({ node, facts, nowMs }: { node: WorkNode; facts: NodeFacts | undefined; nowMs: number }) {
  const cost = facts?.cost ?? null
  const figures = [
    { label: "Agents at work", value: facts ? agentsAtWork(facts) : UNKNOWN },
    { label: "Run time", value: runTime(node, facts, nowMs) },
    { label: "Cost", value: cost === null ? UNKNOWN : formatCost(cost) },
  ]
  return (
    <dl className="grid min-w-0 grid-cols-[auto_minmax(0,1fr)] gap-x-4">
      {figures.map(({ label, value }) => (
        <div key={label} className="contents">
          <dt className="text-ink-subtle">{label}</dt>
          <dd className={cn("break-words tabular-nums", value === UNKNOWN ? "text-ink-subtle" : "text-ink")}>{value}</dd>
        </div>
      ))}
    </dl>
  )
}

/** `2 coders, 1 reviewer`. */
function agentsAtWork({ activeRoles }: NodeFacts): string {
  return roleLabels(activeRoles).join(", ") || "none"
}

function runTime({ state }: WorkNode, facts: NodeFacts | undefined, nowMs: number): string {
  const startedAtMs = facts?.startedAtMs ?? null
  const isEnded = state === "done" || state === "cancelled"
  const endedAtMs = isEnded ? facts?.endedAtMs ?? null : nowMs
  if (startedAtMs !== null && endedAtMs !== null) return formatDuration(endedAtMs - startedAtMs)
  const isBeforeStart = state === "draft" || state === "parked" || state === "waiting" || state === "ready"
  return isBeforeStart ? "not started" : UNKNOWN
}

function Agents({ agents }: { agents: readonly WorkAgent[] }) {
  const openAgentWindow = useAgentWindow()
  if (openAgentWindow === null) return null
  const groups = [
    { title: "Working on it", agents: agents.filter(({ endedAtMs }) => endedAtMs === null) },
    { title: "Worked on it", agents: agents.filter(({ endedAtMs }) => endedAtMs !== null) },
  ]
  return groups.filter((group) => group.agents.length > 0).map((group) => (
    <Section key={group.title} title={group.title}>
      <div className="-mx-1.5">
        <ShortList label={group.title} items={group.agents} keyOf={({ handle }) => handle}
          // Without the tokens, which would leave no room for the name; the agent's page has them
          renderItem={({ handle, role, name, tier, cost }) => (
            <AgentLine size="press" role={role} name={name} tier={tier} tokens={null} cost={cost} onOpen={() => openAgentWindow(handle)} />
          )} />
      </div>
    </Section>
  ))
}

function Links({ work, node, factsById, onSelect }: NodeDetailsProps) {
  const { waitsFor, neededBy } = relationsOf(work, node.id)
  const directions = [{ title: "Waits for", relations: waitsFor }, { title: "Needed by", relations: neededBy }]
  return directions.filter(({ relations }) => relations.length > 0).map(({ title, relations }) => (
    <Section key={title} title={title}>
      <Relations label={title} relations={relations} factsById={factsById} onSelect={onSelect} />
    </Section>
  ))
}

function Commits({ commits }: { commits: readonly GraphCommit[] }) {
  if (commits.length === 0) return null
  return (
    <Section title="Commits">
      <ShortList label="Commits" items={commits} keyOf={({ hash }) => hash} renderItem={({ hash, title }) => (
        <p className="flex min-w-0 items-baseline gap-2"><span className="min-w-0 flex-1 truncate">{title}</span><span className="shrink-0 font-mono text-[10px] text-ink-faint">{hash}</span></p>
      )} />
    </Section>
  )
}

function Relations({ label, relations, factsById, onSelect }: {
  label: string
  relations: GraphRelation[]
  factsById: ReadonlyMap<string, NodeFacts>
  onSelect: (id: string) => void
}) {
  const openFirst = relations.toSorted((a, b) => Number(a.fulfilled) - Number(b.fulfilled))
  return (
    <ShortList label={label} items={openFirst} keyOf={({ node }) => node.id} renderItem={({ node, otherPlan, reason, fulfilled }) => (
      <NodeLink node={node} mark={<FulfilmentMark isFulfilled={fulfilled} />} onSelect={onSelect}
        note={joinedNote(otherPlan && `Plan ${otherPlan.title}`, fulfilled ? null : nodeLook(node, factsById).label, reason)} />
    )} />
  )
}

function FulfilmentMark({ isFulfilled }: { isFulfilled: boolean }) {
  const Icon = isFulfilled ? Check : Circle
  return (
    <span role="img" aria-label={isFulfilled ? "Fulfilled" : "Not fulfilled"}>
      <Icon aria-hidden className={isFulfilled ? "h-3 w-3 text-diff-added" : "h-2 w-2 text-ink-faint"} />
    </span>
  )
}

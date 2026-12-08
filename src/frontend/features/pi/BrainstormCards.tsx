"use client"

// The card of a brainstorm graph node, nested over its children, with the owner's edits of a record node (contract brainstorm-graph).
// A root card shows its place in the pipeline, a node waiting on the owner a needs-you dot, an agent card opens its context.
// Consumes the card tree and EDITABLE_FIELDS of lib/domain/brainstorm.ts, the node views of ./brainstormView and the edits of
// `useBrainstorm`; rows mirror FactoryCard so the tab reads like the factory panel.
import { useState } from "react"
import {
  Archive, ArchiveRestore, BookOpen, Bot, Check, CircleHelp, ClipboardList, Code, Compass, DraftingCompass, ExternalLink, Eye, FileText,
  Gavel, Lightbulb, Network, Pencil, Search, SquareCheck, Trash2, Waves, Zap, type LucideIcon,
} from "lucide-react"
import { Disclosure } from "@/components/ui/Disclosure"
import { CardMeta, Container } from "@/components/ui/ContainerCard"
import { TreeActionButton } from "@/components/ui/file-tree/FileTree"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { InlineText } from "@/components/ui/InlineText"
import { StatusDot } from "@/components/ui/StatusDot"
import {
  EDITABLE_FIELDS, PIPELINE_STATUSES, recordItem,
  type BrainstormFields, type BrainstormIdea, type BrainstormItem, type BrainstormPlan, type BrainstormRecord, type BrainstormRef,
  type EditableText, type Brainstorm, type GraphAgent, type GraphCard, type GraphNode, type GraphNodeKind, type GraphStatus,
} from "@/lib/domain/brainstorm"
import { cn } from "@/lib/utils"
import type { OpenContext } from "./agentContext"
import {
  agentLaunch, answerView, cardFacts, formatCacheShare, formatSpend, isFastLaneTask, isOpenByDefault, nodeAgents, nodeStatus, type CardReference,
} from "./brainstormView"
import type { BrainstormData } from "./useBrainstorm"

const KIND_ICON: Record<GraphNodeKind, LucideIcon> = {
  idea: Lightbulb,
  question: CircleHelp,
  decision: Gavel,
  plan: ClipboardList,
  specification: FileText,
  wave: Waves,
  task: SquareCheck,
  agent: Bot,
}

/** Per agent role; a role missing here shows the agent kind's icon. */
const AGENT_ICON: Partial<Record<string, LucideIcon>> = {
  planner: Compass,
  architect: DraftingCompass,
  orchestrator: Network,
  reviewer: Eye,
  coder: Code,
  documenter: BookOpen,
  scout: Search,
}

const TOGGLE_CLASS = "flex h-5 w-5 items-center justify-center rounded text-ink-faint hover:text-ink aria-pressed:text-ink"

/** What a card reaches: the brainstorm and its edits, `run` (shows a failed edit, answers success), tasks, wave details, contexts. */
export interface GraphCardActions {
  brainstorm: BrainstormData
  brainstormRef: BrainstormRef
  run: (action: () => Promise<unknown>) => Promise<boolean>
  onOpenTask: (repo: string, taskId: string) => void
  onOpenWave: (waveId: string) => void
  onOpenContext: OpenContext
  /** The card a reference led to, highlighted; its ancestors start open. */
  focusedId: string | null
  onFocusCard: (id: string) => void
}

type AnyItem = BrainstormItem<BrainstormRecord>
type AnyChanges = Partial<BrainstormFields[BrainstormRecord]>

/** A record node's item with what its card edits. */
interface EditableRecord { record: BrainstormRecord; item: AnyItem; title: string; texts: EditableText<BrainstormRecord>[] }

function editableRecord(node: GraphNode, actions: GraphCardActions): EditableRecord | null {
  const brainstorm = actions.brainstorm.brainstorm
  const item = brainstorm && recordItem(brainstorm, node)
  if (!item) return null
  const record = node.kind as BrainstormRecord
  const fields = EDITABLE_FIELDS[record] as { title: string; texts: EditableText<BrainstormRecord>[] }
  return { record, item, title: fields.title, texts: fields.texts }
}

// SAFETY: record items are plain JSON objects; callers pass a field name taken from EDITABLE_FIELDS of the item's own record.
const fieldOf = (item: AnyItem, field: PropertyKey) => (item as unknown as Record<PropertyKey, unknown>)[field]

function TextField({ editable, text, actions }: { editable: EditableRecord; text: EditableText<BrainstormRecord>; actions: GraphCardActions }) {
  const label = editable.record === "decision" ? "Decision" : text.label
  const value = fieldOf(editable.item, text.field)
  const shown = text.isLines ? (value as string[]).join("\n") : (value as string)
  const save = (typed: string, reason: string) => {
    const lines = typed.split("\n").map((line) => line.trim()).filter((line) => line !== "")
    const changes = { [text.field]: text.isLines ? lines : typed } as AnyChanges
    return actions.run(() => actions.brainstorm.edit(editable.record, editable.item, changes, reason))
  }
  return (
    <div>
      <p className="text-ink-faint">{label}</p>
      <InlineText multiline withReason label={label} value={shown} onSave={save} />
    </div>
  )
}

/** Renames the item; a plan's specifications belong to it by name and follow its rename. */
function rename(editable: EditableRecord, actions: GraphCardActions, title: string, reason: string): Promise<boolean> {
  const { brainstorm, run } = actions
  return run(async () => {
    await brainstorm.edit(editable.record, editable.item, { [editable.title]: title } as AnyChanges, reason)
    if (editable.record !== "plan") return
    const oldName = (editable.item as BrainstormPlan).plan_name
    const specifications = brainstorm.brainstorm?.logs.specification.items.filter((spec) => spec.plan_name === oldName) ?? []
    for (const specification of specifications) {
      await brainstorm.edit("specification", specification, { plan_name: title }, reason)
    }
  })
}

function ApproveToggle({ plan, actions }: { plan: BrainstormPlan; actions: GraphCardActions }) {
  const isApproved = plan.approved === "yes"
  const toggle = () => actions.run(() => actions.brainstorm.edit("plan", plan, { approved: isApproved ? "no" : "yes" }))
  return (
    <button type="button" aria-pressed={isApproved} aria-label={isApproved ? "Withdraw approval" : "Approve plan"}
      className={TOGGLE_CLASS} onClick={() => void toggle()}>
      <Check aria-hidden className="h-3 w-3" />
    </button>
  )
}

function ParkToggle({ idea, actions }: { idea: BrainstormIdea; actions: GraphCardActions }) {
  const isParked = idea.parked === "yes"
  const toggle = () => actions.run(() => actions.brainstorm.edit("idea", idea, { parked: isParked ? "no" : "yes" }))
  return <TreeActionButton icon={isParked ? ArchiveRestore : Archive} label={isParked ? "Unpark" : "Park"} onClick={() => void toggle()} />
}

function CardActions({ card, editable, actions, onRename, onDelete }: {
  card: GraphCard
  editable: EditableRecord | null
  actions: GraphCardActions
  onRename: () => void
  onDelete: () => void
}) {
  const { node } = card
  const open = node.kind === "wave"
    ? () => actions.onOpenWave(node.id)
    : node.kind === "task" && node.state !== "pending"
      ? () => actions.onOpenTask(actions.brainstormRef.repo, node.id)
      : null
  const agents = actions.brainstorm.brainstorm ? nodeAgents(node, actions.brainstorm.brainstorm.graph, actions.brainstormRef) : []
  return (
    <>
      {editable?.record === "plan" && <ApproveToggle plan={editable.item as BrainstormPlan} actions={actions} />}
      {editable?.record === "idea" && <ParkToggle idea={editable.item as BrainstormIdea} actions={actions} />}
      {editable && <TreeActionButton icon={Pencil} label="Rename" onClick={onRename} />}
      {open && <TreeActionButton icon={ExternalLink} label="Open" onClick={open} />}
      {agents.map((agent) => (
        <TreeActionButton key={agent.handle} icon={Bot} label={`${agent.label} context`}
          onClick={() => actions.onOpenContext({ kind: "agent", handle: agent.handle })} />
      ))}
      {editable && <TreeActionButton icon={Trash2} label="Delete" onClick={onDelete} danger />}
    </>
  )
}

const isOrContains = (card: GraphCard, id: string): boolean => card.node.id === id || card.children.some((child) => isOrContains(child, id))

/** One accent dot on a node waiting on the owner; on a root, with the count of such nodes in its subtree. */
function NeedsOwnerMarker({ node }: { node: GraphNode }) {
  const isRoot = node.from.length === 0
  const count = isRoot ? node.needsOwnerCount ?? 0 : Number(node.needsOwner)
  if (count === 0) return null
  const label = isRoot ? `${count} ${count === 1 ? "needs" : "need"} you` : "needs you"
  return (
    <span role="img" aria-label={label} className="flex items-center gap-0.5 text-ink-muted">
      <span aria-hidden className="h-1.5 w-1.5 rounded-full bg-warning" />
      {isRoot && <span aria-hidden className="tabular-nums">{count}</span>}
    </span>
  )
}

/** The kind indicator at a card's title: a small muted icon and the kind (an agent's role) in faint text, then the needs-you marker. */
function KindIndicator({ node, graph }: { node: GraphNode; graph: Brainstorm["graph"] }) {
  const isFastLane = isFastLaneTask(node, graph)
  const roleIcon = node.agent && AGENT_ICON[node.agent.role]
  const Icon = isFastLane ? Zap : roleIcon ?? KIND_ICON[node.kind]
  const name = isFastLane ? "fast lane" : node.agent?.role ?? node.kind
  return (
    <span className="flex shrink-0 items-center gap-1 self-center text-[11px] font-normal text-ink-faint">
      <Icon aria-hidden className="h-3 w-3 text-ink-muted" />
      <span>{name}</span>
      <NeedsOwnerMarker node={node} />
    </span>
  )
}

/** A root's step in the pipeline open › decided › planned › building › landed, the current one in ink; a parked root shows parked alone. */
function Pipeline({ status }: { status: GraphStatus }) {
  const steps: readonly GraphStatus[] = status === "parked" ? ["parked"] : PIPELINE_STATUSES
  return (
    <ol aria-label="Pipeline" className="flex min-w-0 items-center gap-1 overflow-hidden text-ink-faint">
      {steps.map((step, index) => (
        <li key={step} aria-current={step === status ? "step" : undefined} className="flex shrink-0 items-center gap-1">
          {index > 0 && <span aria-hidden>›</span>}
          <span className={cn(step === status && "text-ink")}>{step}</span>
        </li>
      ))}
    </ol>
  )
}

/** The decisions that answered a question, one `→ title` line each. */
function Answers({ decisions }: { decisions: GraphNode[] }) {
  if (decisions.length === 0) return null
  return (
    <ul className="px-3 pl-[1.625rem] text-[11px] text-ink-muted">
      {decisions.map((decision) => <li key={decision.id} className="truncate" title={decision.title}>→ {decision.title}</li>)}
    </ul>
  )
}

/** One line per reference, each a button that scrolls to and highlights the card it names. */
function References({ references, actions }: { references: CardReference[]; actions: GraphCardActions }) {
  if (references.length === 0) return null
  return (
    <ul className="flex flex-col px-3 pl-[1.625rem] text-[11px] text-ink-faint">
      {references.map((reference) => (
        <li key={`${reference.label}/${reference.id}`} className="flex min-w-0 gap-1">
          <span className="shrink-0">{reference.label}</span>
          <button type="button" title={reference.title} onClick={() => actions.onFocusCard(reference.id)}
            className="min-w-0 truncate rounded text-ink-muted underline-offset-2 hover:text-ink hover:underline">
            {reference.title}
          </button>
        </li>
      ))}
    </ul>
  )
}

const hasText = (editable: EditableRecord): boolean =>
  editable.texts.some((text) => {
    const value = fieldOf(editable.item, text.field)
    return text.isLines ? (value as string[]).length > 0 : (value as string).trim() !== ""
  })

/** The text fields of a node, and of the decisions folded into it, behind a collapsed "Description". */
function Description({ editables, actions }: { editables: EditableRecord[]; actions: GraphCardActions }) {
  return (
    <Disclosure summary="Description" summaryClassName="text-ink-subtle">
      <div className="flex flex-col gap-1 pb-1 pl-1 text-xs text-ink-muted">
        {editables.flatMap((editable) => editable.texts.map((text) => (
          <TextField key={`${editable.item.id}/${String(text.field)}`} editable={editable} text={text} actions={actions} />
        )))}
      </div>
    </Disclosure>
  )
}

/** Child cards; answered questions fold into one expanding line once no question under the card is open. */
function ChildCards({ cards, actions }: { cards: GraphCard[]; actions: GraphCardActions }) {
  const isAnswered = (card: GraphCard) => card.node.kind === "question" && card.node.state === "answered"
  const hasOpenQuestion = cards.some((card) => card.node.kind === "question" && card.node.state === "open")
  const folded = hasOpenQuestion ? [] : cards.filter(isAnswered)
  const hasFocusInside = actions.focusedId !== null && folded.some((card) => isOrContains(card, actions.focusedId as string))
  const render = (card: GraphCard) => <BrainstormCard key={card.key} card={card} actions={actions} />
  return (
    <>
      {folded.length > 0 && (
        <Disclosure key={hasFocusInside ? "open" : "rest"} defaultOpen={hasFocusInside} summaryClassName="px-1 text-ink-faint"
          summary={`${folded.length} ${folded.length === 1 ? "question" : "questions"} answered`}>
          <div className="flex flex-col gap-2 pt-1">{folded.map(render)}</div>
        </Disclosure>
      )}
      {cards.filter((card) => !folded.includes(card)).map(render)}
    </>
  )
}

function StatusLead({ node, nested = [] }: { node: GraphNode; nested?: readonly GraphCard[] }) {
  const status = nodeStatus(node, nested)
  return <span role="img" aria-label={status.label}><StatusDot tone={status.tone} hollow={status.hollow} /></span>
}

/** An agent of the factory chain: role, launch and cache share, state and spend; its title row opens its context. */
function AgentCard({ node, agent, actions }: { node: GraphNode; agent: GraphAgent; actions: GraphCardActions }) {
  const status = nodeStatus(node)
  const launch = agentLaunch(agent)
  const graph = actions.brainstorm.brainstorm?.graph
  return (
    <Container
      nodeId={node.id}
      icon={graph && <KindIndicator node={node} graph={graph} />}
      label={node.title}
      count={formatCacheShare(agent)}
      defaultOpen={false}
      description={launch && <p className="text-[11px] text-ink-faint">{launch}</p>}
      meta={<CardMeta lead={<StatusLead node={node} />} stage={{ label: status.label, failed: status.tone === "error" }}
        trailing={formatSpend(node)} trailingLabel="Tokens and cost" />}
      onSelect={() => actions.onOpenContext({ kind: "agent", handle: agent.handle })}
    />
  )
}

/** One node as a factory container card: title and related counts, description, kind and state, spend; related nodes nested inside. */
export function BrainstormCard({ card, actions }: { card: GraphCard; actions: GraphCardActions }) {
  if (card.node.agent) return <AgentCard node={card.node} agent={card.node.agent} actions={actions} />
  return <RecordOrWorkCard card={card} actions={actions} />
}

/** The card of a brainstorm record, wave or task. */
function RecordOrWorkCard({ card, actions }: { card: GraphCard; actions: GraphCardActions }) {
  const [isRenaming, setIsRenaming] = useState(false)
  const [isConfirmingDelete, setIsConfirmingDelete] = useState(false)
  const { node } = card
  const editable = editableRecord(node, actions)
  if (isRenaming && editable) {
    return (
      <InlineText startEditing withReason label="Rename" value={node.title} className="block"
        onSave={(title, reason) => rename(editable, actions, title, reason)} onDone={() => setIsRenaming(false)} />
    )
  }
  const brainstorm = actions.brainstorm.brainstorm
  const facts = brainstorm ? cardFacts(card, brainstorm) : { counts: "", references: [], summary: "" }
  const { decisions, children } = brainstorm ? answerView(card, brainstorm) : { decisions: [], children: card.children }
  const editables = [editable, ...decisions.map((decision) => editableRecord(decision, actions))].filter((entry) => entry !== null)
  const status = nodeStatus(node, children)
  const isRoot = node.from.length === 0
  const lead = <><StatusLead node={node} nested={children} />{isRoot && <Pipeline status={node.status} />}</>
  const stage = isRoot ? undefined : { label: status.label, failed: status.tone === "error" }
  const deleteConfirm = isConfirmingDelete && editable && (
    <InlineConfirm
      question={`Delete ${node.title}?`}
      onYes={() => { setIsConfirmingDelete(false); void actions.run(() => actions.brainstorm.purge(editable.record, editable.item.id)) }}
      onNo={() => setIsConfirmingDelete(false)}
    />
  )
  const hasChildren = children.length > 0
  const isFocused = actions.focusedId === node.id
  const hasFocusBelow = actions.focusedId !== null && children.some((child) => isOrContains(child, actions.focusedId as string))
  return (
    <Container
      // A card holding the focused one remounts open, since a closed card has not mounted its children.
      key={hasFocusBelow ? "open" : "rest"}
      nodeId={node.id}
      className={isFocused ? "ring-1 ring-ink-muted" : undefined}
      icon={brainstorm && <KindIndicator node={node} graph={brainstorm.graph} />}
      label={node.title}
      count={facts.counts}
      defaultOpen={hasFocusBelow || (hasChildren && isOpenByDefault(node))}
      description={editables.some(hasText) && <Description editables={editables} actions={actions} />}
      meta={<CardMeta lead={lead} stage={stage} trailing={formatSpend(node)} trailingLabel="Tokens and cost" />}
      aside={<>{deleteConfirm}<Answers decisions={decisions} />
        {facts.summary && <p className="truncate px-3 pl-[1.625rem] text-[11px] text-ink-muted" title={facts.summary}>{facts.summary}</p>}
        <References references={facts.references} actions={actions} /></>}
      actions={<CardActions card={card} editable={editable} actions={actions}
        onRename={() => setIsRenaming(true)} onDelete={() => setIsConfirmingDelete(true)} />}
    >
      {hasChildren && <ChildCards cards={children} actions={actions} />}
    </Container>
  )
}

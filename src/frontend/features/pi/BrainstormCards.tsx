"use client"

// The card of a brainstorm graph node, nested over its children, with the owner's edits of a record node (contract brainstorm-graph).
// Consumes the card tree and EDITABLE_FIELDS of lib/domain/brainstorm.ts, the node views of ./brainstormView and the edits of
// `useBrainstorm`; rows mirror FactoryCard so the tab reads like the factory panel.
import { useState } from "react"
import {
  Bot, Check, CircleHelp, ClipboardList, ExternalLink, FileText, Gavel, Lightbulb, Pencil, SquareCheck, Trash2, Waves, Zap,
} from "lucide-react"
import { Disclosure } from "@/components/ui/Disclosure"
import { CardMeta, Container } from "@/components/ui/ContainerCard"
import { TreeActionButton } from "@/components/ui/file-tree/FileTree"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { InlineText } from "@/components/ui/InlineText"
import { StatusDot } from "@/components/ui/StatusDot"
import {
  EDITABLE_FIELDS, isNodeFinished, recordItem,
  type BrainstormFields, type BrainstormItem, type BrainstormPlan, type BrainstormRecord, type BrainstormRef, type EditableText,
  type Brainstorm, type GraphCard,
} from "@/lib/domain/brainstorm"
import type { OpenContext } from "./agentContext"
import { formatCost } from "./subagents"
import { cardFacts, isFastLaneTask, nodeAgents, nodeStatus, type CardReference } from "./brainstormView"
import type { BrainstormData } from "./useBrainstorm"

const KIND_ICON = {
  idea: Lightbulb,
  decision: Gavel,
  plan: ClipboardList,
  specification: FileText,
  wave: Waves,
  task: SquareCheck,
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

function editableRecord(card: GraphCard, actions: GraphCardActions): EditableRecord | null {
  const brainstorm = actions.brainstorm.brainstorm
  const item = brainstorm && recordItem(brainstorm, card.node)
  if (!item) return null
  const record = card.node.kind as BrainstormRecord
  const fields = EDITABLE_FIELDS[record] as { title: string; texts: EditableText<BrainstormRecord>[] }
  return { record, item, title: fields.title, texts: fields.texts }
}

const fieldOf = (item: AnyItem, field: PropertyKey) => (item as unknown as Record<PropertyKey, unknown>)[field]

function TextField({ editable, text, actions }: { editable: EditableRecord; text: EditableText<BrainstormRecord>; actions: GraphCardActions }) {
  const value = fieldOf(editable.item, text.field)
  const shown = text.isLines ? (value as string[]).join("\n") : (value as string)
  const save = (typed: string, reason: string) => {
    const lines = typed.split("\n").map((line) => line.trim()).filter((line) => line !== "")
    const changes = { [text.field]: text.isLines ? lines : typed } as AnyChanges
    return actions.run(() => actions.brainstorm.edit(editable.record, editable.item, changes, reason))
  }
  return (
    <div>
      <p className="text-ink-faint">{text.label}</p>
      <InlineText multiline withReason label={text.label} value={shown} onSave={save} />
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

/** The kind indicator at a card's title: a small muted icon and the kind in faint text; an open question adds one accent dot. */
function KindIndicator({ node, graph }: { node: GraphCard["node"]; graph: Brainstorm["graph"] }) {
  const isFastLane = isFastLaneTask(node, graph)
  const Icon = isFastLane ? Zap : node.kind === "question" ? CircleHelp : KIND_ICON[node.kind]
  const name = isFastLane ? "fast lane" : node.kind
  const isOpenQuestion = node.kind === "question" && node.state === "open"
  const isAnsweredQuestion = node.kind === "question" && !isOpenQuestion
  return (
    <span className="flex shrink-0 items-center gap-1 self-center text-[11px] font-normal text-ink-faint">
      <Icon aria-hidden className="h-3 w-3 text-ink-muted" />
      {isAnsweredQuestion && <Check aria-hidden className="h-3 w-3 text-ink-muted" />}
      <span>{name}</span>
      {isOpenQuestion && <span role="img" aria-label="open" className="h-1.5 w-1.5 rounded-full bg-warning" />}
    </span>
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

/** The node's text fields behind a collapsed "Description". */
function Description({ editable, actions }: { editable: EditableRecord; actions: GraphCardActions }) {
  return (
    <Disclosure summary="Description" summaryClassName="text-ink-subtle">
      <div className="flex flex-col gap-1 pb-1 pl-1 text-xs text-ink-muted">
        {editable.texts.map((text) => <TextField key={String(text.field)} editable={editable} text={text} actions={actions} />)}
      </div>
    </Disclosure>
  )
}

/** One node as a factory container card: title and related counts, description, kind and state, cost; related nodes nested inside. */
export function BrainstormCard({ card, actions }: { card: GraphCard; actions: GraphCardActions }) {
  const [isRenaming, setIsRenaming] = useState(false)
  const [isConfirmingDelete, setIsConfirmingDelete] = useState(false)
  const { node } = card
  const editable = editableRecord(card, actions)
  if (isRenaming && editable) {
    return (
      <InlineText startEditing withReason label="Rename" value={node.title} className="block"
        onSave={(title, reason) => rename(editable, actions, title, reason)} onDone={() => setIsRenaming(false)} />
    )
  }
  const status = nodeStatus(node)
  const brainstorm = actions.brainstorm.brainstorm
  const facts = brainstorm ? cardFacts(card, brainstorm) : { counts: "", references: [] }
  const lead = <span role="img" aria-label={status.label}><StatusDot tone={status.tone} hollow={status.hollow} /></span>
  const stage = { label: status.label, failed: status.tone === "error" }
  const deleteConfirm = isConfirmingDelete && editable && (
    <InlineConfirm
      question={`Delete ${node.title}?`}
      onYes={() => { setIsConfirmingDelete(false); void actions.run(() => actions.brainstorm.purge(editable.record, editable.item.id)) }}
      onNo={() => setIsConfirmingDelete(false)}
    />
  )
  const hasChildren = card.children.length > 0
  const isFocused = actions.focusedId === node.id
  const hasFocusBelow = actions.focusedId !== null && card.children.some((child) => isOrContains(child, actions.focusedId as string))
  return (
    <Container
      // A card holding the focused one remounts open, since a closed card has not mounted its children.
      key={hasFocusBelow ? "open" : "rest"}
      nodeId={node.id}
      className={isFocused ? "ring-1 ring-ink-muted" : undefined}
      icon={brainstorm && <KindIndicator node={node} graph={brainstorm.graph} />}
      label={node.title}
      count={facts.counts}
      defaultOpen={hasFocusBelow || (hasChildren && !isNodeFinished(node))}
      description={editable && editable.texts.length > 0 && <Description editable={editable} actions={actions} />}
      meta={<CardMeta lead={lead} stage={stage} trailing={node.cost > 0 ? formatCost(node.cost) : null} trailingLabel="Cost" />}
      aside={<>{deleteConfirm}<References references={facts.references} actions={actions} /></>}
      actions={<CardActions card={card} editable={editable} actions={actions}
        onRename={() => setIsRenaming(true)} onDelete={() => setIsConfirmingDelete(true)} />}
    >
      {hasChildren && card.children.map((child) => <BrainstormCard key={child.key} card={child} actions={actions} />)}
    </Container>
  )
}

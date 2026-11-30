"use client"

// The item cards of the factory sidebar, one per chain record (contract wave-m1-sidebar-ui). Consumes the groups of
// lib/domain/chain.ts and the actions of `useChain` through `ChainActionsContext`; rows and bodies mirror FactoryCard
// so the sidebar reads like the factory panel.
import { createContext, useContext, useState, type ReactNode } from "react"
import { CircleDot, ClipboardList, FileText, Gavel, Lightbulb, Pencil, Plus, Send, Trash2, type LucideIcon } from "lucide-react"
import { Disclosure } from "@/components/ui/Disclosure"
import { IconButton } from "@/components/ui/IconButton"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { InlineText } from "@/components/ui/InlineText"
import { StatusDot } from "@/components/ui/StatusDot"
import type {
  ChainDecision, ChainFields, ChainIdea, ChainItem, ChainPlan, ChainPoint, ChainRecord, ChainSpecification, InFactoryPlan,
  PrioritizedRecord,
} from "@/lib/domain/chain"
import { cn } from "@/lib/utils"
import { FactoryCard } from "./FactoryCard"
import { inFactoryCard, splitLines, topPriority } from "./chainView"
import type { ChainData } from "./useChain"

const CARD_CLASS = "my-1"
const BODY_CLASS = "flex flex-col gap-1 pb-1 pl-5 text-xs text-ink-muted"
const LIST_CLASS = "flex list-disc flex-col gap-0.5 pl-4"

/** The chain's actions and `run`: runs one, shows its failure at sidebar level, answers whether it succeeded. */
export interface ChainActions {
  chain: ChainData
  run: (action: () => Promise<unknown>) => Promise<boolean>
}

export const ChainActionsContext = createContext<ChainActions | null>(null)

function useChainActions(): ChainActions {
  const actions = useContext(ChainActionsContext)
  if (actions === null) throw new Error("Chain cards need a ChainActionsContext provider")
  return actions
}

const Title = ({ text }: { text: string }) => <span className="min-w-0 flex-1 truncate">{text}</span>

function TitledList({ label, items }: { label: string; items: readonly string[] }) {
  if (items.length === 0) return null
  return (
    <div>
      <p className="text-ink-faint">{label}</p>
      <ul aria-label={label} className={LIST_CLASS}>
        {items.map((item, index) => <li key={index} className="break-words">{item}</li>)}
      </ul>
    </div>
  )
}

function Body({ children }: { children: ReactNode }) {
  return <div className={BODY_CLASS}>{children}</div>
}

/** A multiline text field of `item`, saved through `<record>_edit`. */
function TextField<R extends ChainRecord>({ record, item, field, label }: {
  record: R
  item: ChainItem<R>
  field: keyof ChainFields[R]
  label: string
}) {
  const { chain, run } = useChainActions()
  const value = item[field] as string
  const save = (text: string) => run(() => chain.edit(record, item, { [field]: text } as Partial<ChainFields[R]>))
  return <InlineText multiline label={label} value={value} onSave={save} />
}

/** A list field of a specification, edited as one entry per line. */
function LinesField({ specification, field, label }: {
  specification: ChainSpecification
  field: "today" | "requirements" | "constraints"
  label: string
}) {
  const { chain, run } = useChainActions()
  const save = (text: string) => run(() => chain.edit("specification", specification, { [field]: splitLines(text) }))
  return (
    <div>
      <p className="text-ink-faint">{label}</p>
      <InlineText multiline label={label} value={specification[field].join("\n")} onSave={save} />
    </div>
  )
}

/** A row that adds an item from one typed line; an empty line adds nothing. */
export function AddRow({ label, onAdd, onDone }: { label: string; onAdd: (line: string) => Promise<boolean>; onDone: () => void }) {
  const save = async (text: string) => text.trim() === "" || onAdd(text.trim())
  return <InlineText startEditing label={label} value="" onSave={save} onDone={onDone} className="ml-5 block" />
}

/** An editable card: a Rename action swapping the row for an editor, a Delete action asking first. */
function EditableCard({ icon, name, onRename, onPurge, actions, between, children }: {
  icon: LucideIcon
  name: string
  onRename: (name: string) => Promise<boolean>
  onPurge: () => Promise<unknown>
  actions?: ReactNode
  between?: ReactNode
  children: ReactNode
}) {
  const [isRenaming, setIsRenaming] = useState(false)
  const [isConfirmingDelete, setIsConfirmingDelete] = useState(false)
  if (isRenaming) {
    return <InlineText startEditing label="Rename" value={name} onSave={onRename} onDone={() => setIsRenaming(false)} className="my-1 block" />
  }
  const cardActions = (
    <>
      <IconButton icon={Pencil} label="Rename" onClick={() => setIsRenaming(true)} />
      {actions}
      <IconButton icon={Trash2} label="Delete" onClick={() => setIsConfirmingDelete(true)} />
    </>
  )
  const deleteConfirm = isConfirmingDelete && (
    <InlineConfirm
      question={`Delete ${name}?`}
      onYes={() => { setIsConfirmingDelete(false); void onPurge() }}
      onNo={() => setIsConfirmingDelete(false)}
    />
  )
  return (
    <Disclosure className={CARD_CLASS} icon={icon} summary={<Title text={name} />} actions={cardActions} between={<>{deleteConfirm}{between}</>}>
      {children}
    </Disclosure>
  )
}

/** Cards reorderable by native drag: dropping one on another moves it to that place. */
export function ReorderList<R extends PrioritizedRecord, T extends ChainItem<R>>({ record, items, children }: {
  record: R
  items: readonly T[]
  children: (item: T) => ReactNode
}) {
  const { chain, run } = useChainActions()
  const [dragIndex, setDragIndex] = useState<number | null>(null)
  const [overIndex, setOverIndex] = useState<number | null>(null)
  const endDrag = () => { setDragIndex(null); setOverIndex(null) }
  const drop = (toIndex: number) => {
    const fromIndex = dragIndex
    endDrag()
    if (fromIndex === null || fromIndex === toIndex) return
    void run(() => chain.move(record, items, fromIndex, toIndex))
  }
  return items.map((item, index) => (
    <div
      key={item.id}
      draggable
      onDragStart={(event) => { event.dataTransfer?.setData("text/plain", item.id); setDragIndex(index) }}
      onDragOver={(event) => { event.preventDefault(); setOverIndex(index) }}
      onDragLeave={() => setOverIndex(null)}
      onDrop={(event) => { event.preventDefault(); drop(index) }}
      onDragEnd={endDrag}
      className={cn("rounded", overIndex === index && dragIndex !== index && "bg-hover")}
    >
      {children(item)}
    </div>
  ))
}

export function IdeaCard({ idea }: { idea: ChainIdea }) {
  const { chain, run } = useChainActions()
  return (
    <EditableCard icon={Lightbulb} name={idea.title}
      onRename={(title) => run(() => chain.edit("idea", idea, { title }))}
      onPurge={() => run(() => chain.purge("idea", idea.id))}>
      <Body><TextField record="idea" item={idea} field="text" label="Text" /></Body>
    </EditableCard>
  )
}

export function PointCard({ point }: { point: ChainPoint & { ideas: ChainIdea[] } }) {
  const { chain, run } = useChainActions()
  return (
    <EditableCard icon={CircleDot} name={point.title}
      onRename={(title) => run(() => chain.edit("point", point, { title }))}
      onPurge={() => run(() => chain.purge("point", point.id))}>
      <Body>
        <TextField record="point" item={point} field="text" label="Text" />
        <TitledList label="Ideas" items={point.ideas.map((idea) => idea.title)} />
      </Body>
    </EditableCard>
  )
}

export function DecisionCard({ decision }: { decision: ChainDecision & { closedPoints: ChainPoint[] } }) {
  const { chain, run } = useChainActions()
  return (
    <EditableCard icon={Gavel} name={decision.title}
      onRename={(title) => run(() => chain.edit("decision", decision, { title }))}
      onPurge={() => run(() => chain.purge("decision", decision.id))}>
      <Body>
        <TextField record="decision" item={decision} field="text" label="Text" />
        <TitledList label="Closes" items={decision.closedPoints.map((point) => point.title)} />
      </Body>
    </EditableCard>
  )
}

export function SpecificationCard({ specification }: { specification: ChainSpecification }) {
  const { chain, run } = useChainActions()
  return (
    <EditableCard icon={FileText} name={specification.title}
      onRename={(title) => run(() => chain.edit("specification", specification, { title }))}
      onPurge={() => run(() => chain.purge("specification", specification.id))}>
      <Body>
        <LinesField specification={specification} field="today" label="Today" />
        <LinesField specification={specification} field="requirements" label="Requirements" />
        <LinesField specification={specification} field="constraints" label="Constraints" />
      </Body>
    </EditableCard>
  )
}

export function PlanCard({ plan }: { plan: ChainPlan & { specifications: ChainSpecification[] } }) {
  const { chain, run } = useChainActions()
  const [isAddingSpecification, setIsAddingSpecification] = useState(false)
  const isApproved = plan.approved === "yes"

  // Specifications belong to a plan only by name: they follow its rename
  const rename = (planName: string) => run(async () => {
    await chain.edit("plan", plan, { plan_name: planName })
    for (const specification of plan.specifications) {
      await chain.edit("specification", specification, { plan_name: planName })
    }
  })
  const addSpecification = (title: string) => run(() => chain.add("specification", {
    plan_name: plan.plan_name, title, today: [], requirements: [], constraints: [], priority: topPriority(plan.specifications),
  }))
  const actions = (
    <>
      <IconButton icon={Plus} label="Add specification" onClick={() => setIsAddingSpecification(true)} />
      <IconButton icon={Send} label="Flush plan" disabled={!isApproved} onClick={() => void run(() => chain.flush(plan))} />
    </>
  )
  const addRow = isAddingSpecification && (
    <AddRow label="Specification title" onAdd={addSpecification} onDone={() => setIsAddingSpecification(false)} />
  )
  return (
    <div className="flex min-w-0 items-start gap-1">
      <button
        type="button"
        aria-label={isApproved ? "Withdraw approval" : "Approve plan"}
        aria-pressed={isApproved}
        onClick={() => void run(() => chain.edit("plan", plan, { approved: isApproved ? "no" : "yes" }))}
        className="my-1 flex h-7 w-3 shrink-0 items-center justify-center rounded focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
      >
        {isApproved ? <StatusDot tone="done" /> : <StatusDot tone="idle" hollow />}
      </button>
      <div className="min-w-0 flex-1">
        <EditableCard icon={ClipboardList} name={plan.plan_name} onRename={rename}
          onPurge={() => run(() => chain.purge("plan", plan.id))} actions={actions} between={addRow}>
          <div className="pl-5">
            <ReorderList record="specification" items={plan.specifications}>
              {(specification) => <SpecificationCard specification={specification} />}
            </ReorderList>
          </div>
        </EditableCard>
      </div>
    </div>
  )
}

export function InFactoryCard({ entry }: { entry: InFactoryPlan }) {
  return <FactoryCard card={inFactoryCard(entry)} />
}

"use client"

// The item cards of the factory sidebar, one per brainstorm record (contract wave-m1-sidebar-ui). Consumes the groups of
// lib/domain/brainstorm.ts and the actions of `useBrainstorm` through `BrainstormActionsContext`; rows and bodies mirror FactoryCard
// so the sidebar reads like the factory panel.
import { createContext, useContext, useState, type ReactNode } from "react"
import { CircleDot, ClipboardList, FileText, Gavel, Lightbulb, Pencil, Plus, Send, Trash2, X, type LucideIcon } from "lucide-react"
import { Disclosure } from "@/components/ui/Disclosure"
import { ErrorText } from "@/components/ui/ErrorText"
import { TreeActionButton } from "@/components/ui/file-tree/FileTree"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { InlineText } from "@/components/ui/InlineText"
import { StatusDot } from "@/components/ui/StatusDot"
import type {
  BrainstormFields, BrainstormIdea, BrainstormItem, BrainstormRecord, BrainstormSpecification, InFactoryPlan, ListedDecision,
  ListedPlan, ListedQuestion, ListedSpecification, PrioritizedRecord,
} from "@/lib/domain/brainstorm"
import { cn } from "@/lib/utils"
import { FactoryCard } from "./FactoryCard"
import { inFactoryCard, splitLines, topPriority } from "./brainstormView"
import type { BrainstormData } from "./useBrainstorm"

const BODY_CLASS = "flex flex-col gap-1 pb-1 pl-5 text-xs text-ink-muted"
const LIST_CLASS = "flex list-disc flex-col gap-0.5 pl-4"

/** The brainstorm's actions and `run`: runs one, shows its failure at sidebar level, answers whether it succeeded. */
export interface BrainstormActions {
  brainstorm: BrainstormData
  run: (action: () => Promise<unknown>) => Promise<boolean>
}

export const BrainstormActionsContext = createContext<BrainstormActions | null>(null)

function useBrainstormActions(): BrainstormActions {
  const actions = useContext(BrainstormActionsContext)
  if (actions === null) throw new Error("Brainstorm cards need a BrainstormActionsContext provider")
  return actions
}

function Title({ text, suffix }: { text: string; suffix?: ReactNode }) {
  return (
    <span className="flex min-w-0 flex-1 items-center gap-1.5">
      <span className="min-w-0 truncate">{text}</span>
      {suffix}
    </span>
  )
}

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
function TextField<R extends BrainstormRecord>({ record, item, field, label }: {
  record: R
  item: BrainstormItem<R>
  field: keyof BrainstormFields[R]
  label: string
}) {
  const { brainstorm, run } = useBrainstormActions()
  const value = item[field] as string
  const save = (text: string, reason: string) =>
    run(() => brainstorm.edit(record, item, { [field]: text } as Partial<BrainstormFields[R]>, reason))
  return <InlineText multiline withReason label={label} value={value} onSave={save} />
}

/** A list field of a specification, edited as one entry per line. */
function LinesField({ specification, field, label }: {
  specification: BrainstormSpecification
  field: "today" | "requirements" | "constraints"
  label: string
}) {
  const { brainstorm, run } = useBrainstormActions()
  const save = (text: string, reason: string) =>
    run(() => brainstorm.edit("specification", specification, { [field]: splitLines(text) }, reason))
  return (
    <div>
      <p className="text-ink-faint">{label}</p>
      <InlineText multiline withReason label={label} value={specification[field].join("\n")} onSave={save} />
    </div>
  )
}

/** A row that adds an item from one typed line; an empty line adds nothing. */
export function AddRow({ label, onAdd, onDone }: { label: string; onAdd: (line: string) => Promise<boolean>; onDone: () => void }) {
  const save = async (text: string) => text.trim() === "" || onAdd(text.trim())
  return <InlineText startEditing label={label} value="" onSave={save} onDone={onDone} className="ml-5 block" />
}

/** An editable card: a Rename action swapping the row for an editor, a Delete action asking first. */
function EditableCard({ icon, name, nameSuffix, onRename, onPurge, actions, between, children }: {
  icon: LucideIcon
  name: string
  /** Shown right after the name in the row. */
  nameSuffix?: ReactNode
  onRename: (name: string, reason: string) => Promise<boolean>
  onPurge: () => Promise<unknown>
  actions?: ReactNode
  between?: ReactNode
  children: ReactNode
}) {
  const [isRenaming, setIsRenaming] = useState(false)
  const [isConfirmingDelete, setIsConfirmingDelete] = useState(false)
  if (isRenaming) {
    return <InlineText startEditing withReason label="Rename" value={name} onSave={onRename} onDone={() => setIsRenaming(false)} className="block" />
  }
  const cardActions = (
    <>
      <TreeActionButton icon={Pencil} label="Rename" onClick={() => setIsRenaming(true)} />
      {actions}
      <TreeActionButton icon={Trash2} label="Delete" onClick={() => setIsConfirmingDelete(true)} danger />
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
    <Disclosure icon={icon} summary={<Title text={name} suffix={nameSuffix} />} actions={cardActions} between={<>{deleteConfirm}{between}</>}>
      {children}
    </Disclosure>
  )
}

/** Cards reorderable by native drag: dropping one on another moves it to that place. */
export function ReorderList<R extends PrioritizedRecord, T extends BrainstormItem<R>>({ record, items, children }: {
  record: R
  items: readonly T[]
  children: (item: T) => ReactNode
}) {
  const { brainstorm, run } = useBrainstormActions()
  const [dragIndex, setDragIndex] = useState<number | null>(null)
  const [overIndex, setOverIndex] = useState<number | null>(null)
  const endDrag = () => { setDragIndex(null); setOverIndex(null) }
  const drop = (toIndex: number) => {
    const fromIndex = dragIndex
    endDrag()
    if (fromIndex === null || fromIndex === toIndex) return
    void run(() => brainstorm.move(record, items, fromIndex, toIndex))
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
      className={cn("rounded-md", overIndex === index && dragIndex !== index && "bg-surface-elevated ring-1 ring-ink-muted")}
    >
      {children(item)}
    </div>
  ))
}

export function IdeaCard({ idea }: { idea: BrainstormIdea }) {
  const { brainstorm, run } = useBrainstormActions()
  return (
    <EditableCard icon={Lightbulb} name={idea.title}
      onRename={(title, reason) => run(() => brainstorm.edit("idea", idea, { title }, reason))}
      onPurge={() => run(() => brainstorm.purge("idea", idea.id))}>
      <Body><TextField record="idea" item={idea} field="text" label="Text" /></Body>
    </EditableCard>
  )
}

const titlesOf = (items: readonly { title: string }[]) => items.map((item) => item.title)

/** The state of a question, shown as a dot: attention while open, done once answered. */
function QuestionState({ state }: { state: ListedQuestion["state"] }) {
  return <span role="img" aria-label={state}><StatusDot tone={state === "open" ? "attention" : "done"} /></span>
}

export function QuestionCard({ question }: { question: ListedQuestion }) {
  const { brainstorm, run } = useBrainstormActions()
  return (
    <EditableCard icon={CircleDot} name={question.title} nameSuffix={<QuestionState state={question.state} />}
      onRename={(title, reason) => run(() => brainstorm.edit("question", question, { title }, reason))}
      onPurge={() => run(() => brainstorm.purge("question", question.id))}>
      <Body>
        <TextField record="question" item={question} field="text" label="Text" />
        <TitledList label="Ideas" items={titlesOf(question.ideaItems)} />
      </Body>
    </EditableCard>
  )
}

export function DecisionCard({ decision }: { decision: ListedDecision }) {
  const { brainstorm, run } = useBrainstormActions()
  return (
    <EditableCard icon={Gavel} name={decision.title}
      onRename={(title, reason) => run(() => brainstorm.edit("decision", decision, { title }, reason))}
      onPurge={() => run(() => brainstorm.purge("decision", decision.id))}>
      <Body>
        <TextField record="decision" item={decision} field="text" label="Text" />
        <TitledList label="Answers" items={titlesOf(decision.questionItems)} />
        <TitledList label="Ideas" items={titlesOf(decision.ideaItems)} />
      </Body>
    </EditableCard>
  )
}

export function SpecificationCard({ specification }: { specification: ListedSpecification }) {
  const { brainstorm, run } = useBrainstormActions()
  return (
    <EditableCard icon={FileText} name={specification.title}
      onRename={(title, reason) => run(() => brainstorm.edit("specification", specification, { title }, reason))}
      onPurge={() => run(() => brainstorm.purge("specification", specification.id))}>
      <Body>
        <TitledList label="Ideas" items={titlesOf(specification.ideaItems)} />
        <LinesField specification={specification} field="today" label="Today" />
        <LinesField specification={specification} field="requirements" label="Requirements" />
        <LinesField specification={specification} field="constraints" label="Constraints" />
      </Body>
    </EditableCard>
  )
}

export function PlanCard({ plan }: { plan: ListedPlan }) {
  const { brainstorm, run } = useBrainstormActions()
  const [isAddingSpecification, setIsAddingSpecification] = useState(false)
  const [flushError, setFlushError] = useState<string | null>(null)
  const isApproved = plan.approved === "yes"

  // Specifications belong to a plan only by name: they follow its rename
  const rename = (planName: string, reason: string) => run(async () => {
    await brainstorm.edit("plan", plan, { plan_name: planName }, reason)
    for (const specification of plan.specifications) {
      await brainstorm.edit("specification", specification, { plan_name: planName }, reason)
    }
  })
  // A failed flush shows in this card, near the plan flushed, not in the sidebar-level error
  const flush = async () => {
    try {
      await brainstorm.flush(plan)
      setFlushError(null)
    } catch (error) {
      setFlushError(error instanceof Error ? error.message : String(error))
    }
  }
  const addSpecification = (title: string) => run(() => brainstorm.add("specification", {
    plan_name: plan.plan_name, title, ideas: [], today: [], requirements: [], constraints: [], priority: topPriority(plan.specifications),
  }))
  const actions = (
    <>
      <TreeActionButton icon={Plus} label="Add specification" onClick={() => setIsAddingSpecification(true)} />
      <TreeActionButton icon={Send} label="Flush plan" disabled={!isApproved} onClick={() => void flush()} />
    </>
  )
  const addRow = isAddingSpecification && (
    <AddRow label="Specification title" onAdd={addSpecification} onDone={() => setIsAddingSpecification(false)} />
  )
  const flushErrorRow = flushError !== null && (
    <div className="flex items-start gap-1 pl-5">
      <ErrorText className="min-w-0 flex-1 whitespace-pre-wrap break-words">{flushError}</ErrorText>
      <TreeActionButton icon={X} label="Dismiss" onClick={() => setFlushError(null)} />
    </div>
  )
  return (
    <div className="flex min-w-0 items-start gap-1">
      <button
        type="button"
        aria-label={isApproved ? "Withdraw approval" : "Approve plan"}
        aria-pressed={isApproved}
        onClick={() => void run(() => brainstorm.edit("plan", plan, { approved: isApproved ? "no" : "yes" }))}
        className="flex h-7 w-3 shrink-0 items-center justify-center rounded focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
      >
        {isApproved ? <StatusDot tone="done" /> : <StatusDot tone="idle" hollow />}
      </button>
      <div className="min-w-0 flex-1">
        <EditableCard icon={ClipboardList} name={plan.plan_name} onRename={rename}
          onPurge={() => run(() => brainstorm.purge("plan", plan.id))} actions={actions} between={<>{addRow}{flushErrorRow}</>}>
          <div className="pl-4">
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

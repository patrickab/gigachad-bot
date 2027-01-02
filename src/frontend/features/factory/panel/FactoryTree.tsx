// The rows of the factory's tree: a plan with the tree of its work below it, an idea and a fast-lane task.
// Each says its state by one dot, its title, how far it is and, while it is on its way, what runs or why it does not.
"use client"

import { useState, type ReactNode } from "react"
import { ChevronRight } from "lucide-react"
import { ListRow, type ListRowProps } from "@/components/ui/ListRow"
import { formatAge } from "@/lib/domain/factory"
import { cn } from "@/lib/utils"
import type { WorkNode } from "agent-factory/answers"
import { useAgentWindow } from "./agentWindow"
import { recordOf, RefusalNotice, parkActionOf, useRecordEditing, type OverviewActions } from "./BrainstormRecords"
import type { IdeaCard, PlanCard } from "./brainstormOverview"
import type { FastLaneCard } from "./fastLaneCards"
import { isPartOfGoal, planGoals, workLook, type Goal } from "./planGoals"
import { cardSummary, progressLabel, shortTitle, type StateLook } from "./planGraph/planGraphModel"
import { StateDot } from "./planGraph/StateDot"
import { PlanTree, type TreeWork } from "./PlanTree"
import { UnloadedPlan } from "./UnloadedPlan"

interface CardRowProps {
  /** The entry whose page is open. */
  selectedId: string | null
  /** The factory's message for the card's last failed change; null when none or dismissed. */
  refusal: string | null
  onDismissRefusal: () => void
  actions: OverviewActions
}

/** The chevron's column, which keeps every title on one line of sight. */
const INDENT_CLASS = "w-4 shrink-0"

/** One line of the tree: a long title gets a second line, and the entry whose page is open stands out. */
const TreeLine = ({ title, look: { tone, label }, ...row }: { title: string; look: StateLook } & Omit<ListRowProps, "title" | "mark" | "label" | "wraps">) =>
  <ListRow wraps title={title} label={title} mark={<StateDot tone={tone} label={label} />} className={cn(row.isShown && "bg-surface-elevated")} {...row} />

function summaryOf(node: WorkNode | null, { factsById, nodeById }: TreeWork) {
  if (node === null) return { progress: null, note: null }
  const { progress, detail } = cardSummary(node, factsById, nodeById)
  return { progress, note: detail }
}

function TreeRow({ label, toggle, children }: { label: string; toggle?: ReactNode; children: ReactNode }) {
  return (
    <div role="group" aria-label={label} className="flex min-w-0 items-start">
      {toggle || <span aria-hidden className={INDENT_CLASS} />}
      <div className="min-w-0 flex-1">{children}</div>
    </div>
  )
}

/** A goal, by its wave, or a task. `node` is null while nothing works on it. */
export function NodeRow({ title, node, look, isShown = false, treeWork, onOpen }: {
  title: string; node: WorkNode | null; look: StateLook; isShown?: boolean; treeWork: TreeWork; onOpen: () => void
}) {
  const { progress, note } = summaryOf(node, treeWork)
  return (
    <TreeLine title={title} look={look} isShown={isShown} isMuted={look.tone === "done"}
      end={progress && progressLabel(progress)} note={note} onOpen={onOpen} />
  )
}

/** How many goals of the plan landed and how many points are open. */
function landedLabel({ specifications, openPointCount }: PlanCard, goals: readonly Goal[]): string {
  const landedCount = goals.filter(({ specification, look }) => specification !== null && look.tone === "done").length
  return [`${landedCount}/${specifications.length} landed`, openPointCount > 0 && `${openPointCount} open ${openPointCount === 1 ? "point" : "points"}`].filter(Boolean).join(" · ")
}

/** `isOpenAtFirst`: its work shows without a press. `landedMs`: when it landed, null while it did not or that is unknown. */
export function PlanRow({ card, treeWork, isOpenAtFirst, landedMs, nowMs, selectedId, refusal, onDismissRefusal, actions }: CardRowProps & {
  card: PlanCard; treeWork: TreeWork; isOpenAtFirst: boolean; landedMs: number | null; nowMs: number
}) {
  const [isOpen, setIsOpen] = useState(isOpenAtFirst)
  const { editor, dialog, rowActions } = useRecordEditing(recordOf(card), actions, card)
  const { work, nodeById, factsById } = treeWork
  const node = nodeById.get(card.id) ?? null
  const look = workLook(card, nodeById, factsById)
  const { progress, note } = summaryOf(node, treeWork)
  const goals = planGoals(card, work, factsById)
  const selectedGoal = goals.find((goal) => selectedId !== null && isPartOfGoal(goal, selectedId, nodeById))
  const isTaskSelected = selectedId !== null && nodeById.get(selectedId)?.kind === "task"
  const hasGoals = card.specifications.length > 0 || work.nodes.some(({ parent }) => parent === card.id)
  // The tree below tells how far it is, and the goal that runs or is stuck says so itself
  const isToldByTree = isOpen && hasGoals
  const isToldByGoals = isToldByTree && look.tone !== "waiting" && look.tone !== "owner"
  const shownNote = isToldByGoals ? landedLabel(card, goals) : note
  const parkAction = parkActionOf(card, actions)
  const toggle = hasGoals && (
    <button type="button" aria-expanded={isOpen} aria-label={`Goals of ${card.title}`} onClick={() => setIsOpen(!isOpen)}
      className={cn(INDENT_CLASS, "flex h-7 items-center justify-center rounded text-ink-faint hover:text-ink")}>
      <ChevronRight aria-hidden className={cn("h-3 w-3 transition-transform", isOpen && "rotate-90")} />
    </button>
  )
  return (
    <TreeRow label={card.title} toggle={!isToldByTree && toggle}>
      {editor || (
        <TreeLine title={card.title} look={look}
          isShown={card.id === selectedId || (!isOpen && selectedGoal !== undefined)}
          end={landedMs === null ? !isToldByTree && progress && progressLabel(progress) : formatAge(new Date(landedMs).toISOString(), nowMs)}
          note={shownNote} actions={parkAction ? [parkAction, ...rowActions] : rowActions} onOpen={() => actions.onOpenItem(card.id, card.title)} />
      )}
      {refusal !== null && <RefusalNotice refusal={refusal} onDismiss={onDismissRefusal} />}
      {isToldByTree && (
        <PlanTree node={node} look={look} goals={goals} treeWork={treeWork} title={card.title} chevron={toggle} selectedId={isTaskSelected ? selectedId : selectedGoal?.id ?? null} onOpenItem={actions.onOpenItem}
          unloadedPart={card.isLoaded ? undefined : <UnloadedPlan planId={card.id} loadPlan={actions.brainstorm.loadPlan} />} />
      )}
      {dialog}
    </TreeRow>
  )
}

export function IdeaRow({ card, selectedId, refusal, onDismissRefusal, actions }: CardRowProps & { card: IdeaCard }) {
  const { editor, dialog, rowActions } = useRecordEditing(recordOf(card), actions)
  const parkAction = parkActionOf(card, actions)
  return (
    <TreeRow label={card.title}>
      {editor || (
        <TreeLine title={card.title} look={card.look} isShown={card.id === selectedId}
          actions={parkAction ? [parkAction, ...rowActions] : rowActions} onOpen={() => actions.onOpenItem(card.id, card.title)} />
      )}
      {refusal !== null && <RefusalNotice refusal={refusal} onDismiss={onDismissRefusal} />}
      {dialog}
    </TreeRow>
  )
}

/** A fast-lane task opens its agent. Its question is the supervisor's, so it never waits for the owner. */
export function FastLaneRow({ card, selectedId, nowMs }: { card: FastLaneCard; selectedId: string | null; nowMs: number }) {
  const openAgentWindow = useAgentWindow()
  const title = shortTitle({ kind: "task", title: card.title })
  const isUnderWay = card.look.tone !== "done"
  return (
    <TreeRow label={title}>
      <TreeLine title={title} look={card.look} isShown={card.id === selectedId}
        end={card.landedMs !== null && formatAge(card.changedAt, nowMs)} note={isUnderWay && card.stateLabel}
        onOpen={openAgentWindow ? () => openAgentWindow(card.agentHandle) : undefined} />
    </TreeRow>
  )
}

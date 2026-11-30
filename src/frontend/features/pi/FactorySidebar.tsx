"use client"

// The factory sidebar of a factory Pi session (contract wave-m1-sidebar-ui): the session's brainstorm in five groups.
// Consumes `useBrainstorm` (contract brainstorm-data).
import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import { Plus, X } from "lucide-react"
import { Disclosure } from "@/components/ui/Disclosure"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { SidePanel, SidePanelScroll } from "@/components/ui/SidePanel"
import { StatusDot } from "@/components/ui/StatusDot"
import { useStoredString } from "@/hooks/useStoredString"
import type { BrainstormGroup, BrainstormGroupKey, BrainstormRef } from "@/lib/domain/brainstorm"
import { ApiError } from "@/lib/backend/api"
import {
  AddRow, BrainstormActionsContext, DecisionCard, IdeaCard, InFactoryCard, PlanCard, QuestionCard, ReorderList, type BrainstormActions,
} from "./BrainstormCards"
import { topPriority } from "./brainstormView"
import { useBrainstorm } from "./useBrainstorm"

const WIDTH_KEY = "gigachad:factory-sidebar-width"
const DEFAULT_WIDTH_PX = 320

function storedWidth(stored: string | null): number {
  const width = Number(stored)
  return stored !== null && Number.isFinite(width) && width > 0 ? width : DEFAULT_WIDTH_PX
}

/** A group's open content: marks the group seen whenever it shows new items. */
function SeenContent({ groupKey, hasNew, markSeen, children }: { groupKey: BrainstormGroupKey; hasNew: boolean; markSeen: (group: BrainstormGroupKey) => void; children: ReactNode }) {
  useEffect(() => {
    if (hasNew) markSeen(groupKey)
  }, [groupKey, hasNew, markSeen])
  return <div className="pl-2">{children}</div>
}

function errorMessage(error: unknown): string {
  return error instanceof ApiError || error instanceof Error ? error.message : String(error)
}

function Group<T>({ label, groupKey, group, markSeen, add, children }: {
  label: string
  groupKey: BrainstormGroupKey
  group: BrainstormGroup<T>
  markSeen: (group: BrainstormGroupKey) => void
  /** The group's Add action: its label and what a typed line adds. */
  add?: { label: string; onAdd: (line: string) => Promise<boolean> }
  children: ReactNode
}) {
  const [isAdding, setIsAdding] = useState(false)
  const summary = (
    <>
      <span>{label}</span>
      <span className="tabular-nums text-ink-faint">{group.count}</span>
      {group.hasNew && <span role="img" aria-label="new"><StatusDot tone="done" /></span>}
    </>
  )
  return (
    <Disclosure
      summary={summary}
      actions={add && <IconButton icon={Plus} label={add.label} onClick={() => setIsAdding(true)} />}
      between={add && isAdding && <AddRow label="Title" onAdd={add.onAdd} onDone={() => setIsAdding(false)} />}
    >
      <SeenContent groupKey={groupKey} hasNew={group.hasNew} markSeen={markSeen}>{children}</SeenContent>
    </Disclosure>
  )
}

export function FactorySidebar({ brainstormRef }: { brainstormRef: BrainstormRef }) {
  const brainstorm = useBrainstorm(brainstormRef)
  const { groups, markSeen } = brainstorm
  const [stored, setStored] = useStoredString(WIDTH_KEY)
  const [error, setError] = useState<string | null>(null)

  const run = useCallback(async (action: () => Promise<unknown>) => {
    try {
      await action()
      setError(null)
      return true
    } catch (failure) {
      setError(errorMessage(failure))
      return false
    }
  }, [])
  const actions: BrainstormActions = useMemo(() => ({ brainstorm, run }), [brainstorm, run])
  return (
    // The Pi body runs under the top bar: start below it
    <SidePanel side="right" open label="Factory" width={storedWidth(stored)} onWidthChange={(width) => setStored(String(width))} className="mt-16">
      <SidePanelScroll className="p-2 text-sm">
        {error !== null && (
          <div className="flex items-start gap-1">
            <ErrorText className="min-w-0 flex-1 whitespace-pre-wrap break-words">{error}</ErrorText>
            <IconButton icon={X} label="Dismiss" onClick={() => setError(null)} />
          </div>
        )}
        {groups && (
          <BrainstormActionsContext.Provider value={actions}>
            <Group label="Ideas" group={groups.ideas} groupKey="ideas" markSeen={markSeen} add={{
              label: "Add idea",
              onAdd: (title) => run(() => brainstorm.add("idea", { title, text: "", priority: topPriority(groups.ideas.items) })),
            }}>
              <ReorderList record="idea" items={groups.ideas.items}>{(idea) => <IdeaCard idea={idea} />}</ReorderList>
            </Group>
            <Group label="To discuss" group={groups.discuss} groupKey="discuss" markSeen={markSeen} add={{
              label: "Add question",
              onAdd: (title) => run(() => brainstorm.add("question", { title, text: "", idea: [], state: "open" })),
            }}>
              {groups.discuss.items.map((question) => <QuestionCard key={question.id} question={question} />)}
            </Group>
            <Group label="Decisions" group={groups.decisions} groupKey="decisions" markSeen={markSeen} add={{
              label: "Add decision",
              onAdd: (title) => run(() => brainstorm.add("decision", { title, text: "", closes_questions: [], ideas: [], priority: topPriority(groups.decisions.items) })),
            }}>
              <ReorderList record="decision" items={groups.decisions.items}>{(decision) => <DecisionCard decision={decision} />}</ReorderList>
            </Group>
            <Group label="Plans" group={groups.plans} groupKey="plans" markSeen={markSeen} add={{
              label: "Add plan",
              onAdd: (planName) => run(() => brainstorm.add("plan", { plan_name: planName, approved: "no", priority: topPriority(groups.plans.items) })),
            }}>
              <ReorderList record="plan" items={groups.plans.items}>{(plan) => <PlanCard plan={plan} />}</ReorderList>
            </Group>
            <Group label="In factory" group={groups.factory} groupKey="factory" markSeen={markSeen}>
              {groups.factory.items.map((entry) => <InFactoryCard key={entry.plan.id} entry={entry} />)}
            </Group>
          </BrainstormActionsContext.Provider>
        )}
      </SidePanelScroll>
    </SidePanel>
  )
}

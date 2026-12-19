// The Factory sidebar's Decide inbox: one collapsed row per item that waits on the owner (model ./decideInbox), expanding to the
// full text as markdown and the control that answers it.
// - A row: kind marker, one-line title, what it belongs to, how long it waits; its button toggles it, the caller holds which is open
//   so a card's link (`onShowDecision` of ./BrainstormCards) can open and reveal it (`data-decision-id` marks the row)
// - Controls: brainstorm questions record a decision (`answerQuestion`), coder questions send `tasks.message`, blocked tasks
//   `tasks.retry` or `tasks.cancel` (asked first), plan approvals open the plan's document, where Approve sits
// - An ask listing options `(a) … (b) …` gets one-click choices (`AnswerField`'s `choices`)
// - A refused action shows its message in the row; the lists refresh through the factory's notices, not here
"use client"

import { useState } from "react"
import { CircleHelp, FileCheck, MessageCircleQuestion, OctagonAlert, type LucideIcon } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { useNowMs } from "@/hooks/useNowMs"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { callFactory } from "@/lib/backend/api"
import { cn } from "@/lib/utils"
import { AnswerField, answerQuestion } from "./BrainstormCards"
import { ageLabel, answerOptions, type DecisionItem, type DecisionKind } from "./decideInbox"
import type { BrainstormData } from "./useBrainstorm"

const KIND_MARKERS: Record<DecisionKind, { icon: LucideIcon; label: string }> = {
  coderQuestion: { icon: MessageCircleQuestion, label: "coder question" },
  blockedTask: { icon: OctagonAlert, label: "blocked task" },
  brainstormQuestion: { icon: CircleHelp, label: "brainstorm question" },
  planApproval: { icon: FileCheck, label: "plan approval" },
}

const ROW_CLASS = "flex w-full min-w-0 items-center gap-1.5 rounded px-1 py-0.5 text-left text-xs hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
const TEXT_BUTTON_CLASS = "shrink-0 rounded px-1 text-xs text-ink-muted ring-1 ring-ink-muted/40 hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

/** Runs an action of a row: true once it succeeded, false with its message shown in the row. */
type RunAction = (action: () => Promise<unknown>) => Promise<boolean>

interface DecideInboxProps {
  items: readonly DecisionItem[]
  brainstorm: BrainstormData
  expandedId: string | null
  onToggle: (decisionId: string) => void
  /** Opens the plan `planId`'s document. */
  onOpenPlan: (planId: string) => void
}

/** The inbox's rows, in the model's order. */
export function DecideInbox({ items, brainstorm, expandedId, onToggle, onOpenPlan }: DecideInboxProps) {
  const nowMs = useNowMs()
  return (
    <ul className="flex min-w-0 flex-col">
      {items.map((item) => (
        <DecisionRow key={item.id} item={item} ageText={ageLabel(item.at, nowMs)} isExpanded={item.id === expandedId}
          onToggle={() => onToggle(item.id)} brainstorm={brainstorm} onOpenPlan={onOpenPlan} />
      ))}
    </ul>
  )
}

function KindMarker({ kind }: { kind: DecisionKind }) {
  const { icon: Icon, label } = KIND_MARKERS[kind]
  return (
    <span role="img" aria-label={label} className="flex shrink-0 items-center text-warning">
      <Icon aria-hidden className="h-3 w-3" />
    </span>
  )
}

function DecisionRow({ item, ageText, isExpanded, onToggle, brainstorm, onOpenPlan }: {
  item: DecisionItem
  ageText: string
  isExpanded: boolean
  onToggle: () => void
  brainstorm: BrainstormData
  onOpenPlan: (planId: string) => void
}) {
  const [error, setError] = useState<string | null>(null)
  const run: RunAction = async (action) => {
    try {
      await action()
      setError(null)
      return true
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure))
      return false
    }
  }
  return (
    <li data-decision-id={item.id} className="min-w-0">
      <button type="button" aria-expanded={isExpanded} onClick={onToggle} className={ROW_CLASS}>
        <KindMarker kind={item.kind} />
        <span className={cn("min-w-0 flex-1 text-ink", isExpanded ? "break-words" : "truncate")}>{item.title}</span>
        <span className="min-w-0 max-w-[40%] truncate text-ink-faint">{item.context}</span>
        <span className="shrink-0 tabular-nums text-ink-faint">{ageText}</span>
      </button>
      {isExpanded && (
        <div className="flex min-w-0 flex-col gap-1 pb-2 pl-5 pr-1 text-xs text-ink-muted">
          {item.text !== "" && <LaTeXMarkdown content={item.text} compact />}
          <DecisionControl item={item} run={run} brainstorm={brainstorm} onOpenPlan={onOpenPlan} />
          <ErrorText className="whitespace-pre-wrap break-words">{error}</ErrorText>
        </div>
      )}
    </li>
  )
}

/** What answers the item: an answer field for a question, Retry and Cancel for a blocked task, the plan's document for an approval. */
function DecisionControl({ item, run, brainstorm, onOpenPlan }: {
  item: DecisionItem
  run: RunAction
  brainstorm: BrainstormData
  onOpenPlan: (planId: string) => void
}) {
  const choices = answerOptions(item.text)
  switch (item.kind) {
    case "brainstormQuestion":
      return <AnswerField choices={choices} onSend={(answer) => answerQuestion(item.line, { brainstorm, run }, answer)} />
    case "coderQuestion":
      return <AnswerField choices={choices} onSend={(answer) => run(() => callFactory("tasks.message", { id: item.taskId, text: answer }))} />
    case "blockedTask":
      return <BlockedTaskControls taskId={item.taskId} run={run} />
    case "planApproval":
      return (
        <div className="flex items-center gap-1">
          <button type="button" className={TEXT_BUTTON_CLASS} onClick={() => onOpenPlan(item.planId)}>Open plan</button>
        </div>
      )
  }
}

function BlockedTaskControls({ taskId, run }: { taskId: string; run: RunAction }) {
  const [isConfirmingCancel, setIsConfirmingCancel] = useState(false)
  const cancel = () => {
    setIsConfirmingCancel(false)
    void run(() => callFactory("tasks.cancel", { id: taskId }))
  }
  return (
    <>
      <div className="flex items-center gap-1">
        <button type="button" className={TEXT_BUTTON_CLASS} onClick={() => void run(() => callFactory("tasks.retry", { id: taskId }))}>Retry</button>
        <button type="button" className={TEXT_BUTTON_CLASS} onClick={() => setIsConfirmingCancel(true)}>Cancel</button>
      </div>
      {isConfirmingCancel && <InlineConfirm question="Cancel this task?" onYes={cancel} onNo={() => setIsConfirmingCancel(false)} />}
    </>
  )
}

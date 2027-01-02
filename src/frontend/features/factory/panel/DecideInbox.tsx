// What waits for the owner: one collapsed row per item, expanding to its full text and the control that answers it.
// A refused action shows its message in the row.
"use client"

import { useState } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { useNowMs } from "@/hooks/useNowMs"
import { formatAge } from "@/lib/domain/factory"
import { cn, describeError } from "@/lib/utils"
import { answerDraftKey, AnswerField, answerQuestion, OUTLINED_BUTTON_CLASS, READ_ONLY_HINT } from "./BrainstormRecords"
import { answerOptions, type DecisionItem, type DecisionKind } from "./decideInbox"
import { StateDot } from "./planGraph/StateDot"
import type { BrainstormData } from "./useBrainstorm"

const KIND_LABELS: Record<DecisionKind, string> = { brainstormQuestion: "question", planApproval: "plan to approve" }

const ROW_CLASS = "flex min-h-7 w-full min-w-0 items-start gap-2 rounded-md pl-6 pr-2 text-left text-xs transition-colors hover:bg-surface-elevated"

/** Answers whether the action succeeded; a failure shows in the row. */
type RunAction = (action: () => Promise<unknown>) => Promise<boolean>

interface DecideInboxProps {
  items: readonly DecisionItem[]
  brainstorm: BrainstormData
  expandedId: string | null
  onToggle: (decisionId: string) => void
  onOpenPlan: (planId: string, title: string) => void
}

type ControlProps = Pick<DecideInboxProps, "brainstorm" | "onOpenPlan">

export function DecideInbox({ items, expandedId, onToggle, ...controlProps }: DecideInboxProps) {
  const nowMs = useNowMs()
  return (
    <ul className="flex min-w-0 flex-col">
      {items.map((item) => (
        <DecisionRow key={item.id} item={item} ageText={formatAge(item.at, nowMs)} isExpanded={item.id === expandedId}
          onToggle={() => onToggle(item.id)} {...controlProps} />
      ))}
    </ul>
  )
}

function DecisionRow({ item, ageText, isExpanded, onToggle, ...controlProps }: ControlProps & {
  item: DecisionItem
  ageText: string
  isExpanded: boolean
  onToggle: () => void
}) {
  const [error, setError] = useState<string | null>(null)
  const note = [item.kind === "planApproval" && "Plan to approve", item.context].filter(Boolean).join(" · ")
  const run: RunAction = async (action) => {
    try {
      await action()
      setError(null)
      return true
    } catch (failure) {
      setError(describeError(failure))
      return false
    }
  }
  return (
    <li className="min-w-0">
      <button type="button" aria-expanded={isExpanded} onClick={onToggle} className={ROW_CLASS}>
        <span className="flex h-7 w-3 shrink-0 items-center justify-center"><StateDot tone="owner" label={KIND_LABELS[item.kind]} /></span>
        <span className="min-w-0 flex-1 pl-1">
          <span className={cn("my-1.5 break-words leading-4 text-ink", isExpanded ? "block" : "line-clamp-2")}>{item.title}</span>
          {note && <span className="block truncate pb-1.5 text-ink-subtle">{note}</span>}
        </span>
        <span className="shrink-0 text-[10px] leading-7 tabular-nums text-ink-subtle">{ageText}</span>
      </button>
      {isExpanded && (
        <div className="flex min-w-0 flex-col gap-1 pb-2 pl-12 pr-2 text-xs text-ink-muted">
          {item.text !== "" && <LaTeXMarkdown content={item.text} compact />}
          <DecisionControl item={item} run={run} {...controlProps} />
          <ErrorText className="whitespace-pre-wrap break-words">{error}</ErrorText>
        </div>
      )}
    </li>
  )
}

function DecisionControl({ item, run, brainstorm, onOpenPlan }: ControlProps & { item: DecisionItem; run: RunAction }) {
  switch (item.kind) {
    case "brainstormQuestion":
      if (brainstorm.isReadOnly) return <p className="text-ink-faint">{READ_ONLY_HINT}</p>
      return <AnswerField draftKey={answerDraftKey(item.line, brainstorm)} choices={answerOptions(item.text)}
        onSend={(answer) => answerQuestion(item.line, { brainstorm, run }, answer)} />
    case "planApproval": {
      const plan = brainstorm.brainstorm?.logs.plan.items.find(({ id }) => id === item.planId)
      return (
        <div className="flex items-center gap-1">
          {!brainstorm.isReadOnly && plan && <button type="button" className={OUTLINED_BUTTON_CLASS} onClick={() => void run(() => brainstorm.edit("plan", plan, { approved: "yes" }))}>Approve</button>}
          <button type="button" className={OUTLINED_BUTTON_CLASS} onClick={() => onOpenPlan(item.planId, item.title)}>Open plan</button>
        </div>
      )
    }
  }
}

// The Decide inbox: one collapsed row per item that waits on the owner, expanding to its full text and the control that answers it.
// A refused action shows its message in the row.
"use client"

import { useState } from "react"
import { CircleHelp, FileCheck, type LucideIcon } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { useNowMs } from "@/hooks/useNowMs"
import { formatAge } from "@/lib/domain/factory"
import { cn, describeError } from "@/lib/utils"
import { BUTTON_SIZE_CLASS, type ControlSize } from "./AgentLine"
import { AnswerField, answerQuestion, OUTLINED_BUTTON_CLASS, READ_ONLY_HINT } from "./BrainstormCards"
import { answerOptions, type DecisionItem, type DecisionKind } from "./decideInbox"
import type { BrainstormData } from "./useBrainstorm"

const KIND_MARKERS: Record<DecisionKind, { icon: LucideIcon; label: string }> = {
  brainstormQuestion: { icon: CircleHelp, label: "brainstorm question" },
  planApproval: { icon: FileCheck, label: "plan approval" },
}

const ROW_CLASS = "flex w-full min-w-0 items-center gap-1.5 rounded px-1 py-0.5 text-left text-xs hover:bg-hover"

/** Answers whether the action succeeded; a failure shows in the row. */
type RunAction = (action: () => Promise<unknown>) => Promise<boolean>

interface DecideInboxProps {
  items: readonly DecisionItem[]
  brainstorm: BrainstormData
  expandedId: string | null
  onToggle: (decisionId: string) => void
  onOpenPlan: (planId: string) => void
  /** Of the rows' buttons and answer fields. */
  size?: ControlSize
}

type ControlProps = Pick<DecideInboxProps, "brainstorm" | "onOpenPlan"> & { size: ControlSize }

export function DecideInbox({ items, expandedId, onToggle, size = "dense", ...controlProps }: DecideInboxProps) {
  const nowMs = useNowMs()
  return (
    <ul className="flex min-w-0 flex-col">
      {items.map((item) => (
        <DecisionRow key={item.id} item={item} ageText={formatAge(item.at, nowMs)} isExpanded={item.id === expandedId}
          onToggle={() => onToggle(item.id)} size={size} {...controlProps} />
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

function DecisionRow({ item, ageText, isExpanded, onToggle, ...controlProps }: ControlProps & {
  item: DecisionItem
  ageText: string
  isExpanded: boolean
  onToggle: () => void
}) {
  const [error, setError] = useState<string | null>(null)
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
    <li data-decision-id={item.id} className="min-w-0">
      <button type="button" aria-expanded={isExpanded} onClick={onToggle} className={cn(ROW_CLASS, BUTTON_SIZE_CLASS[controlProps.size])}>
        <KindMarker kind={item.kind} />
        <span className={cn("min-w-0 flex-1", isExpanded ? "break-words text-ink" : "truncate text-ink-muted")}>{item.title}</span>
        <span className="min-w-0 max-w-[40%] truncate text-ink-faint">{item.context}</span>
        <span className="shrink-0 tabular-nums text-ink-faint">{ageText}</span>
      </button>
      {isExpanded && (
        <div className="flex min-w-0 flex-col gap-1 pb-2 pl-5 pr-1 text-xs text-ink-muted">
          {item.text !== "" && <LaTeXMarkdown content={item.text} compact />}
          <DecisionControl item={item} run={run} {...controlProps} />
          <ErrorText className="whitespace-pre-wrap break-words">{error}</ErrorText>
        </div>
      )}
    </li>
  )
}

function DecisionControl({ item, run, brainstorm, onOpenPlan, size }: ControlProps & { item: DecisionItem; run: RunAction }) {
  switch (item.kind) {
    case "brainstormQuestion":
      if (brainstorm.isReadOnly) return <p className="text-ink-faint">{READ_ONLY_HINT}</p>
      return <AnswerField size={size} choices={answerOptions(item.text)} onSend={(answer) => answerQuestion(item.line, { brainstorm, run }, answer)} />
    case "planApproval":
      return (
        <div className="flex items-center gap-1">
          <button type="button" className={cn(OUTLINED_BUTTON_CLASS, BUTTON_SIZE_CLASS[size])} onClick={() => onOpenPlan(item.planId)}>Open plan</button>
        </div>
      )
  }
}

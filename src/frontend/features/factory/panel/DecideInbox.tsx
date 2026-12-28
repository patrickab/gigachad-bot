// The factory overview's Decide inbox: one collapsed row per item that waits on the owner (model ./decideInbox), expanding to the
// full text as markdown and the control that answers it.
// - A row: kind marker, one-line title, what it belongs to, how long it waits; its button toggles it, the caller holds which is open
//   so a card's link (`onShowDecision` of ./BrainstormCards) can open and reveal it (`data-decision-id` marks the row)
// - Controls: brainstorm questions record a decision (`answerQuestion`), plan approvals open the plan's document, where Approve sits
// - A brainstorm question listing options `(a) … (b) …` gets one-click choices (`AnswerField`'s `choices`)
// - A structured ask (contract decision-asks-api) expands to its problem and implications, then every option with its implications,
//   the recommended one marked, and the default if unanswered; it answers by accepting the recommendation, choosing another option
//   (both send the option's index) or an own answer prefilled with the recommended label (sends `text`). A failed delivery shows its
//   `deliveryError` like a refusal; only a delivered answer calls `onAskAnswered`, so the error stays until the next read drops the row
// - A refused action shows its message in the row; the lists refresh through the factory's notices, not here
"use client"

import { useState } from "react"
import { CircleHelp, FileCheck, ListChecks, type LucideIcon } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { useNowMs } from "@/hooks/useNowMs"
import { answerAsk } from "@/lib/client"
import type { Ask, AskAnswerChoice } from "@/lib/domain/decisions"
import { cn, describeError } from "@/lib/utils"
import { BUTTON_SIZE_CLASS, FIELD_SIZE_CLASS, type ControlSize } from "./AgentLine"
import { AnswerField, answerQuestion, READ_ONLY_HINT } from "./BrainstormCards"
import { ageLabel, answerOptions, recommendedIndex, type DecisionItem, type DecisionKind } from "./decideInbox"
import type { BrainstormData } from "./useBrainstorm"

const KIND_MARKERS: Record<DecisionKind, { icon: LucideIcon; label: string }> = {
  structuredAsk: { icon: ListChecks, label: "structured ask" },
  brainstormQuestion: { icon: CircleHelp, label: "brainstorm question" },
  planApproval: { icon: FileCheck, label: "plan approval" },
}

const ROW_CLASS = "flex w-full min-w-0 items-center gap-1.5 rounded px-1 py-0.5 text-left text-xs hover:bg-hover"
const TEXT_BUTTON_CLASS = "shrink-0 rounded px-1 text-xs text-ink-muted ring-1 ring-ink-muted/40 hover:bg-hover hover:text-ink"

/** Runs an action of a row: true once it succeeded, false with its message shown in the row. */
type RunAction = (action: () => Promise<unknown>) => Promise<boolean>

interface DecideInboxProps {
  items: readonly DecisionItem[]
  brainstorm: BrainstormData
  expandedId: string | null
  onToggle: (decisionId: string) => void
  /** Opens the plan `planId`'s document. */
  onOpenPlan: (planId: string) => void
  /** Called once a structured ask's answer was stored and not refused delivery. */
  onAskAnswered?: (askId: string) => void
  /** Of the rows' buttons and answer fields. */
  size?: ControlSize
}

/** What a row's control reaches beyond its item. */
type ControlProps = Pick<DecideInboxProps, "brainstorm" | "onOpenPlan" | "onAskAnswered"> & { size: ControlSize }

/** The inbox's rows, in the model's order. */
export function DecideInbox({ items, expandedId, onToggle, size = "dense", ...controlProps }: DecideInboxProps) {
  const nowMs = useNowMs()
  return (
    <ul className="flex min-w-0 flex-col">
      {items.map((item) => (
        <DecisionRow key={item.id} item={item} ageText={ageLabel(item.at, nowMs)} isExpanded={item.id === expandedId}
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

/** What answers the item: an answer field for a question, the ask's options, the plan's document for an approval. */
function DecisionControl({ item, run, brainstorm, onOpenPlan, onAskAnswered, size }: ControlProps & { item: DecisionItem; run: RunAction }) {
  switch (item.kind) {
    case "brainstormQuestion":
      if (brainstorm.isReadOnly) return <p className="text-ink-faint">{READ_ONLY_HINT}</p>
      return <AnswerField size={size} choices={answerOptions(item.text)} onSend={(answer) => answerQuestion(item.line, { brainstorm, run }, answer)} />
    case "structuredAsk":
      return <AskControls ask={item.ask} run={run} onAnswered={onAskAnswered} size={size} />
    case "planApproval":
      return (
        <div className="flex items-center gap-1">
          <button type="button" className={cn(TEXT_BUTTON_CLASS, BUTTON_SIZE_CLASS[size])} onClick={() => onOpenPlan(item.planId)}>Open plan</button>
        </div>
      )
  }
}

/** Posts the answer; a refused delivery fails the action with the factory's message, though the answer is stored. */
async function sendAskAnswer(askId: string, choice: AskAnswerChoice): Promise<void> {
  const answered = await answerAsk(askId, choice)
  if (answered.delivery === "failed") throw new Error(`Answer stored but not delivered: ${answered.deliveryError ?? "no reason given"}`)
}

/** A structured ask's problem, implications and options, with its three ways to answer. */
function AskControls({ ask, run, onAnswered, size }: { ask: Ask; run: RunAction; onAnswered?: (askId: string) => void; size: ControlSize }) {
  const recommended = recommendedIndex(ask)
  const [ownAnswer, setOwnAnswer] = useState(ask.options[recommended]?.label ?? "")
  const [isSending, setIsSending] = useState(false)
  const send = async (choice: AskAnswerChoice) => {
    if (isSending) return
    setIsSending(true)
    const isAnswered = await run(() => sendAskAnswer(ask.id, choice))
    setIsSending(false)
    if (isAnswered) onAnswered?.(ask.id)
  }
  const isOwnAnswerEmpty = ownAnswer.trim() === ""
  return (
    <div className="flex min-w-0 flex-col gap-2">
      <LaTeXMarkdown content={ask.problem} compact />
      <LaTeXMarkdown content={ask.implications} compact />
      <ol className="flex min-w-0 flex-col gap-1">
        {ask.options.map((option, index) => {
          const isRecommended = index === recommended
          return (
            <li key={option.label} className="flex min-w-0 flex-col gap-0.5 rounded px-1 py-0.5 ring-1 ring-ink-muted/20">
              <div className="flex min-w-0 items-center gap-1.5">
                <span className="min-w-0 flex-1 break-words font-medium text-ink">{option.label}</span>
                {isRecommended && <span className="shrink-0 text-warning">recommended</span>}
                <button type="button" disabled={isSending} className={cn(TEXT_BUTTON_CLASS, BUTTON_SIZE_CLASS[size])}
                  aria-label={`${isRecommended ? "Accept" : "Choose"} ${option.label}`} onClick={() => void send({ option: index })}>
                  {isRecommended ? "Accept" : "Choose"}
                </button>
              </div>
              {option.implications !== "" && <LaTeXMarkdown content={option.implications} compact />}
            </li>
          )
        })}
      </ol>
      {ask.default !== null && <p className="text-ink-faint">If unanswered: {ask.default}</p>}
      <div className="flex min-w-0 items-start gap-1">
        <textarea aria-label="Own answer" value={ownAnswer} readOnly={isSending} rows={Math.max(ownAnswer.split("\n").length, 1)}
          onChange={(event) => setOwnAnswer(event.target.value)}
          className={cn("w-full min-w-0 resize-none rounded bg-surface-elevated px-1 text-xs text-ink outline-none ring-1 ring-divider focus:ring-divider-strong", FIELD_SIZE_CLASS[size])} />
        <button type="button" disabled={isSending || isOwnAnswerEmpty} className={cn(TEXT_BUTTON_CLASS, BUTTON_SIZE_CLASS[size])}
          onClick={() => void send({ text: ownAnswer.trim() })}>Send own answer</button>
      </div>
    </div>
  )
}

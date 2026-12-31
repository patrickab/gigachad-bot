// The session's briefing above the phone's message field: its bottom line, which unfolds to the news, the open decisions and the history.
// A picked option is a line of the draft, so it goes out with whatever else is typed.
"use client"

import { useState } from "react"
import { ChevronUp } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { answerLine, withoutAnswer, withPickedOption } from "@/features/threads/decisionAnswers"
import { DecisionCard } from "@/features/threads/DecisionCard"
import { newsOf, openDecisionsOf } from "@/features/threads/sessionHistory"
import { SessionHistory, SessionNews } from "@/features/threads/SessionHistory"
import { useBriefings } from "@/features/threads/threadWorkspace"
import { useRejections } from "@/features/threads/useRejections"
import { useRefreshed } from "@/hooks/useRefreshed"
import { fetchSessionLog } from "@/lib/client"
import type { SessionDecision } from "@/lib/domain/threads"
import { cn } from "@/lib/utils"
import { readDraft, threadDraftKey, updateDraft, useDraft } from "../drafts"

const REFRESH_MS = 3_000

/** Nothing for a thread that never reported. */
export function ThreadBriefing({ threadId }: { threadId: string }) {
  const report = useBriefings()?.[threadId]
  const [isOpen, setIsOpen] = useState(false)
  if (!report) return null
  const { status, openDecisions } = report
  return (
    <section aria-label="Briefing" className={cn("flex min-h-0 flex-col px-2", isOpen && "border-t border-divider pt-3")}>
      {isOpen && <BriefingDetails threadId={threadId} />}
      <button type="button" aria-expanded={isOpen} aria-label={isOpen ? "Fold the briefing" : undefined} onClick={() => setIsOpen(!isOpen)} className="flex min-h-11 items-center gap-2 text-left text-xs text-ink-muted">
        <ChevronUp aria-hidden className={cn("h-4 w-4 shrink-0 transition-transform", isOpen && "rotate-180")} />
        <span className="min-w-0 flex-1 truncate">{!isOpen && status}</span>
        {openDecisions > 0 && <span className="shrink-0 tabular-nums text-ink">{openDecisions === 1 ? "1 decision" : `${openDecisions} decisions`}</span>}
      </button>
    </section>
  )
}

function BriefingDetails({ threadId }: { threadId: string }) {
  const { value: log, error } = useRefreshed(threadId, (signal) => fetchSessionLog(threadId, signal), { intervalMs: REFRESH_MS, active: true, fallback: "Could not read the briefing" })
  const { reject, isRejected, errorOf } = useRejections(threadId)
  const open = log ? openDecisionsOf(log).filter((decision) => !isRejected(decision)) : []
  return (
    <div className="max-h-[45dvh] overflow-y-auto pb-2">
      <ErrorText>{error}</ErrorText>
      {log && <SessionNews reports={newsOf(log)} />}
      {open.map((decision) => (
        <Decision key={decision.code} threadId={threadId} decision={decision} error={errorOf(decision)} onReject={(dropAnswer) => reject(decision, dropAnswer)} />
      ))}
      {log && <SessionHistory log={log} className="pt-6" />}
    </div>
  )
}

interface DecisionProps {
  threadId: string
  decision: SessionDecision
  error: string | null
  /** Rejects it, and drops its answer from the draft once that went through. */
  onReject: (dropAnswer: () => void) => void
}

function Decision({ threadId, decision, error, onReject }: DecisionProps) {
  const draftKey = threadDraftKey(threadId)
  const { text } = useDraft(draftKey)
  const lines = text.split("\n")
  // Read anew: the user may have typed on or sent while the rejection was under way
  const dropAnswer = () => updateDraft(draftKey, { text: withoutAnswer(readDraft(draftKey).text, decision) })
  return (
    <DecisionCard decision={decision} touch isPicked={(index) => lines.includes(answerLine(decision, index))}
      onPick={(index) => updateDraft(draftKey, { text: withPickedOption(text, decision, index) })} onReject={() => onReject(dropAnswer)} error={error} />
  )
}

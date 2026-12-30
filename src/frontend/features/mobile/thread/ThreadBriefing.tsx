// The session's briefing above the phone's message field: its bottom line, which unfolds to what got done and the open decisions.
// A picked option is a line of the draft, so it goes out with whatever else is typed.
"use client"

import { useState } from "react"
import { ChevronUp } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { answerLine, withPickedOption } from "@/features/threads/decisionAnswers"
import { DecisionCard } from "@/features/threads/DecisionCard"
import { useBriefings } from "@/features/threads/threadWorkspace"
import { useRefreshed } from "@/hooks/useRefreshed"
import { fetchSessionLog } from "@/lib/client"
import { cn } from "@/lib/utils"
import { threadDraftKey, updateDraft, useDraft } from "../drafts"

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
  const draftKey = threadDraftKey(threadId)
  const { text } = useDraft(draftKey)
  const { value: log, error } = useRefreshed(threadId, (signal) => fetchSessionLog(threadId, signal), { intervalMs: REFRESH_MS, active: true, fallback: "Could not read the briefing" })
  const latest = log?.entries.at(0)
  const open = log?.decisions.filter(({ answeredAt }) => !answeredAt) ?? []
  const lines = text.split("\n")
  return (
    <div className="max-h-[45dvh] overflow-y-auto pb-2">
      <ErrorText>{error}</ErrorText>
      {latest && <h2 className="text-pretty text-sm font-medium leading-snug text-ink">{latest.status}</h2>}
      {latest?.done && <div className="mt-1 text-sm text-ink-muted"><LaTeXMarkdown content={latest.done} compact /></div>}
      {open.map((decision) => (
        <DecisionCard key={decision.code} decision={decision} touch isPicked={(index) => lines.includes(answerLine(decision, index))}
          onPick={(index) => updateDraft(draftKey, { text: withPickedOption(text, decision, index) })} />
      ))}
    </div>
  )
}

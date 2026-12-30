// The briefing of a session on its composer: a chevron in the action row with the number of open decisions, and what it unfolds above the composer.
"use client"

import dynamic from "next/dynamic"
import { useEffect, useRef } from "react"
import { ChevronUp } from "lucide-react"
import { useTabActive } from "@/contexts/TabContext"
import { useSessionRows, useThreadSessionStatus } from "@/features/threads/threadSessions"
import { useBriefings } from "@/features/threads/threadWorkspace"
import { useElementSize } from "@/hooks/useElementSize"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import { useStore } from "@/hooks/useStore"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { cn, isAltOnly, isKeyOwnedByTarget } from "@/lib/utils"
import { openBriefings, setBriefingOpen } from "./openBriefings"

const BRIEFING_KEY = "b"

const LazyBriefingPanel = dynamic(() => import("./BriefingPanel").then((m) => ({ default: m.BriefingPanel })), { ssr: false })

const decisionCount = (count: number): string => count === 1 ? "1 open decision" : `${count} open decisions`

/**
 * Nothing for a thread that never reported: a plain chat stays one.
 * - Entering the thread unfolds a report the user has not written to since, once; reports that arrive while they chat only count up
 * - Not while the harness asks or the last turn failed: the chat shows both
 */
export function BriefingChevron({ threadId }: { threadId: string }) {
  const isActive = useTabActive()
  const briefings = useBriefings(isActive)
  const report = briefings?.[threadId]
  const { loading: isStatusLoading } = useSessionRows()
  const isKnown = briefings !== undefined && !isStatusLoading
  const isOpen = useStore(openBriefings, (open) => open.has(threadId))
  const { waiting, failed } = useThreadSessionStatus(threadId)
  const isEntering = useRef(true)

  useEffect(() => {
    if (!isActive) isEntering.current = true
  }, [isActive])
  useEffect(() => {
    if (!isActive || !isKnown || !isEntering.current) return
    isEntering.current = false
    if (report && !report.answeredAt && !waiting && !failed) setBriefingOpen(threadId, true)
  }, [isActive, isKnown, report, waiting, failed, threadId])
  useEffect(() => () => {
    isEntering.current = true
    setBriefingOpen(threadId, false)
  }, [threadId])

  useEscapeLayer(() => setBriefingOpen(threadId, false), isOpen)
  useEventListener("window", "keydown", (event) => {
    // A tab may show a file's chat beside its session: one of them answers the key
    if (event.defaultPrevented || !isAltOnly(event) || event.repeat || event.key.toLowerCase() !== BRIEFING_KEY || isKeyOwnedByTarget(event)) return
    event.preventDefault()
    setBriefingOpen(threadId, !isOpen)
  }, { active: isActive && report !== undefined, capture: true })

  if (!report) return null
  const { openDecisions } = report
  return (
    <button type="button" aria-expanded={isOpen} aria-label={openDecisions > 0 ? `Briefing, ${decisionCount(openDecisions)}` : "Briefing"} onClick={() => setBriefingOpen(threadId, !isOpen)}
      className={cn("mr-1.5 flex h-6 shrink-0 items-center gap-0.5 rounded px-1 text-xs tabular-nums transition-colors hover:bg-hover hover:text-ink", openDecisions > 0 ? "text-ink-muted" : "text-ink-faint")}>
      <ChevronUp aria-hidden className={cn("h-4 w-4 transition-transform", isOpen && "rotate-180")} />
      {openDecisions > 0 && openDecisions}
    </button>
  )
}

/**
 * The unfolded briefing, above everything else on the composer and as wide as the turn cards of the chat's `column`.
 * It floats, so the dock keeps its height and the chat its place.
 */
export function UnfoldedBriefing({ threadId, brainstormRef, column }: { threadId: string; brainstormRef: BrainstormRef; column: HTMLElement | null }) {
  const isOpen = useStore(openBriefings, (open) => open.has(threadId))
  const { width } = useElementSize(column)
  if (!isOpen) return null
  return (
    <div className="absolute inset-x-0 bottom-full mx-auto mb-1 px-[var(--gc-turn-side-margin)]" style={{ maxWidth: width || undefined }}>
      <LazyBriefingPanel threadId={threadId} brainstormRef={brainstormRef} />
    </div>
  )
}

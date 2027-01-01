// Ported from kahme247/ompweb components/ChatWindow-transcript-group-row.tsx (MIT, Copyright (c) 2026 agegr).
// The line a turn's reasoning and tool calls fold behind, with their counts.
"use client"

import { Collapse } from "@/components/ui/Collapse"
import { useId, useState, type JSX, type ReactNode } from "react"
import { ChevronDown, Layers } from "lucide-react"
import "./tools.css"

/** "3 messages"; the number rolls when it changes while mounted. */
function Count({ value, noun }: { value: number; noun: string }): JSX.Element {
  const [first] = useState(value)
  return <><span key={value} className={value === first ? undefined : "pi-count-roll"}>{value}</span>{` ${noun}${value === 1 ? "" : "s"}`}</>
}

function Counts({ messageCount, toolCallCount }: { messageCount: number; toolCallCount: number }): JSX.Element {
  return <><Count value={messageCount} noun="message" />{toolCallCount > 0 && <>{" · "}<Count value={toolCallCount} noun="tool call" /></>}</>
}

/** A collapsed turn's counts alone, with nothing to open. */
export function ProcessSummary({ messageCount, toolCallCount }: { messageCount: number; toolCallCount: number }): JSX.Element {
  return (
    <p className="pi-process-details pi-process-details-toggle pi-process-summary">
      <Layers size={12} strokeWidth={1.8} aria-hidden className="pi-process-details-icon" />
      <span className="pi-process-details-label"><Counts messageCount={messageCount} toolCallCount={toolCallCount} /></span>
    </p>
  )
}

/** `children` renders only while expanded, `folded` below the toggle only while not; `forceOpen` holds it open. */
export function ProcessDetails({ messageCount, toolCallCount, forceOpen = false, folded, children }: { messageCount: number; toolCallCount: number; forceOpen?: boolean; folded?: ReactNode; children: () => ReactNode }): JSX.Element {
  const [toggled, setExpanded] = useState(false)
  const expanded = toggled || forceOpen
  const contentId = useId()

  return (
    <div className="pi-process-details">
      <button
        type="button"
        aria-expanded={expanded}
        aria-controls={contentId}
        onClick={() => setExpanded((value) => !value)}
        className="pi-process-details-toggle"
      >
        <Layers size={12} strokeWidth={1.8} aria-hidden className="pi-process-details-icon" />
        <ChevronDown size={12} strokeWidth={1.8} aria-hidden className="pi-process-details-chevron" data-expanded={expanded || undefined} />
        <span className="pi-process-details-label">Process details · <Counts messageCount={messageCount} toolCallCount={toolCallCount} /></span>
      </button>
      {!expanded && folded}
      <Collapse open={expanded} id={contentId} className="pi-process-details-content">{expanded ? children() : null}</Collapse>
    </div>
  )
}

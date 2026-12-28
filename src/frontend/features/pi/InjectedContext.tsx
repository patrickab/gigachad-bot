// The row of context someone other than the user gave the agent: an ended background process, another agent's message or a note.
// One line, expanding to the process's last output or the text the agent got.
"use client"

import { useState } from "react"
import { ArrowDownToLine, ChevronRight, TerminalSquare } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Collapse } from "@/components/ui/Collapse"
import type { ThreadItem } from "@/lib/client"
import { injectedContextLabel, poolMessageOf } from "@/lib/domain/threads"
import { holdInPlace } from "./PrunedContext"

const ROW_CLASS = "my-2 border-y border-dashed border-divider py-1 text-xs text-ink-muted"
const LINE_CLASS = "flex max-w-full items-center gap-1.5 rounded px-1 py-0.5 text-left"

/** Null when there is nothing to expand to: an ended process whose output is unknown. */
function expandedText(item: Extract<ThreadItem, { kind: "contextInjected" }>): string | null {
  if (item.source.kind !== "process") return item.text
  if (!item.processExit) return null
  return item.processExit.output || "(no output)"
}

export function InjectedContextRow({ item }: { item: Extract<ThreadItem, { kind: "contextInjected" }> }) {
  const [isOpen, setIsOpen] = useState(false)
  const Icon = item.source.kind === "process" ? TerminalSquare : ArrowDownToLine
  const label = injectedContextLabel(item)
  const text = expandedText(item)
  const message = poolMessageOf(item)
  if (text === null) {
    return (
      <div className={ROW_CLASS} data-injected-context={item.itemId}>
        <div className={LINE_CLASS}><Icon size={12} aria-hidden="true" className="shrink-0" /><span className="truncate">{label}</span></div>
      </div>
    )
  }
  return (
    <div className={ROW_CLASS} data-injected-context={item.itemId}>
      <button
        type="button"
        aria-expanded={isOpen}
        onClick={(event) => {
          holdInPlace(event.currentTarget)
          setIsOpen((open) => !open)
        }}
        className={`${LINE_CLASS} hover:text-ink`}
      >
        <Icon size={12} aria-hidden="true" className="shrink-0" />
        <ChevronRight size={12} aria-hidden="true" className={isOpen ? "shrink-0 rotate-90 transition-transform" : "shrink-0 transition-transform"} />
        <span className="truncate">{label}</span>
      </button>
      <Collapse open={isOpen}>
        {message
          ? <div className="mt-1 pl-5"><LaTeXMarkdown content={message.markdown} /></div>
          : <pre className="mt-1 max-h-64 overflow-auto whitespace-pre-wrap pl-5 font-mono text-ink-subtle">{text}</pre>}
      </Collapse>
    </div>
  )
}

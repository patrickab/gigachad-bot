// The row of context someone other than the user gave the agent: an ended background process, another agent's message or a note.
// One line, expanding to the process's last output or the text the agent got.
"use client"

import { useState, type ReactNode } from "react"
import { ArrowDownToLine, TerminalSquare } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import type { ThreadItem } from "@/lib/client"
import { injectedContextLabel, poolMessageOf } from "@/lib/domain/threads"
import { ContextRow } from "./PrunedContext"

/** Null when there is nothing to expand to: an ended process whose output is unknown. */
function expandedContent(item: Extract<ThreadItem, { kind: "contextInjected" }>): ReactNode {
  const message = poolMessageOf(item)
  if (message) return <LaTeXMarkdown content={message.markdown} />
  if (item.source.kind === "process" && !item.processExit) return null
  const text = item.processExit ? item.processExit.output || "(no output)" : item.text
  return <pre className="max-h-64 overflow-auto whitespace-pre-wrap font-mono text-ink-subtle">{text}</pre>
}

export function InjectedContextRow({ item }: { item: Extract<ThreadItem, { kind: "contextInjected" }> }) {
  const [isOpen, setIsOpen] = useState(false)
  const icon = item.source.kind === "process" ? TerminalSquare : ArrowDownToLine
  return (
    <ContextRow icon={icon} label={injectedContextLabel(item)} open={isOpen} onToggle={() => setIsOpen((open) => !open)}>
      {expandedContent(item)}
    </ContextRow>
  )
}

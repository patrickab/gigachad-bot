// The renderers of the factory's custom messages: a `factory-notice` with a card shows as a factory event (./factoryView),
// others as text; a `factory-sync` (what was merged into the agent's worktree) shows as one line that opens its text.
// Registers itself on import with ./renderers.
"use client"

import { Disclosure } from "@/components/ui/Disclosure"
import { isRecord } from "@/lib/utils"
import { factoryCard } from "./factoryCard"
import { FactoryEvent } from "./factoryView"
import { registerMessageRenderer, textOf } from "./renderers"

/**
 * The notice the agent factory sends into the session that declared a task or wave (`factory-notice`). With a card
 * (`details.card`) it shows the card, keyed by `details.key` for the decision that answers it. Without one its text,
 * meant for the agent (only old transcripts): the first line, the rest opens on demand as plain text.
 */
registerMessageRenderer("factory-notice", (message, next) => {
  const card = factoryCard(message.details)
  if (card) {
    const key = isRecord(message.details) && typeof message.details.key === "string" ? message.details.key : undefined
    return <FactoryEvent card={card} text={textOf(message.content)} noticeKey={key} />
  }
  if (typeof message.content !== "string" || !message.content.trim()) return next()
  const [first, ...rest] = message.content.trim().split("\n")
  const title = first.replace(/^factory:\s*/, "")
  if (rest.length === 0) return <p className="my-1 truncate text-xs text-ink-muted">{title}</p>
  return <FoldedText title={title} text={rest.join("\n")} />
})

registerMessageRenderer("factory-sync", (message, next) => {
  const text = textOf(message.content).trim()
  return text ? <FoldedText title={syncTitle(text)} text={text} /> : next()
})

/** A text meant for the agent: its title as one line, the text only when opened. */
function FoldedText({ title, text }: { title: string; text: string }) {
  return (
    <Disclosure className="my-1" summary={<span className="truncate">{title}</span>}>
      <pre className="whitespace-pre-wrap break-words pl-5 font-sans text-xs text-ink-muted">{text}</pre>
    </Disclosure>
  )
}

/** One line for the user on a sync's text, whose wording agent-factory owns (`syncMessage`, `conflictText`). */
function syncTitle(text: string): string {
  // Only at the places the factory writes them: the diff below may hold the same words
  const isConflict = /^`[^`]+` moved, and this worktree conflicts with it/.test(text) || /^[^\n]*\n\nConflicts: /.test(text)
  if (isConflict) return "New changes conflict with this work, the agent resolves them"
  const files = /^Changed files that matter to your work:\n((?:- .*(?:\n|$))+)/m.exec(text)?.[1].trim().split("\n").length
  if (files === undefined) return "New changes were merged into this work"
  return `New changes were merged into this work: ${files} related ${files === 1 ? "file" : "files"}`
}

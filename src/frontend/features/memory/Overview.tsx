// The Memory window's topic tree: one row per topic (name, descriptor, fact count), subtopics indented under their
// parent, and the form that creates a topic. Rows and form hand their actions to useMemoryLibrary through MemoryWindow.
"use client"

import { useState, type FormEvent } from "react"
import { List, Plus } from "lucide-react"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { cn } from "@/lib/utils"
import type { TopicNode } from "@/lib/domain/memory"
import { factCountLabel, topicName, topicRows } from "@/features/memory/memoryUtils"

/** Indentation per tree level of a subtopic's row. */
const INDENT_REM_PER_LEVEL = 1.25

/** The whole topic tree; a row opens its topic, "New topic" creates one. */
export function Overview({ tree, onOpenTopic, onCreateTopic }: {
  tree: TopicNode[]
  onOpenTopic: (path: string) => void
  onCreateTopic: (path: string, descriptor: string) => void
}) {
  const rows = topicRows(tree)
  return (
    <div className="min-h-0 flex-1 overflow-y-auto px-3 pb-6">
      {!rows.length && <p className="px-3 py-2.5 text-sm text-ink-faint">No topics yet</p>}
      {rows.map(({ node, depth }) => (
        <button key={node.path} onClick={() => onOpenTopic(node.path)} aria-label={`Open ${node.path}`}
          className={cn("grid w-full min-w-0 grid-cols-[minmax(0,14rem)_minmax(0,1fr)_6rem] items-center gap-4 rounded-lg border-b border-divider/40 px-3 py-2.5 text-left text-sm transition-colors",
            "hover:border-transparent hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted")}>
          <span className="flex min-w-0 items-center gap-2 text-ink" style={{ paddingLeft: `${depth * INDENT_REM_PER_LEVEL}rem` }}>
            <List className="h-3.5 w-3.5 shrink-0 text-ink-subtle" aria-hidden="true" />
            <span className="truncate">{topicName(node.path)}</span>
          </span>
          <span className="truncate text-ink-muted">{node.descriptor}</span>
          <span className="truncate text-ink-subtle">{factCountLabel(node.factCount)}</span>
        </button>
      ))}
      <NewTopic onCreate={onCreateTopic} />
    </div>
  )
}

const INPUT_CLASS = "min-w-0 rounded bg-transparent px-2 py-1 text-sm text-ink outline-none ring-1 ring-divider placeholder:text-ink-faint focus:ring-divider-strong"

/** "New topic", opening a form for its path and one-line descriptor; Enter creates, Esc cancels. */
function NewTopic({ onCreate }: { onCreate: (path: string, descriptor: string) => void }) {
  const [isOpen, setIsOpen] = useState(false)
  const [path, setPath] = useState("")
  const [descriptor, setDescriptor] = useState("")
  const close = () => {
    setIsOpen(false)
    setPath("")
    setDescriptor("")
  }
  useEscapeLayer(close, isOpen)

  const submit = (event: FormEvent) => {
    event.preventDefault()
    const topic = path.trim()
    const line = descriptor.trim()
    if (!topic || !line) return
    onCreate(topic, line)
    close()
  }

  if (!isOpen) {
    return (
      <button onClick={() => setIsOpen(true)}
        className="mx-3 mt-3 flex items-center gap-1.5 rounded-md px-1 py-0.5 text-xs text-ink-muted transition-colors hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
        <Plus className="h-3.5 w-3.5" />New topic
      </button>
    )
  }

  return (
    <form onSubmit={submit} aria-label="New topic" className="mx-3 mt-3 grid grid-cols-[minmax(0,14rem)_minmax(0,1fr)_auto] items-center gap-2">
      <input autoFocus aria-label="Topic path" placeholder="coding/python" value={path}
        onChange={(event) => setPath(event.target.value)} className={INPUT_CLASS} />
      <input aria-label="Topic descriptor" placeholder="One line: what this topic holds" value={descriptor}
        onChange={(event) => setDescriptor(event.target.value)} className={INPUT_CLASS} />
      <button type="submit" disabled={!path.trim() || !descriptor.trim()}
        className="rounded-md px-2 py-1 text-xs text-ink-muted transition-colors hover:text-ink disabled:opacity-40">
        Create
      </button>
    </form>
  )
}

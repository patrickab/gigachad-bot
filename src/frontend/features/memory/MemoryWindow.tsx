// The Memory window (sidebar's memory button): the host's user memory as topic tree and open topic, edited by hand.
// State and writes live in useMemoryLibrary; Esc goes back from a topic to the tree, at the tree it closes.
"use client"

import { X } from "lucide-react"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { IconButton } from "@/components/ui/IconButton"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { PageHeader, Spinner } from "@/features/memory/MemoryChrome"
import { MemoryPage } from "@/features/memory/MemoryPage"
import { Overview } from "@/features/memory/Overview"
import { useMemoryLibrary } from "@/features/memory/useMemoryLibrary"

/** The topic tree, or the open topic with its facts. */
export function MemoryWindow({ onClose }: { onClose: () => void }) {
  const { tree, topic, page, error, setError, openTopic, back, createTopic, add, update, remove, describe } = useMemoryLibrary()
  useEscapeLayer(back, topic !== null)

  let content
  if (topic) {
    content = page
      ? <MemoryPage key={topic} descriptor={page.descriptor} facts={page.facts}
          onDescribe={describe} onAdd={add} onUpdate={update} onRemove={remove} />
      : !error ? <Spinner label="Loading memory" /> : null
  } else {
    content = tree
      ? <Overview tree={tree} onOpenTopic={openTopic} onCreateTopic={createTopic} />
      : !error ? <Spinner label="Loading memory" /> : null
  }

  return (
    <FloatingWindow onClose={onClose} label="Memory" overlayClassName="z-[95]"
      panelClassName="h-auto max-h-[min(86vh,840px)] max-w-4xl bg-surface">
      <div className="flex shrink-0 items-center justify-between gap-4 px-6 pb-2 pt-5">
        {topic
          ? <PageHeader parent="Memory" current={topic} onBack={back} />
          : <h2 className="text-base font-semibold text-ink">Memory</h2>}
        <IconButton icon={X} label="Close memory" onClick={onClose} />
      </div>
      {content}
      {error && (
        <div role="alert" className="flex shrink-0 items-center justify-between gap-3 border-t border-divider/50 px-6 py-2 text-xs text-danger">
          <span>{error}</span>
          <button onClick={() => setError(null)} aria-label="Dismiss memory error" className="text-ink-muted hover:text-ink">
            <X className="h-3 w-3" />
          </button>
        </div>
      )}
    </FloatingWindow>
  )
}

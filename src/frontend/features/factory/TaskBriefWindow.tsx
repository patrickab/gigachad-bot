// A task's brief in a floating window, opened from the Pi tab's waves and the brainstorm's work list.
// - Trap: the opener's repo may not be the task's; the task's repo comes from `useTaskRepo` (`tasks.get`)
// - A task that cannot be loaded shows the factory's message, never an endless "Loading…"
// - Works with useFactoryTasks (the task and its wave's siblings), useTaskTimeline and taskBrief
"use client"

import { useEffect, useRef, useState } from "react"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { taskBrief } from "./taskBrief"
import { taskRevision } from "./TaskView"
import { useFactoryTask, useFactoryTasks, useTaskRepo } from "./useFactoryTasks"
import { useTaskTimeline } from "./useTaskTimeline"

/** Pixels one press of j or k scrolls. */
const SCROLL_STEP_PX = 80

/** The started tasks of the wave holding `taskId`, in declared order; just `taskId` when no wave holds it. */
function waveSiblings(waves: ReturnType<typeof useFactoryTasks>["waves"], taskId: string): string[] {
  const wave = waves.find((candidate) => candidate.tasks.some((task) => task.taskId === taskId))
  return wave ? wave.tasks.flatMap((task) => (task.taskId ? [task.taskId] : [])) : [taskId]
}

/** The brief of `taskId`; `loadError` is why its task cannot be loaded, shown instead of loading forever. */
function Brief({ taskId, loadError }: { taskId: string; loadError: string | null }) {
  const task = useFactoryTask(taskId)
  const timeline = useTaskTimeline(taskId, taskRevision(task), task?.running ?? false)
  if (!task) return loadError ? <ErrorText>{loadError}</ErrorText> : <p className="text-ink-faint">Loading…</p>
  return (
    <>
      {timeline.error && <ErrorText>{timeline.error}</ErrorText>}
      <LaTeXMarkdown content={taskBrief(task, timeline.entries)} />
    </>
  )
}

/**
 * A task's brief, final message and messages (`taskBrief`) in a floating window, opened from the Pi tab's waves tree.
 *
 * - Keys: j up, k down, h and l the previous and next started task of its wave, Escape closes
 * - "Open task" leaves for the full task view through `onOpenTask`, with the task's repo
 * - The task's repo comes from `tasks.get`, `repo` stands in until it answers: an opener may name its own repo for a task of another
 */
export function TaskBriefWindow({ repo, taskId, onClose, onOpenTask }: { repo: string; taskId: string; onClose: () => void; onOpenTask: (repo: string, taskId: string) => void }) {
  const location = useTaskRepo(taskId)
  const taskRepo = location.repo ?? repo
  const { waves, error: listError } = useFactoryTasks(taskRepo)
  const [shownId, setShownId] = useState(taskId)
  const scroller = useRef<HTMLDivElement>(null)
  const task = useFactoryTask(shownId)
  const siblings = waveSiblings(waves, shownId)
  const taskKey = waves.flatMap((wave) => wave.tasks).find((candidate) => candidate.taskId === shownId)?.key
  const position = siblings.indexOf(shownId)

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return
      const step = { h: -1, l: 1 }[event.key]
      const scroll = { j: -SCROLL_STEP_PX, k: SCROLL_STEP_PX }[event.key]
      if (scroll !== undefined) scroller.current?.scrollBy({ top: scroll })
      const next = step === undefined ? undefined : siblings[position + step]
      if (next !== undefined) setShownId(next)
      if (scroll !== undefined || step !== undefined) event.preventDefault()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [siblings, position])

  return (
    <FloatingWindow onClose={onClose} label="Task brief" panelClassName="max-w-3xl">
      <header className="flex items-center gap-3 border-b border-divider/50 px-6 py-3 text-sm">
        {taskKey && <span className="shrink-0 max-w-full break-all font-mono text-ink-muted">{taskKey}</span>}
        <span className="min-w-0 flex-1 truncate font-medium text-ink">{task?.title ?? shownId.slice(0, 8)}</span>
        {siblings.length > 1 && <span className="shrink-0 tabular-nums text-ink-faint">task {position + 1}/{siblings.length}</span>}
        <button type="button" onClick={() => onOpenTask(taskRepo, shownId)} className="shrink-0 rounded-lg px-2 py-1 text-ink-muted hover:bg-surface-elevated hover:text-ink">Open task</button>
      </header>
      <div ref={scroller} className="min-h-0 flex-1 overflow-y-auto scrollbar-thin">
        <article className="px-10 py-8 text-sm leading-relaxed text-ink"><Brief key={shownId} taskId={shownId} loadError={location.error ?? listError} /></article>
      </div>
      <footer className="border-t border-divider/50 px-6 py-2 text-xs text-ink-faint">j k scroll · h l task · Esc closes</footer>
    </FloatingWindow>
  )
}

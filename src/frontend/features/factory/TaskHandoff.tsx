// The coder's handoff: its last message as markdown, the changed files below with their line totals.
// - Consumes the core's `lastMessage` of the task as `text` and `useTaskReview`'s files; a file click opens the diff
// - Trap: `text` is never the timeline's last coder entry, which may be the commit message the coder was asked for
// - Cost through `formatCost` of `@/lib/domain/factory`, tokens through `./usage`
"use client"

import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { type FactoryTask, formatCost } from "@/lib/domain/factory"
import { formatUsage } from "./usage"
import type { BranchDiffFile } from "@/features/editor/diff/branchPatch"
import type { DiffStart } from "@/lib/domain/files"

/**
 * The coder's last message rendered as markdown, with the files it changed below: a file opens the diff.
 * `onShowChanges` switches the surface to the diff. `start` is what `files` are compared with: since the session start they
 * also hold what was merged in from the target.
 */
export function TaskHandoff({ task, text, files, start, onShowChanges }: {
  task: FactoryTask
  text: string
  files: readonly BranchDiffFile[]
  start: DiffStart
  onShowChanges: () => void
}) {
  const added = files.reduce((sum, file) => sum + (file.added ?? 0), 0)
  const removed = files.reduce((sum, file) => sum + (file.removed ?? 0), 0)
  return (
    <div className="h-full overflow-y-auto scrollbar-thin">
      <article aria-label="Coder handoff" className="mx-auto flex max-w-3xl flex-col gap-6 px-6 py-8">
        <div className="text-sm text-ink"><LaTeXMarkdown outline content={text} /></div>
        {files.length > 0 && (
          <section aria-label="Changed files" className="flex flex-col gap-1 text-xs">
            <div className="flex items-baseline gap-2 pb-1 text-ink-subtle">
              <span>{files.length} {files.length === 1 ? "file" : "files"} changed{start === "session" && " since the session start"}</span>
              <span className="tabular-nums text-ink-faint">+{added} −{removed}</span>
              <button type="button" onClick={onShowChanges} className="ml-auto text-ink-muted hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">View diff</button>
            </div>
            <ul className="flex flex-col">
              {files.map((file) => (
                <li key={file.path}>
                  <button type="button" onClick={onShowChanges} className="flex w-full items-baseline gap-3 rounded px-2 py-1 text-left hover:bg-surface-elevated focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
                    <span className="min-w-0 flex-1 truncate font-mono text-ink-muted">{file.path}</span>
                    <span className="shrink-0 tabular-nums text-ink-faint">+{file.added ?? 0} −{file.removed ?? 0}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}
        {task.usage && <p className="text-[11px] tabular-nums text-ink-faint">{formatUsage(task.usage)} · {formatCost(task.usage.cost)}</p>}
      </article>
    </div>
  )
}

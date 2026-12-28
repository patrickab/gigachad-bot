// Shows a thread's `!`/`!!` run in the transcript: its command, output, exit and whether the model gets the output.
// Importing this module registers it.
"use client"

import { TerminalSquare } from "lucide-react"
import { registerUiPartRenderer } from "@/features/threads/renderers"
import { SHELL_UI_PART_TOOL, shellRunOf, type ShellRun } from "@/lib/domain/threads"

function runNotes(run: ShellRun): string[] {
  const outcome = run.exitCode === null ? "timed out" : run.exitCode !== 0 ? `exit ${run.exitCode}` : null
  const contextNote = !run.context ? "not sent to the model" : run.contextPending ? "goes with the next message" : null
  return [outcome, run.truncated ? "output truncated" : null, contextNote].filter((note): note is string => note !== null)
}

function ShellOutput({ run }: { run: ShellRun }) {
  const notes = runNotes(run)
  return (
    <div className="my-1 font-mono text-xs" data-shell-run>
      <div className="flex items-center gap-1.5 text-ink-muted"><TerminalSquare size={12} aria-hidden="true" />$ {run.command}</div>
      {run.output && <pre className="mt-1 max-h-64 overflow-auto whitespace-pre-wrap text-ink-subtle">{run.output}</pre>}
      {notes.length > 0 && <p className="mt-1 font-sans text-ink-faint">{notes.join(" · ")}</p>}
    </div>
  )
}

registerUiPartRenderer(SHELL_UI_PART_TOOL, (part, next) => {
  const run = shellRunOf(part.content)
  return run ? <ShellOutput run={run} /> : next()
})

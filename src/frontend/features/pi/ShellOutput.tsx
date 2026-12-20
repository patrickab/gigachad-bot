// A thread's `!`/`!!` run in the transcript (contract pi-tab-threads, "Shell commands"), as the Pi tab showed Pi's `!` output.
// - Reads the `shell` UI-only part the backend records: `{command, output, exitCode, truncated, context, contextPending}`
// - Importing this module registers the renderer; a part without a command falls back to the caller's default rendering
"use client"

import { TerminalSquare } from "lucide-react"
import { registerUiPartRenderer } from "@/features/threads/renderers"
import { isRecord } from "@/lib/utils"

const SHELL_TOOL = "shell"

interface ShellRun {
  command: string
  output: string
  /** Null when the run was killed for its timeout. */
  exitCode: number | null
  truncated: boolean
  context: boolean
  contextPending: boolean
}

function shellRunOf(content: unknown): ShellRun | null {
  if (!isRecord(content) || typeof content.command !== "string") return null
  return {
    command: content.command,
    output: typeof content.output === "string" ? content.output : "",
    exitCode: typeof content.exitCode === "number" ? content.exitCode : null,
    truncated: content.truncated === true,
    context: content.context === true,
    contextPending: content.contextPending === true,
  }
}

/** The quiet notes under a run: how it ended when not cleanly, a cut output, and what the model gets of it. */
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

registerUiPartRenderer(SHELL_TOOL, (part, next) => {
  const run = shellRunOf(part.content)
  return run ? <ShellOutput run={run} /> : next()
})

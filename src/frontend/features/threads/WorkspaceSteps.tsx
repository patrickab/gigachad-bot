// A workspace's way into its target as a chain of steps (./mergeSteps), for desktop and phone: one line per step, opened for more.
// - A review and its fix open together, as each finding and its fix share a number: pointing at or focusing one fades every other
// - A finding shows the cheap model's title, its full text on a click; before there is a title, the full text at once
// - The merge fills a circle by its gates. A failed one waits for the user: its mark is the button that tries again
"use client"

import { Check, RotateCcw } from "lucide-react"
import { Fragment, useState, type ReactNode } from "react"
import type { ThreadWorkspace } from "@/lib/domain/threads"
import { cn } from "@/lib/utils"
import { GateList, LoadingCircle, TimeLeft } from "./WorkspaceProgress"
import { SEVERITIES, workspaceSteps, type ReviewFinding, type ReviewRound, type RoundStep, type StepState, type WorkspaceStep } from "./mergeSteps"

type FixTask = NonNullable<NonNullable<ThreadWorkspace["full_run"]>["fix_task"]>
type WorkingSession = NonNullable<ThreadWorkspace["follow_up"]>["waits_for"][number]

/** A finding by its review and its number in it. */
interface Pointed { round: number; finding: number }

interface WorkspaceStepsProps {
  threadId: string
  workspace: ThreadWorkspace
  /** Whether the session's agent works, so a fix it has not reported yet shows as under way. */
  isAgentWorking: boolean
  onRetry: () => void
  isRetrying: boolean
  /** Opens the task that repairs a failed full run; without it the task is plain text. */
  onOpenFixTask?: (taskId: string) => void
}

const STEP_INK: Record<StepState, string> = { waiting: "text-ink-subtle", running: "text-working", merging: "text-warning", done: "text-ink", failed: "text-danger" }
const SEVERITY_NAMES = { blocker: "Blocker", major: "Major", minor: "Minor" }
const OUTPUT_CLASS = "max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-md bg-surface-elevated p-2 font-mono text-[11px] text-ink"

export function WorkspaceSteps({ threadId, workspace, isAgentWorking, onRetry, isRetrying, onOpenFixTask }: WorkspaceStepsProps) {
  const [toggled, setToggled] = useState<ReadonlySet<string>>(new Set())
  const [pointed, setPointed] = useState<Pointed | null>(null)
  const steps = workspaceSteps(workspace, isAgentWorking)
  const bodyOf = (step: WorkspaceStep) => step.kind === "review" || step.kind === "fix"
    ? <RoundBody step={step} pointed={pointed} onPoint={setPointed} />
    : step.kind === "merge" ? mergeBody(workspace, threadId)
    : step.kind === "full-run" ? fullRunBody(workspace, onOpenFixTask) : null
  return (
    <ol aria-label="Steps" className="text-xs text-ink-muted">
      {steps.map((step, index) => {
        const group = "round" in step ? `round-${step.round.number}` : step.key
        const body = hasRoundBody(step) ? bodyOf(step) : null
        // What failed is why the user looks: it starts open, everything else closed
        const isOpen = body !== null && (step.state === "failed") !== toggled.has(group)
        const toggle = () => setToggled((current) => {
          const next = new Set(current)
          if (!next.delete(group)) next.add(group)
          return next
        })
        const isNow = step.state === "running" || step.state === "merging" || step.state === "failed"
        const progress = step.state === "merging" ? workspace.gate_progress ?? null : null
        const line = <>
          <span className={cn("shrink-0", STEP_INK[step.state])}>{step.name}</span>
          <span className="min-w-0 flex-1 break-words">{step.note}</span>
          <span className="shrink-0 tabular-nums text-ink-subtle">{progress ? <TimeLeft progress={progress} /> : step.took}</span>
        </>
        return (
          // The step under way stays in sight below a long review
          <li key={step.key} data-state={step.state} className={cn("relative flex gap-2.5 pb-2.5 last:pb-0", isNow && !isOpen && "sticky bottom-0 bg-surface")}>
            {index < steps.length - 1 && <span aria-hidden className="absolute bottom-0 left-[9.5px] top-[22px] w-px bg-divider" />}
            <StepNode step={step} workspace={workspace} onRetry={onRetry} isRetrying={isRetrying} />
            <div className="min-w-0 flex-1 pt-0.5">
              {body === null
                ? <p className="flex gap-2.5">{line}</p>
                : <button type="button" aria-expanded={isOpen} onClick={toggle} className="flex w-full gap-2.5 rounded text-left">{line}</button>}
              {isOpen && <div className="space-y-2 pb-1 pt-1.5">{body}</div>}
            </div>
          </li>
        )
      })}
    </ol>
  )
}

/** Whether a review or fix has more to show than its line; other steps tell by their body. */
function hasRoundBody(step: WorkspaceStep): boolean {
  if (step.kind === "review") return step.round.findings.length > 0
  return step.kind !== "fix" || step.round.fix !== null && step.round.fix !== undefined
}

const NODE_CLASS = "flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-divider"

function StepNode({ step, workspace, onRetry, isRetrying }: { step: WorkspaceStep; workspace: ThreadWorkspace; onRetry: () => void; isRetrying: boolean }) {
  switch (step.state) {
    case "merging": return <LoadingCircle progress={workspace.gate_progress ?? null} className="h-5 w-5 shrink-0" />
    case "done": return <span className={NODE_CLASS}><Check role="img" aria-label="Done" className="h-3 w-3" /></span>
    case "running": return <span className={cn(NODE_CLASS, "border-working")}><span role="img" aria-label="Running" className="h-1.5 w-1.5 rounded-full bg-working" /></span>
    case "waiting": return <span className={NODE_CLASS} />
    case "failed": return step.kind === "merge"
      ? <button
          type="button" onClick={onRetry} disabled={isRetrying} aria-label="Try the merge again"
          className="group/retry flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-danger font-medium text-danger disabled:opacity-40"
        >
          <span aria-hidden className="group-hover/retry:hidden group-focus-visible/retry:hidden">!</span>
          <RotateCcw aria-hidden className="hidden h-3 w-3 group-hover/retry:block group-focus-visible/retry:block" />
        </button>
      : <span role="img" aria-label="Failed" className={cn(NODE_CLASS, "border-danger font-medium text-danger")}>!</span>
  }
}

interface RoundBodyProps {
  step: RoundStep
  pointed: Pointed | null
  onPoint: (pointed: Pointed | null) => void
}

/** A review's findings or their fixes: the summary, then the entries by severity. */
function RoundBody({ step: { kind, round }, pointed, onPoint }: RoundBodyProps) {
  const summary = kind === "review" ? round.summary : round.fix?.summary
  const numbered = round.findings.map((finding, index) => ({ finding, number: index + 1 }))
  return <>
    {summary && <p className="break-words"><InlineCode text={summary} /></p>}
    {kind === "review" && !summary && round.is_summarizing && <p className="animate-pulse">Summarizing…</p>}
    {[...SEVERITIES, null].map((severity) => {
      const members = numbered.filter(({ finding, number }) => finding.severity === severity && (kind === "review" || outcomeOf(round, number)))
      if (members.length === 0) return null
      return <section key={severity} aria-label={severity ? SEVERITY_NAMES[severity] : "Other"}>
        {severity && <h3 className={cn("mb-1", severity === "minor" ? "text-ink-subtle" : "text-danger")}>{SEVERITY_NAMES[severity]}</h3>}
        <ul className="space-y-1.5">
          {members.map(({ finding, number }) => {
            const own = { round: round.number, finding: number }
            const isFaint = pointed !== null && (pointed.round !== own.round || pointed.finding !== own.finding)
            return <li
              key={number} data-faint={isFaint || undefined}
              onMouseEnter={() => onPoint(own)} onMouseLeave={() => onPoint(null)} onFocus={() => onPoint(own)} onBlur={() => onPoint(null)}
              className={cn("flex gap-2 transition-opacity motion-reduce:transition-none", isFaint && "opacity-40")}
            >
              <span className={cn("flex h-5 w-5 shrink-0 items-center justify-center rounded-md border tabular-nums",
                severity === "blocker" || severity === "major" ? "border-transparent bg-danger-soft text-danger" : "border-divider text-ink-muted")}>{number}</span>
              {kind === "review" ? <Finding finding={finding} /> : <Outcome round={round} number={number} />}
            </li>
          })}
        </ul>
      </section>
    })}
  </>
}

function outcomeOf(round: ReviewRound, number: number) {
  return round.fix?.outcomes.find((outcome) => outcome.finding === number)
}

function Finding({ finding: { title, text, place } }: { finding: ReviewFinding }) {
  const [isOpen, setOpen] = useState(false)
  const file = place && <span className="block break-all font-mono text-[11px] text-ink-subtle">{isOpen ? place : place.split("/").at(-1)}</span>
  if (!title) return <div className="min-w-0 flex-1 break-words pt-0.5 text-ink"><InlineCode text={text} />{file}</div>
  return (
    <button type="button" aria-expanded={isOpen} onClick={() => setOpen(!isOpen)} className="min-w-0 flex-1 break-words rounded pt-0.5 text-left text-ink">
      <InlineCode text={title} />
      {isOpen && <span className="block py-1 text-ink-muted"><InlineCode text={text} /></span>}
      {file}
    </button>
  )
}

function Outcome({ round, number }: { round: ReviewRound; number: number }) {
  const outcome = outcomeOf(round, number)
  if (!outcome) return null
  // Focusable, so the keyboard links it to its finding too
  return <p tabIndex={0} className="min-w-0 flex-1 break-words rounded pt-0.5 text-ink">
    {!outcome.is_fixed && <span className="text-warning">Rejected: </span>}<InlineCode text={outcome.note} />
  </p>
}

/** `text` with what stands in backticks as code. */
function InlineCode({ text }: { text: string }) {
  return <>{text.split(/`([^`\n]+)`/).map((part, index) => index % 2 === 1
    ? <code key={index} className="break-words font-mono text-[11px]">{part}</code>
    : <Fragment key={index}>{part}</Fragment>)}</>
}

function mergeBody({ state, gate_progress: progress, last_land: landing, conflict, follow_up: followUp }: ThreadWorkspace, threadId: string): ReactNode {
  if (state === "landing") return progress && progress.gates.length > 0 ? <GateList label="Checks" progress={progress} /> : null
  if (followUp && followUp.waits_for.length > 0) return <ul aria-label="Waits for" className="list-disc space-y-0.5 pl-4 text-ink">
    {followUp.waits_for.map((session) => <li key={session.thread_id} className="break-words">{workingSessionName(session, threadId)}</li>)}
  </ul>
  if (conflict) return <ul aria-label="Files in conflict" className="space-y-0.5 font-mono text-[11px] text-ink">
    {conflict.files.map((file) => <li key={file} className="break-all">{file}</li>)}
  </ul>
  if (!landing?.detail) return null
  return landing.ok ? <p className="break-words">{landing.detail}</p> : <pre className={OUTPUT_CLASS}>{landing.detail}</pre>
}

function workingSessionName(session: WorkingSession, shownThreadId: string): string {
  const name = session.thread_id === shownThreadId ? "This session" : session.title || "Untitled session"
  return session.is_side_question ? `${name} (side question)` : name
}

function fullRunBody({ full_run: fullRun, gate_progress: progress }: ThreadWorkspace, onOpenFixTask?: (taskId: string) => void): ReactNode {
  if (!fullRun) return null
  if (fullRun.state === "running") return progress && progress.gates.length > 0 ? <GateList label="Checks" progress={progress} /> : null
  const { failing, fix_task: fixTask } = fullRun
  if (!failing && !fixTask) return null
  return <>
    {failing && <pre className={OUTPUT_CLASS}>{failing}</pre>}
    {fixTask && <FixTaskLine task={fixTask} onOpen={onOpenFixTask} />}
  </>
}

function FixTaskLine({ task, onOpen }: { task: FixTask; onOpen?: (taskId: string) => void }) {
  return <p>Fix task: {onOpen
    ? <button type="button" onClick={() => onOpen(task.id)} className="rounded text-left break-words text-ink underline-offset-2 hover:underline">{task.title}</button>
    : <span className="text-ink">{task.title}</span>}</p>
}

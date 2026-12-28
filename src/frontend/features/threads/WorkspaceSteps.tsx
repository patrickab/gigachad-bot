// A workspace's way into its target as a chain of steps (./mergeSteps), for desktop and phone: one line per step, opened for more.
// - A review and its fix open together: pointing at or focusing a finding fades all but it, its fix and itself in other rounds
// - A finding says why the reviewer kept it open, that it waits for the user's decision, and what the user decided
// - A finding shows the cheap model's problem and implication, before there are any the first lines of its claim. A click adds the
//   whole claim, the file and the line. All of it is Markdown, numbered as list entries
// - A failed review shows its reason
// - The merge shows the session list's dot, with an arc as long as its gates are done. A failed one waits for the user: its mark is the button that tries again
"use client"

import { Check, ChevronRight, RotateCcw } from "lucide-react"
import { useState, type ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { StatusDot } from "@/components/ui/StatusDot"
import { useNowMs } from "@/hooks/useNowMs"
import { isRejecting, SEVERITIES, SEVERITY_NAMES } from "@/lib/domain/severities"
import type { ThreadWorkspace } from "@/lib/domain/threads"
import { cn } from "@/lib/utils"
import { GateList, overallShare, TimeLeft } from "./WorkspaceProgress"
import { workspaceSteps, type ReviewFinding, type RoundStep, type StepState, type WorkspaceStep } from "./mergeSteps"
import { sessionStatusMark, useSessionRows, useThreadSessionStatus } from "./threadSessions"
import { useSupervisedWork } from "./useSupervisedWork"

type FixTask = NonNullable<NonNullable<ThreadWorkspace["full_run"]>["fix_task"]>
type WorkingSession = NonNullable<ThreadWorkspace["follow_up"]>["waits_for"][number]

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
const CLOCK_MS = 1_000
const TEXT_STYLE = { fontSize: 12, color: "var(--ink)" }
const OUTPUT_CLASS = "max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-md bg-surface-elevated p-2 font-mono text-[11px] text-ink"

export function WorkspaceSteps({ threadId, workspace, isAgentWorking, onRetry, isRetrying, onOpenFixTask }: WorkspaceStepsProps) {
  const [toggled, setToggled] = useState<ReadonlySet<string>>(new Set())
  const [pointedId, setPointedId] = useState<string | null>(null)
  const steps = workspaceSteps(workspace, isAgentWorking)
  const bodyOf = (step: WorkspaceStep) => step.kind === "review" || step.kind === "fix"
    ? <RoundBody step={step} pointedId={pointedId} onPoint={setPointedId} />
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
            <StepNode threadId={threadId} step={step} workspace={workspace} onRetry={onRetry} isRetrying={isRetrying} />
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
  if (step.kind === "review") return step.round.findings.length > 0 || Boolean(step.round.failure)
  return step.kind !== "fix" || step.round.fix !== null && step.round.fix !== undefined
}

/** The dot the session list shows for this session while it merges, from the same mark. */
function MergeDot({ threadId, progress }: { threadId: string; progress: ThreadWorkspace["gate_progress"] }) {
  const { rows } = useSessionRows()
  const row = rows.find(({ key }) => key === threadId)
  const factoryWork = useSupervisedWork(row ? [row] : [])
  const mark = sessionStatusMark({ ...useThreadSessionStatus(threadId), workspaceJob: "Merging", factoryWork: row && factoryWork(row) })
  const now = useNowMs(CLOCK_MS, Boolean(progress))
  return (
    <span className="flex h-5 w-5 shrink-0 items-center justify-center">
      <StatusDot tone={mark?.tone ?? "landing"} large={row?.thread.isSupervisor} share={progress ? overallShare(progress, now) : 0} />
    </span>
  )
}

const NODE_CLASS = "flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-divider"

function StepNode({ threadId, step, workspace, onRetry, isRetrying }: { threadId: string; step: WorkspaceStep; workspace: ThreadWorkspace; onRetry: () => void; isRetrying: boolean }) {
  switch (step.state) {
    case "merging": return <MergeDot threadId={threadId} progress={workspace.gate_progress ?? null} />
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
  /** The finding pointed at, in whichever round. */
  pointedId: string | null
  onPoint: (findingId: string | null) => void
}

/** A review's findings or their fixes: the summary, then the entries by severity; of a failed review its reason. */
function RoundBody({ step: { kind, round, undecidedIds }, pointedId, onPoint }: RoundBodyProps) {
  const summary = kind === "review" ? round.summary : round.fix?.summary
  if (round.failure) return <pre className={OUTPUT_CLASS}>{round.failure}</pre>
  const numbered = round.findings.map((finding, index) => ({ finding, number: index + 1 }))
  return <>
    {summary && <Text content={summary} />}
    {kind === "review" && !summary && round.is_summarizing && <p className="animate-pulse">Summarizing…</p>}
    {SEVERITIES.map((severity) => {
      const members = numbered.filter(({ finding }) => finding.severity === severity && (kind === "review" || finding.answer !== null))
      if (members.length === 0) return null
      return <section key={severity} aria-label={SEVERITY_NAMES[severity]}>
        <h3 className={cn("mb-1", isRejecting(severity) ? "text-danger" : "text-ink-subtle")}>{SEVERITY_NAMES[severity]}</h3>
        <div className="space-y-1.5">
          {members.map(({ finding, number }) => {
            const { id } = finding
            const isFaint = pointedId !== null && pointedId !== id
            return <div
              key={id} data-finding={id} data-faint={isFaint || undefined}
              onMouseEnter={() => onPoint(id)} onMouseLeave={() => onPoint(null)} onFocus={() => onPoint(id)} onBlur={() => onPoint(null)}
              className={cn("transition-opacity motion-reduce:transition-none", isFaint && "opacity-40")}
            >
              {kind === "review" ? <Finding finding={finding} number={number} needsDecision={undecidedIds.includes(id)} /> : <Outcome finding={finding} number={number} />}
            </div>
          })}
        </div>
      </section>
    })}
  </>
}

function Finding({ finding, number, needsDecision }: { finding: ReviewFinding; number: number; needsDecision: boolean }) {
  const { problem, implications, claim, file, line } = finding
  const [isOpen, setOpen] = useState(false)
  const short = problem ? [`**Problem:** ${problem}`, implicationText(implications)] : [claim]
  const place = line ? `${file}:${line}` : file
  const details = isOpen ? [problem ? claim : "", place ? `\`${place}\`` : ""] : []
  const toggle = () => {
    // Marking text to copy it ends in a click too
    if (window.getSelection()?.isCollapsed !== false) setOpen(!isOpen)
  }
  // The whole entry takes the click, its button serves the keyboard: Markdown holds lists and paragraphs, which a button must not
  return (
    <div onClick={toggle} className="flex cursor-pointer gap-1.5">
      <div className="min-w-0 flex-1">
        <div className={cn(!problem && !isOpen && "line-clamp-2")}><Text content={listItem(number, [...short, ...details])} /></div>
        <FindingStanding finding={finding} needsDecision={needsDecision} />
      </div>
      <button
        type="button" aria-expanded={isOpen} aria-label={`Details of finding ${number}`}
        onClick={(event) => { event.stopPropagation(); setOpen(!isOpen) }}
        className="flex h-5 w-5 shrink-0 items-center justify-center rounded text-ink-subtle hover:text-ink"
      >
        <ChevronRight aria-hidden className={cn("h-3 w-3 transition-transform motion-reduce:transition-none", isOpen && "rotate-90")} />
      </button>
    </div>
  )
}

/** Why a finding is still open and the user's part in it; nothing for a new one nobody ruled on. */
function FindingStanding({ finding: { kept_open_because: keptOpenBecause, ruling }, needsDecision }: { finding: ReviewFinding; needsDecision: boolean }) {
  if (!keptOpenBecause && !needsDecision && !ruling) return null
  return (
    // Indented like the text of the list entry above
    <div className="mt-1 space-y-1 pl-[1.25em]">
      {keptOpenBecause && <Text content={`**Still open for the reviewer:** ${keptOpenBecause}`} />}
      {needsDecision && <p className="text-warning">Needs your decision: tell the agent in the chat whether to fix it</p>}
      {ruling && <Text content={`**You decided ${ruling.must_fix ? "to fix it" : "not to fix it"}:** ${ruling.reason}`} />}
    </div>
  )
}

function implicationText(implications: string[]): string {
  if (implications.length < 2) return implications.length === 0 ? "" : `**Implication:** ${implications[0]}`
  return ["**Implications:**", ...implications.map((implication) => `- ${implication}`)].join("\n")
}

const OUTCOME_LABELS = { fixed: "", rejected: "**Rejected:** ", left_open: "**Left open:** " }

function Outcome({ finding: { answer, note }, number }: { finding: ReviewFinding; number: number }) {
  const label = answer ? OUTCOME_LABELS[answer] : ""
  // Focusable, so the keyboard links it to its finding too
  return <div tabIndex={0} className="rounded"><Text content={listItem(number, [`${label}${note ?? ""}`])} /></div>
}

/** Entry `number` of a Markdown list with `blocks` as its paragraphs, empty ones left out. */
function listItem(number: number, blocks: string[]): string {
  const marker = `${number}. `
  return marker + blocks.filter(Boolean).join("\n\n").replace(/\n(?=[^\n])/g, `\n${" ".repeat(marker.length)}`)
}

/** Markdown at the popover's size; long names and paths wrap, as it is narrow. */
function Text({ content }: { content: string }) {
  return <div className="break-words [&_code]:!whitespace-normal [&_code]:break-words"><LaTeXMarkdown content={content} compact style={TEXT_STYLE} /></div>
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

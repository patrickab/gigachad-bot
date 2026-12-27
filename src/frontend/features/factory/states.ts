// What the factory screens show of a task's state. Consumes the core's task (`state`, `interrupted`, `running`),
// provides the shown state, its tone, the board columns, and the revision of a task's or wave's row, which tells when its
// details are read again; a state's words are `TASK_STATE_LABELS` of `@/lib/domain/factory`. Which actions a task takes comes
// from the core (`FactoryTask.actions`).
// - A state this frontend does not know (one the factory dropped, still stored on an old task) shows as `unknown`:
//   a neutral label and tone, in the Working column
import { RATE_LIMIT_WAIT_REASON } from "agent-factory/answers"
import type { StatusTone } from "@/components/ui/StatusDot"
import { TASK_STATE_LABELS, type FactoryBoardWave, type FactoryShownState, type FactoryTask, type FactoryTaskState } from "@/lib/domain/factory"

/**
 * The state the screens show for `task`.
 *
 * - `starting`: its session has no factory state yet, shown as "Launching session" until the agent works
 * - `interrupted`: the core reports the task interrupted (no runner lives), also before its first factory state
 */
export function shownState(task: Pick<FactoryTask, "state" | "interrupted">): FactoryShownState {
  if (task.interrupted) return "interrupted"
  return task.state === null ? "starting" : knownState(task.state)
}

/** `state` itself when this frontend knows it, else `unknown`. */
export function knownState(state: FactoryTaskState): FactoryShownState {
  return Object.hasOwn(TASK_STATE_LABELS, state) ? state : "unknown"
}

interface BoardColumn {
  id: string
  title: string
  states: readonly FactoryShownState[]
  /** Tone of the column's dot while it holds a task. */
  tone: StatusTone
}

/** States that wait on the supervisor or the user: the Waiting block at the top of Working. */
export const WAITING_STATES: readonly FactoryShownState[] = ["waiting_answer", "blocked", "interrupted"]

/** Board columns in display order, every shown state belongs to exactly one. Working holds the waiting states too, in its Waiting block. */
export const BOARD_COLUMNS: readonly BoardColumn[] = [
  { id: "working", title: "Working", states: [...WAITING_STATES, "starting", "running", "reviewing", "unknown"], tone: "active" },
  { id: "merging", title: "Merging", states: ["merging"], tone: "landing" },
  { id: "finished", title: "Finished", states: ["done", "cancelled"], tone: "done" },
]

/** States of a finished task: its diff no longer moves. */
export const FINISHED_STATES: readonly FactoryShownState[] = ["done", "cancelled"]

/** One-line status of a task: the shown state, the round once the first one started, and until when it waits for a rate limit. */
export function taskStatusLine(task: Pick<FactoryTask, "state" | "interrupted" | "round"> & Partial<Pick<FactoryTask, "reason">>): string {
  const label = TASK_STATE_LABELS[shownState(task)]
  const round = task.round ?? 0
  const line = round > 0 ? `${label} · round ${round}` : label
  const isWaitingForRateLimit = shownState(task) === "running" && task.reason?.startsWith(RATE_LIMIT_WAIT_REASON)
  return isWaitingForRateLimit ? `${line} · ${task.reason}` : line
}

/** Visual weight of a state: what is running, what is reviewed or merged, what waits on the user, what failed. */
export function statusTone(state: FactoryShownState): StatusTone {
  if (state === "starting" || state === "running") return "active"
  if (state === "reviewing" || state === "merging") return "landing"
  if (state === "waiting_answer") return "attention"
  if (state === "blocked" || state === "interrupted") return "error"
  if (state === "done") return "done"
  return "idle"
}

/** Tone of a task's dot: its state's, pulsing only while a runner holds the task. */
export function taskTone(task: Pick<FactoryTask, "state" | "interrupted" | "running">): StatusTone {
  const tone = statusTone(shownState(task))
  if (task.running) return tone === "landing" ? tone : "active"
  return tone === "active" || tone === "landing" ? "ready" : tone
}

/** What moves when the task's session grows: its state, its runner and its usage. */
export function taskRevision(task: FactoryTask | undefined): string {
  if (!task) return ""
  return `${task.state ?? ""}|${task.round ?? ""}|${task.at ?? ""}|${Number(task.running)}|${task.usage?.output ?? ""}`
}

/** What moves when a wave's work does: its stage, its runner, what it waits for, its tasks' states, its last review or merge and its usage. */
export function waveRevision(wave: FactoryBoardWave): string {
  const taskStates = wave.tasks.map((task) => task.state).join(",")
  return `${wave.stage}|${wave.reason ?? ""}|${Number(wave.running)}|${Number(wave.interrupted)}|${Number(wave.attention)}|${taskStates}|${wave.endedAt ?? ""}|${wave.usage?.output ?? ""}`
}

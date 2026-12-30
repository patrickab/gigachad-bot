// What the factory screens show of a task's state: its status line, tone and board column. Also whether a task's or wave's row moved.
import { RATE_LIMIT_WAIT_REASON } from "agent-factory/answers"
import type { StatusTone } from "@/components/ui/StatusDot"
import { TASK_STATE_LABELS, type FactoryShownState, type FactoryTask, type FactoryTaskState, type FactoryWaveRow } from "@/lib/domain/factory"

/** The state the screens show for `task`: `interrupted` before any other, `starting` until it has one. */
export function shownState(task: Pick<FactoryTask, "state" | "interrupted">): FactoryShownState {
  if (task.interrupted) return "interrupted"
  return task.state === null ? "starting" : knownState(task.state)
}

/** `unknown` for a state this frontend does not know. */
export function knownState(state: FactoryTaskState): FactoryShownState {
  return Object.hasOwn(TASK_STATE_LABELS, state) ? state : "unknown"
}

interface BoardColumn {
  id: string
  title: string
  states: readonly FactoryShownState[]
  /** While it holds a task. */
  tone: StatusTone
}

/** States that wait on the supervisor or the user. */
export const WAITING_STATES: readonly FactoryShownState[] = ["waiting_answer", "blocked", "interrupted"]

/** Board columns in display order; every shown state belongs to exactly one. */
export const BOARD_COLUMNS: readonly BoardColumn[] = [
  { id: "working", title: "Working", states: [...WAITING_STATES, "starting", "running", "reviewing", "unknown"], tone: "active" },
  { id: "merging", title: "Merging", states: ["merging"], tone: "landing" },
  { id: "finished", title: "Finished", states: ["done", "cancelled"], tone: "done" },
]

export const FINISHED_STATES: readonly FactoryShownState[] = ["done", "cancelled"]

/** The shown state, the round once the first one started, and until when the task waits for a rate limit. */
export function taskStatusLine(task: Pick<FactoryTask, "state" | "interrupted" | "round"> & Partial<Pick<FactoryTask, "reason">>): string {
  const label = TASK_STATE_LABELS[shownState(task)]
  const round = task.round ?? 0
  const line = round > 0 ? `${label} · round ${round}` : label
  const isWaitingForRateLimit = shownState(task) === "running" && task.reason?.startsWith(RATE_LIMIT_WAIT_REASON)
  return isWaitingForRateLimit ? `${line} · ${task.reason}` : line
}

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

/** Differs once the task's state, runner or usage moved, so that its details are read again. */
export function taskRevision(task: FactoryTask | undefined): string {
  if (!task) return ""
  return `${task.state ?? ""}|${task.round ?? ""}|${task.at ?? ""}|${Number(task.running)}|${task.usage?.output ?? ""}`
}

/** Differs once the wave's stage, tasks or usage moved, so that its details are read again. */
export function waveRevision(wave: FactoryWaveRow): string {
  const taskStates = wave.tasks.map((task) => task.state).join(",")
  return `${wave.stage}|${wave.reason ?? ""}|${Number(wave.running)}|${Number(wave.interrupted)}|${Number(wave.attention)}|${taskStates}|${wave.endedAt ?? ""}|${wave.usage?.output ?? ""}`
}

export { isWaveFinal, waveTone } from "./panel/waveTone"

// Which state a factory task shows, whether that one is final, and how it looks in the factory's tree.
import { isShownState, TASK_STATE_LABELS, type FactoryShownState } from "@/lib/domain/factory"
import type { StateLook, StateTone } from "./planGraph/planGraphModel"

/** The state the screens show for `task`: `interrupted` before any other, `starting` until it has one. */
export function shownState(task: { state: string | null; interrupted: boolean }): FactoryShownState {
  if (task.interrupted) return "interrupted"
  return task.state === null ? "starting" : knownState(task.state)
}

/** `unknown` for a state this frontend does not know. */
export function knownState(state: string): FactoryShownState {
  return isShownState(state) ? state : "unknown"
}

export const FINISHED_STATES: readonly FactoryShownState[] = ["done", "cancelled"]

const TREE_TONES: Record<FactoryShownState, StateTone> = {
  starting: "waiting",
  running: "running",
  reviewing: "review",
  merging: "review",
  waiting_answer: "blocked",
  blocked: "blocked",
  interrupted: "blocked",
  done: "done",
  cancelled: "quiet",
  unknown: "quiet",
}

/** A task outside a wave in the factory's tree and on an idea's page; `waiting_answer` waits for the supervisor, not the owner. */
export const taskLook = (state: FactoryShownState): StateLook => ({ label: TASK_STATE_LABELS[state], tone: TREE_TONES[state] })

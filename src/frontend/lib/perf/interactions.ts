// Times interactions from the input event to the paint of each of their steps. One per name runs at a time, for a limited time.
import { handledPressAt } from "./presses"
import { isRecording } from "./recording"
import { bufferRecord } from "./records"
import { newTrace, requestsBefore, roundMs } from "./requestTimings"
import { sizeClassOf, viewDetail } from "./view"

export type PickerKind = "sessions" | "chats" | "files" | "documents" | "tabs" | "visuals" | "other"
export type SearchKind = "sessions" | "chats" | "files" | "documents"
export type InteractionName = "app_load" | "switch_tab" | "open_session" | "return_session" | "open_chat" | "new_session" | "send"
  | "open_file" | "open_diff" | "open_plans" | "open_board" | `picker_${PickerKind}` | `search_${SearchKind}`
export type Step = "shown" | "preview" | "first" | "complete" | "ready" | "own_message" | "first_output" | "results"

interface Interaction {
  name: InteractionName
  key?: string
  trace: string
  /** On the clock of `performance.now()`, as every time here. */
  startedAt: number
  /** Steps marked so far, painted or about to be. */
  steps: Set<Step>
  /** Marked steps not recorded yet. */
  pendingSteps: number
  /** Takes no further step and ends with its pending ones. */
  isEnding: boolean
  isOwnMessagePainted: boolean
  hasHandedOutTrace: boolean
  /** Main thread time the recording itself took for it. */
  recordingMs: number
}

const TIME_LIMIT_MS = 60_000
/** A model takes its time until the first output. */
const SEND_TIME_LIMIT_MS = 10 * 60_000

const LAST_STEPS: Record<InteractionName, Step> = {
  app_load: "ready",
  switch_tab: "shown",
  open_session: "complete",
  return_session: "shown",
  open_chat: "complete",
  new_session: "ready",
  send: "first_output",
  open_file: "shown",
  open_diff: "shown",
  open_plans: "shown",
  open_board: "shown",
  picker_sessions: "preview",
  picker_chats: "preview",
  picker_files: "preview",
  picker_documents: "preview",
  picker_tabs: "preview",
  picker_visuals: "shown",
  picker_other: "shown",
  search_sessions: "results",
  search_chats: "results",
  search_files: "results",
  search_documents: "results",
}

/** In the order they started, the newest last. */
const running = new Map<InteractionName, Interaction>()

/** Those within their time limit: read `running` through here. */
function runningInteractions(): Map<InteractionName, Interaction> {
  const now = performance.now()
  for (const { name, startedAt } of running.values()) {
    const limitMs = name === "send" ? SEND_TIME_LIMIT_MS : TIME_LIMIT_MS
    if (now - startedAt > limitMs) running.delete(name)
  }
  return running
}

export function isInteractionRunning(): boolean {
  return runningInteractions().size > 0
}

function begin(name: InteractionName, startedAt: number, key?: string): Interaction {
  const interaction = {
    name, key, startedAt, trace: newTrace(), steps: new Set<Step>(), pendingSteps: 0, isEnding: false,
    isOwnMessagePainted: false, hasHandedOutTrace: false, recordingMs: 0,
  }
  // Deleted first: a name set again would keep its old place in the order
  running.delete(name)
  running.set(name, interaction)
  return interaction
}

/** Start `app_load`, which counts from the start of the navigation. */
export function startPageLoad(): void {
  if (!document.hidden) begin("app_load", 0)
}

/** Start `name` at the press being handled, else now, in place of a running one; `key` tells two targets apart. */
export function startInteraction(name: InteractionName, { key }: { key?: string } = {}): void {
  if (!isRecording() || document.hidden) return
  const calledAt = performance.now()
  const startedAt = handledPressAt() ?? calledAt
  const current = running.get(name)
  const isRepeatedCall = current?.startedAt === startedAt && current.key === key
  if (isRepeatedCall) return
  const interaction = begin(name, startedAt, key)
  interaction.recordingMs += performance.now() - calledAt
}

/** Let the running `name` mark the requests from now on, in place of one started after it. */
export function handOutTrace(name: InteractionName): void {
  const calledAt = performance.now()
  const interaction = runningInteractions().get(name)
  if (!interaction) return
  // Deleted first, it becomes the newest in the order
  running.delete(name)
  running.set(name, interaction)
  interaction.recordingMs += performance.now() - calledAt
}

/** Record `step` of a running `name` after the next paint, once; call it from an effect that committed the step's content. */
export function interactionPainted(name: InteractionName, step: Step, { key, count }: { key?: string; count?: number } = {}): void {
  const calledAt = performance.now()
  const interaction = runningInteractions().get(name)
  if (!interaction || interaction.isEnding || interaction.steps.has(step)) return
  const isOtherTarget = key !== undefined && interaction.key !== undefined && key !== interaction.key
  if (isOtherTarget) return
  interaction.steps.add(step)
  interaction.pendingSteps += 1
  requestAnimationFrame(() => setTimeout(() => recordStep(interaction, step, count)))
  interaction.recordingMs += performance.now() - calledAt
}

function recordStep(interaction: Interaction, step: Step, count?: number): void {
  const paintedAt = performance.now()
  const { name, trace, startedAt, recordingMs } = interaction
  const isDropped = runningInteractions().get(name) !== interaction
  if (isDropped) return
  interaction.pendingSteps -= 1
  const isOver = interaction.isEnding && interaction.pendingSteps === 0
  if (step === LAST_STEPS[name] || isOver) running.delete(name)
  if (step === "own_message") interaction.isOwnMessagePainted = true
  const { surface, device } = viewDetail()
  bufferRecord({
    endedAt: paintedAt,
    build: () => ({
      area: "browser.interaction",
      name: `${name}.${step}`,
      ms: roundMs(paintedAt - startedAt),
      trace,
      detail: {
        surface,
        device,
        ...(count !== undefined && { size: sizeClassOf(count) }),
        ...requestsBefore(paintedAt, trace),
        recording_ms: roundMs(recordingMs),
      },
    }),
  })
  interaction.recordingMs += performance.now() - paintedAt
}

/** End a running `name` that waits for no further step: those marked already are still recorded. */
export function endInteraction(name: InteractionName): void {
  const interaction = running.get(name)
  if (!interaction) return
  if (interaction.pendingSteps === 0) running.delete(name)
  else interaction.isEnding = true
}

/** Drop a running `name` with the steps marked but not painted yet, e.g. of a view closed before its content came. */
export function cancelInteraction(name: InteractionName): void {
  running.delete(name)
}

/** Drop all: a hidden page paints nothing. */
export function cancelAllInteractions(): void {
  running.clear()
}

/** The newest running interaction that marks requests with its trace, a `send` only until its message is painted and sent. */
export function tracingInteraction(): Interaction | undefined {
  return [...runningInteractions().values()].findLast(({ name, steps, isOwnMessagePainted, hasHandedOutTrace }) => {
    const isMessageSent = isOwnMessagePainted && hasHandedOutTrace
    // A new session's first message goes out while the last step of `new_session` waits for its paint
    return !isMessageSent && !steps.has(LAST_STEPS[name])
  })
}

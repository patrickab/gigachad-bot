// A view's hold on one agent thread: its live summary and transcript, its capabilities and the actions the user takes on it.
// What an action changes arrives as events on the thread, not as its return value.
import { useEffect, useMemo, useSyncExternalStore } from "react"
import { useLoaded } from "@/hooks/useLoaded"
import {
  ApiError, answerThreadDialog, interruptThread, putThreadModel,
  fetchThreadConfiguration, removeThreadTurn, runThreadCommand, steerThreadMessage, takeBackThreadMessage, liveThread, type LiveThread, type LiveThreadState,
  type Capability, type Json, type ModelRef, type RemoveTurnOptions,
  type PendingMessage, type TakenBackMessage, type ThreadId, type TurnId,
} from "@/lib/client"
import { noteOwnInterrupt } from "./ownInterrupts"
import { typedPrompt } from "./skillText"
import { useHarnesses } from "./threadLists"

/** The thread's configuration, not kept live: read on mount and by `readAgain`, undefined until read. */
export function useThreadConfiguration(threadId: ThreadId | null) {
  const { value: configuration, error, reload } = useLoaded(threadId, fetchThreadConfiguration)
  return { configuration, error, readAgain: reload }
}

export interface ThreadActions {
  /**
   * Stop the turn and take its waiting messages back: `returned` holds them for the composer, also when the stop failed (`error`).
   * After a stop that did not answer them, `lost` gives the messages it dropped once the thread can be read again, without their images.
   */
  interrupt: () => Promise<{ returned: TakenBackMessage[]; error: unknown; lost?: Promise<TakenBackMessage[]> }>
  /** Null when the agent already has the message. */
  takeBack: (messageId: string) => Promise<TakenBackMessage | null>
  /** Give a waiting follow-up to the running turn; false when the agent already has it. */
  steerNow: (messageId: string) => Promise<boolean>
  setModel: (model: ModelRef) => Promise<void>
  command: (name: string, args: string) => Promise<void>
  answerDialog: (dialogId: string, answer: Json) => Promise<void>
  /** Remove `turn` and every later turn; answers them, oldest first. The thread is up to date once it resolves. */
  removeTurn: (turn: TurnId, opts?: RemoveTurnOptions) => Promise<TurnId[]>
}

/** 404: the agent has read the message; 409: the harness has taken it, but its agent has not read it yet. */
const TAKEN_STATUSES = [404, 409]

async function unlessTaken<T>(change: Promise<T>, taken: T): Promise<T> {
  try {
    return await change
  } catch (reason) {
    if (reason instanceof ApiError && TAKEN_STATUSES.includes(reason.status)) return taken
    throw reason
  }
}

/** Shown with the messages of `lost`: the browser's copy of a waiting message does not tell whether it had images. */
export const LOST_IMAGES_NOTICE = "Messages that were waiting when you stopped are back in the message box; any images they had were not restored."

/** Once the thread is read again, however long that takes: those of `waiting` it neither lists as waiting nor surely holds as sent. */
async function lostMessages(live: LiveThread, waiting: readonly PendingMessage[]): Promise<TakenBackMessage[]> {
  const releases = [live.attach()]
  await live.reread()
  await new Promise<void>((resolve) => {
    const resolveOnceRead = () => { if (live.store.get().isLoaded || live.store.get().isMissing) resolve() }
    releases.push(live.store.subscribe(resolveOnceRead))
    resolveOnceRead()
  })
  const { pending, transcript, itemTimes } = live.store.get().thread
  releases.forEach((release) => release())
  const sent = transcript.items.filter((item) => item.kind === "user")
  const isLost = ({ id, text, at }: PendingMessage) => {
    if (pending.some((message) => message.id === id)) return false
    const index = sent.findIndex((item) => (itemTimes.get(item.itemId) ?? "") >= at && typedPrompt(item.text) === typedPrompt(text))
    if (index >= 0) sent.splice(index, 1) // it stands for one message only
    return index < 0
  }
  return waiting.filter(isLost).map(({ text }) => ({ text, images: [] }))
}

async function interrupt(threadId: string, live: LiveThread): ReturnType<ThreadActions["interrupt"]> {
  const waiting = live.store.get().thread.pending
  const withoutMessages = (error: unknown) => ({ returned: [], error, ...(waiting.length > 0 && { lost: lostMessages(live, waiting) }) })
  noteOwnInterrupt(threadId)
  try {
    const interruption = await interruptThread(threadId)
    if (interruption === undefined) return withoutMessages(null)
    const { returned, failure } = interruption
    return { returned, error: failure === null ? null : new Error(failure) }
  } catch (error) {
    return withoutMessages(error)
  } finally {
    noteOwnInterrupt(threadId) // again: the stop may have waited for a long tool call
  }
}

function threadActions(threadId: string, live: LiveThread): ThreadActions {
  return {
    interrupt: () => interrupt(threadId, live),
    takeBack: (messageId) => unlessTaken(takeBackThreadMessage(threadId, messageId), null),
    steerNow: (messageId) => unlessTaken(steerThreadMessage(threadId, messageId).then(() => true), false),
    setModel: (model) => putThreadModel(threadId, model),
    command: (name, args) => runThreadCommand(threadId, name, args),
    answerDialog: (dialogId, answer) => answerThreadDialog(threadId, dialogId, answer),
    removeTurn: async (turn, opts = {}) => {
      const droppedTurns = await removeThreadTurn(threadId, turn, opts)
      await live.reread() // the engine announces no removed items
      return droppedTurns
    },
  }
}

/**
 * Hold `threadId` live while mounted and re-render only when what `select` picks of its state changes.
 *
 * `select` answers a field of the state or a primitive derived from it, never a new object.
 */
export function useThreadSelector<T>(threadId: string, select: (state: LiveThreadState) => T): T {
  const live = liveThread(threadId)
  useEffect(() => live.attach(), [live])
  const selectCurrent = () => select(live.store.get())
  return useSyncExternalStore(live.store.subscribe, selectCurrent, selectCurrent)
}

const selectEarlier = (state: LiveThreadState) => state.thread.earlier

/** Load the rest of the transcript in the background while `isShown`; answers whether some of it is still missing. */
export function useWholeTranscript(threadId: string, isShown = true): boolean {
  const earlier = useThreadSelector(threadId, selectEarlier)
  useEffect(() => earlier && isShown ? liveThread(threadId).loadInBackground() : undefined, [threadId, earlier, isShown])
  return earlier !== null
}

export function useThreadActions(threadId: string): ThreadActions {
  const live = liveThread(threadId)
  return useMemo(() => threadActions(threadId, live), [threadId, live])
}

const NO_CAPABILITIES: ReadonlySet<Capability> = new Set()
const harnessIdOf = (state: LiveThreadState) => state.summary?.harness

/** What the thread's harness can do, empty until known. Features gate on it, never on a harness name. */
export function useThreadCapabilities(threadId: string): ReadonlySet<Capability> {
  const harnessId = useThreadSelector(threadId, harnessIdOf)
  const harnesses = useHarnesses()
  return useMemo(() => {
    const harness = harnesses.find(({ id }) => id === harnessId)
    return harness ? new Set(harness.capabilities as Capability[]) : NO_CAPABILITIES
  }, [harnesses, harnessId])
}

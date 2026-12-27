// A view's hold on one agent thread: its live summary and transcript, its capabilities and the actions the user takes on it.
// What an action changes arrives as events on the thread, not as its return value.
import { useEffect, useMemo, useSyncExternalStore } from "react"
import { useLoaded } from "@/hooks/useLoaded"
import {
  ApiError, answerThreadDialog, archiveThread, forkListedThread, interruptThread, pinThread, putThreadModel,
  fetchThreadConfiguration, removeThreadTurn, runThreadCommand, sendToThread, steerThreadMessage, takeBackThreadMessage, liveThread, type LiveThread, type LiveThreadState,
  type Capability, type CheckpointId, type Json, type ModelRef, type OutgoingImage, type RemoveTurnOptions, type SendMode, type ThreadSummary,
  type PendingMessage, type TakenBackMessage, type ThreadId, type TurnId,
} from "@/lib/client"
import { useHarnesses } from "./threadLists"

/** The thread's configuration, not kept live: read on mount and by `readAgain`, undefined until read. */
export function useThreadConfiguration(threadId: ThreadId | null) {
  const { value: configuration, error, reload } = useLoaded(threadId, fetchThreadConfiguration)
  return { configuration, error, readAgain: reload }
}

export interface ThreadActions {
  send: (text: string, images?: OutgoingImage[], mode?: SendMode) => Promise<void>
  /** Stop the turn and take its waiting messages back: `returned` holds them for the composer, also when the stop failed (`error`). */
  interrupt: () => Promise<{ returned: TakenBackMessage[]; error: unknown }>
  /** Null when the agent already has the message. */
  takeBack: (messageId: string) => Promise<TakenBackMessage | null>
  /** Give a waiting follow-up to the running turn; false when the agent already has it. */
  steerNow: (messageId: string) => Promise<boolean>
  setModel: (model: ModelRef) => Promise<void>
  command: (name: string, args: string) => Promise<void>
  answerDialog: (dialogId: string, answer: Json) => Promise<void>
  pin: (pinned: boolean) => Promise<void>
  archive: (archived: boolean) => Promise<void>
  /** A new thread holding the transcript up to the checkpoint. */
  fork: (checkpointId: CheckpointId) => Promise<ThreadSummary>
  /** Remove `turn` and every later turn; answers them, oldest first. The thread is up to date once it resolves. */
  removeTurn: (turn: TurnId, opts?: RemoveTurnOptions) => Promise<TurnId[]>
}

/** Status of a message its agent has read. */
const READ_STATUS = 404
/** Status of a message the harness has taken, but its agent has not read yet. */
const BEING_TAKEN_STATUS = 409
const TAKEN_STATUSES = [READ_STATUS, BEING_TAKEN_STATUS]

async function unlessTaken<T>(change: Promise<T>, taken: T): Promise<T> {
  try {
    return await change
  } catch (reason) {
    if (reason instanceof ApiError && TAKEN_STATUSES.includes(reason.status)) return taken
    throw reason
  }
}

async function interruptKeepingPending(threadId: string, pending: readonly PendingMessage[]): ReturnType<ThreadActions["interrupt"]> {
  const attempts = await Promise.all(pending.map(async ({ id, text }) => {
    try {
      return { taken: await takeBackThreadMessage(threadId, id), copy: null }
    } catch (reason) {
      if (reason instanceof ApiError && reason.status === READ_STATUS) return { taken: null, copy: null }
      // The interrupt drops an unread message, so its text is kept; one read just before the stop is then there twice
      return { taken: null, copy: { text, images: [] } }
    }
  }))
  let error: unknown = null
  await interruptThread(threadId).catch((reason: unknown) => { error = reason })
  const returned = attempts.map(({ taken, copy }) => taken ?? (error === null ? copy : null))
  return { returned: returned.filter((message) => message !== null), error }
}

function threadActions(threadId: string, live: LiveThread): ThreadActions {
  return {
    send: (text, images = [], mode = "prompt") => sendToThread(threadId, text, images, mode),
    interrupt: () => interruptKeepingPending(threadId, live.store.get().thread.pending),
    takeBack: (messageId) => unlessTaken(takeBackThreadMessage(threadId, messageId), null),
    steerNow: (messageId) => unlessTaken(steerThreadMessage(threadId, messageId).then(() => true), false),
    setModel: (model) => putThreadModel(threadId, model),
    command: (name, args) => runThreadCommand(threadId, name, args),
    answerDialog: (dialogId, answer) => answerThreadDialog(threadId, dialogId, answer),
    pin: (pinned) => pinThread(threadId, pinned),
    archive: (archived) => archiveThread(threadId, archived),
    fork: (checkpointId) => forkListedThread(threadId, checkpointId),
    removeTurn: async (turn, opts = {}) => {
      const droppedTurns = await removeThreadTurn(threadId, turn, opts)
      if (!opts.dryRun) await live.reread() // the engine announces no removed items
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

const wholeState = (state: LiveThreadState) => state

/** Hold `threadId` live while mounted; re-renders on every change of the thread. `summary` is null until first read. */
export function useThread(threadId: string) {
  const state = useThreadSelector(threadId, wholeState)
  const actions = useThreadActions(threadId)
  return {
    summary: state.summary,
    transcript: state.thread.transcript,
    contextUsage: state.thread.contextUsage,
    isLoaded: state.isLoaded,
    connection: state.connection,
    error: state.error,
    actions,
  }
}

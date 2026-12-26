// A view's hold on one agent thread: its live summary and transcript (`@/lib/client`'s `state/liveThread.ts`) plus the actions the user takes on it.
// Every action is one call of `@/lib/client`'s `api/threads.ts`; the result arrives as events on the thread, not as a return value.
// Exceptions: a non-dry `removeTurn` re-reads the thread itself (the engine emits no item removal), `fork`
// answers the new thread, `removeTurn` the turns it drops.
// - `useThreadCapabilities` is what features gate on, never a harness name: the thread's harness's set from the catalog
// - `useThreadSelector` reads one part of the live state: a view's chrome (header, composer) that reads only its status and
//   summary does not re-render per streamed delta, only the part that reads the transcript does
// - `useThreadConfiguration` is no live state: no event tells that an agent's issues changed, so a view reads them when it shows them
import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react"
import { useLoaded } from "@/hooks/useLoaded"
import {
  ApiError, answerThreadDialog, archiveThread, forkListedThread, interruptThread, pinThread, putThreadModel,
  fetchThreadConfiguration, removeThreadTurn, runThreadCommand, sendToThread, steerThreadMessage, takeBackThreadMessage, liveThread, type LiveThread, type LiveThreadState,
  type Capability, type CheckpointId, type Json, type ModelRef, type OutgoingImage, type RemoveTurnOptions, type SendMode, type ThreadSummary,
  type PendingMessage, type TakenBackMessage, type ThreadId, type TurnId,
} from "@/lib/client"
import { useHarnesses } from "./threadLists"

/** A new function per call, as `useLoaded` reads again for a new one. */
const newConfigurationRead = () => (threadId: ThreadId) => fetchThreadConfiguration(threadId)

/** The thread's configuration, read on mount and by `readAgain`; undefined meanwhile, after a failure and for a null id. */
export function useThreadConfiguration(threadId: ThreadId | null) {
  const [read, setRead] = useState(newConfigurationRead)
  const { value: configuration, error } = useLoaded(threadId, read)
  const readAgain = useCallback(() => setRead(newConfigurationRead), [])
  return { configuration, error, readAgain }
}

export interface ThreadActions {
  send: (text: string, images?: OutgoingImage[], mode?: SendMode) => Promise<void>
  /**
   * Stop the turn. An interrupt drops the waiting messages, so they are taken off the queue first: `returned` holds
   * them for the composer, also when the interrupt failed (`error`).
   */
  interrupt: () => Promise<{ returned: TakenBackMessage[]; error: unknown }>
  /** Take a waiting message off the queue: its content, null when the agent already has it. */
  takeBack: (messageId: string) => Promise<TakenBackMessage | null>
  /** Give a waiting follow-up to the running turn; false when it is no longer waiting. */
  steerNow: (messageId: string) => Promise<boolean>
  setModel: (model: ModelRef) => Promise<void>
  command: (name: string, args: string) => Promise<void>
  answerDialog: (dialogId: string, answer: Json) => Promise<void>
  pin: (pinned: boolean) => Promise<void>
  archive: (archived: boolean) => Promise<void>
  /** A new thread holding the transcript up to the checkpoint. */
  fork: (checkpointId: CheckpointId) => Promise<ThreadSummary>
  /** Remove `turn` and every later turn; answers them, oldest first. A non-dry run resolves once re-read. */
  removeTurn: (turn: TurnId, opts?: RemoveTurnOptions) => Promise<TurnId[]>
}

/** The harness has the message, but its agent did not read it yet. */
const BEING_TAKEN = 409
/** Not found: the agent has it. */
const TAKEN_STATUSES = [404, BEING_TAKEN]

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
      if (reason instanceof ApiError && reason.status !== BEING_TAKEN && TAKEN_STATUSES.includes(reason.status)) return { taken: null, copy: null }
      // Unread, and dropped by the interrupt: the text is what is left of it. Read just before the stop, it is there twice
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
      if (!opts.dryRun) await live.reread()
      return droppedTurns
    },
  }
}

/**
 * Hold `threadId` live while mounted and read what `select` picks of its state; re-renders only when the pick changes (`Object.is`).
 *
 * `select` must answer the same value for an unchanged state: a field of it, or a primitive derived from it, never a new object.
 */
export function useThreadSelector<T>(threadId: string, select: (state: LiveThreadState) => T): T {
  const live = liveThread(threadId)
  useEffect(() => live.attach(), [live])
  const selectCurrent = () => select(live.store.get())
  return useSyncExternalStore(live.store.subscribe, selectCurrent, selectCurrent)
}

const selectEarlier = (state: LiveThreadState) => state.thread.earlier

/** Load the rest of the transcript in the background while `isShown`, again after each reload; whether some of it is still missing. */
export function useWholeTranscript(threadId: string, isShown = true): boolean {
  const earlier = useThreadSelector(threadId, selectEarlier)
  useEffect(() => earlier && isShown ? liveThread(threadId).loadInBackground() : undefined, [threadId, earlier, isShown])
  return earlier !== null
}

/** The actions on `threadId`, stable for the thread. */
export function useThreadActions(threadId: string): ThreadActions {
  const live = liveThread(threadId)
  return useMemo(() => threadActions(threadId, live), [threadId, live])
}

const NO_CAPABILITIES: ReadonlySet<Capability> = new Set()
const harnessIdOf = (state: LiveThreadState) => state.summary?.harness

/** The capabilities of the thread's harness; empty until both the harness catalog and the thread's summary are read. */
export function useThreadCapabilities(threadId: string): ReadonlySet<Capability> {
  const harnessId = useThreadSelector(threadId, harnessIdOf)
  const harnesses = useHarnesses()
  return useMemo(() => {
    const harness = harnesses.find(({ id }) => id === harnessId)
    return harness ? new Set(harness.capabilities as Capability[]) : NO_CAPABILITIES
  }, [harnesses, harnessId])
}

const wholeState = (state: LiveThreadState) => state

/** Hold `threadId` live while mounted. `summary` is null until the first read answers. Re-renders on every change of the thread. */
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

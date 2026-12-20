// A view's hold on one agent thread: its live summary and transcript (`@/lib/client`'s `state/liveThread.ts`) plus the actions the user takes on it.
// Every action is one call of `@/lib/client`'s `api/threads.ts`; the result arrives as events on the thread, not as a return value.
// Exceptions: `rewind` and a non-dry `removeTurn` re-read the thread themselves (the engine emits no item removal), `fork`
// answers the new thread, `removeTurn` the turns it drops.
// - `useThreadCapabilities` is what features gate on, never a harness name: the thread's harness's set from the catalog
// - `useThreadSelector` reads one part of the live state: a view's chrome (header, composer) that reads only its status and
//   summary does not re-render per streamed delta, only the part that reads the transcript does
import { useEffect, useMemo, useSyncExternalStore } from "react"
import {
  answerThreadDialog, archiveThread, forkListedThread, injectThreadContext, interruptThread, pinThread, putThreadModel,
  removeThreadTurn, rewindThread, runThreadCommand, sendToThread, liveThread, type LiveThread, type LiveThreadState,
  type Capability, type CheckpointId, type Json, type ModelRef, type OutgoingImage, type RemoveTurnOptions, type SendMode, type ThreadSummary,
  type TurnId,
} from "@/lib/client"
import { useHarnesses } from "./threadLists"

export interface ThreadActions {
  send: (text: string, images?: OutgoingImage[], mode?: SendMode) => Promise<void>
  interrupt: () => Promise<void>
  setModel: (model: ModelRef) => Promise<void>
  command: (name: string, args: string) => Promise<void>
  answerDialog: (dialogId: string, answer: Json) => Promise<void>
  /** Context the next turn sees, not a user message (workbench file state, diff comments). */
  injectContext: (text: string) => Promise<void>
  pin: (pinned: boolean) => Promise<void>
  archive: (archived: boolean) => Promise<void>
  /** Drop every turn after the checkpoint's, with `restoreFiles` its file changes too; resolves once re-read. */
  rewind: (checkpointId: CheckpointId, restoreFiles: boolean) => Promise<void>
  /** A new thread holding the transcript up to the checkpoint. */
  fork: (checkpointId: CheckpointId) => Promise<ThreadSummary>
  /** Remove `turn` and every later turn; answers them, oldest first. A non-dry run resolves once re-read. */
  removeTurn: (turn: TurnId, opts?: RemoveTurnOptions) => Promise<TurnId[]>
}

function threadActions(threadId: string, live: LiveThread): ThreadActions {
  return {
    send: (text, images = [], mode = "prompt") => sendToThread(threadId, text, images, mode),
    interrupt: () => interruptThread(threadId),
    setModel: (model) => putThreadModel(threadId, model),
    command: (name, args) => runThreadCommand(threadId, name, args),
    answerDialog: (dialogId, answer) => answerThreadDialog(threadId, dialogId, answer),
    injectContext: (text) => injectThreadContext(threadId, text),
    pin: (pinned) => pinThread(threadId, pinned),
    archive: (archived) => archiveThread(threadId, archived),
    rewind: async (checkpointId, restoreFiles) => {
      await rewindThread(threadId, checkpointId, restoreFiles)
      await live.reread()
    },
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

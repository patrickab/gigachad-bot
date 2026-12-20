// One agent thread's live state on the shared socket (`threadSocket.ts`): summary, transcript, context usage, connection.
// - Holders count: the first `attach` subscribes, the last release unsubscribes and empties the state; the object itself
//   stays registered, so a view that keeps it across a remount and a newcomer share one subscriber
// - A reload (first subscribe, resync, reconnect without cursor, `reread`) reads summary, items and checkpoints; events
//   arriving meanwhile are held and applied after them, replacing items by id, so nothing is lost or doubled
// - Checkpoints are read again after each applied `turn.ended`, so the finished turn's items get their `checkpointId`;
//   a harness without checkpoints answers 409 and the thread has none
// - The engine emits no item removal: after a rewind the caller `reread`s, which drops the rewound turns
// - Streamed events are applied in one batch per display frame (a burst of deltas renders once), timed by the platform
// - An imported thread's history (`/history`, contract imported-threads) is read once, on the first reload whose summary
//   has `imported`, and kept in front of the items of every later reload: it never changes after the import
// - UI-only parts (`/ui-parts`) are read beside every reload and again on `ui_parts_changed`; the last read is placed
//   among the items of every later reload and event batch, so a part never waits for its tool call's re-read
// - `connection` is the layer's connection state of the socket, `reconnecting` while the socket retries this thread alone;
//   a subscription's `error` frame shows in `error` until the next summary or reload read answers
// - Views hold it through `useThread`
import { ApiError, fetchThread, fetchThreadCheckpoints, fetchThreadHistory, fetchThreadItems, fetchThreadUiParts } from "../api"
import type { Checkpoint, EngineEvent, ThreadItem, ThreadSummary, UiPart } from "@/lib/domain/threads"
import { createStore, type Store } from "@/lib/store"
import { scheduleFrame } from "../setup"
import type { ConnectionState } from "../streams/connection"
import { subscribeThread } from "../streams/threadSocket"
import { applyThreadEvents, emptyThreadState, loadThreadState, withCheckpoints, withUiParts } from "./transcript"
import type { ThreadState } from "./threadTypes"

export interface LiveThreadState {
  summary: ThreadSummary | null
  thread: ThreadState
  /** Summary and items of the current subscription are read. */
  isLoaded: boolean
  /** Counts the loads and applied `turn.ended` events: what reads derived from the thread (usage) re-read on. */
  revision: number
  connection: ConnectionState
  error: string | null
}

export interface LiveThread {
  store: Store<LiveThreadState>
  /** Hold the thread live; returns the release. */
  attach: () => () => void
  /** Read summary, items and checkpoints again while held; resolves once read (or failed into `error`). */
  reread: () => Promise<void>
}

/** The engine's answer for a capability the thread's harness lacks (contract threads-http-api). */
const CAPABILITY_UNSUPPORTED_STATUS = 409

const liveThreads = new Map<string, LiveThread>()

/** The thread's live state, shared by every view of it. */
export function liveThread(threadId: string): LiveThread {
  let live = liveThreads.get(threadId)
  if (!live) {
    live = createLiveThread(threadId)
    liveThreads.set(threadId, live)
  }
  return live
}

/**
 * Show `summary` for its thread until the first read answers, when none is read yet.
 *
 * A thread just created or forked answers with its summary: seeding it lets the thread's first view show its model and thinking at
 * once instead of an empty top bar that fills only once the subscription read the thread.
 */
export function seedThreadSummary(summary: ThreadSummary): void {
  const { store } = liveThread(summary.threadId)
  if (store.get().summary === null) store.set({ ...store.get(), summary })
}

function initialState(): LiveThreadState {
  return { summary: null, thread: emptyThreadState(), isLoaded: false, revision: 0, connection: "connecting", error: null }
}

/** The thread's checkpoints; none when its harness has no checkpoint capability. */
async function readCheckpoints(threadId: string): Promise<Checkpoint[]> {
  try {
    return await fetchThreadCheckpoints(threadId)
  } catch (error) {
    const isUnsupported = error instanceof ApiError && error.status === CAPABILITY_UNSUPPORTED_STATUS
    if (isUnsupported) return []
    throw error
  }
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function createLiveThread(threadId: string): LiveThread {
  const store = createStore<LiveThreadState>(initialState())
  let holders = 0
  let unsubscribe: (() => void) | null = null
  /** Counts reloads, summary and checkpoint reads: an answer of an outdated one is dropped. */
  let reloadGeneration = 0
  let summaryGeneration = 0
  let checkpointGeneration = 0
  let uiPartsGeneration = 0
  /** The last read UI-only parts, kept across reloads until a newer read answers. */
  let uiParts: UiPart[] = []
  let pendingEvents: EngineEvent[] = []
  /** `error` holds the socket's failure of this thread's subscription, cleared once the thread reads again. */
  let hasStreamError = false
  let cancelFlush: (() => void) | null = null
  /** The imported history once read; a failed read is forgotten, so the next reload retries it. */
  let history: Promise<ThreadItem[]> | null = null

  const historyOf = (summary: ThreadSummary): Promise<ThreadItem[]> => {
    if (!summary.imported) return Promise.resolve([])
    history ??= fetchThreadHistory(threadId).then(({ items }) => items)
    history.catch(() => { history = null })
    return history
  }

  const update = (patch: Partial<LiveThreadState>) => store.set({ ...store.get(), ...patch })

  const flush = () => {
    cancelFlush?.()
    cancelFlush = null
    if (!store.get().isLoaded || pendingEvents.length === 0) return
    const events = pendingEvents
    pendingEvents = []
    const hasTurnEnded = events.some((event) => event.type === "turn.ended")
    update({ thread: applyThreadEvents(store.get().thread, threadId, events), ...(hasTurnEnded && { revision: store.get().revision + 1 }) })
    if (hasTurnEnded) refreshCheckpoints()
  }

  const readThread = async () => {
    const [summary, items, checkpoints] = await Promise.all([
      fetchThread(threadId), fetchThreadItems(threadId), readCheckpoints(threadId),
    ])
    const historyItems = await historyOf(summary)
    return { summary, thread: loadThreadState(threadId, items, summary.status, checkpoints, historyItems) }
  }

  const reload = (): Promise<void> => {
    const generation = ++reloadGeneration
    checkpointGeneration += 1
    pendingEvents = []
    cancelFlush?.()
    cancelFlush = null
    update({ isLoaded: false })
    refreshUiParts()
    return readThread().then(
      ({ summary, thread }) => {
        if (generation !== reloadGeneration) return
        hasStreamError = false
        update({ summary, thread: withUiParts(thread, threadId, uiParts), isLoaded: true, revision: store.get().revision + 1, error: null })
        flush()
      },
      (error: unknown) => {
        if (generation !== reloadGeneration) return
        update({ error: messageOf(error) })
      },
    )
  }

  const refreshSummary = () => {
    const generation = ++summaryGeneration
    fetchThread(threadId).then(
      (summary) => {
        if (generation !== summaryGeneration) return
        // The socket resubscribes after a stream error and re-reads the summary: an answer means the thread is reachable again
        const clearedError = hasStreamError ? { error: null } : {}
        hasStreamError = false
        update({ summary, ...clearedError })
      },
      (error: unknown) => { if (generation === summaryGeneration) update({ error: messageOf(error) }) },
    )
  }

  const refreshCheckpoints = () => {
    const generation = ++checkpointGeneration
    readCheckpoints(threadId).then(
      (checkpoints) => {
        if (generation !== checkpointGeneration) return
        update({ thread: withCheckpoints(store.get().thread, threadId, checkpoints) })
      },
      (error: unknown) => { if (generation === checkpointGeneration) update({ error: messageOf(error) }) },
    )
  }

  const refreshUiParts = () => {
    const generation = ++uiPartsGeneration
    fetchThreadUiParts(threadId).then(
      (parts) => {
        if (generation !== uiPartsGeneration) return
        uiParts = parts
        update({ thread: withUiParts(store.get().thread, threadId, parts) })
      },
      (error: unknown) => { if (generation === uiPartsGeneration) update({ error: messageOf(error) }) },
    )
  }

  const subscribe = () => subscribeThread(threadId, {
    onEvent: (event) => {
      pendingEvents.push(event)
      if (store.get().isLoaded) cancelFlush ??= scheduleFrame(flush)
    },
    onReload: reload,
    onSummaryChanged: refreshSummary,
    onUiPartsChanged: refreshUiParts,
    onError: (_status, message) => {
      hasStreamError = true
      update({ error: message })
    },
    onConnection: (connection) => update({ connection }),
  })

  const release = () => {
    holders -= 1
    if (holders > 0) return
    unsubscribe?.()
    unsubscribe = null
    reloadGeneration += 1
    summaryGeneration += 1
    checkpointGeneration += 1
    uiPartsGeneration += 1
    uiParts = []
    pendingEvents = []
    hasStreamError = false
    cancelFlush?.()
    cancelFlush = null
    store.set(initialState())
  }

  return {
    store,
    attach: () => {
      holders += 1
      if (holders === 1) unsubscribe = subscribe()
      let isHeld = true
      return () => {
        if (!isHeld) return
        isHeld = false
        release()
      }
    },
    reread: () => holders > 0 ? reload() : Promise.resolve(),
  }
}

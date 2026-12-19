// One agent thread's live state on the shared socket (`threadSocket.ts`): summary, transcript, context usage, connection.
// - Holders count: the first `attach` subscribes, the last release unsubscribes and empties the state; the object itself
//   stays registered, so a view that keeps it across a remount and a newcomer share one subscriber
// - A reload (first subscribe, resync, reconnect without cursor) reads summary and items; events arriving meanwhile are
//   held and applied after them, replacing items by id, so nothing is lost or doubled
// - Streamed events are applied in one batch per display frame (a burst of deltas renders once)
// - An imported thread's history (`/history`, contract imported-threads) is read once, on the first reload whose summary
//   has `imported`, and kept in front of the items of every later reload: it never changes after the import
// - Views hold it through `useThread`
import { fetchThread, fetchThreadHistory, fetchThreadItems } from "@/lib/backend/api"
import type { EngineEvent, ThreadItem, ThreadSummary } from "@/lib/domain/threads"
import { createStore, type Store } from "@/lib/store"
import { subscribeThread, type SocketStatus } from "./threadSocket"
import { applyThreadEvents, emptyThreadState, loadThreadState } from "./transcript"
import type { ThreadState } from "./types"

export interface LiveThreadState {
  summary: ThreadSummary | null
  thread: ThreadState
  /** Summary and items of the current subscription are read. */
  isLoaded: boolean
  connection: SocketStatus
  error: string | null
}

export interface LiveThread {
  store: Store<LiveThreadState>
  /** Hold the thread live; returns the release. */
  attach: () => () => void
}

/** Delay of a batch while the page is hidden: `requestAnimationFrame` stalls there. */
const HIDDEN_FLUSH_MS = 50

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

function initialState(): LiveThreadState {
  return { summary: null, thread: emptyThreadState(), isLoaded: false, connection: { kind: "connecting" }, error: null }
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** Next animation frame while the page is visible, else a short timer. Returns the cancel. */
function scheduleAtDisplayRate(flush: () => void): () => void {
  if (typeof document !== "undefined" && !document.hidden && typeof requestAnimationFrame === "function") {
    const frame = requestAnimationFrame(flush)
    return () => cancelAnimationFrame(frame)
  }
  const timer = setTimeout(flush, HIDDEN_FLUSH_MS)
  return () => clearTimeout(timer)
}

function createLiveThread(threadId: string): LiveThread {
  const store = createStore<LiveThreadState>(initialState())
  let holders = 0
  let unsubscribe: (() => void) | null = null
  /** Counts reloads and summary reads: an answer of an outdated one is dropped. */
  let reloadGeneration = 0
  let summaryGeneration = 0
  let pendingEvents: EngineEvent[] = []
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
    update({ thread: applyThreadEvents(store.get().thread, threadId, events) })
  }

  const readThread = async () => {
    const [summary, items] = await Promise.all([fetchThread(threadId), fetchThreadItems(threadId)])
    const historyItems = await historyOf(summary)
    return { summary, thread: loadThreadState(threadId, items, summary.status, historyItems) }
  }

  const reload = () => {
    const generation = ++reloadGeneration
    pendingEvents = []
    cancelFlush?.()
    cancelFlush = null
    update({ isLoaded: false })
    readThread().then(
      ({ summary, thread }) => {
        if (generation !== reloadGeneration) return
        update({ summary, thread, isLoaded: true, error: null })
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
      (summary) => { if (generation === summaryGeneration) update({ summary }) },
      (error: unknown) => { if (generation === summaryGeneration) update({ error: messageOf(error) }) },
    )
  }

  const subscribe = () => subscribeThread(threadId, {
    onEvent: (event) => {
      pendingEvents.push(event)
      if (store.get().isLoaded) cancelFlush ??= scheduleAtDisplayRate(flush)
    },
    onReload: reload,
    onSummaryChanged: refreshSummary,
    onError: (_status, message) => update({ error: message }),
    onStatus: (connection) => update({ connection }),
  })

  const release = () => {
    holders -= 1
    if (holders > 0) return
    unsubscribe?.()
    unsubscribe = null
    reloadGeneration += 1
    summaryGeneration += 1
    pendingEvents = []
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
  }
}

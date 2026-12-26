// One agent thread's live state on the shared socket (`threadSocket.ts`): summary, transcript, context usage, connection.
// - Holders count: the first `attach` subscribes. After the last release a loaded thread rests: it stays subscribed for
//   `RESTING_THREAD_MS`, at most `MAX_RESTING_THREADS` of them, so going back to it shows it without a read. Then, or once it
//   would have to read again, it unsubscribes and empties its state. The object itself stays registered, so a view that keeps
//   it across a remount and a newcomer share one subscriber
// - A reload (`reread`, or a subscription without cursor once the backend says it stands: first subscribe, resync,
//   reconnect before any event) reads summary, items and checkpoints; events
//   arriving meanwhile are held and applied after them, replacing items by id, so nothing is lost or doubled
// - A reload that failed with a 5xx or without a connection is tried again with a growing, capped delay until it succeeds, a
//   newer reload starts or the last holder leaves. Events stay held meanwhile: no read answers the activity they tell.
//   A refusal (4xx) is final
// - A thread opens with the newest page of its transcript. The view showing it asks for the rest in the background
//   (`loadInBackground`), after the first paint so opening never waits for it, one read for all of it, as every read costs the
//   engine the whole transcript; `loadEarlier` (the reader left the end or a search needs it now) starts or joins that read.
//   `thread.earlier`: what is still left out, a new object after every reload.
//   Changes of older items arriving during the read win over it
// - A later reload reads back to the first item loaded before, so nothing loaded goes. An imported thread's history precedes
//   the first item, so it shows once everything is loaded
// - Checkpoints are read again after each applied `turn.ended`, so the finished turn's items get their `checkpointId`;
//   a harness without checkpoints answers 409 and the thread has none
// - The thread's usage sums (`threadUsage.ts`) count each `turn.ended` on arrival, not with its batch, so a held event is
//   never added to sums read after it. They are read again after every load but the first (a readout reads them on mount);
//   a reconnect is told to them, as it replays events of turns they may already hold
// - The engine emits no item removal: after removing turns the caller `reread`s, which drops them
// - Streamed events are applied in one batch per display frame (a burst of deltas renders once), timed by the platform
// - An imported thread's history (`/history`, contract imported-threads) is read on the first reload whose summary has
//   `imported` and kept in front of the items of every later reload; each summary re-read (`threads_changed`) of an
//   imported thread reads it again and replaces the shown block, so terminal turns written after the import appear.
//   A failed re-read keeps the last good history. This only follows the display: continuing the thread in the app
//   resumes from the engine's import-time copy, without the later terminal turns (contract terminal-session-import)
// - UI-only parts (`/ui-parts`) are read beside every reload, on `ui_parts_changed` and on a resubscribe from a cursor; the last read is placed
//   among the items of every later reload and event batch, so a part never waits for its tool call's re-read
// - Pending messages (`/pending`, 409: none) are read with every reload, then replaced by each `pending.updated`
// - Tool-server status lines (`/tool-status`) are read at the same times (`tool_status_changed` for theirs), kept like
//   UI-only parts and merged with the engine's status items into `thread.statusLines`
// - `notices` are toasts: engine `notice` items that arrive as `item.added` events and `tool_notice` frames, oldest first,
//   each dropped `NOTICE_DURATION_MS` after it arrived; never filled from a read, so a reload shows none again
// - `connection` is the layer's connection state of the socket, `reconnecting` while the socket retries this thread alone;
//   a subscription's `error` frame shows in `error` until the next summary or reload read answers; every `error` is cut to
//   one short line
// - Views hold it through `useThread`
import {
  ApiError, fetchThread, fetchThreadCheckpoints, fetchThreadContextUsage, fetchThreadHistory, fetchThreadItems, fetchThreadPending,
  fetchThreadToolStatus, fetchThreadUiParts, type ThreadItemsRange,
} from "../api"
import type {
  Checkpoint, EngineEvent, NoticeAction, NoticeLevel, PendingMessage, ThreadItem, ThreadSummary, ToolNotice, ToolStatusLine, TranscriptItem, UiPart,
} from "@/lib/domain/threads"
import { createStore, type Store } from "@/lib/store"
import { isHidden, onForeground, scheduleFrame } from "../setup"
import type { ConnectionState } from "../streams/connection"
import { subscribeThread } from "../streams/threadSocket"
import { applyThreadEvents, emptyThreadState, loadThreadState, withCheckpoints, withLiveProgress, withEarlierItems, withToolStatusLines, withUiParts } from "./transcript"
import type { ThreadState } from "./threadTypes"
import { countEndedTurn, markUsageReconnected, threadUsageResource } from "./threadUsage"

/** A notice shown live, as a toast: from the harness or a tool server. */
export interface LiveNotice {
  id: string
  level: NoticeLevel
  text: string
  action?: NoticeAction
}

export interface LiveThreadState {
  summary: ThreadSummary | null
  thread: ThreadState
  /** Summary and items of the current subscription are read. */
  isLoaded: boolean
  /** Counts the loads and applied `turn.ended` events: what reads derived from the thread (context breakdown) re-read on. */
  revision: number
  connection: ConnectionState
  error: string | null
  /** Notices that arrived live, oldest first, each for `NOTICE_DURATION_MS`. */
  notices: LiveNotice[]
}

export interface LiveThread {
  store: Store<LiveThreadState>
  /** Hold the thread live; returns the release. */
  attach: () => () => void
  /** Read the rest of the transcript now; resolves once shown (or failed into `error`). */
  loadEarlier: () => Promise<void>
  /** Read the rest of the transcript shortly, once the app is in view; a failure stays silent. Returns the stop; the last view's aborts it. */
  loadInBackground: () => () => void
  /** Read summary, items and checkpoints again while held; resolves once read (or failed into `error`). */
  reread: () => Promise<void>
}

/** The read of everything older than the loaded items, while on its way. */
interface RestRead {
  done: Promise<void>
  /** The newest version of every item changed since the read began, by item id: the answer may hold an older one. */
  changedItems: Map<string, TranscriptItem>
}

/** The engine's answer for a capability the thread's harness lacks (contract threads-http-api). */
const CAPABILITY_UNSUPPORTED_STATUS = 409

/** How long a live notice shows: the old Pi tab's toast time. */
export const NOTICE_DURATION_MS = 6_000
/** Delay before a failed reload is tried again, doubled per failure in a row up to the maximum. */
const RELOAD_RETRY_INITIAL_MS = 500
const RELOAD_RETRY_MAX_MS = 15_000
/** Lets a just opened thread draw, and one opened only in passing end, before the rest of its transcript is read. */
const BACKGROUND_READ_DELAY_MS = 1_000
/** The longest `error` shown, in characters. */
const MAX_ERROR_LENGTH = 160

/** How many threads no view holds stay live, so going back to one shows it at once, and for how long. */
const MAX_RESTING_THREADS = 4
const RESTING_THREAD_MS = 10 * 60_000

const liveThreads = new Map<string, LiveThread>()

/** The loaded threads whose last view closed, longest resting first, each with what ends its rest and empties it. */
const restingThreads = new Map<string, () => void>()

/** Empty every resting thread, as if each had rested too long. */
export function dropRestingThreads(): void {
  for (const drop of [...restingThreads.values()]) drop()
}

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
  return { summary: null, thread: emptyThreadState(), isLoaded: false, revision: 0, connection: "connecting", error: null, notices: [] }
}

/** `read`'s answer, or none when the thread's harness lacks the capability (409). */
async function readUnlessUnsupported<T>(read: () => Promise<T[]>): Promise<T[]> {
  try {
    return await read()
  } catch (error) {
    const isUnsupported = error instanceof ApiError && error.status === CAPABILITY_UNSUPPORTED_STATUS
    if (isUnsupported) return []
    throw error
  }
}

/** Whether a read failed for a passing reason: the backend answered 5xx or was unreachable (fetch's TypeError). */
function isTransientFailure(error: unknown): boolean {
  return error instanceof ApiError ? error.status >= 500 : error instanceof TypeError
}

/** The thread's checkpoints; none when its harness has no checkpoint capability. */
function readCheckpoints(threadId: string): Promise<Checkpoint[]> {
  return readUnlessUnsupported(() => fetchThreadCheckpoints(threadId))
}

/** The thread's pending messages; none when its harness has neither steer nor queue. */
function readPending(threadId: string): Promise<PendingMessage[]> {
  return readUnlessUnsupported(() => fetchThreadPending(threadId))
}

function liveNoticeOf({ id, level, text, action }: LiveNotice): LiveNotice {
  return { id, level, text, ...(action && { action }) }
}

/** The notice of an engine `notice` item `event` adds; none for any other event. */
function noticesAddedBy(event: EngineEvent): LiveNotice[] {
  return event.type === "item.added" && event.item.type === "notice" ? [liveNoticeOf(event.item)] : []
}

/** `state` with the imported history block `shown` replaced by `next` at the front of its items. */
function withHistory(state: ThreadState, shown: ThreadItem[], next: ThreadItem[]): ThreadState {
  if (shown === next) return state
  const shownIds = new Set(shown.map(({ itemId }) => itemId))
  const liveItems = state.transcript.items.filter(({ itemId }) => !shownIds.has(itemId))
  return { ...state, transcript: { ...state.transcript, items: [...next, ...liveItems] } }
}

/** The page's items, then the later versions of them and results of their calls among `changedItems`, which replace them. */
function withChangedItems(pageItems: TranscriptItem[], changedItems: Iterable<TranscriptItem>): TranscriptItem[] {
  const itemIds = new Set(pageItems.map(({ id }) => id))
  const callIds = new Set(pageItems.flatMap((item) => item.type === "tool_call" ? [item.callId] : []))
  const isOfPage = (item: TranscriptItem) => itemIds.has(item.id) || (item.type === "tool_result" && callIds.has(item.callId))
  return [...pageItems, ...[...changedItems].filter(isOfPage)]
}

/** A failure as one short line: the thread shows `error` in a single notice row, never a page of text. */
export function errorLine(message: string): string {
  const singleLine = message.replace(/\s+/g, " ").trim()
  return singleLine.length > MAX_ERROR_LENGTH ? `${singleLine.slice(0, MAX_ERROR_LENGTH - 1)}…` : singleLine
}

function messageOf(error: unknown): string {
  return errorLine(error instanceof Error ? error.message : String(error))
}

function createLiveThread(threadId: string): LiveThread {
  const store = createStore<LiveThreadState>(initialState())
  let holders = 0
  let unsubscribe: (() => void) | null = null
  /** Set while no view holds the loaded thread but it stays live. */
  let stopResting: (() => void) | null = null
  /** Counts reloads, summary and checkpoint reads: an answer of an outdated one is dropped. */
  let reloadGeneration = 0
  let summaryGeneration = 0
  let checkpointGeneration = 0
  let uiPartsGeneration = 0
  let toolStatusGeneration = 0
  let historyGeneration = 0
  /** The last read UI-only parts, kept across reloads until a newer read answers. */
  let uiParts: UiPart[] = []
  /** The last read tool-server status lines, kept across reloads until a newer read answers. */
  let toolStatusLines: ToolStatusLine[] = []
  /** Per shown notice its removal timer. */
  const noticeTimers = new Map<string, ReturnType<typeof setTimeout>>()
  let pendingEvents: EngineEvent[] = []
  let reloadRetryTimer: ReturnType<typeof setTimeout> | undefined
  let reloadRetryDelayMs = RELOAD_RETRY_INITIAL_MS
  /** `error` holds the socket's failure of this thread's subscription, cleared once the thread reads again. */
  let hasStreamError = false
  let cancelFlush: (() => void) | null = null
  /** The imported history last shown; null until a read answers, so the next reload retries a failed first read. */
  let history: ThreadItem[] | null = null
  /** The failure of the last read of older items while `error` shows it, cleared once one succeeds. */
  let earlierError: string | null = null
  let restRead: RestRead | null = null
  /** The views that want the rest in the background: they share the read, the last one to stop aborts it. */
  let backgroundViews = 0
  let backgroundAbort = new AbortController()

  const readHistory = async (): Promise<ThreadItem[]> => (await fetchThreadHistory(threadId)).items

  const historyOf = (summary: ThreadSummary): Promise<ThreadItem[]> => {
    if (!summary.imported) return Promise.resolve([])
    return history ? Promise.resolve(history) : readHistory()
  }

  const update = (patch: Partial<LiveThreadState>) => store.set({ ...store.get(), ...patch })

  const dismissNotice = (noticeId: string) => {
    noticeTimers.delete(noticeId)
    update({ notices: store.get().notices.filter(({ id }) => id !== noticeId) })
  }

  /** Show `notices` for `NOTICE_DURATION_MS`; a notice already shown (a re-delivered item) is not shown twice. */
  const showNotices = (notices: LiveNotice[]) => {
    const newNotices = notices.filter(({ id }) => !noticeTimers.has(id))
    if (newNotices.length === 0) return
    for (const { id } of newNotices) noticeTimers.set(id, setTimeout(() => dismissNotice(id), NOTICE_DURATION_MS))
    update({ notices: [...store.get().notices, ...newNotices] })
  }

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

  /** What a reload reads: at least everything loaded so far, on the first load the newest page. */
  const rangeToReload = (): ThreadItemsRange => {
    const { revision, thread } = store.get()
    if (revision === 0) return {}
    // `earlier.before` is the first loaded item; without `earlier` everything was loaded
    return thread.earlier ? { since: thread.earlier.before } : { whole: true }
  }

  const readThread = async () => {
    // Context usage otherwise only arrives with the next turn's event: read it so a reload shows it at once.
    // A harness without the capability (or a failed read) shows none, as before a first turn.
    const [summary, { items, earlier }, checkpoints, pending, contextUsage] = await Promise.all([
      fetchThread(threadId), fetchThreadItems(threadId, rangeToReload()), readCheckpoints(threadId), readPending(threadId),
      fetchThreadContextUsage(threadId).catch(() => null),
    ])
    const historyItems = await historyOf(summary)
    const thread = loadThreadState(threadId, items, summary.status, checkpoints, earlier ? [] : historyItems)
    return { summary, thread: { ...thread, earlier, pending, contextUsage }, historyItems }
  }

  const resetReloadRetry = () => {
    clearTimeout(reloadRetryTimer)
    reloadRetryDelayMs = RELOAD_RETRY_INITIAL_MS
  }

  const scheduleReloadRetry = () => {
    reloadRetryTimer = setTimeout(load, reloadRetryDelayMs)
    reloadRetryDelayMs = Math.min(reloadRetryDelayMs * 2, RELOAD_RETRY_MAX_MS)
  }

  const reload = (): Promise<void> => {
    resetReloadRetry()
    pendingEvents = []
    return load()
  }

  /** One attempt of a reload; the events held so far are applied once an attempt succeeds. */
  const load = (): Promise<void> => {
    const generation = ++reloadGeneration
    checkpointGeneration += 1
    restRead = null
    cancelFlush?.()
    cancelFlush = null
    update({ isLoaded: false })
    refreshUiParts()
    refreshToolStatus()
    return readThread().then(
      ({ summary, thread, historyItems }) => {
        if (generation !== reloadGeneration) return
        hasStreamError = false
        // A history re-read may have answered while this reload ran: show the newest
        if (summary.imported) history ??= historyItems
        const withNewestHistory = history && !thread.earlier ? withHistory(thread, historyItems, history) : thread
        const placed = withToolStatusLines(withUiParts(withNewestHistory, threadId, uiParts), threadId, toolStatusLines)
        const { revision } = store.get()
        const isFirstLoad = revision === 0
        update({ summary, thread: withLiveProgress(placed, threadId, store.get().thread), isLoaded: true, revision: revision + 1, error: null })
        flush()
        if (!isFirstLoad) threadUsageResource(threadId).invalidate()
      },
      (error: unknown) => {
        if (generation !== reloadGeneration) return
        update({ error: messageOf(error) })
        if (isTransientFailure(error)) scheduleReloadRetry()
      },
    )
  }

  /** Read everything before the first loaded item and put it in front; shared while on its way, dropped by a reload. */
  const readRest = (signal?: AbortSignal): Promise<void> => {
    if (restRead) return restRead.done
    const { isLoaded, thread } = store.get()
    if (!isLoaded || !thread.earlier) return Promise.resolve()
    const { before } = thread.earlier
    const generation = reloadGeneration
    const changedItems = new Map<string, TranscriptItem>()
    const read = async () => {
      const { items, earlier } = await fetchThreadItems(threadId, { before, whole: true, signal })
      // A reload meanwhile read the transcript anew
      if (generation !== reloadGeneration) return
      flush()
      const merged = withEarlierItems(store.get().thread, threadId, withChangedItems(items, changedItems.values()), earlier)
      const clearedError = earlierError !== null && store.get().error === earlierError ? { error: null } : {}
      earlierError = null
      update({ thread: earlier || !history ? merged : withHistory(merged, [], history), ...clearedError })
    }
    const started: RestRead = { changedItems, done: read().finally(() => { if (restRead === started) restRead = null }) }
    restRead = started
    return started.done
  }

  const loadEarlier = async (): Promise<void> => {
    if (restRead) {
      const isRead = await restRead.done.then(() => true, () => false)
      if (isRead) return
    }
    const generation = reloadGeneration
    try {
      await readRest()
    } catch (error) {
      if (generation !== reloadGeneration) return
      earlierError = messageOf(error)
      update({ error: earlierError })
    }
  }

  const loadInBackground = () => {
    if (backgroundViews === 0) backgroundAbort = new AbortController()
    backgroundViews += 1
    const { signal } = backgroundAbort
    // Silent: what is missing can still be asked for
    const start = () => { readRest(signal).catch(() => {}) }
    let stopWaiting: (() => void) | null = null
    const timer = setTimeout(() => {
      if (!isHidden()) return start()
      stopWaiting = onForeground(() => {
        stopWaiting?.()
        start()
      })
    }, BACKGROUND_READ_DELAY_MS)
    return () => {
      clearTimeout(timer)
      stopWaiting?.()
      backgroundViews -= 1
      if (backgroundViews === 0) backgroundAbort.abort()
    }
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
        if (summary.imported) refreshHistory()
      },
      (error: unknown) => { if (generation === summaryGeneration) update({ error: messageOf(error) }) },
    )
  }

  /** Read the imported history again and replace the shown one; a failed read keeps it. */
  const refreshHistory = () => {
    const generation = ++historyGeneration
    readHistory().then(
      (items) => {
        if (generation !== historyGeneration) return
        const shownHistory = history ?? []
        history = items
        // A running reload shows `history` once it answers
        if (!store.get().isLoaded || store.get().thread.earlier) return
        const thread = withHistory(store.get().thread, shownHistory, items)
        update({ thread: withUiParts(thread, threadId, uiParts) })
      },
      (error: unknown) => { if (generation === historyGeneration) update({ error: messageOf(error) }) },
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
        // Before the first load the thread has no items: a part shown then would stand alone. The load places `uiParts`
        if (store.get().revision === 0) return
        update({ thread: withUiParts(store.get().thread, threadId, parts) })
      },
      (error: unknown) => { if (generation === uiPartsGeneration) update({ error: messageOf(error) }) },
    )
  }

  const refreshToolStatus = () => {
    const generation = ++toolStatusGeneration
    fetchThreadToolStatus(threadId).then(
      (lines) => {
        if (generation !== toolStatusGeneration) return
        toolStatusLines = lines
        update({ thread: withToolStatusLines(store.get().thread, threadId, lines) })
      },
      (error: unknown) => { if (generation === toolStatusGeneration) update({ error: messageOf(error) }) },
    )
  }

  const subscribe = () => subscribeThread(threadId, {
    onEvent: (event) => {
      // Shown on arrival, not with its batch, so notices keep the order they arrived in beside `tool_notice` frames
      showNotices(noticesAddedBy(event))
      if (event.type === "turn.ended") countEndedTurn(threadId, event.result)
      pendingEvents.push(event)
      if (event.type === "item.added" || event.type === "item.updated") restRead?.changedItems.set(event.item.id, event.item)
      if (store.get().isLoaded) cancelFlush ??= scheduleFrame(flush)
    },
    onReload: () => {
      if (stopResting) empty()
      else void reload()
    },
    onSummaryChanged: refreshSummary,
    onUiPartsChanged: refreshUiParts,
    onToolStatusChanged: refreshToolStatus,
    onToolNotice: (notice: ToolNotice) => showNotices([liveNoticeOf(notice)]),
    onError: (_status, message) => {
      if (stopResting) return empty()
      hasStreamError = true
      update({ error: errorLine(message) })
    },
    onConnection: (connection) => {
      const previous = store.get().connection
      const isReconnected = connection === "open" && (previous === "reconnecting" || previous === "offline")
      // Not known while the stream is down; the next subscription starts with the current one
      const thread = connection === "open" ? store.get().thread : { ...store.get().thread, activity: null }
      update({ connection, thread })
      if (isReconnected) markUsageReconnected(threadId)
    },
  })

  /** Stay subscribed for a while without a view; what the thread would have to read again (a reload, an error) ends it. */
  const rest = () => {
    const timer = setTimeout(empty, RESTING_THREAD_MS)
    restingThreads.set(threadId, () => {
      clearTimeout(timer)
      empty()
    })
    stopResting = () => {
      clearTimeout(timer)
      restingThreads.delete(threadId)
      stopResting = null
    }
    if (restingThreads.size > MAX_RESTING_THREADS) restingThreads.values().next().value?.()
  }

  const release = () => {
    holders -= 1
    if (holders > 0) return
    const { isLoaded, error } = store.get()
    if (isLoaded && error === null) rest()
    else empty()
  }

  const empty = () => {
    stopResting?.()
    unsubscribe?.()
    unsubscribe = null
    resetReloadRetry()
    reloadGeneration += 1
    summaryGeneration += 1
    checkpointGeneration += 1
    uiPartsGeneration += 1
    toolStatusGeneration += 1
    historyGeneration += 1
    history = null
    earlierError = null
    restRead = null
    uiParts = []
    toolStatusLines = []
    for (const timer of noticeTimers.values()) clearTimeout(timer)
    noticeTimers.clear()
    pendingEvents = []
    hasStreamError = false
    cancelFlush?.()
    cancelFlush = null
    store.set(initialState())
  }

  return {
    store,
    attach: () => {
      // A read failed while the thread rested: it may have missed something
      if (stopResting && store.get().error !== null) empty()
      holders += 1
      stopResting?.()
      if (holders === 1) unsubscribe ??= subscribe()
      let isHeld = true
      return () => {
        if (!isHeld) return
        isHeld = false
        release()
      }
    },
    loadEarlier,
    loadInBackground,
    reread: () => {
      if (holders > 0) return reload()
      // A resting thread would come back as it was before what the caller changed
      if (stopResting) empty()
      return Promise.resolve()
    },
  }
}

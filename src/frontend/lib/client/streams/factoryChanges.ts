/**
 * The page's one WebSocket to the backend's factory change notices (`WS /api/factory/changes`, `backend/routes/factory.py`).
 *
 * - Provides `observeFactoryChanges`: views of factory state re-read on a notice instead of polling, each on the topics it names
 * - Built on the shared stream core (`connection.ts`): backoff, connection state, close 2 s after the last listener leaves,
 *   so a remount (React strict mode, a tab switch) keeps the socket
 * - Cursorless: notices sent while the socket was down are lost, so every reopen after a drop runs each listener once as a
 *   resync; the first open does not (callers read on mount)
 * - Each listener runs one at a time: a read takes seconds and starts a factory process on the host, while a running factory
 *   notices twice a second. Notices during a run, or within `NOTICE_REST_MS` after it, become one more run (`pacedRuns.ts`)
 * - Only `{type: "factory_changed"}` frames notify; any other frame or non-JSON text is ignored
 * - A frame whose `topics` is no list of strings (an older backend sends none) says that everything may have changed
 */
"use client"

import { apiWsUrl } from "../urls"
import { createReconnectingStream, type ConnectionStateSource, type StreamLink, type StreamTransport } from "./connection"
import { NOTICE_REST_MS, pacedRuns } from "./pacedRuns"
import { openWebSocket } from "./transports"

const BACKOFF = { initialMs: 500, maxMs: 3_000 }
const IDLE_CLOSE_MS = 2_000

/** What a notice says changed; a wave goes by the first 8 characters of its id, a task and a session by the whole id. */
export type FactoryTopic =
  | `session:${string}`
  | `task:${string}`
  | `wave:${string}`
  | "workspace"
  | "brainstorm"
  | "decisions"
  | "release"
  | "other"

interface FactoryNotice {
  /** Null when everything may have changed. */
  topics: readonly string[] | null
}

function isStringList(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string")
}

/** The notice of a socket frame, null for any other frame. */
function parseNotice(data: unknown): FactoryNotice | null {
  if (typeof data !== "string") return null
  try {
    const { type, topics } = JSON.parse(data) as { type?: unknown; topics?: unknown }
    if (type !== "factory_changed") return null
    return { topics: isStringList(topics) ? topics : null }
  } catch {
    return null
  }
}

function openNoticeSocket(_cursor: null, link: StreamLink<FactoryNotice, never>): StreamTransport {
  const socket = openWebSocket(apiWsUrl("/factory/changes"), (data) => {
    const notice = parseNotice(data)
    if (notice) link.deliver(notice)
  })
  socket.onopen = () => link.opened()
  socket.onclose = () => link.dropped()
  return {
    close() {
      socket.onclose = null
      socket.close()
    },
  }
}

const factoryNotices = createReconnectingStream<FactoryNotice>({
  connect: openNoticeSocket,
  backoff: BACKOFF,
  idleCloseMs: IDLE_CLOSE_MS,
})

/** The factory notice socket's connection state. */
export const factoryChangesConnection: ConnectionStateSource = factoryNotices

/**
 * Run `listener` after factory change notices and after each reopen following a drop, one run at a time. Returns the unobserve.
 *
 * With `topics` it runs only after notices that hold one of them or that carry no topics, and after a reopen.
 *
 * A listener that reads must return its promise: the next run waits for it and the rest after it. One that returns
 * undefined read nothing, so the next notice runs it at once.
 */
export function observeFactoryChanges(listener: () => unknown, topics?: readonly FactoryTopic[]): () => void {
  const runs = pacedRuns(listener, () => NOTICE_REST_MS)
  const followedTopics = topics && new Set<string>(topics)
  const isFollowed = (notice: FactoryNotice) =>
    !followedTopics || !notice.topics || notice.topics.some((topic) => followedTopics.has(topic))
  const unsubscribe = factoryNotices.subscribe({
    onFrame: (notice) => { if (isFollowed(notice)) void runs.ask() },
    onResync: runs.ask,
  })
  return () => {
    runs.stop()
    unsubscribe()
  }
}

/**
 * The page's one WebSocket to the backend's factory change notices (`WS /api/factory/changes`, `backend/routes/factory.py`).
 *
 * - Provides `observeFactoryChanges`: lists of factory tasks, waves and brainstorms re-read on a notice instead of polling
 * - Built on the shared stream core (`connection.ts`): backoff, connection state, close 2 s after the last listener leaves,
 *   so a remount (React strict mode, a tab switch) keeps the socket
 * - Cursorless: notices sent while the socket was down are lost, so every reopen after a drop runs each listener once as a
 *   resync; the first open does not (callers read on mount)
 * - Each listener runs one at a time: a read takes seconds and starts a factory process on the host, while a running factory
 *   notices twice a second. Notices during a run, or within `REST_MS` after it, become one more run (`pacedRuns.ts`)
 * - Only `{type: "factory_changed"}` frames notify; any other frame or non-JSON text is ignored
 */
"use client"

import { apiWsUrl } from "../urls"
import { createReconnectingStream, type ConnectionStateSource, type StreamLink, type StreamTransport } from "./connection"
import { pacedRuns } from "./pacedRuns"
import { openWebSocket } from "./transports"

const BACKOFF = { initialMs: 500, maxMs: 3_000 }
const IDLE_CLOSE_MS = 2_000
/** The least time between the end of a listener's run and its next one. */
const REST_MS = 2_000

function isFactoryChanged(data: unknown): boolean {
  if (typeof data !== "string") return false
  try {
    return (JSON.parse(data) as { type?: unknown }).type === "factory_changed"
  } catch {
    return false
  }
}

function openNoticeSocket(_cursor: null, link: StreamLink<void, never>): StreamTransport {
  const socket = openWebSocket(apiWsUrl("/factory/changes"), (data) => {
    if (isFactoryChanged(data)) link.deliver()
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

const factoryNotices = createReconnectingStream<void>({
  connect: openNoticeSocket,
  backoff: BACKOFF,
  idleCloseMs: IDLE_CLOSE_MS,
})

/** The factory notice socket's connection state. */
export const factoryChangesConnection: ConnectionStateSource = factoryNotices

/**
 * Run `listener` after factory change notices and after each reopen following a drop, one run at a time. Returns the unobserve.
 *
 * A listener that reads must return its promise: the next run waits for it and the rest after it. One that returns
 * undefined read nothing, so the next notice runs it at once.
 */
export function observeFactoryChanges(listener: () => unknown): () => void {
  const runs = pacedRuns(listener, () => REST_MS)
  const unsubscribe = factoryNotices.subscribe({ onFrame: runs.ask, onResync: runs.ask })
  return () => {
    runs.stop()
    unsubscribe()
  }
}

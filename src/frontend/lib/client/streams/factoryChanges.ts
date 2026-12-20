/**
 * The page's one WebSocket to the backend's factory change notices (`WS /api/factory/changes`, `backend/routes/factory.py`).
 *
 * - Provides `observeFactoryChanges`: lists of factory tasks, waves and brainstorms re-read on a notice instead of polling
 * - Built on the shared stream core (`connection.ts`): backoff, connection state, close 2 s after the last listener leaves,
 *   so a remount (React strict mode, a tab switch) keeps the socket
 * - Cursorless: notices sent while the socket was down are lost, so every reopen after a drop runs each listener once as a
 *   resync; the first open does not (callers read on mount)
 * - Only `{type: "factory_changed"}` frames notify; any other frame or non-JSON text is ignored
 */
"use client"

import { apiWsUrl } from "../urls"
import { createReconnectingStream, type ConnectionStateSource, type StreamLink, type StreamTransport } from "./connection"

const BACKOFF = { initialMs: 500, maxMs: 10_000 }
const IDLE_CLOSE_MS = 2_000

function isFactoryChanged(data: unknown): boolean {
  if (typeof data !== "string") return false
  try {
    return (JSON.parse(data) as { type?: unknown }).type === "factory_changed"
  } catch {
    return false
  }
}

function openNoticeSocket(_cursor: null, link: StreamLink<void, never>): StreamTransport {
  const socket = new WebSocket(apiWsUrl("/factory/changes"))
  socket.onopen = () => link.opened()
  socket.onmessage = (message) => {
    if (isFactoryChanged(message.data)) link.deliver()
  }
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

/** Run `listener` on every factory change notice and once on each reopen after a drop. Returns the unobserve. */
export function observeFactoryChanges(listener: () => void): () => void {
  return factoryNotices.subscribe({ onFrame: listener, onResync: listener })
}

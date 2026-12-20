/**
 * The page's one WebSocket to the backend's factory change notices (`WS /api/factory/changes`, `backend/routes/factory.py`).
 *
 * - Provides `observeFactoryChanges`: lists of factory tasks, waves and brainstorms re-read on a notice instead of polling
 * - Every listener also runs on each (re)open: notices sent while the socket was down are lost
 * - Reconnects with backoff while anyone listens; closes shortly after the last listener leaves, so a remount (React strict
 *   mode, a tab switch) keeps the socket
 * - Only `{type: "factory_changed"}` frames notify; any other frame or non-JSON text is ignored
 */
"use client"

import { apiWsUrl } from "./urls"

const RETRY_MIN_MS = 500
const RETRY_MAX_MS = 10_000
const IDLE_CLOSE_MS = 2_000

const listeners = new Set<() => void>()
let socket: WebSocket | null = null
let retryMs = RETRY_MIN_MS
let retryTimer: ReturnType<typeof setTimeout> | undefined
let idleTimer: ReturnType<typeof setTimeout> | undefined

function notify() {
  for (const listener of [...listeners]) listener()
}

function isFactoryChanged(data: unknown): boolean {
  if (typeof data !== "string") return false
  try {
    return (JSON.parse(data) as { type?: unknown }).type === "factory_changed"
  } catch {
    return false
  }
}

function connect() {
  if (socket || retryTimer) return
  const opened = new WebSocket(apiWsUrl("/factory/changes"))
  socket = opened
  opened.onopen = () => {
    retryMs = RETRY_MIN_MS
    notify()
  }
  opened.onmessage = (message) => {
    if (isFactoryChanged(message.data)) notify()
  }
  opened.onclose = () => {
    socket = null
    if (listeners.size === 0) return
    retryTimer = setTimeout(() => {
      retryTimer = undefined
      connect()
    }, retryMs)
    retryMs = Math.min(retryMs * 2, RETRY_MAX_MS)
  }
}

function closeWhenIdle() {
  clearTimeout(idleTimer)
  idleTimer = setTimeout(() => {
    idleTimer = undefined
    if (listeners.size > 0) return
    clearTimeout(retryTimer)
    retryTimer = undefined
    retryMs = RETRY_MIN_MS
    const closing = socket
    socket = null
    if (closing) {
      closing.onclose = null
      closing.close()
    }
  }, IDLE_CLOSE_MS)
}

/** Run `listener` on every factory change notice and every (re)open of the socket. Returns the unobserve. */
export function observeFactoryChanges(listener: () => void): () => void {
  listeners.add(listener)
  clearTimeout(idleTimer)
  idleTimer = undefined
  connect()
  let isObserving = true
  return () => {
    if (!isObserving) return
    isObserving = false
    listeners.delete(listener)
    if (listeners.size === 0) closeWhenIdle()
  }
}

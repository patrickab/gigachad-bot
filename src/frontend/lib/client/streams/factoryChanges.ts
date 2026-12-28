// The agent factory's change notices: views of factory state read again on a notice instead of polling.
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
  /** Null when everything may have changed: an older backend names no topics. */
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

export const factoryChangesConnection: ConnectionStateSource = factoryNotices

/**
 * Run `listener` after each change notice, with `topics` only after those that may concern one of them, and after a
 * reconnect. Returns the unobserve.
 *
 * A listener that reads must return its promise: runs never overlap and rest in between, so notices meanwhile become one
 * run. One that returns undefined read nothing, and the next notice runs it at once.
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

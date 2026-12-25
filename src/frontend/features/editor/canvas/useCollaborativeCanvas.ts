// One canvas's collaboration: loads the snapshot, sends debounced per-entity mutations and applies the mutation stream.
// - A new endpoint gets a new session; failed sends retry with backoff, only the latest pending mutation per entity is kept
// - The stream (`@/lib/client`) dedupes replayed batches and reconnects itself; its connection state drives the sync
//   status: a drop reads `error` (`offline` without network), the reopen publishes, and a reopen after `offline` resends
// - A stream that asks for a resync is replaced: the snapshot is loaded again, unsent edits stay on top of it
// - A remote batch renders before the next event runs: an editor diffing an older document would delete or revert it
// - A closed session keeps sending what is queued, batch after batch: without its stream the POST's answer confirms a batch,
//   and an unreachable server is retried without limit, as no Retry button is left for it. The network's
//   return wakes it at once, before a new session of the same canvas can send a newer edit it would revert. A page that goes away takes the rest with it
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { flushSync } from "react-dom"
import {
  ApiError, loadCanvasSnapshot, onOnline, submitCanvasMutations, type CanvasEndpoint, type ConnectionState,
  subscribeToCanvasMutationBatches,
} from "@/lib/client"
import { CANVAS_COLLECTIONS, COLLECTION_KIND, applyCanvasMutations, diffEntities, type CanvasAcceptedBatch, type CanvasDocument, type CanvasMutation } from "@/lib/domain/canvasDocument"

type CanvasCollaborationStatus = "loading" | "synced" | "saving" | "offline" | "error"

/** The document and status the hook exposes, tagged with the canvas they belong to. */
type Published = { endpoint: CanvasEndpoint; document: CanvasDocument | null; status: CanvasCollaborationStatus }

export interface CollaborativeCanvas {
  document: CanvasDocument | null
  /** Commit a locally edited document, sending the derived mutations after a short debounce. */
  replace: (nextDocument: CanvasDocument) => void
  status: CanvasCollaborationStatus
  retry: () => void
}

const SEND_DEBOUNCE_MS = 75
const RETRY_INITIAL_MS = 250
const RETRY_MAX_MS = 5_000
const RETRY_MAX_ATTEMPTS = 5

type Entity = { id: string }
/** All mutable state of one loaded canvas. A new canvas endpoint gets a new session, so
 * late callbacks from the previous one are recognised and change nothing on screen. */
type Session = {
  endpoint: CanvasEndpoint
  server: CanvasDocument | null
  revision: number
  viewport: CanvasDocument["viewport"]
  pending: CanvasMutation[]
  /** Sent mutations; kept as an overlay until the stream delivers `ackRevision`. */
  inFlight: { mutations: CanvasMutation[]; ackRevision?: number } | null
  attempts: number
  sendTimer?: NodeJS.Timeout | number
  /** Apart from `sendTimer`, so an edit made while the snapshot is being reloaded keeps the reload's retry. */
  loadTimer?: NodeJS.Timeout | number
  /** Set while a stream follows the canvas. */
  closeStream?: () => void
  connection: ConnectionState
  /** Set on a closed session with unsent edits: ends its wait for the network's return. */
  stopOnline?: () => void
}

/** Diff two documents into per-entity upserts and deletes, comparing changed collections by id and JSON equality. */
function deriveMutations(previous: CanvasDocument, next: CanvasDocument): CanvasMutation[] {
  return CANVAS_COLLECTIONS.flatMap((collection) => {
    if (previous[collection] === next[collection]) return []
    const entity = COLLECTION_KIND[collection]
    return diffEntities<Entity>(previous[collection], next[collection]).map((change): CanvasMutation => change.after
      ? { mutationId: crypto.randomUUID(), entity, kind: "upsert", id: change.id, value: change.after as unknown as Record<string, unknown> }
      : { mutationId: crypto.randomUUID(), entity, kind: "delete", id: change.id })
  })
}

/** Keep only the latest pending mutation per entity. */
function compact(mutations: CanvasMutation[]): CanvasMutation[] {
  const latest = new Map(mutations.map((change) => [`${change.entity}:${change.id}`, change]))
  return mutations.filter((change) => latest.get(`${change.entity}:${change.id}`) === change)
}

function failureStatus(): CanvasCollaborationStatus {
  return typeof navigator !== "undefined" && navigator.onLine === false ? "offline" : "error"
}

/**
 * Server-sequenced collaboration for one `.canvas` document. POSTs only acknowledge
 * the revision holding a batch; the gapless stream is the single source of content.
 */
export function useCollaborativeCanvas(endpoint: CanvasEndpoint): CollaborativeCanvas {
  const [published, setPublished] = useState<Published>({ endpoint, document: null, status: "loading" })
  // A new canvas starts blank and loading until its session publishes
  if (published.endpoint !== endpoint) setPublished({ endpoint, document: null, status: "loading" })
  const documentRef = useRef<CanvasDocument | null>(null)
  const sessionRef = useRef<Session | null>(null)

  // Late updates from a previous canvas's session carry its endpoint and are dropped
  const patch = useCallback((endpoint: CanvasEndpoint, update: Partial<Omit<Published, "endpoint">>) => {
    setPublished((previous) => previous.endpoint === endpoint ? { ...previous, ...update } : previous)
  }, [])

  const publish = useCallback((session: Session) => {
    if (sessionRef.current !== session || !session.server) return
    const base = applyCanvasMutations(session.server, session.inFlight?.mutations ?? [])
    documentRef.current = { ...applyCanvasMutations(base, session.pending), viewport: session.viewport }
    patch(session.endpoint, { document: documentRef.current, status: session.inFlight || session.pending.length > 0 ? "saving" : "synced" })
  }, [patch])

  const run = useCallback((session: Session, timer: "sendTimer" | "loadTimer", action: () => void, delay: number) => {
    clearTimeout(session[timer])
    session[timer] = setTimeout(action, delay)
  }, [])

  const fail = useCallback((session: Session, error: unknown, timer: "sendTimer" | "loadTimer", action: () => void) => {
    if (sessionRef.current === session) patch(session.endpoint, { status: failureStatus() })
    const transient = !(error instanceof ApiError) || error.status === 408 || error.status === 429 || error.status >= 500
    // Retry network and 408/429/5xx errors with capped exponential backoff, give up on other API errors
    const isOpen = sessionRef.current === session
    if (!transient || (isOpen && session.attempts >= RETRY_MAX_ATTEMPTS)) return
    run(session, timer, action, Math.min(RETRY_INITIAL_MS * 2 ** session.attempts, RETRY_MAX_MS))
    session.attempts += 1
  }, [patch, run])

  const send = useCallback(function sendSession(session: Session) {
    if (!session.server || session.inFlight) return
    if (session.pending.length === 0) return session.stopOnline?.()
    const inFlight = { mutations: session.pending }
    session.inFlight = inFlight
    session.pending = []
    submitCanvasMutations(session.endpoint, inFlight.mutations).then(({ revision }) => {
      if (session.inFlight !== inFlight) return
      session.attempts = 0
      const isClosed = sessionRef.current !== session
      if (isClosed || session.revision >= revision) {
        session.inFlight = null
        sendSession(session)
        publish(session)
      } else {
        session.inFlight = { ...inFlight, ackRevision: revision }
      }
    }).catch((error: unknown) => {
      if (session.inFlight !== inFlight) return
      // Mutation IDs are idempotent, so resending ones the server already holds is safe.
      session.inFlight = null
      session.pending = compact([...inFlight.mutations, ...session.pending])
      publish(session)
      fail(session, error, "sendTimer", () => sendSession(session))
    })
  }, [fail, publish])

  const resend = useCallback((session: Session) => {
    session.attempts = 0
    clearTimeout(session.sendTimer)
    send(session)
    publish(session)
  }, [publish, send])

  const receiveConnectionState = useCallback((session: Session, state: ConnectionState) => {
    const wasOffline = session.connection === "offline"
    session.connection = state
    if (sessionRef.current !== session || state === "connecting") return
    if (state !== "open") return patch(session.endpoint, { status: failureStatus() })
    if (wasOffline) resend(session)
    else publish(session)
  }, [patch, publish, resend])

  const receiveBatch = useCallback((session: Session, batch: CanvasAcceptedBatch) => {
    if (!session.server) return
    session.server = applyCanvasMutations(session.server, batch.mutations)
    session.revision = batch.revision
    const ack = session.inFlight?.ackRevision
    if (ack !== undefined && ack <= batch.revision) {
      session.inFlight = null
      send(session)
    }
    flushSync(() => publish(session))
  }, [publish, send])

  const load = useCallback(function loadSession(session: Session) {
    loadCanvasSnapshot(session.endpoint).then(({ revision, document: snapshot }) => {
      if (sessionRef.current !== session) return
      session.attempts = 0
      session.server = snapshot
      session.revision = revision
      session.viewport ??= snapshot.viewport
      // A reloaded snapshot already holds what was acknowledged up to its revision: the stream will not repeat it
      const ack = session.inFlight?.ackRevision
      if (ack !== undefined && ack <= revision) session.inFlight = null
      // A retry or the network's return during a reload loads twice: the later load takes over the stream
      session.closeStream?.()
      session.closeStream = subscribeToCanvasMutationBatches(
        session.endpoint,
        revision,
        (batch) => receiveBatch(session, batch),
        (state) => receiveConnectionState(session, state),
        () => {
          session.closeStream = undefined
          loadSession(session)
        },
      )
      // Rendered at once like a remote batch: a reload brings other people's changes
      flushSync(() => publish(session))
      send(session)
    }).catch((error: unknown) => {
      if (sessionRef.current === session) fail(session, error, "loadTimer", () => loadSession(session))
    })
  }, [fail, publish, receiveBatch, receiveConnectionState, send])

  useEffect(() => {
    const session: Session = {
      endpoint, server: null, revision: 0, viewport: undefined, pending: [], inFlight: null, attempts: 0, connection: "connecting",
    }
    sessionRef.current = session
    documentRef.current = null
    load(session)
    // Before the stream exists nothing reports the network's return: reload a failed snapshot at once
    const stopOnline = onOnline(() => {
      if (session.closeStream || sessionRef.current !== session) return
      session.attempts = 0
      clearTimeout(session.loadTimer)
      load(session)
    })
    return () => {
      stopOnline()
      clearTimeout(session.sendTimer)
      clearTimeout(session.loadTimer)
      sessionRef.current = null
      session.closeStream?.()
      // The server holds an acknowledged batch, only the stream just closed would have cleared it
      if (session.inFlight?.ackRevision !== undefined) session.inFlight = null
      send(session) // flush what is queued, or leave it to the batch still in flight
      if (session.inFlight) session.stopOnline = onOnline(() => resend(session))
    }
  }, [endpoint, load, resend, send])

  const retry = useCallback(() => {
    const session = sessionRef.current
    if (!session) return
    if (session.closeStream) return resend(session)
    session.attempts = 0
    clearTimeout(session.loadTimer)
    patch(session.endpoint, { status: "loading" })
    load(session)
  }, [load, patch, resend])

  const replace = useCallback((nextDocument: CanvasDocument) => {
    const session = sessionRef.current
    const current = documentRef.current
    if (!session?.server || !current) return
    session.viewport = nextDocument.viewport
    const changes = deriveMutations(current, nextDocument)
    documentRef.current = nextDocument
    patch(session.endpoint, { document: nextDocument })
    if (changes.length === 0) return
    session.pending = compact([...session.pending, ...changes])
    patch(session.endpoint, { status: "saving" })
    run(session, "sendTimer", () => send(session), SEND_DEBOUNCE_MS)
  }, [patch, run, send])

  return { document: published.document, replace, status: published.status, retry }
}

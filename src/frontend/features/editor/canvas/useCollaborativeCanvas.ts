// One canvas's collaboration: loads the snapshot, sends debounced per-entity mutations and applies the mutation stream.
// - A new endpoint gets a new session; failed sends retry with backoff, only the latest pending mutation per entity is kept
// - The stream (`@/lib/client`) dedupes replayed batches and reconnects itself; its connection state drives the sync
//   status: a drop reads `error` (`offline` without network), the reopen publishes, and a reopen after `offline` resends
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import {
  ApiError, loadCanvasSnapshot, onOnline, submitCanvasMutations, type CanvasEndpoint, type ConnectionState,
  subscribeToCanvasMutationBatches,
} from "@/lib/client"
import { CANVAS_COLLECTIONS, COLLECTION_KIND, KIND_COLLECTION, diffEntities, type CanvasAcceptedBatch, type CanvasCollection, type CanvasDocument, type CanvasMutation } from "@/lib/domain/canvasDocument"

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
 * late callbacks from the previous one are recognised and dropped. */
type Session = {
  endpoint: CanvasEndpoint
  server: CanvasDocument | null
  revision: number
  viewport: CanvasDocument["viewport"]
  pending: CanvasMutation[]
  /** Sent mutations; kept as an overlay until the stream delivers `ackRevision`. */
  inFlight: { mutations: CanvasMutation[]; ackRevision?: number } | null
  attempts: number
  timer?: NodeJS.Timeout | number
  closeStream?: () => void
  connection: ConnectionState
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

/** Apply upserts and deletes in order to a copy of `document`, touching only affected collections. */
function applyMutations(document: CanvasDocument, mutations: CanvasMutation[]): CanvasDocument {
  const next = { ...document }
  for (const change of mutations) {
    const collection = KIND_COLLECTION[change.entity]
    const values = [...(next[collection] as Entity[])]
    const index = values.findIndex((value) => value.id === change.id)
    if (change.kind === "delete") {
      if (index !== -1) values.splice(index, 1)
    } else if (index === -1) {
      values.push({ ...change.value, id: change.id })
    } else {
      values[index] = { ...change.value, id: change.id }
    }
    ;(next as Record<CanvasCollection, unknown>)[collection] = values
  }
  return next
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
    const base = applyMutations(session.server, session.inFlight?.mutations ?? [])
    documentRef.current = { ...applyMutations(base, session.pending), viewport: session.viewport }
    patch(session.endpoint, { document: documentRef.current, status: session.inFlight || session.pending.length > 0 ? "saving" : "synced" })
  }, [patch])

  const run = useCallback((session: Session, action: () => void, delay: number) => {
    clearTimeout(session.timer)
    session.timer = setTimeout(() => {
      if (sessionRef.current === session) action()
    }, delay)
  }, [])

  const fail = useCallback((session: Session, error: unknown, action: () => void) => {
    patch(session.endpoint, { status: failureStatus() })
    const transient = !(error instanceof ApiError) || error.status === 408 || error.status === 429 || error.status >= 500
    // Retry network and 408/429/5xx errors with capped exponential backoff, give up on other API errors
    if (!transient || session.attempts >= RETRY_MAX_ATTEMPTS) return
    run(session, action, Math.min(RETRY_INITIAL_MS * 2 ** session.attempts, RETRY_MAX_MS))
    session.attempts += 1
  }, [patch, run])

  const send = useCallback(function sendSession(session: Session) {
    if (!session.server || session.inFlight || session.pending.length === 0) return
    const inFlight = { mutations: session.pending }
    session.inFlight = inFlight
    session.pending = []
    submitCanvasMutations(session.endpoint, inFlight.mutations).then(({ revision }) => {
      if (session.inFlight !== inFlight) return
      session.attempts = 0
      if (session.revision >= revision) {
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
      fail(session, error, () => sendSession(session))
    })
  }, [fail, publish])

  const resend = useCallback((session: Session) => {
    session.attempts = 0
    clearTimeout(session.timer)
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
    session.server = applyMutations(session.server, batch.mutations)
    session.revision = batch.revision
    const ack = session.inFlight?.ackRevision
    if (ack !== undefined && ack <= batch.revision) {
      session.inFlight = null
      send(session)
    }
    publish(session)
  }, [publish, send])

  const load = useCallback(function loadSession(session: Session) {
    loadCanvasSnapshot(session.endpoint).then(({ revision, document: snapshot }) => {
      if (sessionRef.current !== session) return
      session.attempts = 0
      session.server = snapshot
      session.revision = revision
      session.viewport ??= snapshot.viewport
      session.closeStream = subscribeToCanvasMutationBatches(
        session.endpoint,
        revision,
        (batch) => receiveBatch(session, batch),
        (state) => receiveConnectionState(session, state),
      )
      publish(session)
      send(session)
    }).catch((error: unknown) => {
      if (sessionRef.current === session) fail(session, error, () => loadSession(session))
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
      if (session.server || sessionRef.current !== session) return
      session.attempts = 0
      clearTimeout(session.timer)
      load(session)
    })
    return () => {
      stopOnline()
      clearTimeout(session.timer)
      send(session) // flush edits still inside the debounce window
      sessionRef.current = null
      session.closeStream?.()
    }
  }, [endpoint, load, send])

  const retry = useCallback(() => {
    const session = sessionRef.current
    if (!session) return
    if (session.server) return resend(session)
    session.attempts = 0
    clearTimeout(session.timer)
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
    run(session, () => send(session), SEND_DEBOUNCE_MS)
  }, [patch, run, send])

  return { document: published.document, replace, status: published.status, retry }
}

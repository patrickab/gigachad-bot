// The brainstorm of a factory session and the owner's edits: add (e.g. the answer field's decision), edit and purge.
// Consumes the core's `brainstorm.get` and `brainstorm.call` (contract brainstorm-graph) and the backend's factory change
// notices (which cover the brainstorm logs), provides `useBrainstorm`.
// - Every `brainstorm.get` answer passes `parseFactoryAnswer` (contract factory-answer-parser): a rejected one is a failed read
import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { callFactory, observeFactoryChanges } from "@/lib/client"
import type { BrainstormRecordName } from "agent-factory/answers"
import {
  type Brainstorm, type BrainstormFields, type BrainstormItem, type BrainstormRef,
  type EditableRecordKind,
} from "@/lib/domain/brainstorm"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"
import { describeError } from "@/lib/utils"

export interface BrainstormData {
  /** Null until `brainstorm.get` answered, and for a null ref. */
  brainstorm: Brainstorm | null
  /** Why the last `brainstorm.get` failed; null once a read succeeds. */
  readError: string | null
  /** `reason`: why, stored on the log line; sent only when not blank. */
  add<R extends EditableRecordKind>(record: R, data: Partial<BrainstormFields[R]>, reason?: string): Promise<void>
  /** `reason`: as for `add`. */
  edit<R extends BrainstormRecordName>(record: R, item: BrainstormItem<R>, changes: Partial<BrainstormFields[R]>, reason?: string): Promise<void>
  /** Delete: the item leaves `brainstorm` at once and returns if the call is refused. */
  purge(record: BrainstormRecordName, id: string): Promise<void>
}

/**
 * The brainstorm of `brainstormRef`; null until the first answer and for a null ref.
 *
 * - Read on mount, on a factory change notice (brainstorm logs, and wave and task states the graph carries), on a reopened notice socket
 * - One read at a time: a read asked for while one runs waits for it, and every read asked for meanwhile shares that one follow-up
 * - A failed read, or one the parser rejects, keeps the last answer, sets `readError` and is reported with `console.error`
 * - Every add, edit and purge runs as the session `origin`: the core refuses one without it
 * - Every add and edit re-reads after it settles, then rejects with the call's error if it failed
 * - A purged item is hidden before the call and stays hidden from every later answer: a read started before the purge still carries it.
 *   Only a failed purge shows it again; purge settles with the call, its re-read runs behind it
 */
export function useBrainstorm(brainstormRef: BrainstormRef | null, origin: string | null): BrainstormData {
  const repo = brainstormRef?.repo ?? null
  const store = brainstormRef?.store ?? null
  const refKey = repo === null || store === null ? null : `${repo}\n${store}`
  const [answered, setAnswered] = useState<{ refKey: string; brainstorm: Brainstorm } | null>(null)
  const [failedRead, setFailedRead] = useState<{ refKey: string; message: string } | null>(null)
  /** Purged ids per ref: two repos' brainstorms number their items alike. */
  const [purged, setPurged] = useState<readonly { refKey: string; id: string }[]>([])
  const readRef = useRef<(() => Promise<void>) | null>(null)

  useEffect(() => {
    if (repo === null || store === null || refKey === null) return
    let cancelled = false
    let running: Promise<void> | null = null
    let followUp: Promise<void> | null = null
    const readOnce = () => callFactory<unknown>("brainstorm.get", { repo }).then(
      (value) => {
        if (cancelled) return
        const parsed = parseFactoryAnswer("brainstorm.get", value)
        if (!parsed.ok) {
          console.error(parsed.problem, value)
          setFailedRead({ refKey, message: parsed.problem })
          return
        }
        setAnswered({ refKey, brainstorm: parsed.answer })
        setFailedRead(null)
      },
      (cause: unknown) => {
        if (cancelled) return
        console.error("brainstorm.get failed", cause)
        setFailedRead({ refKey, message: describeError(cause) })
      },
    )
    // A read takes seconds on a large brainstorm and notices come faster: overlapping reads piled up on the factory, and dropping
    // all but the newest answer meant none ever showed.
    const readBrainstorm = (): Promise<void> => {
      if (running === null) {
        running = readOnce().finally(() => { running = null })
        return running
      }
      followUp ??= running.then(() => {
        followUp = null
        return readBrainstorm()
      })
      return followUp
    }
    readRef.current = readBrainstorm
    void readBrainstorm()
    const stop = observeFactoryChanges(() => { void readBrainstorm() })
    return () => {
      cancelled = true
      readRef.current = null
      stop()
    }
  }, [repo, store, refKey])

  const answeredBrainstorm = answered !== null && answered.refKey === refKey ? answered.brainstorm : null
  const brainstorm = useMemo(
    () => (answeredBrainstorm === null ? null : withoutItems(
      answeredBrainstorm, new Set(purged.filter((item) => item.refKey === refKey).map(({ id }) => id)),
    )),
    [answeredBrainstorm, purged, refKey],
  )
  const readError = failedRead !== null && failedRead.refKey === refKey ? failedRead.message : null

  /** Sends one `brainstorm.call`, re-reads after it settles, then rejects as the call did. */
  const callRecord = useCallback(async (record: BrainstormRecordName, op: "add" | "edit", params: Record<string, unknown>) => {
    if (repo === null) throw new Error("No brainstorm to change")
    const failure = await callFactory("brainstorm.call", { repo, record, op, ...params }, origin === null ? {} : { origin }).then(
      () => null,
      (cause: unknown) => ({ cause }),
    )
    await readRef.current?.()
    if (failure) throw failure.cause
  }, [repo, origin])

  const purge = useCallback(async (record: BrainstormRecordName, id: string) => {
    if (repo === null || refKey === null) throw new Error("No brainstorm to change")
    const purgedItem = { refKey, id }
    setPurged((items) => [...items, purgedItem])
    try {
      await callFactory("brainstorm.call", { repo, record, op: "purge", id }, origin === null ? {} : { origin })
    } catch (failure) {
      setPurged((items) => items.filter((item) => item !== purgedItem))
      throw failure
    } finally {
      void readRef.current?.()
    }
  }, [repo, refKey, origin])

  return useMemo<BrainstormData>(() => ({
    brainstorm,
    readError,
    add: (record, data, reason) => callRecord(record, "add", { data, ...reasonParam(reason) }),
    edit: (record, item, changes, reason) =>
      callRecord(record, "edit", { id: item.id, based_on_seq: item.seq, data: changes, ...reasonParam(reason) }),
    purge,
  }), [brainstorm, readError, callRecord, purge])
}

/** `brainstorm` without the log items of `ids`; their graph nodes stay, a card or line needs both. */
function withoutItems(brainstorm: Brainstorm, ids: ReadonlySet<string>): Brainstorm {
  if (ids.size === 0) return brainstorm
  const logs = Object.fromEntries(Object.entries(brainstorm.logs).map(
    ([record, log]) => [record, { ...log, items: log.items.filter((item) => !ids.has(item.id)) }],
  ))
  // SAFETY: the same records with the same item types, fewer items.
  return { ...brainstorm, logs: logs as unknown as Brainstorm["logs"] }
}

/** The `reason` param of a call: only when not blank, trimmed. */
function reasonParam(reason: string | undefined): { reason?: string } {
  const trimmedReason = reason?.trim()
  return trimmedReason ? { reason: trimmedReason } : {}
}

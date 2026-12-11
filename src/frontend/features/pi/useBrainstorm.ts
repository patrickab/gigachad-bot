// The brainstorm of a factory session and the owner's edits: add (e.g. the answer field's decision), edit and purge.
// Consumes the core's `brainstorm.get` and `brainstorm.call` (contract brainstorm-graph), provides `useBrainstorm`.
// - Every `brainstorm.get` answer passes `parseFactoryAnswer` (contract factory-answer-parser): a rejected one is a failed read
import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { callFactory } from "@/lib/backend/api"
import type { BrainstormRecordName } from "agent-factory/answers"
import {
  concernsBrainstorm, type Brainstorm, type BrainstormFields, type BrainstormItem, type BrainstormRef,
  type EditableRecordKind,
} from "@/lib/domain/brainstorm"
import { concernsFactory } from "@/lib/domain/factory"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"
import { observePiSocket } from "./piSocket"

export interface BrainstormData {
  /** Null until `brainstorm.get` answered, and for a null ref. */
  brainstorm: Brainstorm | null
  /** Why the last `brainstorm.get` failed; null once a read succeeds. */
  readError: string | null
  /** `reason`: why, stored on the log line; sent only when not blank. */
  add<R extends EditableRecordKind>(record: R, data: Partial<BrainstormFields[R]>, reason?: string): Promise<void>
  /** `reason`: as for `add`. */
  edit<R extends BrainstormRecordName>(record: R, item: BrainstormItem<R>, changes: Partial<BrainstormFields[R]>, reason?: string): Promise<void>
  /** Delete: the item is gone entirely. */
  purge(record: BrainstormRecordName, id: string): Promise<void>
}

/**
 * The brainstorm of `brainstormRef`; null until the first answer and for a null ref.
 *
 * - Read on mount, on a notice of the brainstorm store or the factory (the graph carries wave and task states), on a reopened socket
 * - One read at a time: a read asked for while one runs waits for it, and every read asked for meanwhile shares that one follow-up
 * - A failed read, or one the parser rejects, keeps the last answer, sets `readError` and is reported with `console.error`
 * - Every add, edit and purge re-reads after it settles, then rejects with the call's error if it failed
 */
export function useBrainstorm(brainstormRef: BrainstormRef | null): BrainstormData {
  const repo = brainstormRef?.repo ?? null
  const store = brainstormRef?.store ?? null
  const refKey = repo === null || store === null ? null : `${repo}\n${store}`
  const [answered, setAnswered] = useState<{ refKey: string; brainstorm: Brainstorm } | null>(null)
  const [failedRead, setFailedRead] = useState<{ refKey: string; message: string } | null>(null)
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
        setFailedRead({ refKey, message: cause instanceof Error ? cause.message : String(cause) })
      },
    )
    // A read takes seconds on a large brainstorm and notices come faster: overlapping reads piled up on pi-host, and dropping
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
    const stop = observePiSocket({
      onHostEvent: (event) => {
        if (concernsBrainstorm(event, store) || concernsFactory(event)) void readBrainstorm()
      },
      onOpen: () => { void readBrainstorm() },
    }, { hold: true })
    return () => {
      cancelled = true
      readRef.current = null
      stop()
    }
  }, [repo, store, refKey])

  const brainstorm = answered !== null && answered.refKey === refKey ? answered.brainstorm : null
  const readError = failedRead !== null && failedRead.refKey === refKey ? failedRead.message : null

  /** Sends one `brainstorm.call`, re-reads after it settles, then rejects as the call did. */
  const callRecord = useCallback(async (record: BrainstormRecordName, op: "add" | "edit" | "purge", params: Record<string, unknown>) => {
    if (repo === null) throw new Error("No brainstorm to change")
    const failure = await callFactory("brainstorm.call", { repo, record, op, ...params }).then(
      () => null,
      (cause: unknown) => ({ cause }),
    )
    await readRef.current?.()
    if (failure) throw failure.cause
  }, [repo])

  return useMemo<BrainstormData>(() => ({
    brainstorm,
    readError,
    add: (record, data, reason) => callRecord(record, "add", { data, ...reasonParam(reason) }),
    edit: (record, item, changes, reason) =>
      callRecord(record, "edit", { id: item.id, based_on_seq: item.seq, data: changes, ...reasonParam(reason) }),
    purge: (record, id) => callRecord(record, "purge", { id }),
  }), [brainstorm, readError, callRecord])
}

/** The `reason` param of a call: only when not blank, trimmed. */
function reasonParam(reason: string | undefined): { reason?: string } {
  const trimmedReason = reason?.trim()
  return trimmedReason ? { reason: trimmedReason } : {}
}

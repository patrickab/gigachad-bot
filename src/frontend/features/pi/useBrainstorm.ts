// The brainstorm of a factory session and the owner's edits. Consumes the core's `brainstorm.get` and `brainstorm.call`
// (contract brainstorm-graph), provides `useBrainstorm`.
import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { callFactory } from "@/lib/backend/api"
import {
  concernsBrainstorm, type Brainstorm, type BrainstormFields, type BrainstormItem, type BrainstormRecord, type BrainstormRef,
} from "@/lib/domain/brainstorm"
import { concernsFactory } from "@/lib/domain/factory"
import { observePiSocket } from "./piSocket"

export interface BrainstormData {
  /** Null until `brainstorm.get` answered, and for a null ref. */
  brainstorm: Brainstorm | null
  /** `reason`: why, stored on the log line; sent only when not blank. */
  edit<R extends BrainstormRecord>(record: R, item: BrainstormItem<R>, changes: Partial<BrainstormFields[R]>, reason?: string): Promise<void>
  /** Delete: the item is gone entirely. */
  purge(record: BrainstormRecord, id: string): Promise<void>
}

/**
 * The brainstorm of `brainstormRef`; null until the first answer and for a null ref.
 *
 * - Read on mount, on a notice of the brainstorm store or the factory (the graph carries wave and task states), on a reopened socket
 * - A failed read keeps the last answer and is reported with `console.error`
 * - Every edit re-reads after it settles, then rejects with the call's error if it failed
 */
export function useBrainstorm(brainstormRef: BrainstormRef | null): BrainstormData {
  const repo = brainstormRef?.repo ?? null
  const store = brainstormRef?.store ?? null
  const refKey = repo === null || store === null ? null : `${repo}\n${store}`
  const [answered, setAnswered] = useState<{ refKey: string; brainstorm: Brainstorm } | null>(null)
  const readRef = useRef<(() => Promise<void>) | null>(null)

  useEffect(() => {
    if (repo === null || store === null || refKey === null) return
    let cancelled = false
    let latest = 0
    const readBrainstorm = () => {
      const call = ++latest
      const isCurrent = () => !cancelled && call === latest
      return callFactory<Brainstorm>("brainstorm.get", { repo }).then(
        (brainstorm) => { if (isCurrent()) setAnswered({ refKey, brainstorm }) },
        (cause: unknown) => { if (isCurrent()) console.error("brainstorm.get failed", cause) },
      )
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

  /** Sends one `brainstorm.call`, re-reads after it settles, then rejects as the call did. */
  const callRecord = useCallback(async (record: BrainstormRecord, op: "edit" | "purge", params: Record<string, unknown>) => {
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
    edit: (record, item, changes, reason) => {
      const trimmedReason = reason?.trim()
      const reasonParam = trimmedReason ? { reason: trimmedReason } : {}
      return callRecord(record, "edit", { id: item.id, based_on_seq: item.seq, data: changes, ...reasonParam })
    },
    purge: (record, id) => callRecord(record, "purge", { id }),
  }), [brainstorm, callRecord])
}

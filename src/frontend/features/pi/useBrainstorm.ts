// The data of a factory session's sidebar. Consumes the core's `brainstorm.get`, `brainstorm.call`, `brainstorm.flush` and
// `plans.get` (run/views.md of the store agent-factory-dev/ideas), provides
// `useBrainstorm`: the brainstorm, its sidebar groups with seen markers, and its mutations.
import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { ApiError, callFactory } from "@/lib/backend/api"
import {
  brainstormGroups, concernsBrainstorm, markGroupSeen, NOTHING_SEEN, planStore, priorityEdits,
  type Brainstorm, type BrainstormFields, type BrainstormFlush, type BrainstormGroupKey, type BrainstormGroups, type BrainstormItem, type BrainstormPlan,
  type BrainstormRecord, type BrainstormRef, type BrainstormSeen, type InFactoryPlan, type PrioritizedRecord,
} from "@/lib/domain/brainstorm"
import { concernsFactory, type FactoryPlan } from "@/lib/domain/factory"
import { observePiSocket } from "./piSocket"

export interface BrainstormData {
  /** Null until `brainstorm.get` answered, and for a null ref. */
  brainstorm: Brainstorm | null
  /** Null with `brainstorm`. */
  groups: BrainstormGroups | null
  add<R extends BrainstormRecord>(record: R, fields: Partial<BrainstormFields[R]>): Promise<void>
  /** Approve a plan = edit("plan", plan, { approved: "yes" }). `reason`: why, stored on the log line; sent only when not blank. */
  edit<R extends BrainstormRecord>(record: R, item: BrainstormItem<R>, changes: Partial<BrainstormFields[R]>, reason?: string): Promise<void>
  /** Drag: `items` the list shown (a group's items or a plan's specifications), as served. */
  move<R extends PrioritizedRecord>(record: R, items: readonly BrainstormItem<R>[], fromIndex: number, toIndex: number): Promise<void>
  /** Delete = purge: the item is gone entirely. */
  purge(record: BrainstormRecord, id: string): Promise<void>
  flush(plan: BrainstormPlan): Promise<BrainstormFlush>
  markSeen(group: BrainstormGroupKey): void
}

const seenKey = (store: string) => `gigachad:brainstorm-seen:${store}`

function storedSeen(store: string): BrainstormSeen {
  try {
    const stored = JSON.parse(localStorage.getItem(seenKey(store)) ?? "null") as BrainstormSeen | null
    const isSeen = typeof stored?.logs === "object" && stored.logs !== null && Array.isArray(stored.factory)
    return isSeen ? { logs: { ...NOTHING_SEEN.logs, ...stored.logs }, factory: stored.factory } : NOTHING_SEEN
  } catch {
    // No store (server render, a blocked store) or a broken entry: everything counts as new.
    return NOTHING_SEEN
  }
}

function storeSeen(store: string, seen: BrainstormSeen): void {
  try {
    localStorage.setItem(seenKey(store), JSON.stringify(seen))
  } catch {
    // A full or unavailable store only costs the markers after a reload.
  }
}

const isNotFound = (cause: unknown) => cause instanceof ApiError && cause.code === "not_found"

/** The plans of `brainstorm` the factory has a version of, in plan log order. */
async function readInFactory(brainstorm: Brainstorm): Promise<InFactoryPlan[]> {
  const answers = await Promise.all(brainstorm.logs.plan.items.map(async (plan) => {
    try {
      const factory = await callFactory<FactoryPlan>("plans.get", { plan: planStore(brainstorm, plan.plan_name) })
      return factory.at !== null ? [{ plan, factory }] : []
    } catch (cause) {
      if (isNotFound(cause)) return []
      throw cause
    }
  }))
  return answers.flat()
}

/**
 * The brainstorm of `brainstormRef` with its sidebar groups and mutations.
 *
 * - Read on mount, on a `sessions_changed` notice of the brainstorm store and on a reopened socket; in-factory also on factory notices
 * - Every mutation re-reads, then rejects with its ApiError if it failed
 * - A failed read keeps the last answer and is reported with `console.error`
 */
export function useBrainstorm(brainstormRef: BrainstormRef | null): BrainstormData {
  const repo = brainstormRef?.repo ?? null
  const store = brainstormRef?.store ?? null
  const refKey = repo === null || store === null ? null : `${repo}\n${store}`
  const [answered, setAnswered] = useState<{ refKey: string; brainstorm: Brainstorm; inFactory: InFactoryPlan[] } | null>(null)
  const [seen, setSeen] = useState<{ store: string; seen: BrainstormSeen } | null>(null)
  const readRef = useRef<(() => Promise<void>) | null>(null)

  useEffect(() => {
    if (repo === null || store === null || refKey === null) return
    let cancelled = false
    let latest = 0
    let latestInFactory = 0
    let lastBrainstorm: Brainstorm | null = null
    const readInFactoryOf = (brainstorm: Brainstorm, call: number) => {
      const inFactoryCall = ++latestInFactory
      const isCurrent = () => !cancelled && call === latest && inFactoryCall === latestInFactory
      return readInFactory(brainstorm).then(
        (inFactory) => { if (isCurrent()) setAnswered({ refKey, brainstorm, inFactory }) },
        (cause: unknown) => { if (isCurrent()) console.error("plans.get failed", cause) },
      )
    }
    const readBrainstorm = () => {
      const call = ++latest
      return callFactory<Brainstorm>("brainstorm.get", { repo }).then(
        (brainstorm) => {
          if (cancelled || call !== latest) return
          lastBrainstorm = brainstorm
          return readInFactoryOf(brainstorm, call)
        },
        (cause: unknown) => { if (!cancelled && call === latest) console.error("brainstorm.get failed", cause) },
      )
    }
    const readInFactoryAgain = async () => { if (lastBrainstorm) await readInFactoryOf(lastBrainstorm, latest) }
    readRef.current = readBrainstorm
    void readBrainstorm()
    const stop = observePiSocket({
      onHostEvent: (event) => {
        if (concernsBrainstorm(event, store)) void readBrainstorm()
        else if (concernsFactory(event)) void readInFactoryAgain()
      },
      onOpen: () => { void readBrainstorm() },
    }, { hold: true })
    return () => {
      cancelled = true
      readRef.current = null
      stop()
    }
  }, [repo, store, refKey])

  const current = answered !== null && answered.refKey === refKey ? answered : null
  const currentSeen = useMemo(
    () => (store === null ? NOTHING_SEEN : seen?.store === store ? seen.seen : storedSeen(store)),
    [store, seen],
  )

  /** Runs `call`, re-reads after it settles, then answers or rejects as `call` did. */
  const mutate = useCallback(async <T>(call: () => Promise<T>): Promise<T> => {
    const outcome = await call().then(
      (value) => ({ isOk: true as const, value }),
      (cause: unknown) => ({ isOk: false as const, cause }),
    )
    await readRef.current?.()
    if (!outcome.isOk) throw outcome.cause
    return outcome.value
  }, [])

  const callRecord = useCallback((record: BrainstormRecord, op: "add" | "edit" | "purge", params: Record<string, unknown>) => {
    if (repo === null) return Promise.reject(new Error("No brainstorm to change"))
    return callFactory("brainstorm.call", { repo, record, op, ...params })
  }, [repo])

  return useMemo<BrainstormData>(() => ({
    brainstorm: current?.brainstorm ?? null,
    groups: current ? brainstormGroups(current.brainstorm, current.inFactory, currentSeen) : null,
    add: (record, fields) => mutate(async () => { await callRecord(record, "add", { data: fields }) }),
    edit: (record, item, changes, reason) => mutate(async () => {
      const trimmedReason = reason?.trim()
      const reasonParam = trimmedReason ? { reason: trimmedReason } : {}
      await callRecord(record, "edit", { id: item.id, based_on_seq: item.seq, data: changes, ...reasonParam })
    }),
    move: (record, items, fromIndex, toIndex) => mutate(async () => {
      const seqById = new Map(items.map((item) => [item.id, item.seq]))
      const prioritized = items.map((item) => ({ id: item.id, priority: item.priority }))
      for (const { id, priority } of priorityEdits(prioritized, fromIndex, toIndex)) {
        await callRecord(record, "edit", { id, based_on_seq: seqById.get(id), data: { priority } })
      }
    }),
    purge: (record, id) => mutate(async () => { await callRecord(record, "purge", { id }) }),
    flush: (plan) => mutate(() => {
      if (repo === null) return Promise.reject(new Error("No brainstorm to flush"))
      return callFactory<BrainstormFlush>("brainstorm.flush", { repo, plan_name: plan.plan_name })
    }),
    markSeen: (group) => {
      if (store === null || current === null) return
      const marked = markGroupSeen(currentSeen, group, current.brainstorm, current.inFactory)
      storeSeen(store, marked)
      setSeen({ store, seen: marked })
    },
  }), [current, currentSeen, mutate, callRecord, repo, store])
}

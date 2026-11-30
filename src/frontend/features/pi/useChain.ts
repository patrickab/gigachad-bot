// The data of a factory session's sidebar. Consumes the core's `chain.get`, `chain.call`, `chain.flush` and `plans.get`
// (contract chain-interfaces), provides `useChain`: the chain, its sidebar groups with seen markers, and its mutations.
import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { ApiError, callFactory } from "@/lib/backend/api"
import {
  chainGroups, concernsChain, markGroupSeen, NOTHING_SEEN, priorityEdits,
  type Chain, type ChainFields, type ChainFlush, type ChainGroupKey, type ChainGroups, type ChainItem, type ChainPlan,
  type ChainRecord, type ChainRef, type ChainSeen, type InFactoryPlan, type PrioritizedRecord,
} from "@/lib/domain/chain"
import { concernsFactory, type FactoryPlan } from "@/lib/domain/factory"
import { observePiSocket } from "./piSocket"

export interface ChainData {
  /** Null until `chain.get` answered, and for a null ref. */
  chain: Chain | null
  /** Null with `chain`. */
  groups: ChainGroups | null
  add<R extends ChainRecord>(record: R, fields: Partial<ChainFields[R]>): Promise<void>
  /** Approve a plan = edit("plan", plan, { approved: "yes" }). */
  edit<R extends ChainRecord>(record: R, item: ChainItem<R>, changes: Partial<ChainFields[R]>): Promise<void>
  /** Drag: `items` the list shown (a group's items or a plan's specifications), as served. */
  move<R extends PrioritizedRecord>(record: R, items: readonly ChainItem<R>[], fromIndex: number, toIndex: number): Promise<void>
  /** Delete = purge: the item is gone entirely. */
  purge(record: ChainRecord, id: string): Promise<void>
  flush(plan: ChainPlan): Promise<ChainFlush>
  markSeen(group: ChainGroupKey): void
}

const seenKey = (store: string) => `gigachad:chain-seen:${store}`

function storedSeen(store: string): ChainSeen {
  try {
    const stored = JSON.parse(localStorage.getItem(seenKey(store)) ?? "null") as ChainSeen | null
    const isSeen = typeof stored?.logs === "object" && stored.logs !== null && Array.isArray(stored.factory)
    return isSeen ? { logs: { ...NOTHING_SEEN.logs, ...stored.logs }, factory: stored.factory } : NOTHING_SEEN
  } catch {
    // No store (server render, a blocked store) or a broken entry: everything counts as new.
    return NOTHING_SEEN
  }
}

function storeSeen(store: string, seen: ChainSeen): void {
  try {
    localStorage.setItem(seenKey(store), JSON.stringify(seen))
  } catch {
    // A full or unavailable store only costs the markers after a reload.
  }
}

const isNotFound = (cause: unknown) => cause instanceof ApiError && cause.code === "not_found"

/** The plans of `chain` the factory has a version of, in plan log order. */
async function readInFactory(chain: Chain): Promise<InFactoryPlan[]> {
  const answers = await Promise.all(chain.logs.plan.items.map(async (plan) => {
    try {
      const factory = await callFactory<FactoryPlan>("plans.get", { plan: plan.plan_name })
      return factory.at !== null ? [{ plan, factory }] : []
    } catch (cause) {
      if (isNotFound(cause)) return []
      throw cause
    }
  }))
  return answers.flat()
}

/**
 * The chain of `chainRef` with its sidebar groups and mutations.
 *
 * - Read on mount, on a `sessions_changed` notice of the chain store and on a reopened socket; in-factory also on factory notices
 * - Every mutation re-reads, then rejects with its ApiError if it failed
 * - A failed read keeps the last answer and is reported with `console.error`
 */
export function useChain(chainRef: ChainRef | null): ChainData {
  const repo = chainRef?.repo ?? null
  const store = chainRef?.store ?? null
  const refKey = repo === null || store === null ? null : `${repo}\n${store}`
  const [answered, setAnswered] = useState<{ refKey: string; chain: Chain; inFactory: InFactoryPlan[] } | null>(null)
  const [seen, setSeen] = useState<{ store: string; seen: ChainSeen } | null>(null)
  const readRef = useRef<(() => Promise<void>) | null>(null)

  useEffect(() => {
    if (repo === null || store === null || refKey === null) return
    let cancelled = false
    let latest = 0
    let latestInFactory = 0
    let lastChain: Chain | null = null
    const readInFactoryOf = (chain: Chain, call: number) => {
      const inFactoryCall = ++latestInFactory
      const isCurrent = () => !cancelled && call === latest && inFactoryCall === latestInFactory
      return readInFactory(chain).then(
        (inFactory) => { if (isCurrent()) setAnswered({ refKey, chain, inFactory }) },
        (cause: unknown) => { if (isCurrent()) console.error("plans.get failed", cause) },
      )
    }
    const readChain = () => {
      const call = ++latest
      return callFactory<Chain>("chain.get", { repo }).then(
        (chain) => {
          if (cancelled || call !== latest) return
          lastChain = chain
          return readInFactoryOf(chain, call)
        },
        (cause: unknown) => { if (!cancelled && call === latest) console.error("chain.get failed", cause) },
      )
    }
    const readInFactoryAgain = async () => { if (lastChain) await readInFactoryOf(lastChain, latest) }
    readRef.current = readChain
    void readChain()
    const stop = observePiSocket({
      onHostEvent: (event) => {
        if (concernsChain(event, store)) void readChain()
        else if (concernsFactory(event)) void readInFactoryAgain()
      },
      onOpen: () => { void readChain() },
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

  const callTool = useCallback((tool: string, args: Record<string, unknown>) => {
    if (repo === null) return Promise.reject(new Error("No chain to change"))
    return callFactory("chain.call", { repo, tool, args })
  }, [repo])

  return useMemo<ChainData>(() => ({
    chain: current?.chain ?? null,
    groups: current ? chainGroups(current.chain, current.inFactory, currentSeen) : null,
    add: (record, fields) => mutate(async () => { await callTool(`${record}_add`, { ...fields }) }),
    edit: (record, item, changes) => mutate(async () => {
      await callTool(`${record}_edit`, { id: item.id, based_on_seq: item.seq, ...changes })
    }),
    move: (record, items, fromIndex, toIndex) => mutate(async () => {
      const seqById = new Map(items.map((item) => [item.id, item.seq]))
      const prioritized = items.map((item) => ({ id: item.id, priority: item.priority }))
      for (const { id, priority } of priorityEdits(prioritized, fromIndex, toIndex)) {
        await callTool(`${record}_edit`, { id, based_on_seq: seqById.get(id), priority })
      }
    }),
    purge: (record, id) => mutate(async () => { await callTool(`${record}_purge`, { id }) }),
    flush: (plan) => mutate(() => {
      if (repo === null) return Promise.reject(new Error("No chain to flush"))
      return callFactory<ChainFlush>("chain.flush", { repo, plan_name: plan.plan_name })
    }),
    markSeen: (group) => {
      if (store === null || current === null) return
      const marked = markGroupSeen(currentSeen, group, current.chain, current.inFactory)
      storeSeen(store, marked)
      setSeen({ store, seen: marked })
    },
  }), [current, currentSeen, mutate, callTool, repo, store])
}

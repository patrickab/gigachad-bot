// The factory work of an agent thread, for the Pi tab's factory part (./useThreadFactory) and the phone's thread screen.
// - The factory's origin is the harness's own session id (`summary.harnessSessionId`), the thread id until the harness started. The
//   thread id is read as well (a brainstorm opened before the start), and for a thread imported from a Pi session that session's
//   id (its old waves), taken from the session file's name `<timestamp>_<session id>.jsonl`
// - Consumes `useSessionWaves` (one read per origin) and the thread's summary
"use client"

import { useMemo } from "react"
import { useThreadSelector } from "@/features/threads/useThread"
import type { LiveThreadState } from "@/lib/client"
import type { FactoryAgentRow } from "@/lib/domain/factory"
import { useSessionWaves, type SessionFactory } from "./useSessionWaves"

export interface ThreadWork {
  origin: string
  /** The thread's other ids its factory work may be recorded under. */
  otherOwnIds: string[]
  waves: SessionFactory["waves"]
  brainstorm: SessionFactory["brainstorm"]
  activeAgents: FactoryAgentRow[]
  /** What the factory ran for the thread cost in dollars, null while no read knows it. */
  cost: number | null
  /** Every id was read and none failed: only then is a missing brainstorm known to be missing. */
  isRead: boolean
  error: string | null
  /** Read the origin's work again. */
  refresh: SessionFactory["refresh"]
}

const PI_SESSION_FILE = /_([^/_]+)\.jsonl$/

/** The original Pi session id of a thread imported from a Pi session file, else null. */
function importedPiSessionId(state: LiveThreadState): string | null {
  const imported = state.summary?.imported
  if (imported?.source !== "pi") return null
  return PI_SESSION_FILE.exec(imported.path)?.[1] ?? null
}

const selectHarnessSessionId = (state: LiveThreadState): string | null => state.summary?.harnessSessionId ?? null

/** The items of all lists, each id once, earlier lists' first. */
function mergeById<T extends { id: string }>(...lists: readonly (readonly T[])[]): T[] {
  const byId = new Map<string, T>()
  for (const item of lists.flat()) if (!byId.has(item.id)) byId.set(item.id, item)
  return [...byId.values()]
}

const activeRows = (factory: SessionFactory): FactoryAgentRow[] => factory.agents?.rows.filter((row) => row.active) ?? []

/** The sum of the factories' known costs, null while none is known. */
function knownCost(factories: readonly SessionFactory[]): number | null {
  const costs = factories.flatMap((factory) => factory.tree?.header.cost ?? [])
  return costs.length === 0 ? null : costs.reduce((total, cost) => total + cost, 0)
}

const isGoodRead = (id: string | null, factory: SessionFactory) => id === null || (factory.tree !== null && factory.error === null)

/** The factory work recorded under any id of thread `threadId`; empty for a thread that supervises none. */
export function useThreadWork(threadId: string): ThreadWork {
  const harnessSessionId = useThreadSelector(threadId, selectHarnessSessionId)
  const importedSessionId = useThreadSelector(threadId, importedPiSessionId)
  const origin = harnessSessionId ?? threadId
  // An id read already is null here: each origin is read once
  const otherThreadId = origin === threadId ? null : threadId
  const otherImportedId = importedSessionId === origin || importedSessionId === threadId ? null : importedSessionId
  const otherOwnIds = useMemo(() => [otherThreadId, otherImportedId].filter((id) => id !== null), [otherThreadId, otherImportedId])
  const own = useSessionWaves(origin)
  const thread = useSessionWaves(otherThreadId)
  const imported = useSessionWaves(otherImportedId)

  const waves = useMemo(() => mergeById(own.waves, thread.waves, imported.waves), [own.waves, thread.waves, imported.waves])
  const activeAgents = useMemo(() => mergeById(activeRows(own), activeRows(thread), activeRows(imported)), [own, thread, imported])
  return {
    origin, otherOwnIds, waves, activeAgents,
    brainstorm: own.brainstorm ?? thread.brainstorm ?? imported.brainstorm,
    cost: knownCost([own, thread, imported]),
    isRead: isGoodRead(origin, own) && isGoodRead(otherThreadId, thread) && isGoodRead(otherImportedId, imported),
    error: own.error ?? thread.error ?? imported.error,
    refresh: own.refresh,
  }
}

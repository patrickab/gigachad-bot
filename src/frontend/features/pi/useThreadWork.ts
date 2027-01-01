// The factory work of an agent thread, merged over every id it may be recorded under.
"use client"

import { useMemo } from "react"
import { useThreadSelector } from "@/features/threads/useThread"
import type { LiveThreadState } from "@/lib/client"
import type { FactoryAgentRow } from "@/lib/domain/factory"
import { useSessionWaves, type SessionFactory } from "@/features/factory/panel/useSessionWaves"

export interface ThreadWork {
  origin: string
  /** The thread's other ids its factory work may be recorded under. */
  otherOwnIds: string[]
  waves: SessionFactory["waves"]
  brainstorm: SessionFactory["brainstorm"]
  activeAgents: FactoryAgentRow[]
  /** The ids the factory ran agents for, however long ago: only these are worth a read of their ended agents. At most three. */
  agentOrigins: string[]
  /** What the factory ran for the thread cost in dollars, null while no read knows it. */
  cost: number | null
  /** It started waves or plans in its chat: the factory view is for such sessions only. Null until that is known. */
  isFactorySession: boolean | null
  /** Every id was read and none failed: only then is a missing brainstorm known to be missing. */
  isRead: boolean
  error: string | null
  /** Read the origin's work again. */
  refresh: SessionFactory["refresh"]
}

// `<timestamp>_<session id>.jsonl`
const PI_SESSION_FILE = /_([^/_]+)\.jsonl$/

function importedPiSessionId(state: LiveThreadState): string | null {
  const imported = state.summary?.imported
  if (imported?.source !== "pi") return null
  return PI_SESSION_FILE.exec(imported.path)?.[1] ?? null
}

const selectIsSupervisor = (state: LiveThreadState): boolean => state.summary?.isSupervisor ?? false

const selectIsLoaded = (state: LiveThreadState): boolean => state.summary !== null

const selectHarnessSessionId = (state: LiveThreadState): string | null => state.summary?.harnessSessionId ?? null

function mergeById<T extends { id: string }>(...lists: readonly (readonly T[])[]): T[] {
  const byId = new Map<string, T>()
  for (const item of lists.flat()) if (!byId.has(item.id)) byId.set(item.id, item)
  return [...byId.values()]
}

function knownCost(factories: readonly SessionFactory[]): number | null {
  const costs = factories.flatMap((factory) => factory.cost ?? [])
  return costs.length === 0 ? null : costs.reduce((total, cost) => total + cost, 0)
}

// A known cost alone tells of agents outside waves that ended
const hasAgents = ({ waves, activeAgents, brainstorm, cost }: SessionFactory) =>
  waves.length > 0 || activeAgents.length > 0 || brainstorm !== null || cost !== null

const isGoodRead = (id: string | null, factory: SessionFactory) => id === null || (factory.isRead && factory.error === null)

// The harness's session id is the factory's origin. The thread id is read too (a brainstorm opened before the harness started),
// and an imported thread's Pi session id (its old waves). One equal to an earlier one is null.
function useOwnIds(threadId: string) {
  const harnessSessionId = useThreadSelector(threadId, selectHarnessSessionId)
  const importedSessionId = useThreadSelector(threadId, importedPiSessionId)
  const origin = harnessSessionId ?? threadId
  const otherThreadId = origin === threadId ? null : threadId
  const otherImportedId = importedSessionId === origin || importedSessionId === threadId ? null : importedSessionId
  const otherOwnIds = useMemo(() => [otherThreadId, otherImportedId].filter((id) => id !== null), [otherThreadId, otherImportedId])
  return { origin, otherThreadId, otherImportedId, otherOwnIds }
}

/** The harness's own id first. */
export function useThreadSessionIds(threadId: string): string[] {
  const { origin, otherOwnIds } = useOwnIds(threadId)
  return useMemo(() => [origin, ...otherOwnIds], [origin, otherOwnIds])
}

export function useThreadWork(threadId: string): ThreadWork {
  const { origin, otherThreadId, otherImportedId, otherOwnIds } = useOwnIds(threadId)
  const isSupervisor = useThreadSelector(threadId, selectIsSupervisor)
  const isLoaded = useThreadSelector(threadId, selectIsLoaded)
  const own = useSessionWaves(origin)
  const thread = useSessionWaves(otherThreadId)
  const imported = useSessionWaves(otherImportedId)

  const waves = useMemo(() => mergeById(own.waves, thread.waves, imported.waves), [own.waves, thread.waves, imported.waves])
  const activeAgents = useMemo(() => mergeById(own.activeAgents, thread.activeAgents, imported.activeAgents), [own.activeAgents, thread.activeAgents, imported.activeAgents])
  const brainstorm = own.brainstorm ?? thread.brainstorm ?? imported.brainstorm
  const isRead = isGoodRead(origin, own) && isGoodRead(otherThreadId, thread) && isGoodRead(otherImportedId, imported)
  const hasOwnAgents = hasAgents(own)
  const hasThreadAgents = hasAgents(thread)
  const hasImportedAgents = hasAgents(imported)
  const agentOrigins = useMemo(() => [hasOwnAgents && origin, hasThreadAgents && otherThreadId, hasImportedAgents && otherImportedId].filter((id) => typeof id === "string"),
    [hasOwnAgents, hasThreadAgents, hasImportedAgents, origin, otherThreadId, otherImportedId])
  const hasFactoryWork = isSupervisor || brainstorm !== null || waves.length > 0
  // Before the thread is loaded its other ids are unknown, and work may be recorded under them
  const isKnown = hasFactoryWork || (isLoaded && isRead)
  return {
    origin, otherOwnIds, waves, activeAgents, agentOrigins, brainstorm,
    isFactorySession: isKnown ? hasFactoryWork : null,
    cost: knownCost([own, thread, imported]),
    isRead,
    error: own.error ?? thread.error ?? imported.error,
    refresh: own.refresh,
  }
}

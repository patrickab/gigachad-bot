// The factory part of a Pi tab's thread (contract thread-tab-parts): the Factory panel for `ThreadView`'s `aside` and the top bar's
// Factory button and active agents.
// - The factory's origin is the harness's own session id (`summary.harnessSessionId`), the thread id until the harness started. The
//   thread id is read as well (a brainstorm opened before the start), and for a thread imported from a Pi session that session's
//   id (its old waves), taken from the session file's name `<timestamp>_<session id>.jsonl`
// - `header.cost` is what the factory ran for the thread (under any of these ids) cost, null while no read knows it
// - Shown only under an agent window host; the panel only while the thread has factory work (brainstorm or waves) or an error
// - `FactorySidebar` loads when it first shows; it takes `revealKey` on mount, so the click that loads it reveals it too
// - Consumes `useSessionWaves` (one read per origin), `FactorySidebar`, `callFactory("brainstorm.open")` and the thread's summary
"use client"

import dynamic from "next/dynamic"
import { useCallback, useMemo, useState, type ReactNode } from "react"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { type LiveThreadState, callFactory } from "@/lib/client"
import { useThreadSelector } from "@/features/threads/useThread"
import type { FactoryAgentRow } from "@/lib/domain/factory"
import { useAgentWindow } from "./agentWindow"
import type { PiTopBarHeader } from "./PiTopBar"
import { useSessionWaves, type SessionFactory } from "./useSessionWaves"
import { describeError } from "@/lib/utils"

const LazyFactorySidebar = dynamic(
  () => import("./FactorySidebar").then((m) => ({ default: m.FactorySidebar })),
  { ssr: false },
)

export interface ThreadFactory {
  /** The Factory panel, null while there is none to show. */
  aside: ReactNode | null
  header: Pick<PiTopBarHeader, "onOpenFactory" | "activeAgents"> & {
    /** Dollars the factory's agents cost for the thread, null while unknown. */
    cost: number | null
  }
}

const PI_SESSION_FILE = /_([^/_]+)\.jsonl$/

/** The original Pi session id of a thread imported from a Pi session file, else null. */
export function importedPiSessionId(state: LiveThreadState): string | null {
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

/** The Factory panel and top bar fields of thread `threadId`, whose folder is `repo`. */
export function useThreadFactory(threadId: string, repo: string): ThreadFactory {
  const isFactoryShown = useAgentWindow() !== null
  const harnessSessionId = useThreadSelector(threadId, selectHarnessSessionId)
  const importedSessionId = useThreadSelector(threadId, importedPiSessionId)
  const origin = harnessSessionId ?? threadId
  // An id read already is null here: each origin is read once
  const otherThreadId = origin === threadId ? null : threadId
  const otherImportedId = importedSessionId === origin || importedSessionId === threadId ? null : importedSessionId
  const otherOwnIds = useMemo(() => [otherThreadId, otherImportedId].filter((id) => id !== null), [otherThreadId, otherImportedId])
  const ownWaves = useSessionWaves(origin)
  const threadWaves = useSessionWaves(otherThreadId)
  const importedWaves = useSessionWaves(otherImportedId)

  const waves = useMemo(
    () => mergeById(ownWaves.waves, threadWaves.waves, importedWaves.waves),
    [ownWaves.waves, threadWaves.waves, importedWaves.waves],
  )
  const brainstorm = ownWaves.brainstorm ?? threadWaves.brainstorm ?? importedWaves.brainstorm
  const activeAgents = useMemo(
    () => mergeById(activeRows(ownWaves), activeRows(threadWaves), activeRows(importedWaves)),
    [ownWaves, threadWaves, importedWaves],
  )
  const readError = ownWaves.error ?? threadWaves.error ?? importedWaves.error
  const cost = knownCost([ownWaves, threadWaves, importedWaves])

  // Counts the owner's clicks: the panel reveals its tab on each, also when it mounts once the brainstorm exists
  const [factoryRequests, setFactoryRequests] = useState(0)
  const [openError, setOpenError] = useState<string | null>(null)
  // Only good reads tell that the thread has no brainstorm: before them or after a failed one, opening would re-point an
  // existing brainstorm at the thread's folder
  const isRead = (id: string | null, factory: SessionFactory) => id === null || (factory.tree !== null && factory.error === null)
  const isBrainstormKnown = isRead(origin, ownWaves) && isRead(otherThreadId, threadWaves) && isRead(otherImportedId, importedWaves)
  const { refresh } = ownWaves
  // A thread without a brainstorm gets one first: the panel's brainstorm is where its factory work starts
  const openFactory = useCallback(async () => {
    try {
      if (!brainstorm && isBrainstormKnown) {
        await callFactory("brainstorm.open", { repo }, { origin })
        refresh()
      }
      setOpenError(null)
    } catch (cause) {
      console.error("brainstorm.open failed", cause)
      setOpenError(`brainstorm.open failed: ${describeError(cause)}`)
    }
    setFactoryRequests((count) => count + 1)
  }, [brainstorm, isBrainstormKnown, repo, origin, refresh])

  const error = openError ?? readError
  const hasFactoryWork = brainstorm !== null || waves.length > 0
  const isPanelShown = isFactoryShown && (hasFactoryWork || openError !== null)
  const revealKey = factoryRequests > 0 ? String(factoryRequests) : null
  const aside = isPanelShown
    ? <ErrorBoundary resetLabel="Reload factory panel"><LazyFactorySidebar factory={{ brainstorm, waves }} origin={origin} otherOwnIds={otherOwnIds} revealKey={revealKey} error={error} /></ErrorBoundary>
    : null
  return { aside, header: { activeAgents, cost, onOpenFactory: isFactoryShown ? () => void openFactory() : undefined } }
}

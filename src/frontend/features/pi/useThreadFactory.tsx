// The factory part of a Pi tab's thread (contract thread-tab-parts): the Factory panel for `ThreadView`'s `aside` and the top bar's
// Factory button and active agents.
// - The factory's origin is the thread id; a thread imported from a Pi session also reads the waves of that session's id (its
//   old waves), taken from the session file's name `<timestamp>_<session id>.jsonl`
// - `header.cost` is what the factory ran for the thread (and its original Pi session) cost, null while no read knows it
// - Shown only under an agent window host; the panel only while the thread has factory work (brainstorm or waves) or an error
// - Consumes `useSessionWaves` (one read per origin), `FactorySidebar`, `callFactory("brainstorm.open")` and the thread's summary
"use client"

import { useCallback, useMemo, useState, type ReactNode } from "react"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import type { LiveThreadState } from "@/features/threads/liveThread"
import { useThreadSelector } from "@/features/threads/useThread"
import { callFactory } from "@/lib/backend/api"
import type { FactoryAgentRow } from "@/lib/domain/factory"
import { useAgentWindow } from "./agentWindow"
import { FactorySidebar } from "./FactorySidebar"
import type { PiTopBarHeader } from "./PiTopBar"
import { useSessionWaves, type SessionFactory } from "./useSessionWaves"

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

/** The items of both lists, each id once, `primary`'s first. */
function mergeById<T extends { id: string }>(primary: readonly T[], secondary: readonly T[]): T[] {
  const primaryIds = new Set(primary.map((item) => item.id))
  return [...primary, ...secondary.filter((item) => !primaryIds.has(item.id))]
}

const activeRows = (factory: SessionFactory): FactoryAgentRow[] => factory.agents?.rows.filter((row) => row.active) ?? []

/** The sum of the factories' known costs, null while none is known. */
function knownCost(factories: readonly SessionFactory[]): number | null {
  const costs = factories.flatMap((factory) => factory.tree?.header.cost ?? [])
  return costs.length === 0 ? null : costs.reduce((total, cost) => total + cost, 0)
}

const describeFailure = (cause: unknown) => (cause instanceof Error ? cause.message : String(cause))

/** The Factory panel and top bar fields of thread `threadId`, whose folder is `repo`. */
export function useThreadFactory(threadId: string, repo: string): ThreadFactory {
  const isFactoryShown = useAgentWindow() !== null
  const piSessionId = useThreadSelector(threadId, importedPiSessionId)
  const threadWaves = useSessionWaves(threadId)
  const piSessionWaves = useSessionWaves(piSessionId)

  const waves = useMemo(() => mergeById(threadWaves.waves, piSessionWaves.waves), [threadWaves.waves, piSessionWaves.waves])
  const brainstorm = threadWaves.brainstorm ?? piSessionWaves.brainstorm
  const activeAgents = useMemo(() => mergeById(activeRows(threadWaves), activeRows(piSessionWaves)), [threadWaves, piSessionWaves])
  const readError = threadWaves.error ?? piSessionWaves.error
  const cost = knownCost([threadWaves, piSessionWaves])

  // Counts the owner's clicks: the panel reveals its tab on each, also when it mounts once the brainstorm exists
  const [factoryRequests, setFactoryRequests] = useState(0)
  const [openError, setOpenError] = useState<string | null>(null)
  // Only good reads tell that the thread has no brainstorm: before them or after a failed one, opening would re-point an
  // existing brainstorm at the thread's folder
  const isPiSessionRead = piSessionId === null || (piSessionWaves.tree !== null && piSessionWaves.error === null)
  const isBrainstormKnown = threadWaves.tree !== null && threadWaves.error === null && isPiSessionRead
  const { refresh } = threadWaves
  // A thread without a brainstorm gets one first: the panel's brainstorm is where its factory work starts
  const openFactory = useCallback(async () => {
    try {
      if (!brainstorm && isBrainstormKnown) {
        await callFactory("brainstorm.open", { repo }, { origin: threadId })
        refresh()
      }
      setOpenError(null)
    } catch (cause) {
      console.error("brainstorm.open failed", cause)
      setOpenError(`brainstorm.open failed: ${describeFailure(cause)}`)
    }
    setFactoryRequests((count) => count + 1)
  }, [brainstorm, isBrainstormKnown, repo, threadId, refresh])

  const error = openError ?? readError
  const hasFactoryWork = brainstorm !== null || waves.length > 0
  const isPanelShown = isFactoryShown && (hasFactoryWork || openError !== null)
  const revealKey = factoryRequests > 0 ? String(factoryRequests) : null
  const aside = isPanelShown
    ? <ErrorBoundary resetLabel="Reload factory panel"><FactorySidebar factory={{ brainstorm, waves }} origin={threadId} revealKey={revealKey} error={error} /></ErrorBoundary>
    : null
  return { aside, header: { activeAgents, cost, onOpenFactory: isFactoryShown ? () => void openFactory() : undefined } }
}

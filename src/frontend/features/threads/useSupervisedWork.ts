// What the factory does right now for the sessions that started waves, for the inbox's dots.
// - One read for all sessions, and none while no session listed started a wave: each read starts a factory process on the host
// - A failed read keeps the last answer: the dots then show what was true last
import { useMemo } from "react"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { FACTORY_VIEWS, factoryRead, type FactoryWork, type SessionRow } from "@/lib/client"
import type { FactoryWaveRow } from "@/lib/domain/factory"

/** The work `wave` adds to its session, null while no runner holds it or it waits behind another. A review counts as merging, as on the wave's own dot. */
function workOf({ running, stage }: FactoryWaveRow): keyof FactoryWork | null {
  if (!running) return null
  if (stage === "reviewing" || stage === "merging") return "merging"
  return stage === "orchestrating" || stage === "building" ? "building" : null
}

/** The work under way of every session, by the id its waves name as origin: the harness's own or the thread's. */
function workByOrigin(waves: readonly FactoryWaveRow[]): ReadonlyMap<string, FactoryWork> {
  const works = new Map<string, FactoryWork>()
  for (const wave of waves) {
    const work = workOf(wave)
    if (work === null || !wave.origin) continue
    works.set(wave.origin, { ...(works.get(wave.origin) ?? { building: false, merging: false }), [work]: true })
  }
  return works
}

const NO_WAVES: FactoryWaveRow[] = []

function workFinder(works: ReadonlyMap<string, FactoryWork>): (row: SessionRow) => FactoryWork | undefined {
  return ({ thread }) => {
    if (!thread.isSupervisor) return undefined
    return works.get(thread.threadId) ?? (thread.harnessSessionId ? works.get(thread.harnessSessionId) : undefined)
  }
}

/** Finds the factory work of a session in the last answer read; reads nothing itself. */
export function heldSupervisedWork(): (row: SessionRow) => FactoryWork | undefined {
  return workFinder(workByOrigin(factoryRead(FACTORY_VIEWS.inbox.waves()).resource.get()?.waveRows ?? NO_WAVES))
}

/** Finds the factory work under way of a session, undefined without any; kept current while the page is visible and `rows` holds a session that started a wave. */
export function useSupervisedWork(rows: readonly SessionRow[]): (row: SessionRow) => FactoryWork | undefined {
  const hasSupervisor = rows.some((row) => row.thread.isSupervisor)
  const { answer } = useFactoryRead(hasSupervisor ? FACTORY_VIEWS.inbox.waves() : null)
  const waves = answer?.waveRows ?? NO_WAVES
  const works = useMemo(() => workByOrigin(waves), [waves])
  return workFinder(works)
}

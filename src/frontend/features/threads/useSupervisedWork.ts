// What the factory does right now for the sessions that started waves, for the dots of the session lists.
import { useMemo, useSyncExternalStore } from "react"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { FACTORY_VIEWS, factoryRead, subscribeFactoryReads, type FactoryWork, type SessionRow, type ThreadSummary } from "@/lib/client"
import type { FactoryWaveRow } from "@/lib/domain/factory"

/** The work a wave adds to its session, null while it is not under way. A review counts as merging, as on the wave's own dot. */
function workOf({ running, stage }: FactoryWaveRow): keyof FactoryWork | null {
  if (!running) return null
  if (stage === "reviewing" || stage === "merging") return "merging"
  return stage === "orchestrating" || stage === "building" ? "building" : null
}

/** By the session id the waves name: the harness's own or the thread's. */
function workByOrigin(waves: readonly FactoryWaveRow[]): ReadonlyMap<string, FactoryWork> {
  const works = new Map<string, FactoryWork>()
  for (const wave of waves) {
    const work = workOf(wave)
    if (work === null || !wave.origin) continue
    works.set(wave.origin, { ...(works.get(wave.origin) ?? { building: false, merging: false }), [work]: true })
  }
  return works
}

const NO_WAVES: readonly FactoryWaveRow[] = []

function workFinder(works: ReadonlyMap<string, FactoryWork>): (row: Pick<SessionRow, "thread">) => FactoryWork | undefined {
  return ({ thread }) => {
    if (!thread.isSupervisor) return undefined
    return works.get(thread.threadId) ?? (thread.harnessSessionId ? works.get(thread.harnessSessionId) : undefined)
  }
}

const heldWaves = (): readonly FactoryWaveRow[] => factoryRead(FACTORY_VIEWS.inbox.waves()).answer()?.waveRows ?? NO_WAVES

/** Finds a session's factory work in the last answer read; reads nothing itself. */
export function heldSupervisedWork(): (row: Pick<SessionRow, "thread">) => FactoryWork | undefined {
  return workFinder(workByOrigin(heldWaves()))
}

/** The factory work of `thread`, read anew; none when the read fails. */
export async function readSupervisedWork(thread: ThreadSummary): Promise<FactoryWork | undefined> {
  const waves = factoryRead(FACTORY_VIEWS.inbox.waves())
  await waves.refresh()
  return waves.failure() ? undefined : heldSupervisedWork()({ thread })
}

/** `heldSupervisedWork`, following every answer another view reads. */
export function useHeldSupervisedWork(): (row: Pick<SessionRow, "thread">) => FactoryWork | undefined {
  const waves = useSyncExternalStore(subscribeFactoryReads, heldWaves, () => NO_WAVES)
  const works = useMemo(() => workByOrigin(waves), [waves])
  return workFinder(works)
}

/** Keeps the factory work of `rows` current for the `held` functions, while the page is visible. */
export function useSupervisedWorkReads(rows: readonly SessionRow[]): void {
  const hasSupervisor = rows.some((row) => row.thread.isSupervisor)
  // Each read starts a factory process on the host: none while no listed session started a wave
  useFactoryRead(hasSupervisor ? FACTORY_VIEWS.inbox.waves() : null)
}

// The fast-lane cards of a repo for the Plans tab: the shared `tasks.list` with the time it was read, provides `useFastLaneTasks`.
// - Reads through `useFactoryRead` (contract factory-read-client), so an open task board of the repo shares the read
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { factoryRead, FACTORY_VIEWS } from "@/lib/client"
import type { FactoryListedTask } from "@/lib/domain/factory"

/** The tasks of a repo and when they were read (ms), the clock the 7-day window counts from. */
export interface ReadTasks { tasks: FactoryListedTask[]; readAtMs: number }

const NO_TASKS: ReadTasks = { tasks: [], readAtMs: 0 }

/** The tasks of `repo` in the default window of `tasks.list`, which holds all `fastLaneSections` shows, as of the last read, none until the first answer; read only while `isShown`. */
export function useFastLaneTasks(repo: string, isShown = true): ReadTasks {
  const declared = FACTORY_VIEWS.plansPanel.fastLaneTasks(repo)
  const { answer } = useFactoryRead(declared, { isShown })
  return answer ? { tasks: answer.tasks, readAtMs: factoryRead(declared).readAtMs() } : NO_TASKS
}

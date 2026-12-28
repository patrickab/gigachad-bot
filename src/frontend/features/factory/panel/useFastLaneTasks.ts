// Reads a repo's factory tasks for the overview's fast-lane cards, with the time they were read.
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { factoryRead, FACTORY_VIEWS } from "@/lib/client"
import type { FactoryTask } from "@/lib/domain/factory"

export interface ReadTasks { tasks: FactoryTask[]; readAtMs: number }

const NO_TASKS: ReadTasks = { tasks: [], readAtMs: 0 }

/** None until the first answer; reads only while `isShown`. */
export function useFastLaneTasks(repo: string, isShown = true): ReadTasks {
  const declared = FACTORY_VIEWS.plansPanel.fastLaneTasks(repo)
  const { answer } = useFactoryRead(declared, { isShown })
  return answer ? { tasks: answer.tasks, readAtMs: factoryRead(declared).readAtMs() } : NO_TASKS
}

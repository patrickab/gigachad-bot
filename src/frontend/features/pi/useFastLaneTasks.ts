// The fast-lane cards of a repo for the Plans tab: the core's `tasks.list` as the parsed tasks, provides `useFastLaneTasks`.
// - Every answer passes `parseFactoryAnswer` (contract factory-answer-parser): a rejected one is a failed read
// - Read on mount, on pi-host's notices of the factory and on a reopened socket; a failed read keeps the last tasks
import { useEffect, useState } from "react"
import { callFactory } from "@/lib/backend/api"
import { concernsFactory, type FactoryListedTask } from "@/lib/domain/factory"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"
import { observePiSocket } from "./piSocket"

/** The tasks of a repo and when they were read (ms), the clock the 7-day window counts from. */
export interface ReadTasks { tasks: FactoryListedTask[]; readAtMs: number }

const NO_TASKS: ReadTasks = { tasks: [], readAtMs: 0 }

/** The tasks of `repo` as of the last read, none until the first answer. */
export function useFastLaneTasks(repo: string): ReadTasks {
  const [answered, setAnswered] = useState<{ repo: string; read: ReadTasks } | null>(null)

  useEffect(() => {
    let isCancelled = false
    const read = () => callFactory<unknown>("tasks.list", { repo }).then(
      (value) => {
        if (isCancelled) return
        const parsed = parseFactoryAnswer("tasks.list", value)
        if (parsed.ok) setAnswered({ repo, read: { tasks: parsed.answer.tasks, readAtMs: Date.now() } })
        else console.error(parsed.problem, value)
      },
      (cause: unknown) => {
        if (!isCancelled) console.error("tasks.list failed", cause)
      },
    )
    void read()
    const stop = observePiSocket({
      onHostEvent: (event) => {
        if (concernsFactory(event)) void read()
      },
      onOpen: () => { void read() },
    }, { hold: true })
    return () => {
      isCancelled = true
      stop()
    }
  }, [repo])

  return answered?.repo === repo ? answered.read : NO_TASKS
}

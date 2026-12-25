// Task and wave lists of the factory repos, shared by the board and the task view, and the starts still on their way.
// Consumes the shared factory reads (contract factory-read-client) and the core's `tasks.start` and `tasks.get`, provides
// `useFactoryTasks`, `useFactoryTask`, `useTaskRepo`, `useTaskLastMessage`, `useFactoryLaunches`, `startTask`, `launchTask`,
// `retryLaunch` and `dismissLaunch`.
// - Trap: a listed task has no `lastMessage`; only `tasks.get` answers it (`useTaskLastMessage`)
import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { callFactory, factoryRead, heldFactoryAnswers, subscribeFactoryReads } from "@/lib/client"
import { type FactoryTask, type FactoryTaskDetail, type FactoryTaskStart, type FactoryWave } from "@/lib/domain/factory"
import { errorMessage } from "@/lib/utils"

const NO_TASKS: FactoryTask[] = []
const NO_WAVES: FactoryWave[] = []

/**
 * Whether the wave list is older than `task`: it lacks the wave of a running task.
 * Only waves that ended over a day ago are left out of the list, and none of their tasks runs.
 */
function isAheadOfWaves(task: FactoryTask, waves: FactoryWave[]): boolean {
  // `== null`: a task of an older core has no `wave`
  if (task.wave == null || !task.running) return false
  return !waves.some((wave) => wave.id === task.wave)
}

/**
 * Tasks of the repo at path `repo`, newest first, every task the core holds for it (started here or from the CLI), and
 * its waves.
 *
 * - Kept current by `useFactoryRead`, for every view of the repo together and only while one is visible
 * - Both lists stay empty until both were read (`isRead`), so no task of a wave shows outside it meanwhile
 * - A running task whose wave is not listed yet is left out until the wave list has it, or failed to be read
 * - `refresh` reads both again, for a change this page made itself
 * - A failed read keeps the last tasks and waves and sets `error`, the next successful one clears it
 */
export function useFactoryTasks(repo: string): { tasks: FactoryTask[]; waves: FactoryWave[]; error: string | null; isRead: boolean; refresh: () => Promise<void> } {
  const { answer: taskList, error: tasksError, refresh: refreshTasks } = useFactoryRead("tasks.list", { repo })
  const { answer: waveList, error: wavesError, refresh: refreshWaves } = useFactoryRead("waves.list", { repo })
  const isRead = taskList !== undefined && waveList !== undefined
  const hasWavesFailure = wavesError !== null
  const tasks = useMemo(() => {
    if (!isRead) return NO_TASKS
    const shown = taskList.tasks.filter((task) => hasWavesFailure || !isAheadOfWaves(task, waveList.waves))
    return shown.toSorted((left, right) => right.createdAt.localeCompare(left.createdAt))
  }, [isRead, taskList, waveList, hasWavesFailure])

  const refresh = useCallback(async () => { await Promise.all([refreshTasks(), refreshWaves()]) }, [refreshTasks, refreshWaves])
  return { tasks, waves: isRead ? waveList.waves : NO_WAVES, error: tasksError ?? wavesError, isRead, refresh }
}

function findTask(id: string): FactoryTask | undefined {
  return heldFactoryAnswers("tasks.list").flatMap((list) => list.tasks).find((task) => task.id === id)
}

/** The task `id` as the last read of its repo's list has it, undefined until a view read that list. */
export function useFactoryTask(id: string): FactoryTask | undefined {
  return useSyncExternalStore(subscribeFactoryReads, () => findTask(id), () => undefined)
}

interface TaskLocation {
  id: string
  repo: string | null
  error: string | null
}

/**
 * The repo of task `id` as the core's `tasks.get` answers it, or the core's refusal; both null while asked.
 *
 * - For an opener that cannot know the task's repo: a brainstorm's work list names a task of another repo than its own
 */
export function useTaskRepo(id: string): { repo: string | null; error: string | null } {
  const [location, setLocation] = useState<TaskLocation | null>(null)

  useEffect(() => {
    let isCurrent = true
    callFactory<FactoryTask>("tasks.get", { id })
      .then((task) => isCurrent && setLocation({ id, repo: task.repo, error: null }))
      .catch((cause) => isCurrent && setLocation({ id, repo: null, error: errorMessage(cause, "Could not load the task") }))
    return () => { isCurrent = false }
  }, [id])

  const isAnswered = location?.id === id
  return isAnswered ? { repo: location.repo, error: location.error } : { repo: null, error: null }
}

/**
 * What the coder of task `id` said last, as the core's `tasks.get` answers it; null until read or while it has said nothing.
 *
 * - Read on mount and again whenever `revision` changes (the owner passes a value that moves with the task)
 * - `id` is fixed per mount: key the owner by task
 * - A failed read keeps the message and sets `error`, the next successful one clears it
 */
export function useTaskLastMessage(id: string, revision: string): { lastMessage: string | null; error: string } {
  const [lastMessage, setLastMessage] = useState<string | null>(null)
  const [error, setError] = useState("")

  useEffect(() => {
    let isCurrent = true
    callFactory<FactoryTaskDetail>("tasks.get", { id }).then(
      (task) => {
        if (!isCurrent) return
        setLastMessage(task.lastMessage)
        setError("")
      },
      (cause: unknown) => { if (isCurrent) setError(errorMessage(cause, "Could not load the coder's last message")) },
    )
    return () => { isCurrent = false }
  }, [id, revision])

  return { lastMessage, error }
}

/** A start the user sent whose task is not in the list yet: on its way, or refused with `error`. */
export interface FactoryLaunch {
  id: string
  body: FactoryTaskStart
  /** Why the core refused the start, null while it runs. */
  error: string | null
}

const NO_LAUNCHES: FactoryLaunch[] = []
/** Starts of each repo, by path, oldest first. Module state: a start outlives the board that sent it. */
const launches = new Map<string, FactoryLaunch[]>()
const launchListeners = new Set<() => void>()
let launchCount = 0

function subscribeLaunches(listener: () => void): () => void {
  launchListeners.add(listener)
  return () => { launchListeners.delete(listener) }
}

function setLaunches(repo: string, update: (current: FactoryLaunch[]) => FactoryLaunch[]) {
  launches.set(repo, update(launches.get(repo) ?? NO_LAUNCHES))
  for (const listener of launchListeners) listener()
}

/** Start a task and wait for the core to accept it; rejects with its refusal. The list holds the task afterwards, if it can be read. */
export async function startTask(body: FactoryTaskStart): Promise<void> {
  await callFactory<FactoryTask>("tasks.start", { ...body })
  await factoryRead("tasks.list", { repo: body.repo }).refresh()
}

async function runLaunch(launch: FactoryLaunch): Promise<void> {
  const { repo } = launch.body
  try {
    // The list holds the task before its launch goes, so the card never blinks out.
    await startTask(launch.body)
    setLaunches(repo, (current) => current.filter((candidate) => candidate.id !== launch.id))
  } catch (cause) {
    const error = errorMessage(cause, "Could not start the task")
    setLaunches(repo, (current) => current.map((candidate) => candidate.id === launch.id ? { ...candidate, error } : candidate))
  }
}

/**
 * Start a task without waiting for it: the start shows as a launch until the task is in its repo's list, or stays
 * with the core's refusal until it is retried or dismissed.
 */
export function launchTask(body: FactoryTaskStart): Promise<void> {
  launchCount += 1
  const launch: FactoryLaunch = { id: `launch-${launchCount}`, body, error: null }
  setLaunches(body.repo, (current) => [...current, launch])
  return runLaunch(launch)
}

/** Send the refused launch `id` of `repo` again. */
export function retryLaunch(repo: string, id: string): Promise<void> {
  const launch = launches.get(repo)?.find((candidate) => candidate.id === id)
  if (!launch) return Promise.resolve()
  const retried = { ...launch, error: null }
  setLaunches(repo, (current) => current.map((candidate) => candidate.id === id ? retried : candidate))
  return runLaunch(retried)
}

export function dismissLaunch(repo: string, id: string) {
  setLaunches(repo, (current) => current.filter((candidate) => candidate.id !== id))
}

/** The launches of the repo at path `repo`, oldest first. */
export function useFactoryLaunches(repo: string): FactoryLaunch[] {
  return useSyncExternalStore(subscribeLaunches, () => launches.get(repo) ?? NO_LAUNCHES, () => NO_LAUNCHES)
}

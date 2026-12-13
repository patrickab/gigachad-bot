// Task and wave lists of the factory repos, shared by the board and the task view, and the starts still on their way.
// Consumes the core's `tasks.list`, `waves.list` and `tasks.start` and pi-host's `sessions_changed` notice, provides `useFactoryTasks`,
// `useFactoryTask`, `useTaskRepo` (`tasks.get`), `useFactoryLaunches`, `launchTask`, `retryLaunch` and `dismissLaunch`.
// - The whole `waves.list` answer passes `parseFactoryAnswer` (contract factory-answer-parser), though only `waves` is read
import { useCallback, useEffect, useState, useSyncExternalStore } from "react"
import { observePiSocket, type HostEvent } from "@/features/pi/piSocket"
import { callFactory } from "@/lib/backend/api"
import { concernsFactory, type FactoryTask, type FactoryTaskStart, type FactoryWave } from "@/lib/domain/factory"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"
import { errorMessage } from "@/lib/utils"

interface TaskList {
  tasks: FactoryTask[]
  waves: FactoryWave[]
  error: string | null
}

const EMPTY: TaskList = { tasks: [], waves: [], error: null }

/** Last read of each repo, by path. Kept after the last hook unmounts, so a reopened board shows it until the next read. */
const lists = new Map<string, TaskList>()
/** The read of a repo in flight, and the one more read every ask during it shares. */
interface Read {
  current: Promise<void>
  queued: Promise<void> | null
}

const reading = new Map<string, Read>()
const listeners = new Set<() => void>()
/** Mounted `useFactoryTasks` hooks per repo path: the repos `sessions_changed` reads again. */
const watchers = new Map<string, number>()
let stopLive: (() => void) | null = null

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

function setList(repo: string, list: TaskList) {
  lists.set(repo, list)
  for (const listener of listeners) listener()
}

/** The repo's waves; an answer the parser rejects throws its problem line. */
async function readWaves(repo: string): Promise<FactoryWave[]> {
  const value = await callFactory<unknown>("waves.list", { repo })
  const parsed = parseFactoryAnswer("waves.list", value)
  if (parsed.ok) return parsed.answer.waves
  console.error(parsed.problem, value)
  throw new Error(parsed.problem)
}

async function fetchList(repo: string): Promise<void> {
  try {
    const [{ tasks }, waves] = await Promise.all([
      callFactory<{ tasks: FactoryTask[] }>("tasks.list", { repo }),
      readWaves(repo),
    ])
    setList(repo, { tasks: [...tasks].sort((left, right) => right.createdAt.localeCompare(left.createdAt)), waves, error: null })
  } catch (cause) {
    const last = lists.get(repo) ?? EMPTY
    setList(repo, { tasks: last.tasks, waves: last.waves, error: errorMessage(cause, "Factory is unreachable") })
  }
}

function startRead(repo: string): Promise<void> {
  const read: Read = { current: fetchList(repo).finally(() => reading.delete(repo)), queued: null }
  reading.set(repo, read)
  return read.current
}

/** Read the tasks and waves of `repo` again. An ask during a read waits for one more read after it, so it never settles on older data. */
function readTasks(repo: string): Promise<void> {
  const read = reading.get(repo)
  if (!read) return startRead(repo)
  read.queued ??= read.current.then(() => startRead(repo))
  return read.queued
}

function readWatched() {
  for (const repo of watchers.keys()) void readTasks(repo)
}

/** pi-host announces a change of a task (its record, lock or session file) as `sessions_changed`, a reopened socket may have missed one. */
function startLive(): () => void {
  return observePiSocket({
    onHostEvent: (event: HostEvent) => {
      if (concernsFactory(event)) readWatched()
    },
    onOpen: readWatched,
  }, { hold: true })
}

function watchRepo(repo: string): () => void {
  watchers.set(repo, (watchers.get(repo) ?? 0) + 1)
  stopLive ??= startLive()
  return () => {
    const left = (watchers.get(repo) ?? 1) - 1
    if (left > 0) watchers.set(repo, left)
    else watchers.delete(repo)
    if (watchers.size > 0) return
    stopLive?.()
    stopLive = null
  }
}

/**
 * Tasks of the repo at path `repo`, newest first, every task the core holds for it (started here or from the CLI), and
 * its waves. A factory without waves (`waves.list` unknown) has none.
 *
 * - Read on mount, and again on pi-host's `sessions_changed` notice of a factory path and on a reopened socket. No
 *   polling
 * - `refresh` reads again, for a change this page made itself
 * - A failed read, or a `waves.list` answer the parser rejects, keeps the last tasks and waves and sets `error`, the next successful one clears it
 */
export function useFactoryTasks(repo: string): { tasks: FactoryTask[]; waves: FactoryWave[]; error: string | null; refresh: () => Promise<void> } {
  const list = useSyncExternalStore(subscribe, () => lists.get(repo) ?? EMPTY, () => EMPTY)

  useEffect(() => {
    const unwatch = watchRepo(repo)
    void readTasks(repo)
    return unwatch
  }, [repo])

  const refresh = useCallback(() => readTasks(repo), [repo])
  return { tasks: list.tasks, waves: list.waves, error: list.error, refresh }
}

function findTask(id: string): FactoryTask | undefined {
  for (const list of lists.values()) {
    const task = list.tasks.find((candidate) => candidate.id === id)
    if (task) return task
  }
  return undefined
}

/** The task `id` as the last read of its repo's list has it, undefined until a `useFactoryTasks` read it. */
export function useFactoryTask(id: string): FactoryTask | undefined {
  return useSyncExternalStore(subscribe, () => findTask(id), () => undefined)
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

/** A start the user sent whose task is not in the list yet: on its way, or refused with `error`. */
export interface FactoryLaunch {
  id: string
  body: FactoryTaskStart
  /** Why the core refused the start, null while it runs. */
  error: string | null
}

const NO_LAUNCHES: FactoryLaunch[] = []
/** Starts of each repo, by path, oldest first. Module state like `lists`: a start outlives the board that sent it. */
const launches = new Map<string, FactoryLaunch[]>()
let launchCount = 0

function setLaunches(repo: string, update: (current: FactoryLaunch[]) => FactoryLaunch[]) {
  launches.set(repo, update(launches.get(repo) ?? NO_LAUNCHES))
  for (const listener of listeners) listener()
}

async function runLaunch(launch: FactoryLaunch): Promise<void> {
  const { repo } = launch.body
  try {
    await callFactory<FactoryTask>("tasks.start", { ...launch.body })
    // The list holds the task before its launch goes, so the card never blinks out.
    await readTasks(repo)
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
  return useSyncExternalStore(subscribe, () => launches.get(repo) ?? NO_LAUNCHES, () => NO_LAUNCHES)
}

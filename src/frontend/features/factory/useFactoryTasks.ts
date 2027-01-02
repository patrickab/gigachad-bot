// Task and wave lists of the factory repos as rows, the details of an opened task or wave, and the starts still on their way.
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { useStore } from "@/hooks/useStore"
import { callFactory, factoryRead, FACTORY_VIEWS, heldFactoryAnswers, readFactoryAnswer, subscribeFactoryReads } from "@/lib/client"
import type { FactoryTask, FactoryTaskDetail, FactoryTaskStart, FactoryWave, FactoryWaveDetail, FactoryWaveRow } from "@/lib/domain/factory"
import { createStore } from "@/lib/store"
import { errorMessage } from "@/lib/utils"
import { FINISHED_STATES, shownState, taskRevision, waveRevision } from "./states"

const NO_TASKS: FactoryTask[] = []
const NO_WAVES: FactoryWaveRow[] = []

/** Whether the wave list was read before the wave of `task` started. */
function isAheadOfWaves(task: FactoryTask, waves: FactoryWaveRow[]): boolean {
  // The list leaves out only waves that ended long ago, whose tasks do not run
  if (task.wave === null || !task.running) return false
  return !waves.some((wave) => wave.id === task.wave)
}

function waveRowOf(wave: FactoryWave): FactoryWaveRow {
  return { ...wave, endedAt: wave.merge?.at ?? wave.reviews.at(-1)?.at ?? null }
}

/**
 * The unfinished and recently finished tasks of the repo at path `repo`, newest first, and its waves; null reads nothing.
 *
 * - Both lists stay empty until both were read, and a running task is left out while the wave it names is not listed yet
 * - Kept current while a view of the repo is visible; `refresh` reads again after a change this page made
 * - A failed read keeps the last tasks and waves
 */
export function useFactoryTasks(repo: string | null): { tasks: FactoryTask[]; waves: FactoryWaveRow[]; error: string | null; isRead: boolean; refresh: () => Promise<void> } {
  const { answer: taskList, error: tasksError, refresh: refreshTasks } = useFactoryRead(repo === null ? null : FACTORY_VIEWS.board.tasks(repo))
  const { answer: waveList, error: wavesError, refresh: refreshWaves } = useFactoryRead(repo === null ? null : FACTORY_VIEWS.board.waves(repo))
  const waves = waveList?.waveRows
  const isRead = taskList !== undefined && waves !== undefined
  const hasWavesFailure = wavesError !== null
  const tasks = useMemo(() => {
    if (!isRead) return NO_TASKS
    const shown = taskList.tasks.filter((task) => hasWavesFailure || !isAheadOfWaves(task, waves))
    return shown.toSorted((left, right) => right.createdAt.localeCompare(left.createdAt))
  }, [isRead, taskList, waves, hasWavesFailure])

  const refresh = useCallback(async () => { await Promise.all([refreshTasks(), refreshWaves()]) }, [refreshTasks, refreshWaves])
  return { tasks, waves: isRead ? waves : NO_WAVES, error: tasksError ?? wavesError, isRead, refresh }
}

/** The finished tasks of `repo` that `current` lacks, read only while `isWanted`: the factory then looks at every task there ever was. */
export function useOlderTasks(repo: string, current: FactoryTask[], isWanted: boolean): { olderTasks: FactoryTask[]; isLoading: boolean; error: string | null; refresh: () => Promise<void> } {
  const { answer, error, refresh } = useFactoryRead(isWanted ? FACTORY_VIEWS.olderTasks.tasks(repo) : null)
  const olderTasks = useMemo(() => {
    if (answer === undefined) return NO_TASKS
    const currentIds = new Set(current.map((task) => task.id))
    // `current` left out an unfinished task on purpose (`isAheadOfWaves`)
    return answer.tasks.filter((task) => !currentIds.has(task.id) && FINISHED_STATES.includes(shownState(task)))
  }, [answer, current])
  return { olderTasks, isLoading: isWanted && answer === undefined && error === null, error, refresh }
}

interface AnsweredDetail<T> {
  id: string
  /** Of the row the read was for; null when none was known. */
  revision: string | null
  detail: T | undefined
  error: string | null
  isRetryDue?: boolean
}

/** Each try starts a factory process on the host. */
export const RETRY_FAILED_DETAIL_MS = 15_000

/** How the details of one kind are read. It has to keep its identity: define it outside the component. */
interface DetailSource<T> {
  read: (id: string) => Promise<T>
  /** Of the row `detail` belongs to; null when it does not tell. */
  revisionOf: (detail: T) => string | null
  /** The error's text for a failure without one. */
  failureText: string
}

/**
 * What a list's row lacks of the task or wave `id` (null reads nothing), read again whenever the row's `revision` differs from
 * the one last read; null while no row is known. A failed read keeps the last `detail` and is repeated.
 */
export function useOpenedDetail<T>(id: string | null, revision: string | null, source: DetailSource<T>): { detail: T | undefined; error: string | null } {
  const [lastAnswer, setLastAnswer] = useState<AnsweredDetail<T> | null>(null)
  const readingId = useRef<string | null>(null)
  const answered = lastAnswer?.id === id ? lastAnswer : null
  const isRowAnswered = answered !== null && (revision === null || revision === answered.revision)
  const isDetailOfRow = answered?.detail !== undefined && source.revisionOf(answered.detail) === revision
  const isCurrent = !answered?.isRetryDue && (isRowAnswered || isDetailOfRow)

  // `lastAnswer`: a row that moved during a read is compared with its answer once that arrived
  useEffect(() => {
    if (id === null || isCurrent || readingId.current === id) return
    readingId.current = id
    const settle = (answerOver: (previous: T | undefined) => Pick<AnsweredDetail<T>, "detail" | "error">) => {
      if (readingId.current !== id) return
      readingId.current = null
      setLastAnswer((previous) => ({ id, revision, ...answerOver(previous?.id === id ? previous.detail : undefined) }))
    }
    source.read(id).then(
      (detail) => settle(() => ({ detail, error: null })),
      (cause: unknown) => settle((previous) => ({ detail: previous, error: errorMessage(cause, source.failureText) })),
    )
  }, [id, revision, source, isCurrent, lastAnswer])

  useEffect(() => {
    if (!lastAnswer?.error || lastAnswer.isRetryDue) return
    const timer = setTimeout(() => setLastAnswer({ ...lastAnswer, isRetryDue: true }), RETRY_FAILED_DETAIL_MS)
    return () => clearTimeout(timer)
  }, [lastAnswer])

  return { detail: answered?.detail, error: answered?.error ?? null }
}

const TASK_DETAIL: DetailSource<FactoryTaskDetail> = {
  read: (id) => readFactoryAnswer("tasks.get", { id }),
  revisionOf: taskRevision,
  failureText: "Could not load the task",
}
const WAVE_DETAIL: DetailSource<FactoryWaveDetail> = {
  read: async (id) => (await readFactoryAnswer("waves.get", { id })).wave,
  revisionOf: (wave) => waveRevision(waveRowOf(wave)),
  failureText: "Could not load the wave",
}

function findTask(id: string): FactoryTask | undefined {
  return heldFactoryAnswers("tasks.list").flatMap((list) => list.tasks).find((task) => task.id === id)
}

/**
 * The opened task `id`: `task` is its row in a list already read, at once, `detail` the whole task once read. A task no list
 * holds is its detail. `task` stays current only while the caller keeps its list read (`useFactoryTasks`).
 */
export function useOpenedTask(id: string): { task: FactoryTask | undefined; detail: FactoryTaskDetail | undefined; error: string | null } {
  const listed = useSyncExternalStore(subscribeFactoryReads, () => findTask(id), () => undefined)
  const { detail, error } = useOpenedDetail(id, listed ? taskRevision(listed) : null, TASK_DETAIL)
  return { task: listed ?? detail, detail, error }
}

/** The whole wave `id`; `wave` is its row, undefined until listed. */
export function useWaveDetail(id: string, wave: FactoryWaveRow | undefined): { detail: FactoryWaveDetail | undefined; error: string | null } {
  return useOpenedDetail(id, wave ? waveRevision(wave) : null, WAVE_DETAIL)
}

/** A start the user sent whose task is not in the list yet: on its way, or refused with `error`. */
export interface FactoryLaunch {
  id: string
  body: FactoryTaskStart
  /** Null while the start runs. */
  error: string | null
  onAccepted?: () => void
}

const NO_LAUNCHES: FactoryLaunch[] = []
/** By repo path, oldest first. A start outlives the board that sent it. */
const launches = createStore<ReadonlyMap<string, FactoryLaunch[]>>(new Map())
let launchCount = 0

function setLaunches(repo: string, update: (current: FactoryLaunch[]) => FactoryLaunch[]) {
  const byRepo = launches.get()
  launches.set(new Map(byRepo).set(repo, update(byRepo.get(repo) ?? NO_LAUNCHES)))
}

/** Resolves once the factory accepted the task and its repo's list was read again; rejects with the refusal. */
export async function startTask(body: FactoryTaskStart): Promise<void> {
  await callFactory("tasks.start", { ...body })
  await factoryRead(FACTORY_VIEWS.board.tasks(body.repo)).refresh()
}

async function runLaunch(launch: FactoryLaunch): Promise<void> {
  const { repo } = launch.body
  try {
    // The list holds the task before its launch goes, so the card never blinks out
    await startTask(launch.body)
  } catch (cause) {
    const error = errorMessage(cause, "Could not start the task")
    setLaunches(repo, (current) => current.map((candidate) => candidate.id === launch.id ? { ...candidate, error } : candidate))
    return
  }
  setLaunches(repo, (current) => current.filter((candidate) => candidate.id !== launch.id))
  launch.onAccepted?.()
}

/**
 * Starts a task that shows as a launch until it is in its repo's list; a refused one stays until it is retried or dismissed.
 * `onAccepted` runs once the factory accepted it, also on a retry.
 */
export function launchTask(body: FactoryTaskStart, onAccepted?: () => void): Promise<void> {
  launchCount += 1
  const launch: FactoryLaunch = { id: `launch-${launchCount}`, body, error: null, onAccepted }
  setLaunches(body.repo, (current) => [...current, launch])
  return runLaunch(launch)
}

export function retryLaunch(repo: string, id: string): Promise<void> {
  const launch = launches.get().get(repo)?.find((candidate) => candidate.id === id)
  if (!launch) return Promise.resolve()
  const retried = { ...launch, error: null }
  setLaunches(repo, (current) => current.map((candidate) => candidate.id === id ? retried : candidate))
  return runLaunch(retried)
}

export function dismissLaunch(repo: string, id: string) {
  setLaunches(repo, (current) => current.filter((candidate) => candidate.id !== id))
}

/** Oldest first. */
export function useFactoryLaunches(repo: string): FactoryLaunch[] {
  return useStore(launches, (byRepo) => byRepo.get(repo) ?? NO_LAUNCHES)
}

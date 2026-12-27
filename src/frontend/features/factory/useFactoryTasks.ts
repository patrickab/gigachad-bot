// Task and wave lists of the factory repos as rows, the details of an opened task or wave, and the starts still on their way.
// Consumes the shared factory reads (contract factory-read-client) and the core's `tasks.start`, `tasks.get` and `waves.get`, provides
// `useFactoryTasks`, `useOlderTasks`, `useOpenedTask`, `useWaveDetail`, `useOpenedDetail`, `useFactoryLaunches`, `startTask`,
// `launchTask`, `retryLaunch` and `dismissLaunch`.
// - A list holds rows only (contract board-list-rows): what a row lacks is read when its task or wave is opened, and again once the row moved
//   or, after a failed read, a while later: a finished row never moves
// - Trap: `tasks.list` leaves out older finished tasks unless asked with `all`, which costs the host a view of every task ever
// - Trap: the wave rows of an older factory lack what the board shows; it is then asked for the whole waves
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { callFactory, factoryRead, FACTORY_VIEWS, heldFactoryAnswers, subscribeFactoryReads } from "@/lib/client"
import type { FactoryBoardWave, FactoryTask, FactoryTaskDetail, FactoryTaskStart, FactoryWave, FactoryWaveDetail, FactoryWaveRow } from "@/lib/domain/factory"
import { errorMessage } from "@/lib/utils"
import { FINISHED_STATES, shownState, taskRevision, waveRevision } from "./states"

const NO_TASKS: FactoryTask[] = []
const NO_WAVES: FactoryBoardWave[] = []

/**
 * Whether the wave list is older than `task`: it lacks the wave of a running task.
 * Only waves that ended over a day ago are left out of the list, and none of their tasks runs.
 */
function isAheadOfWaves(task: FactoryTask, waves: FactoryBoardWave[]): boolean {
  // `== null`: a task of an older core has no `wave`
  if (task.wave == null || !task.running) return false
  return !waves.some((wave) => wave.id === task.wave)
}

const isBoardWave = (row: FactoryWaveRow): row is FactoryBoardWave => row.createdAt !== undefined

/** A whole wave as its row. */
function boardWaveOf(wave: FactoryWave): FactoryBoardWave {
  return { ...wave, endedAt: wave.merge?.at ?? wave.reviews.at(-1)?.at ?? null }
}

/** The waves of `repo` as the board shows them, undefined until read: its rows, from an older factory its whole waves. */
function useBoardWaves(repo: string | null): { waves: FactoryBoardWave[] | undefined; error: string | null; refresh: () => Promise<void> } {
  const { answer: rowList, error: rowsError, refresh: refreshRows } = useFactoryRead(repo === null ? null : FACTORY_VIEWS.board.waves(repo))
  const rows = rowList?.waveRows
  const isOlderFactory = rows !== undefined && !rows.every(isBoardWave)
  const { answer: wholeList, error: wholeError, refresh: refreshWhole } = useFactoryRead(repo !== null && isOlderFactory ? FACTORY_VIEWS.board.wholeWaves(repo) : null)
  const waves = useMemo(() => rows?.every(isBoardWave) ? rows : wholeList?.waves?.map(boardWaveOf), [rows, wholeList])
  const refresh = useCallback(async () => { await Promise.all([refreshRows(), refreshWhole()]) }, [refreshRows, refreshWhole])
  return { waves, error: rowsError ?? wholeError, refresh }
}

/**
 * Tasks of the repo at path `repo`, newest first (started here or from the CLI), and its waves, as rows; null reads nothing.
 *
 * - The unfinished and the recently finished tasks (the default window of `tasks.list`), older ones through `useOlderTasks`
 * - Kept current by `useFactoryRead`, for every view of the repo together and only while one is visible
 * - Both lists stay empty until both were read (`isRead`), so no task of a wave shows outside it meanwhile
 * - A running task whose wave is not listed yet is left out until the wave list has it, or failed to be read
 * - `refresh` reads both again, for a change this page made itself
 * - A failed read keeps the last tasks and waves and sets `error`, the next successful one clears it
 */
export function useFactoryTasks(repo: string | null): { tasks: FactoryTask[]; waves: FactoryBoardWave[]; error: string | null; isRead: boolean; refresh: () => Promise<void> } {
  const { answer: taskList, error: tasksError, refresh: refreshTasks } = useFactoryRead(repo === null ? null : FACTORY_VIEWS.board.tasks(repo))
  const { waves, error: wavesError, refresh: refreshWaves } = useBoardWaves(repo)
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

/** The finished tasks of `repo` that `current` (its default list) lacks, read only while `isWanted`; `isLoading` until the first answer. */
export function useOlderTasks(repo: string, current: FactoryTask[], isWanted: boolean): { olderTasks: FactoryTask[]; isLoading: boolean; error: string | null; refresh: () => Promise<void> } {
  const { answer, error, refresh } = useFactoryRead(isWanted ? FACTORY_VIEWS.olderTasks.tasks(repo) : null)
  const olderTasks = useMemo(() => {
    if (answer === undefined) return NO_TASKS
    const currentIds = new Set(current.map((task) => task.id))
    // Finished ones only: `current` holds every unfinished task, or left it out on purpose (`isAheadOfWaves`)
    return answer.tasks.filter((task) => !currentIds.has(task.id) && FINISHED_STATES.includes(shownState(task)))
  }, [answer, current])
  return { olderTasks, isLoading: isWanted && answer === undefined && error === null, error, refresh }
}

interface AnsweredDetail<T> {
  id: string
  /** The revision asked for; null when no row was known. */
  revision: string | null
  detail: T | undefined
  error: string | null
  /** Set a while after a failed read, so that it is read again. */
  isRetryDue?: boolean
}

/** How long a failed detail read waits to be tried again; each try starts a factory process on the host. */
export const RETRY_FAILED_DETAIL_MS = 15_000

/** How the details of one kind are read; keep it outside the component. */
interface DetailSource<T> {
  read: (id: string) => Promise<T>
  /** The revision of the row `detail` belongs to; null when it does not tell. */
  revisionOf: (detail: T) => string | null
  /** The error's text for a failure without one. */
  failureText: string
}

/**
 * What a row lacks, of the task or wave `id` (null reads nothing): read on mount and again whenever the row's `revision` moved.
 *
 * - One read per revision: a row that arrives during or after the first read (`revision` null until then) and shows what that
 *   read answered causes none
 * - A failed read keeps the last `detail` and sets `error`, the next good one clears it
 * - A failed read is tried again after `RETRY_FAILED_DETAIL_MS` while mounted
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
  read: (id) => callFactory<FactoryTaskDetail>("tasks.get", { id }),
  revisionOf: taskRevision,
  failureText: "Could not load the task",
}
const WAVE_DETAIL: DetailSource<FactoryWaveDetail> = {
  read: async (id) => (await callFactory<{ wave: FactoryWaveDetail }>("waves.get", { id })).wave,
  revisionOf: (wave) => waveRevision(boardWaveOf(wave)),
  failureText: "Could not load the wave",
}

function findTask(id: string): FactoryTask | undefined {
  return heldFactoryAnswers("tasks.list").flatMap((list) => list.tasks).find((task) => task.id === id)
}

/**
 * The opened task `id`: `task` is its row in the last read list at once, `detail` the rest (branch, session, last message)
 * once `tasks.get` answered; `error` is why that failed.
 *
 * - The caller keeps the list read (`useFactoryTasks`). A task no list holds, e.g. an older finished one, is its detail
 */
export function useOpenedTask(id: string): { task: FactoryTask | undefined; detail: FactoryTaskDetail | undefined; error: string | null } {
  const listed = useSyncExternalStore(subscribeFactoryReads, () => findTask(id), () => undefined)
  const { detail, error } = useOpenedDetail(id, listed ? taskRevision(listed) : null, TASK_DETAIL)
  return { task: listed ?? detail, detail, error }
}

/** What the row `wave` of the opened wave `id` lacks (reviews, gates, merge, goal, branch, tasks); the row is undefined until listed. */
export function useWaveDetail(id: string, wave: FactoryBoardWave | undefined): { detail: FactoryWaveDetail | undefined; error: string | null } {
  return useOpenedDetail(id, wave ? waveRevision(wave) : null, WAVE_DETAIL)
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
  await callFactory("tasks.start", { ...body })
  await factoryRead(FACTORY_VIEWS.board.tasks(body.repo)).refresh()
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

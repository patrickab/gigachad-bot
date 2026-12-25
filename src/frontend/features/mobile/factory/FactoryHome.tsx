// The phone's factory channel (`/m/factory`) of one repository: what waits for the user or the supervisor, what works, the
// supervisor sessions behind it, and the finished waves and tasks.
// - The repository is the user's last pick on this device; without one that of the newest session
// - A task of a wave shows inside its wave only; it surfaces here while it waits
// - Finished work grows without end: `FINISHED_PAGE` entries at a time
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
// - Reads the current tasks (`useFactoryTasks`); the whole history only once Show more pages past the finished ones
//   (`useOlderTasks`). The finished count and the supervisor sessions span the tasks read
=======
// - Reads the default window of `tasks.list`; the whole history only once more finished tasks are asked for than it holds.
//   Until then the finished count and the supervisor sessions span the window only
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
"use client"

import Link from "next/link"
import { useEffect, useState } from "react"
import { Plus } from "lucide-react"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { StatusDot } from "@/components/ui/StatusDot"
import { FINISHED_STATES, shownState, WAITING_STATES } from "@/features/factory/states"
import { useFactoryTasks, useOlderTasks } from "@/features/factory/useFactoryTasks"
import { piSessionRepository, usePiRepositoriesRead } from "@/features/pi/usePiSidebar"
import { sessionStatusMark, useSessionRows, useSessionStatuses } from "@/features/threads/threadSessions"
import { useNowMs } from "@/hooks/useNowMs"
import { callFactory } from "@/lib/client"
import type { FactoryTask } from "@/lib/domain/factory"
import { baseName, shortPath } from "@/lib/paths"
import { readStorage, writeStorage } from "@/lib/storage"
import { describeError } from "@/lib/utils"
import { MobileScreen } from "../MobileScreen"
import { newSessionHref, threadHref } from "../routes"
import { EmptyNote, HeaderPicker, LinkRow, QUIET_BUTTON, SectionHeading } from "../ui"
import { isWaveFinal, TaskRow, WaveRow } from "./FactoryRows"

const REPO_KEY = "mobile-factory-repo"
const FINISHED_PAGE = 15

/** The repositories the factory knows, null until read. */
function useFactoryRepos(): { repos: string[] | null; error: string | null } {
  const [repos, setRepos] = useState<string[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    let isCurrent = true
    callFactory<{ repos: string[] }>("repos.list", {}).then(
      (answer) => { if (isCurrent) setRepos(answer.repos) },
      (reason: unknown) => { if (isCurrent) setError(describeError(reason)) },
    )
    return () => { isCurrent = false }
  }, [])
  return { repos, error }
}

/** The repository in view: the last pick on this device, else the newest session's, else the first; null until known. */
export function useFactoryRepo() {
  const { repos, error } = useFactoryRepos()
  const [picked, setPicked] = useState(() => readStorage(REPO_KEY))
  const { repositories, isSettled: areRepositoriesSettled } = usePiRepositoriesRead()
  const { rows, loading } = useSessionRows()
  const newest = rows.map((row) => piSessionRepository(row, repositories)?.path).find((path) => path !== undefined && repos?.includes(path))
  const isSettled = !loading && (rows.length === 0 || areRepositoriesSettled)
  const repo = picked && repos?.includes(picked) ? picked : isSettled ? newest ?? repos?.[0] ?? null : null
  const pick = (path: string) => {
    writeStorage(REPO_KEY, path)
    setPicked(path)
  }
  return { repos, repo, error, pick }
}

export function FactoryHome() {
  const { repos, repo, error, pick } = useFactoryRepo()
  const choiceOf = (path: string) => ({ value: path, label: baseName(path), detail: shortPath(path) })
  return (
    <MobileScreen title="Factory" actions={repo && <HeaderPicker label="Repository" choices={(repos ?? []).map(choiceOf)} current={choiceOf(repo)} onChange={pick} />}>
      <ErrorText className="px-4 py-2">{error}</ErrorText>
      {repo ? <RepoFactory key={repo} repo={repo} /> : !error && (repos?.length === 0 ? <EmptyNote>The factory has no repository yet</EmptyNote> : <LoadingPlaceholder />)}
    </MobileScreen>
  )
}

function RepoFactory({ repo }: { repo: string }) {
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
  const { tasks: currentTasks, waves, error, isRead } = useFactoryTasks(repo)
  const [finishedShown, setFinishedShown] = useState(FINISHED_PAGE)
  const [isOlderWanted, setOlderWanted] = useState(false)
  const { olderTasks, isLoading: isLoadingOlder, error: olderError, refresh: refreshOlder } = useOlderTasks(repo, currentTasks, isOlderWanted)
  const tasks = [...currentTasks, ...olderTasks]
=======
  const { tasks, waves, error, isRead } = useFactoryTasks(repo)
  const [finishedShown, setFinishedShown] = useState(FINISHED_PAGE)
  const [isHistoryWanted, setHistoryWanted] = useState(false)
  const { olderTasks, isLoading: isLoadingOlder, error: olderError } = useOlderTasks(repo, tasks, isHistoryWanted)
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995

  const needsYou = tasks.filter((task) => WAITING_STATES.includes(shownState(task)))
  const working = tasks.filter((task) => task.wave === null && !needsYou.includes(task) && !FINISHED_STATES.includes(shownState(task)))
  const waitingWaves = waves.filter((wave) => wave.attention && !isWaveFinal(wave))
  const workingWaves = waves.filter((wave) => !wave.attention && !isWaveFinal(wave))
  const finished = [
    ...waves.filter(isWaveFinal).map((wave) => ({ key: wave.id, at: wave.merge?.at ?? wave.reviews.at(-1)?.at ?? "", row: <WaveRow wave={wave} /> })),
    ...[...tasks, ...olderTasks].filter((task) => task.wave === null && FINISHED_STATES.includes(shownState(task))).map((task) => ({ key: task.id, at: task.at ?? task.createdAt, row: <TaskRow task={task} /> })),
  ].sort((left, right) => right.at.localeCompare(left.at))

  if (!isRead && !error) return <LoadingPlaceholder />
  const waitingCount = waitingWaves.length + needsYou.length
  const workingCount = workingWaves.length + working.length
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
  const hasHiddenFinished = finished.length > finishedShown
  const mayHaveOlder = !isOlderWanted || isLoadingOlder || olderError !== null
  const showMore = () => {
    if (!hasHiddenFinished) setOlderWanted(true)
    if (olderError !== null) void refreshOlder()
    setFinishedShown((count) => count + FINISHED_PAGE)
=======
  // Only the history read tells whether there is older finished work
  const hasMoreFinished = finished.length > finishedShown || !isHistoryWanted || isLoadingOlder
  const showMoreFinished = () => {
    const nextShown = finishedShown + FINISHED_PAGE
    setFinishedShown(nextShown)
    if (nextShown > finished.length) setHistoryWanted(true)
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
  }
  return (
    <div className="pb-6">
      <ErrorText className="px-4 py-2">{error ?? olderError}</ErrorText>
      {waitingCount > 0 && <>
        <SectionHeading count={waitingCount}>Waiting</SectionHeading>
        {waitingWaves.map((wave) => <WaveRow key={wave.id} wave={wave} />)}
        {needsYou.map((task) => <TaskRow key={task.id} task={task} />)}
      </>}
      {workingCount > 0 && <>
        <SectionHeading count={workingCount}>Working</SectionHeading>
        {workingWaves.map((wave) => <WaveRow key={wave.id} wave={wave} />)}
        {working.map((task) => <TaskRow key={task.id} task={task} />)}
      </>}
      {waitingCount + workingCount === 0 && (
        <p className="px-6 pb-3 pt-10 text-center text-sm text-ink-faint">Nothing is running</p>
      )}
      <div className="flex justify-center px-4 py-2">
        <LinkButton href={newSessionHref({ kind: "task", repo })} />
      </div>
      <Supervisors tasks={tasks} />
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
      {(finished.length > 0 || mayHaveOlder) && <>
        <SectionHeading count={finished.length || undefined}>Finished</SectionHeading>
        {finished.slice(0, finishedShown).map(({ key, row }) => <div key={key}>{row}</div>)}
        <ErrorText className="px-4 py-2">{olderError}</ErrorText>
        {(hasHiddenFinished || mayHaveOlder) && (
          <button type="button" disabled={isLoadingOlder} onClick={showMore} className="min-h-11 w-full text-sm text-ink-subtle active:bg-hover">
            {isLoadingOlder ? "Loading…" : "Show more"}
          </button>
        )}
      </>}
=======
      {finished.length > 0 && <SectionHeading count={finished.length}>Finished</SectionHeading>}
      {finished.slice(0, finishedShown).map(({ key, row }) => <div key={key}>{row}</div>)}
      {hasMoreFinished && (
        <button type="button" disabled={isLoadingOlder} onClick={showMoreFinished} className="min-h-11 w-full text-sm text-ink-subtle active:bg-hover">
          {isLoadingOlder ? "Loading…" : finished.length > 0 ? "Show more" : "Show finished tasks"}
        </button>
      )}
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
    </div>
  )
}

function LinkButton({ href }: { href: string }) {
  return <Link href={href} className={QUIET_BUTTON}><Plus className="h-4 w-4" aria-hidden="true" />New task</Link>
}

<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
/** The agent sessions that started any of `tasks`, newest first. */
=======
/** The agent sessions that started `tasks`, newest first. */
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
function Supervisors({ tasks }: { tasks: FactoryTask[] }) {
  const { rows } = useSessionRows()
  const statuses = useSessionStatuses(rows)
  const nowMs = useNowMs()
  const origins = new Set(tasks.flatMap((task) => (task as { origin?: string | null }).origin ?? []))
  const supervisors = rows.filter(({ thread }) => origins.has(thread.threadId) || (thread.harnessSessionId != null && origins.has(thread.harnessSessionId)))
  if (supervisors.length === 0) return null
  return <>
    <SectionHeading count={supervisors.length}>Supervisors</SectionHeading>
    {supervisors.map((row) => {
      const status = statuses.get(row.key)
      const mark = status ? sessionStatusMark(status, nowMs) : null
      return <LinkRow key={row.key} href={threadHref(row.thread.threadId)} label={row.title} detail={mark?.label ?? "Idle"}
        trailing={mark ? <StatusDot tone={mark.tone} hollow={mark.hollow} /> : undefined} />
    })}
  </>
}

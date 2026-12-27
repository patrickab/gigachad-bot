// The user's scheduled tasks, also those agents made: the overview with a line per task (`ScheduledTasks`), and one task as a page to edit with its last runs (`ScheduledTaskPage`).
// - The list is read again every few seconds while it is open, so runs are followed as they go
// - A run's session opens as a tab
"use client"

import { useState } from "react"
import { Pause, Play, Plus, Power, Trash2 } from "lucide-react"
import { EditorPage, EditorProperty, EditorSection } from "@/components/ui/EditorPage"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { LIBRARY_CLASS, LibraryNote, LibraryScroll, LibrarySearch, LibrarySection } from "@/components/ui/Library"
import { ListRow } from "@/components/ui/ListRow"
import { useOpenItem } from "@/components/ui/snap-view/SnapContent"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { Switch } from "@/components/ui/Switch"
import { threadItem } from "@/contexts/TabContext"
import { useIsMounted } from "@/hooks/useIsMounted"
import { useNowMs } from "@/hooks/useNowMs"
import { usePolling } from "@/hooks/usePolling"
import { useStore } from "@/hooks/useStore"
import { Spinner } from "@/components/ui/PageChrome"
import { deleteScheduledTask, enableScheduledTask, fetchScheduledTasks, fetchTaskRuns, fetchThread, runScheduledTask } from "@/lib/client"
import { dayAndTime, type ScheduledTask, type TaskRun } from "@/lib/domain/schedules"
import { baseName } from "@/lib/paths"
import { createStore } from "@/lib/store"
import { cn } from "@/lib/utils"
import { dropEdits, TaskForm } from "./TaskForm"

const REFRESH_MS = 4_000
const NEW_TASK = "new"

const RUN_TONE: Record<TaskRun["status"], StatusTone> = {
  starting: "active", running: "active", completed: "done", interrupted: "ready", failed: "error",
}

const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error))

/** Counts the changes made here, so the overview and an open task show each other's at once. */
const changeCount = createStore(0)

/** The tasks, read again every few seconds, and what changes them; a refusal is in `error`. */
function useScheduledTasks(isVisible: boolean) {
  const openItem = useOpenItem()
  const changes = useStore(changeCount)
  const [tasks, setTasks] = useState<ScheduledTask[] | null>(null)
  /** Why the last change was refused, and why the list could not be read: the next good read clears only the latter. */
  const [error, setError] = useState<string | null>(null)
  const [readError, setReadError] = useState<string | null>(null)
  usePolling(async (signal) => {
    try {
      const read = await fetchScheduledTasks(signal)
      if (signal.aborted) return
      setTasks(read)
      setReadError(null)
    } catch (failure) {
      if (!signal.aborted) setReadError(messageOf(failure))
    }
  }, { intervalMs: REFRESH_MS, active: isVisible, restartKey: String(changes) })

  /** Run a change and show its effect or its refusal; whether it went through. */
  const change = async (act: () => Promise<unknown>) => {
    setError(null)
    try {
      await act()
      changeCount.set(changeCount.get() + 1)
      return true
    } catch (failure) {
      setError(messageOf(failure))
      return false
    }
  }
  const openThread = (threadId: string) => change(async () => {
    openItem(threadItem(await fetchThread(threadId), null))
  })
  return { tasks, error: error ?? readError, change, openThread }
}

/** Every task as an overview; `onOpen` shows one or the form for `NEW_TASK`, `shownId` is the one on screen beside it. */
export function ScheduledTasks({ isShown, shownId, onOpen }: { isShown: boolean; shownId: string | null; onOpen: (taskId: string, title: string) => void }) {
  const { tasks, error, change } = useScheduledTasks(isShown)
  const [query, setQuery] = useState("")
  return (
    <div className={cn(LIBRARY_CLASS, "flex-col")}>
      <LibrarySearch label="Search scheduled tasks" query={query} onQuery={setQuery}
        actions={<IconButton icon={Plus} label="New scheduled task" onClick={() => onOpen(NEW_TASK, "New scheduled task")} />} />
      {tasks
        ? <TaskList tasks={tasks} query={query} shownId={shownId} onOpen={onOpen} onChange={change} />
        : !error && <Spinner label="Loading scheduled tasks" />}
      <ErrorText className="mt-auto shrink-0 border-t border-divider/50 px-4 py-2">{error}</ErrorText>
    </div>
  )
}

/** Task `taskId` as a page to edit, with its last runs, or an empty one for `NEW_TASK`; `onCreated` hears of the task made from it, unless the page was left by then. */
export function ScheduledTaskPage({ taskId, isShown, onCreated }: { taskId: string; isShown: boolean; onCreated: (task: ScheduledTask) => void }) {
  const { tasks, error, change, openThread } = useScheduledTasks(isShown)
  const now = useNowMs()
  // The view may show another task by the time a new one is stored
  const isOpen = useIsMounted()
  const task = tasks?.find((candidate) => candidate.id === taskId)
  const notice = <ErrorText className="mt-auto shrink-0 border-t border-divider/50 px-4 py-2">{error}</ErrorText>
  if (taskId !== NEW_TASK && !task) {
    return (
      <EditorPage notice={notice}>
        {tasks ? <LibraryNote>This task was deleted</LibraryNote> : !error && <Spinner label="Loading scheduled task" />}
      </EditorPage>
    )
  }
  const save = async (store: () => Promise<ScheduledTask>) => {
    let stored: ScheduledTask | null = null
    await change(async () => { stored = await store() })
    if (stored && !task && isOpen.current) onCreated(stored)
    return stored
  }
  return (
    <TaskForm task={task} onSave={save} notice={notice}
      state={task && stateOf(task, now) !== "Finished" && <EditorProperty label="Active">
        <Switch label={`${task.title} enabled`} checked={task.enabled} onToggle={() => void change(() => enableScheduledTask(task.id, !task.enabled))} />
      </EditorProperty>}>
      {task && <Runs task={task} isShown={isShown} onOpenThread={openThread} />}
    </TaskForm>
  )
}

const TASK_STATES = ["Active", "Paused", "Finished"] as const

/** A single run whose time has passed is finished and cannot be resumed; one paused before can. */
function stateOf({ enabled, schedule: { runAt } }: ScheduledTask, now: number): (typeof TASK_STATES)[number] {
  if (enabled) return "Active"
  return runAt != null && Date.parse(runAt) <= now ? "Finished" : "Paused"
}

const placeOf = (task: ScheduledTask) => task.cwd ? baseName(task.cwd) : "One session"

interface TaskRowProps {
  shownId: string | null
  onOpen: (taskId: string, title: string) => void
  onChange: (act: () => Promise<unknown>) => Promise<boolean>
}

function TaskList({ tasks, query, ...actions }: TaskRowProps & { tasks: ScheduledTask[]; query: string }) {
  const now = useNowMs()
  const wanted = query.trim().toLowerCase()
  const found = tasks.filter((task) => [task.title, task.scheduleText, placeOf(task)].some((text) => text.toLowerCase().includes(wanted)))
  return (
    <LibraryScroll>
      {found.length === 0 && <LibraryNote>{wanted ? "No matches" : "No scheduled tasks yet"}</LibraryNote>}
      {TASK_STATES.map((state) => {
        const shown = found.filter((task) => stateOf(task, now) === state)
        return shown.length > 0 && (
          <LibrarySection key={state} name={state} count={shown.length}>
            <ul className="pb-2">{shown.map((task) => <li key={task.id}><TaskRow task={task} now={now} {...actions} /></li>)}</ul>
          </LibrarySection>
        )
      })}
    </LibraryScroll>
  )
}

/** When it runs next, else when it last ran, else that it no longer will. */
function timeOf(task: ScheduledTask, now: number): string {
  if (task.nextRunAt) return dayAndTime(task.nextRunAt, now)
  if (task.lastRun) return dayAndTime(task.lastRun.startedAt, now)
  return stateOf(task, now) === "Finished" ? "Expired" : "Never ran"
}

function TaskRow({ task, now, shownId, onOpen, onChange }: TaskRowProps & { task: ScheduledTask; now: number }) {
  const [isDeleting, setIsDeleting] = useState(false)
  const { lastRun, title, enabled } = task
  if (isDeleting) {
    return <div className="px-2 py-1.5 text-xs">
      <InlineConfirm question={`Delete “${title}”?`} onNo={() => setIsDeleting(false)} onYes={() => void onChange(() => deleteScheduledTask(task.id).then(() => dropEdits(task.id)))} />
    </div>
  }
  const toggle = { icon: enabled ? Pause : Power, label: `${enabled ? "Pause" : "Resume"} ${title}`, onClick: () => void onChange(() => enableScheduledTask(task.id, !enabled)) }
  return (
    <ListRow title={title} label={`Open ${title}`} hint={[`${task.scheduleText} · ${placeOf(task)}`, lastRun?.error].filter(Boolean).join("\n")}
      mark={lastRun && <StatusDot tone={RUN_TONE[lastRun.status]} label={`Last run ${lastRun.status}`} />} end={timeOf(task, now)}
      isMuted={!enabled} isShown={task.id === shownId} onOpen={() => onOpen(task.id, title)}
      actions={[
        { icon: Play, label: `Run ${title} now`, isDisabled: lastRun !== null && lastRun.finishedAt === null, onClick: () => void onChange(() => runScheduledTask(task.id)) },
        ...(stateOf(task, now) === "Finished" ? [] : [toggle]),
        { icon: Trash2, label: `Delete ${title}`, onClick: () => setIsDeleting(true) },
      ]} />
  )
}

/** The task's last runs, each opening the session it went to. */
function Runs({ task, isShown, onOpenThread }: { task: ScheduledTask; isShown: boolean; onOpenThread: (threadId: string) => void }) {
  const now = useNowMs()
  const [runs, setRuns] = useState<TaskRun[] | null>(null)
  usePolling(async (signal) => {
    const read = await fetchTaskRuns(task.id, signal).catch(() => null) // The list's own reading reports an unreachable backend
    if (read && !signal.aborted) setRuns(read)
  }, { intervalMs: REFRESH_MS, active: isShown })
  if (!runs?.length) return null
  return (
    <EditorSection name="Runs">
      <ul className="-mx-2 max-h-52 overflow-y-auto">
        {runs.map(({ id, status, startedAt, error, threadId }) => <li key={id}>
          <ListRow label={`Open run of ${dayAndTime(startedAt, now)}, ${status}`} hint={error ?? undefined} mark={<StatusDot tone={RUN_TONE[status]} label={status} />}
            title={<>{dayAndTime(startedAt, now)}<span className={cn("ml-3", error ? "text-danger" : "text-ink-subtle")}>{error ?? status}</span></>}
            onOpen={threadId ? () => onOpenThread(threadId) : undefined} />
        </li>)}
      </ul>
    </EditorSection>
  )
}

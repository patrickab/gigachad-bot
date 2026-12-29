// The user's scheduled tasks, also those agents made: an overview with a line per task, and one task as a page to edit with its last runs.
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
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useBusyCount } from "@/hooks/useBusyCount"
import { useIsMounted } from "@/hooks/useIsMounted"
import { useNowMs } from "@/hooks/useNowMs"
import { useRefreshed } from "@/hooks/useRefreshed"
import { useStore } from "@/hooks/useStore"
import { Spinner } from "@/components/ui/Spinner"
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

/** Counts the changes made here, so the overview and an open task show each other's at once. */
const changeCount = createStore(0)

async function makeChange(act: () => Promise<unknown>): Promise<void> {
  await act()
  changeCount.set(changeCount.get() + 1)
}

function useScheduledTasks(isVisible: boolean) {
  const openItem = useOpenItem()
  const version = useStore(changeCount)
  const { value: tasks, error: readError } = useRefreshed("tasks", fetchScheduledTasks,
    { intervalMs: REFRESH_MS, active: isVisible, version, fallback: "Could not read the scheduled tasks" })
  // Kept apart: a good read clears only why reading failed, not why a change was refused
  const { run: change, pending: isChanging, error } = useAsyncAction(makeChange, "Could not change the scheduled tasks")
  const openThread = (threadId: string) => {
    if (isChanging) return
    void change(async () => openItem(threadItem(await fetchThread(threadId), null)))
  }
  return { tasks, error: error || readError, change, isChanging, openThread }
}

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

/** Task `taskId` as a page to edit, or an empty one for `NEW_TASK`; `onCreated` is not called once the page was left. */
export function ScheduledTaskPage({ taskId, isShown, onCreated }: { taskId: string; isShown: boolean; onCreated: (task: ScheduledTask) => void }) {
  const { tasks, error, change, isChanging, openThread } = useScheduledTasks(isShown)
  const now = useNowMs()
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
        <Switch label={`${task.title} enabled`} checked={task.enabled} disabled={isChanging} onToggle={() => void change(() => enableScheduledTask(task.id, !task.enabled))} />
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

function timeOf(task: ScheduledTask, now: number): string {
  if (task.nextRunAt) return dayAndTime(task.nextRunAt, now)
  if (task.lastRun) return dayAndTime(task.lastRun.startedAt, now)
  return stateOf(task, now) === "Finished" ? "Expired" : "Never ran"
}

function TaskRow({ task, now, shownId, onOpen, onChange }: TaskRowProps & { task: ScheduledTask; now: number }) {
  const [isDeleting, setIsDeleting] = useState(false)
  // Per row: a change of one task does not hold up the others
  const { busy, track } = useBusyCount()
  const change = (act: () => Promise<unknown>) => void track(() => onChange(act))
  const { lastRun, title, enabled } = task
  if (isDeleting) {
    return <div className="px-2 py-1.5 text-xs">
      <InlineConfirm question={`Delete “${title}”?`} busy={busy} onNo={() => setIsDeleting(false)} onYes={() => change(() => deleteScheduledTask(task.id).then(() => dropEdits(task.id)))} />
    </div>
  }
  const toggle = { icon: enabled ? Pause : Power, label: `${enabled ? "Pause" : "Resume"} ${title}`, isDisabled: busy, onClick: () => change(() => enableScheduledTask(task.id, !enabled)) }
  return (
    <ListRow title={title} label={`Open ${title}`} note={lastRun?.error}
      mark={lastRun && <StatusDot tone={RUN_TONE[lastRun.status]} label={`Last run ${lastRun.status}`} />} end={timeOf(task, now)}
      isMuted={!enabled} isShown={task.id === shownId} onOpen={() => onOpen(task.id, title)}
      actions={[
        { icon: Play, label: `Run ${title} now`, isDisabled: busy || (lastRun !== null && lastRun.finishedAt === null), onClick: () => change(() => runScheduledTask(task.id)) },
        ...(stateOf(task, now) === "Finished" ? [] : [toggle]),
        { icon: Trash2, label: `Delete ${title}`, onClick: () => setIsDeleting(true) },
      ]} />
  )
}

function Runs({ task, isShown, onOpenThread }: { task: ScheduledTask; isShown: boolean; onOpenThread: (threadId: string) => void }) {
  const now = useNowMs()
  const { value: runs, error: readError } = useRefreshed(task.id, (signal) => fetchTaskRuns(task.id, signal),
    { intervalMs: REFRESH_MS, active: isShown, fallback: "Could not read the runs" })
  if (!runs?.length && !readError) return null
  return (
    <EditorSection name="Runs">
      <ErrorText>{readError}</ErrorText>
      <ul className="-mx-2 max-h-52 overflow-y-auto">
        {runs?.map(({ id, status, startedAt, error, threadId }) => <li key={id}>
          <ListRow label={`Open run of ${dayAndTime(startedAt, now)}, ${status}`} mark={<StatusDot tone={RUN_TONE[status]} label={status} />}
            title={<>{dayAndTime(startedAt, now)}<span className="ml-3 text-ink-subtle">{status}</span></>}
            onOpen={threadId ? () => onOpenThread(threadId) : undefined} />
          {error && <p className="px-2 pb-1 text-xs text-danger">{error}</p>}
        </li>)}
      </ul>
    </EditorSection>
  )
}

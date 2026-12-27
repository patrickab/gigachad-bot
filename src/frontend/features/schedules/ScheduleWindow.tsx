// The Scheduled tasks window (sidebar's clock button): every task of the user, also those agents made, and the open task
// with its form and its last runs. Esc goes back from a task to the list, at the list it closes.
// - The list is read again every few seconds while the window shows, so runs are followed as they go
// - A row's session opens as a tab, which closes the window
"use client"

import { useState } from "react"
import { Loader2, Play, Plus, Trash2, X } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { IconButton } from "@/components/ui/IconButton"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { Switch } from "@/components/ui/Switch"
import { threadItem, type WorkspaceItem } from "@/contexts/TabContext"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useNowMs } from "@/hooks/useNowMs"
import { usePolling } from "@/hooks/usePolling"
import { PageHeader, Spinner } from "@/components/ui/PageChrome"
import { deleteScheduledTask, enableScheduledTask, fetchScheduledTasks, fetchTaskRuns, fetchThread, runScheduledTask } from "@/lib/client"
import { dayAndTime, type ScheduledTask, type TaskRun } from "@/lib/domain/schedules"
import { baseName } from "@/lib/paths"
import { cn } from "@/lib/utils"
import { TaskForm } from "./TaskForm"

const REFRESH_MS = 4_000
const NEW_TASK = "new"

const RUN_TONE: Record<TaskRun["status"], StatusTone> = {
  starting: "active", running: "active", completed: "done", interrupted: "ready", failed: "error",
}

const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error))

export function ScheduleWindow({ onOpenItem, onClose }: { onOpenItem: (item: WorkspaceItem) => void; onClose: () => void }) {
  const [tasks, setTasks] = useState<ScheduledTask[] | null>(null)
  /** The open task's id, `NEW_TASK` for the empty form, null for the list. */
  const [openId, setOpenId] = useState<string | null>(null)
  /** Why the last change was refused, and why the list could not be read: the next good read clears only the latter. */
  const [error, setError] = useState<string | null>(null)
  const [readError, setReadError] = useState<string | null>(null)
  const back = () => { setOpenId(null); setError(null) }
  useEscapeLayer(back, openId !== null)

  const refresh = async (signal?: AbortSignal) => {
    try {
      const read = await fetchScheduledTasks(signal)
      if (signal?.aborted) return
      setTasks(read)
      setReadError(null)
    } catch (failure) {
      if (!signal?.aborted) setReadError(messageOf(failure))
    }
  }
  usePolling(refresh, { intervalMs: REFRESH_MS })

  /** Run a change and show its effect or its refusal; whether it went through. */
  const change = async (act: () => Promise<unknown>) => {
    setError(null)
    try {
      await act()
      await refresh()
      return true
    } catch (failure) {
      setError(messageOf(failure))
      return false
    }
  }
  const openThread = (threadId: string) => change(async () => {
    onOpenItem(threadItem(await fetchThread(threadId), null))
    onClose()
  })

  const task = tasks?.find((candidate) => candidate.id === openId)
  const isFormOpen = openId === NEW_TASK || task !== undefined
  return (
    <FloatingWindow onClose={onClose} label="Scheduled tasks" overlayClassName="z-[95]"
      panelClassName="h-auto max-h-[min(86vh,840px)] max-w-4xl bg-surface">
      <div className="flex shrink-0 items-center justify-between gap-4 px-6 pb-2 pt-5">
        {isFormOpen
          ? <PageHeader parent="Scheduled tasks" current={task?.title ?? "New"} onBack={back} />
          : <h2 className="text-base font-semibold text-ink">Scheduled tasks</h2>}
        <div className="flex items-center gap-1">
          {!isFormOpen && <IconButton icon={Plus} label="New scheduled task" onClick={() => { setError(null); setOpenId(NEW_TASK) }} />}
          <IconButton icon={X} label="Close scheduled tasks" onClick={onClose} />
        </div>
      </div>
      {!isFormOpen && (tasks
        ? <TaskList tasks={tasks} onOpen={(id) => { setError(null); setOpenId(id) }} onOpenThread={openThread} onChange={change} />
        : !readError && <Spinner label="Loading scheduled tasks" />)}
      {isFormOpen && (
        <div className="min-h-0 flex-1 overflow-y-auto px-6 pb-6">
          <TaskForm key={openId} task={task} onSave={async (save) => { if (await change(save)) back() }} />
          {task && <Runs key={`runs-${task.id}`} task={task} onOpenThread={openThread} />}
        </div>
      )}
      <ErrorText className="shrink-0 border-t border-divider/50 px-6 py-2">{error ?? readError}</ErrorText>
    </FloatingWindow>
  )
}

interface TaskListProps {
  tasks: ScheduledTask[]
  onOpen: (taskId: string) => void
  onOpenThread: (threadId: string) => void
  onChange: (act: () => Promise<unknown>) => Promise<boolean>
}

function TaskList({ tasks, onOpen, onOpenThread, onChange }: TaskListProps) {
  return (
    <ul aria-label="Scheduled tasks" className="min-h-0 flex-1 overflow-y-auto px-3 pb-6">
      {!tasks.length && <li className="px-3 py-2.5 text-sm text-ink-faint">No scheduled tasks yet</li>}
      {tasks.map((task) => <TaskRow key={task.id} task={task} onOpen={onOpen} onOpenThread={onOpenThread} onChange={onChange} />)}
    </ul>
  )
}

const ROW_BUTTON_CLASS = "min-w-0 text-left focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

function TaskRow({ task, onOpen, onOpenThread, onChange }: Omit<TaskListProps, "tasks"> & { task: ScheduledTask }) {
  const now = useNowMs()
  const [isDeleting, setIsDeleting] = useState(false)
  const { lastRun } = task
  const isRunning = lastRun !== null && lastRun.finishedAt === null
  const { runAt } = task.schedule
  /** A single run whose time has passed cannot be resumed; one paused before can. */
  const isOver = !task.enabled && runAt != null && Date.parse(runAt) <= now
  const lastThread = lastRun?.threadId

  if (isDeleting) {
    return <li className="border-b border-divider/40 px-3 py-2.5">
      <InlineConfirm question={`Delete “${task.title}”?`} onNo={() => setIsDeleting(false)}
        onYes={() => void onChange(() => deleteScheduledTask(task.id))} />
    </li>
  }
  return (
    <li className="group/task grid grid-cols-[minmax(0,1fr)_9rem_9rem_3.5rem_2.25rem] items-center gap-4 rounded-lg border-b border-divider/40 px-3 py-2.5 text-sm transition-colors hover:border-transparent hover:bg-hover">
      <button onClick={() => onOpen(task.id)} aria-label={`Open ${task.title}`} className={ROW_BUTTON_CLASS}>
        <span className={cn("block truncate", task.enabled ? "text-ink" : "text-ink-muted")}>{task.title}</span>
        <span className="block truncate text-xs text-ink-subtle">{task.scheduleText} · {task.cwd ? baseName(task.cwd) : "One session"}</span>
        {lastRun?.error && <span className="block truncate text-xs text-danger">{lastRun.error}</span>}
      </button>
      <span className="truncate text-xs text-ink-muted">{task.nextRunAt ? dayAndTime(task.nextRunAt, now) : !isOver ? "Paused" : lastRun ? "Done" : "Expired"}</span>
      {lastRun
        ? <button disabled={!lastThread} onClick={() => lastThread && onOpenThread(lastThread)} aria-label={`Open last run of ${task.title}, ${lastRun.status}`}
            className={cn(ROW_BUTTON_CLASS, "flex items-center gap-2 text-xs text-ink-subtle enabled:hover:text-ink")}>
            <StatusDot tone={RUN_TONE[lastRun.status]} /><span className="truncate">{dayAndTime(lastRun.startedAt, now)}</span>
          </button>
        : <span />}
      <span className="flex opacity-0 transition-opacity focus-within:opacity-100 group-hover/task:opacity-100">
        <IconButton icon={Play} label={`Run ${task.title} now`} disabled={isRunning} onClick={() => void onChange(() => runScheduledTask(task.id))} />
        <IconButton icon={Trash2} label={`Delete ${task.title}`} onClick={() => setIsDeleting(true)} />
      </span>
      {isOver ? <span /> : <Switch label={`${task.title} enabled`} checked={task.enabled}
        onToggle={() => void onChange(() => enableScheduledTask(task.id, !task.enabled))} />}
    </li>
  )
}

/** The task's last runs, each opening the session it went to. */
function Runs({ task, onOpenThread }: { task: ScheduledTask; onOpenThread: (threadId: string) => void }) {
  const now = useNowMs()
  const [runs, setRuns] = useState<TaskRun[] | null>(null)
  usePolling(async (signal) => {
    const read = await fetchTaskRuns(task.id, signal).catch(() => null) // The list's own reading reports an unreachable backend
    if (read && !signal.aborted) setRuns(read)
  }, { intervalMs: REFRESH_MS })
  if (!runs) return <Loader2 className="mt-6 h-3.5 w-3.5 animate-spin text-ink-faint" aria-label="Loading runs" />
  if (!runs.length) return null
  return (
    <section aria-label="Runs" className="mt-6">
      <h3 className="text-[11px] text-ink-subtle">Runs</h3>
      <ul className="mt-1">
        {runs.map((run) => <li key={run.id}>
          <button disabled={!run.threadId} onClick={() => run.threadId && onOpenThread(run.threadId)}
            className="flex w-full items-center gap-3 rounded-md px-2 py-1.5 text-left text-xs text-ink-muted enabled:hover:bg-hover enabled:hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
            <StatusDot tone={RUN_TONE[run.status]} />
            <span className="w-32 shrink-0">{dayAndTime(run.startedAt, now)}</span>
            <span className={cn("min-w-0 truncate", run.error ? "text-danger" : "text-ink-subtle")}>{run.error ?? run.status}</span>
          </button>
        </li>)}
      </ul>
    </section>
  )
}

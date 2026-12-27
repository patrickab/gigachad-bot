// One factory task's screen: header with its state, panes (session, brief, handoff, changes, preview) and the agent panel.
// - Commands (retry, cancel) are exactly those of the core's `FactoryTask.actions`; nothing is derived from the state
// - The handoff and the brief's final message are the core's `lastMessage` (`useTaskLastMessage`), never a timeline entry: the
//   coder's last entry may be the commit message it was asked for
// - The shown state comes from `states.ts`: an unknown stored state shows as "Unknown state"
// - The session is read only while its pane is shown (`useTaskSession`)
// - `taskReview` reads the diff and sends its review comments as one message, only while the core accepts `tasks.message`
"use client"

import { useEffect, useState } from "react"
import { ArrowLeft } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { PanelToggleButton } from "@/components/ui/PanelToggleButton"
import { PillTabs } from "@/components/ui/PillTabs"
import { StatusDot } from "@/components/ui/StatusDot"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { callFactory, postTaskQuestion } from "@/lib/client"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import type { SelectedPassage } from "@/components/content/passages/Passages"
import type { FactoryTask, FactoryTaskAction, FactoryTaskCommand } from "@/lib/domain/factory"
import { cn } from "@/lib/utils"
import { useFreePanelFront } from "@/features/editor/FilePanel"
import { ThreadAsk } from "@/features/pi/ThreadAsk"
import { AgentPanel } from "./AgentPanel"
import { PreviewPane } from "./PreviewPane"
import { taskBrief } from "./taskBrief"
import { TaskHandoff } from "./TaskHandoff"
import { TaskSession } from "./TaskSession"
import { shownState, statusTone, taskRevision, taskStatusLine } from "./states"
import { ICON_BUTTON_CLASS, PRIMARY_BUTTON_CLASS, QUIET_BUTTON_CLASS } from "./styles"
import { BranchDiff } from "@/features/editor/diff/BranchDiff"
import { useTaskReview } from "./taskReview"
import { useFactoryTask, useFactoryTasks, useTaskLastMessage } from "./useFactoryTasks"
import { useTaskSession } from "./useTaskSession"
import { useTaskTimeline } from "./useTaskTimeline"

type TaskPane = "session" | "brief" | "handoff" | "changes" | "preview"

const PANES: readonly { value: TaskPane; label: string }[] = [
  { value: "session", label: "Session" },
  { value: "brief", label: "Brief" },
  { value: "handoff", label: "Handoff" },
  { value: "changes", label: "Changes" },
  { value: "preview", label: "Preview" },
]

/** The commands the header offers: those of the task `actions` the core accepts now. */
function taskCommands(actions: readonly FactoryTaskAction[]): Record<FactoryTaskCommand, boolean> {
  return { retry: actions.includes("tasks.retry"), cancel: actions.includes("tasks.cancel") }
}

/** The passage named so that an agent that knows nothing of the task finds its changes. */
function inTask(passage: SelectedPassage, { title, branch, merged }: FactoryTask): SelectedPassage {
  const change = merged ? `commit ${merged}` : `branch ${branch}, uncommitted work included`
  return { ...passage, document: { ...passage.document, name: `${passage.document.name} in the changes of the task "${title}" (${change})` } }
}

const commandFailure = (command: FactoryTaskCommand) => `Could not ${command} the task`

/**
 * One task: its diff as the surface (or its preview, or its brief with what was said to and by its coder, `taskBrief`), its timeline and a message box to its coder in the tab's file panel.
 *
 * - The task comes from its repo's task list (`useFactoryTasks` keeps it current), undefined until the list has it
 * - The timeline is read on whenever the task moves and, while a runner holds it, on a poll; the diff follows its
 *   growth while the Changes or Handoff pane is shown or review comments are pending
 * - The session is read only while the Session pane is shown
 * - A command or message answers the task as the core has it then, the list is read again after it
 * - Review comments on the diff go out as one message with "Send review", the round it opens arrives the same way
 */
export function TaskView({ repo, taskId, onBack }: {
  repo: string
  taskId: string
  onBack: () => void
}) {
  const { error: tasksError, refresh } = useFactoryTasks(repo)
  const task = useFactoryTask(taskId)
  useTabWorkingDirectory(task?.repo)
  const timeline = useTaskTimeline(taskId, taskRevision(task), task?.running ?? false)
  const { lastMessage, error: lastMessageError } = useTaskLastMessage(taskId, taskRevision(task))
  const handoff = task?.running ? null : lastMessage
  const [chosen, setPane] = useState<TaskPane>("session")
  const pane = chosen === "handoff" && !handoff ? "session" : chosen
  const panes = PANES.filter((one) => one.value !== "handoff" || handoff)
  const showsSession = pane === "session"
  const session = useTaskSession(task?.sessionId ?? "", taskRevision(task), task?.running ?? false, showsSession)
  // A failed read is repeated only while the session shows: elsewhere its error would stay
  const sessionError = showsSession ? session.error : ""
  const showsDiff = pane === "changes" || pane === "handoff"
  const { diff, review } = useTaskReview(taskId, task, timeline.entries.length, showsDiff, refresh)
  useEffect(() => {
    if (diff.error) cancelInteraction("open_diff")
  }, [diff.error])
  const showPane = (next: TaskPane) => {
    if (next !== "changes") cancelInteraction("open_diff")
    else if (pane !== "changes") startInteraction("open_diff")
    setPane(next)
  }
  const leaveTask = () => {
    cancelInteraction("open_diff")
    onBack()
  }
  const [panelOpen, setPanelOpen] = useState(true)
  const freePanelFront = useFreePanelFront()
  const [confirmingCancel, setConfirmingCancel] = useState(false)
  const { run, pending, error: commandError } = useAsyncAction(async (command: FactoryTaskCommand) => {
    try {
      await callFactory<FactoryTask>(`tasks.${command}`, { id: taskId })
      await refresh()
    } finally {
      setConfirmingCancel(false)
    }
  }, commandFailure)

  const state = task && shownState(task)
  const commands = task && taskCommands(task.actions)
  const canMessage = task?.actions.includes("tasks.message") ?? false

  return (
    <div className="flex h-full min-h-0">
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex h-12 shrink-0 items-center gap-3 border-b border-divider/20 px-4">
          <button type="button" aria-label="Back to board" onClick={leaveTask} className={ICON_BUTTON_CLASS}>
            <ArrowLeft className="h-4 w-4" />
          </button>
          <h2 className="min-w-0 flex-1 truncate text-sm font-semibold tracking-tight text-ink">{task?.title ?? "Task"}</h2>
          {task && state && (
            <span aria-label="Task state" className="flex min-w-0 shrink items-center gap-2 text-[11px] text-ink-subtle">
              <StatusDot tone={statusTone(state)} />
              <span className="truncate">{taskStatusLine(task)} · {task.branch}</span>
            </span>
          )}
          {review.notes.length > 0 && <button
            type="button"
            disabled={!review.canSend || review.sending}
            onClick={() => void review.send()}
            className={cn(PRIMARY_BUTTON_CLASS, "shrink-0")}
          >Send review <span className="tabular-nums opacity-70">{review.notes.length}</span></button>}
          {commands && (confirmingCancel
            ? <div className="w-48 shrink-0"><InlineConfirm question="Cancel this task?" busy={pending} onYes={() => void run("cancel")} onNo={() => setConfirmingCancel(false)} /></div>
            : <>
              {commands.retry && <button type="button" disabled={pending} onClick={() => void run("retry")} className={PRIMARY_BUTTON_CLASS}>Retry</button>}
              {commands.cancel && <button type="button" disabled={pending} onClick={() => setConfirmingCancel(true)} className={QUIET_BUTTON_CLASS}>Cancel</button>}
            </>)}
          <PillTabs
            className="shrink-0"
            options={panes}
            value={pane}
            onChange={showPane}
            tabs={{ label: "Task view", idPrefix: "task-tab", panelId: "task-pane" }}
          />
          {!panelOpen && <PanelToggleButton open={false} onClick={() => { freePanelFront(); setPanelOpen(true) }} openLabel="Open agent" closeLabel="Close agent" />}
        </div>
        <ErrorText className="px-3 py-1">{commandError || review.sendError || tasksError || diff.error || sessionError || lastMessageError}</ErrorText>
        <div id="task-pane" role="tabpanel" aria-labelledby={`task-tab-${pane}`} className="min-h-0 flex-1">
          {!task ? (
            <div className="flex h-full items-center justify-center text-xs text-ink-faint">Loading task</div>
          ) : pane === "preview" ? (
            <PreviewPane taskId={task.id} />
          ) : pane === "session" ? (
            <TaskSession transcript={session.transcript} />
          ) : pane === "brief" ? (
            <div className="h-full overflow-y-auto scrollbar-thin">
              <article aria-label="Task brief" className="mx-auto max-w-3xl px-6 py-8 text-sm text-ink"><LaTeXMarkdown outline content={taskBrief(task, lastMessage, timeline.entries)} /></article>
            </div>
          ) : pane === "handoff" && handoff ? (
            <TaskHandoff task={task} text={handoff} files={diff.files ?? []} onShowChanges={() => showPane("changes")} />
          ) : (
            <BranchDiff files={diff.files} root={task.branch} review={review} renderAsk={(ask) => (
              <ThreadAsk {...ask} passage={inTask(ask.passage, task)} open={() => postTaskQuestion(task.id)} />
            )} />
          )}
        </div>
      </div>
      {task && state && panelOpen && <AgentPanel
        task={task}
        entries={timeline.entries}
        timelineError={timeline.error}
        canMessage={canMessage}
        onSent={() => void refresh()}
        onClose={() => setPanelOpen(false)}
      />}
    </div>
  )
}

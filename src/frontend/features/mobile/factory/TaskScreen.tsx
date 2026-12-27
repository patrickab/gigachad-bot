// One factory task on the phone (`/m/task`): its session, brief, handoff and changes, with exactly the commands the core
// accepts now (`FactoryTask.actions`) and a composer to its coder while it takes messages.
// - Title and state come from the task's row at once, its session and last message with its detail (`useOpenedTask`)
// - The handoff and the brief's final message are the detail's `lastMessage`, never a timeline entry
"use client"

import { useState } from "react"
import { Ban, MoreHorizontal, RotateCw } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import "@/components/content/markdown/MarkdownRenderer"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { StatusDot } from "@/components/ui/StatusDot"
import { taskStatusLine, taskTone } from "@/features/factory/states"
import { taskBrief } from "@/features/factory/taskBrief"
import { useTaskReview } from "@/features/factory/taskReview"
import { useFactoryTasks, useOpenedTask } from "@/features/factory/useFactoryTasks"
import { sessionPlaceholder, useTaskSession } from "@/features/factory/useTaskSession"
import { useTaskTimeline } from "@/features/factory/useTaskTimeline"
import { callFactory } from "@/lib/client"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import { describeError } from "@/lib/utils"
import { MobileComposer } from "../MobileComposer"
import { MobileScreen } from "../MobileScreen"
import { DiffView } from "../review/DiffView"
import { FACTORY_HREF } from "../routes"
import { TranscriptItems } from "../thread/TranscriptList"
import { BottomSheet, EmptyNote, ICON_BUTTON, Segments, SheetRow, useShownSurface } from "../ui"

type TaskPane = "session" | "brief" | "handoff" | "changes"

/** The task's transcript. Mounted only once the task's detail is known: `useTaskSession` reads the session it was mounted with. */
function TaskSessionPane({ sessionId, isRunning }: { sessionId: string; isRunning: boolean }) {
  const session = useTaskSession(sessionId, isRunning)
  const { transcript, error } = session
  const placeholder = sessionPlaceholder(session)
  return (
    <>
      {transcript && <ErrorText className="px-4 py-1">{error}</ErrorText>}
      {transcript && placeholder === null
        ? <TranscriptItems items={transcript.items} streaming={null} isRunning={isRunning} />
        : <div className="min-h-0 flex-1 overflow-y-auto"><EmptyNote>{placeholder}</EmptyNote></div>}
    </>
  )
}

export function TaskScreen({ repo, taskId }: { repo: string; taskId: string }) {
  const { error: listError, isRead, refresh } = useFactoryTasks(repo)
  const { task, detail, error: detailError } = useOpenedTask(taskId)
  const isRunning = task?.running ?? false
  const timeline = useTaskTimeline(taskId, detail?.sessionId ?? "", isRunning)
  const lastMessage = detail?.lastMessage ?? null
  const handoff = isRunning ? null : lastMessage
  const [chosen, setPane] = useState<TaskPane | null>(null)
  const [isMenuOpen, setMenuOpen] = useState(false)
  const [confirmsCancel, setConfirmsCancel] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // A finished task opens on its outcome, a running one on what its agent does
  const pane: TaskPane = chosen === null || (chosen === "handoff" && !handoff) ? (handoff ? "handoff" : "session") : chosen
  const { diff, review } = useTaskReview(taskId, task, timeline.entries.length, pane === "changes", refresh)
  const canMessage = task?.actions.includes("tasks.message") ?? false
  useShownSurface("task", { isReady: !!task })
  const showPane = (next: TaskPane) => {
    if (next === "changes" && pane !== "changes") startInteraction("open_diff")
    else if (next !== "changes") cancelInteraction("open_diff")
    setPane(next)
  }

  const closeMenu = () => { setMenuOpen(false); setConfirmsCancel(false) }
  const run = async (command: "retry" | "cancel") => {
    closeMenu()
    setError(null)
    try {
      await callFactory(`tasks.${command}`, { id: taskId })
      await refresh()
    } catch (reason) {
      setError(describeError(reason))
    }
  }
  const canRetry = task?.actions.includes("tasks.retry") ?? false
  const canCancel = task?.actions.includes("tasks.cancel") ?? false
  const shownError = error || listError || timeline.error || diff.error || detailError

  return (
    <MobileScreen
      title={task?.title ?? "Task"}
      subtitle={task && <span className="flex items-center gap-1.5"><StatusDot tone={taskTone(task)} /><span className="truncate">{taskStatusLine(task)}</span></span>}
      back={FACTORY_HREF}
      actions={(canRetry || canCancel) && <button type="button" aria-label="Task actions" onClick={() => setMenuOpen(true)} className={ICON_BUTTON}><MoreHorizontal className="h-5 w-5" aria-hidden="true" /></button>}
    >
      <div className="flex h-full flex-col">
        <Segments label="Task view" value={pane} onChange={showPane} options={[
          { value: "session", label: "Session" },
          { value: "brief", label: "Brief" },
          ...(handoff ? [{ value: "handoff" as const, label: "Handoff" }] : []),
          { value: "changes", label: "Changes", count: diff.files?.length },
        ]} />
        <ErrorText className="px-4 py-1">{shownError}</ErrorText>
        {task?.question && <p className="mx-3 mb-2 rounded-2xl border border-divider bg-surface px-4 py-3 text-sm text-ink">{task.question}</p>}
        {!task ? (isRead && detailError ? <EmptyNote>This task is no longer listed</EmptyNote> : !shownError && <LoadingPlaceholder />)
          : pane === "session" ? (detail ? <TaskSessionPane key={detail.sessionId} sessionId={detail.sessionId} isRunning={isRunning} /> : !detailError && <LoadingPlaceholder />)
          : <div className="min-h-0 flex-1 overflow-y-auto">
            {pane === "changes" ? <DiffView files={diff.files} review={review} canSend={review.canSend} />
              : <article className="px-4 pb-6 text-sm">{pane === "brief" ? <LaTeXMarkdown content={taskBrief(task, lastMessage, timeline.entries)} /> : handoff ? <LaTeXMarkdown content={handoff} /> : <EmptyNote>No handoff</EmptyNote>}</article>}
          </div>}
        {canMessage && pane !== "changes" && (
          <MobileComposer isRunning={false} draftKey={`task:${taskId}`} placeholder={task?.question ? "Answer" : "Message the coder"}
            onSend={async (text) => { await callFactory("tasks.message", { id: taskId, text }); await refresh() }} />
        )}
      </div>
      <BottomSheet title={confirmsCancel ? "Cancel this task?" : "Task"} isOpen={isMenuOpen} onClose={closeMenu}>
        {canRetry && !confirmsCancel && <SheetRow icon={RotateCw} label="Retry" onClick={() => void run("retry")} />}
        {canCancel && <SheetRow icon={Ban} danger label={confirmsCancel ? "Yes, cancel it" : "Cancel the task"} onClick={() => confirmsCancel ? void run("cancel") : setConfirmsCancel(true)} />}
        {confirmsCancel && <SheetRow label="Keep it running" onClick={closeMenu} />}
      </BottomSheet>
    </MobileScreen>
  )
}

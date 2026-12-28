// A repo's factory tab: the board, or one task's view when the workspace item names a task.
"use client"

import { useEffect } from "react"
import { useTab, useTabActive, type WorkspaceItem } from "@/contexts/TabContext"
import { cancelInteraction, interactionPainted, showSurface } from "@/lib/perf"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { legacySessionItem, piSessionTabItem } from "@/features/pi/LegacySessionTab"
import { FactoryBoard } from "./FactoryBoard"
import { factoryItem, parseFactoryPath } from "./items"
import { TaskView } from "./TaskView"
import { useFactoryTasks } from "./useFactoryTasks"

/** Tell the performance records that the board is in front, and end `open_board` once its tasks show. */
function useBoardRecords({ repo, isInFront, taskCount, hasFailed }: { repo: string; isInFront: boolean; taskCount: number | undefined; hasFailed: boolean }) {
  useEffect(() => {
    if (isInFront && taskCount !== undefined) return showSurface("board", taskCount)
  }, [isInFront, taskCount])
  useEffect(() => {
    if (!isInFront) return
    if (taskCount !== undefined) interactionPainted("open_board", "shown", { count: taskCount })
    else if (hasFailed) cancelInteraction("open_board")
  }, [repo, isInFront, taskCount, hasFailed])
}

export function FactorySurface({ item }: { item: WorkspaceItem }) {
  const { setWorkspaceItem } = useTab()
  const { repo, taskId } = parseFactoryPath(item.path)
  const { tasks, waves, error, isRead, refresh } = useFactoryTasks(repo)
  const isTabActive = useTabActive()
  useBoardRecords({ repo, isInFront: isTabActive && !taskId, taskCount: isRead ? tasks.length : undefined, hasFailed: error !== null })
  const openTask = (id: string) => setWorkspaceItem(factoryItem(repo, id))
  const openSession = (sessionId: string) => {
    // After a failed lookup the Pi tab opens all the same: it tries again and shows the error
    piSessionTabItem(sessionId, repo, null).then(setWorkspaceItem, () => setWorkspaceItem(legacySessionItem(sessionId, repo, null)))
  }
  return taskId ? (
    <TaskView key={taskId} repo={repo} taskId={taskId} onBack={() => setWorkspaceItem(factoryItem(repo))} />
  ) : (
    <ErrorBoundary key={repo} resetLabel="Reload board"><FactoryBoard repo={repo} tasks={tasks} waves={waves} error={error} refresh={refresh} onOpenTask={openTask} onOpenSession={openSession} /></ErrorBoundary>
  )
}

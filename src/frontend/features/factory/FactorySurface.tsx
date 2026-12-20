// A repo's factory tab: the board, or one task's view when the workspace item names a task.
// - Reads the task and wave lists here so the task view stays current as well as the board
// - The board sits in its own error boundary: a render error leaves the tab, not the app, with the fallback
// - "Open … session" opens the session's thread, or a factory agent's session as its read-only transcript (`piSessionTabItem`);
//   a failed lookup still opens the Pi tab, whose `LegacySessionTab` retries and shows the error
// - Works with FactoryBoard, TaskView and useFactoryTasks
"use client"

import { useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { legacySessionItem, piSessionTabItem } from "@/features/pi/LegacySessionTab"
import { FactoryBoard } from "./FactoryBoard"
import { factoryItem, parseFactoryPath } from "./items"
import { TaskView } from "./TaskView"
import { useFactoryTasks } from "./useFactoryTasks"

/** Public entry of the factory feature: a repo's board, or the task a `factory` workspace item names. */
export function FactorySurface({ item }: { item: WorkspaceItem }) {
  const { setWorkspaceItem } = useTab()
  const { repo, taskId } = parseFactoryPath(item.path)
  // Read here, so the task view's `useFactoryTask` stays current as well as the board.
  const { tasks, waves, error, refresh } = useFactoryTasks(repo)
  const openTask = (id: string) => setWorkspaceItem(factoryItem(repo, id))
  const openSession = (sessionId: string) => {
    piSessionTabItem(sessionId, repo, null).then(setWorkspaceItem, () => setWorkspaceItem(legacySessionItem(sessionId, repo, null)))
  }
  return taskId ? (
    <TaskView key={taskId} repo={repo} taskId={taskId} onBack={() => setWorkspaceItem(factoryItem(repo))} />
  ) : (
    <ErrorBoundary key={repo} resetLabel="Reload board"><FactoryBoard repo={repo} tasks={tasks} waves={waves} error={error} refresh={refresh} onOpenTask={openTask} onOpenSession={openSession} /></ErrorBoundary>
  )
}

import type { WorkspaceItem } from "@/contexts/TabContext"

/** A task item's path: the task id, "@", the repo path. An absolute repo path starts with "/", so it never reads as one. */
const TASK_ITEM_PATH = /^([^@/]+)@(\/.*)$/

/**
 * Workspace item that shows the factory board of the repo at path `repo`, or one of its tasks when `taskId` is given,
 * on its brief with `taskPane`.
 */
export function factoryItem(repo: string, taskId?: string, taskPane?: "brief"): WorkspaceItem {
  return { kind: "factory", path: taskId ? `${taskId}@${repo}` : repo, projectSlug: null, ...(taskPane ? { taskPane } : {}) }
}

/** Repo path and task a factory item's path names. */
export function parseFactoryPath(path: string): { repo: string; taskId: string | null } {
  const task = TASK_ITEM_PATH.exec(path)
  return task ? { repo: task[2], taskId: task[1] } : { repo: path, taskId: null }
}

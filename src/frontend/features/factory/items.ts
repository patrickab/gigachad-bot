// The workspace items of the factory: a repository's board and its tasks.
import type { WorkspaceItem } from "@/contexts/TabContext"

/** `<task id>@<absolute repo path>`; a repo path alone starts with "/", so it never reads as one. */
const TASK_ITEM_PATH = /^([^@/]+)@(\/.*)$/

/** The item of the board of the repo at path `repo`, with `taskId` of one of its tasks. */
export function factoryItem(repo: string, taskId?: string): WorkspaceItem {
  return { kind: "factory", path: taskId ? `${taskId}@${repo}` : repo, projectSlug: null }
}

export function parseFactoryPath(path: string): { repo: string; taskId: string | null } {
  const task = TASK_ITEM_PATH.exec(path)
  return task ? { repo: task[2], taskId: task[1] } : { repo: path, taskId: null }
}

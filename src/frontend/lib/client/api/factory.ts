// Calls to the agent factory: its actions, and the diffs, previews and questions of its tasks.
import type { components } from "../generated/openapi"
import { apiClient, dataOf, fileForm, post } from "../http/request"
import type { FactoryActionName, FactoryPreview } from "@/lib/domain/factory"
import type { BranchChanges, DiffStart } from "@/lib/domain/files"
import type { ThreadSummary } from "@/lib/domain/threads"

/** Read by GET, so that the browser answers an unchanged list from its cache. */
const CACHED_READS: ReadonlySet<FactoryActionName> = new Set(["waves.list", "tasks.list", "brainstorm.get"])

/**
 * Run a factory action and answer its result unchecked as `T`.
 * - A refusal rejects with an `ApiError` that carries the factory's message, `code` (`invalid`, `not_found`, `busy`, `refused`,
 *   `failed`) and `detail` (`{force: true}` on a removal `force` would allow)
 * - `options.origin` names the Pi session the call is made for
 */
export function callFactory<T>(
  action: FactoryActionName,
  params: Record<string, unknown> = {},
  options: { origin?: string } = {},
): Promise<T> {
  if (CACHED_READS.has(action) && options.origin === undefined) {
    return dataOf(apiClient.GET("/api/factory/read", { params: { query: { action, params: JSON.stringify(params) } } })) as Promise<T>
  }
  const origin = options.origin === undefined ? {} : { origin: options.origin }
  return post<T>("/factory/call", { action, params, ...origin })
}

const taskPath = (id: string) => ({ path: { task_id: id } })

/** The task's code changes against its target branch or the commit it started on. */
export function getFactoryTaskDiff(id: string, since: DiffStart): Promise<BranchChanges> {
  return dataOf(apiClient.GET("/api/factory/tasks/{task_id}/diff", { params: { ...taskPath(id), query: { since } } }))
}

/** A hidden thread that reads the task's folder, for a question about its changes; the caller deletes it. */
export function postTaskQuestion(id: string): Promise<ThreadSummary> {
  return dataOf(apiClient.POST("/api/factory/tasks/{task_id}/questions", { params: taskPath(id) }))
}

/** The task's preview, null when none was started. */
export function getFactoryPreview(id: string): Promise<FactoryPreview | null> {
  return dataOf(apiClient.GET("/api/factory/tasks/{task_id}/preview", { params: taskPath(id) }))
}

export function startFactoryPreview(id: string): Promise<FactoryPreview> {
  return dataOf(apiClient.POST("/api/factory/tasks/{task_id}/preview/start", { params: taskPath(id) }))
}

export function stopFactoryPreview(id: string): Promise<FactoryPreview> {
  return dataOf(apiClient.POST("/api/factory/tasks/{task_id}/preview/stop", { params: taskPath(id) }))
}

/** Store an image for a task's request or message on the host, resolves to its absolute path. */
export async function uploadFactoryImage(image: File): Promise<string> {
  // The schema types a file part as a string
  const body = fileForm(image) as unknown as components["schemas"]["Body_post_image_api_factory_images_post"]
  const { path } = await dataOf(apiClient.POST("/api/factory/images", { body }))
  return path
}

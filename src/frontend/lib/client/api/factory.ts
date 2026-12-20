// Factory routes: every factory action through the core (`POST /api/factory/call`), and the task previews and task
// diffs the backend serves itself (`backend/routes/factory_preview.py`, `backend/routes/factory.py`).
// - The backend's own routes are typed by its schema through `apiClient`
// - The core's answers are untyped by the schema (contract exception): `callFactory`'s caller names them from `lib/factory-answers`
import type { components } from "../generated/openapi"
import { apiClient, dataOf, fileForm, post } from "../http/request"
import type { FactoryActionName, FactoryActions, FactoryPreview, FactoryTaskDiff } from "@/lib/domain/factory"

/**
 * Run the core's action `action` with `params` and answer its result as is. A refusal throws `ApiError` with the
 * core's one-sentence message, its `code` (`invalid`, `not_found`, `busy`, `refused`, `failed`) and its `detail`
 * (`{force: true}` on a removal `force` would allow). `options.origin` names the calling Pi session, sent beside the
 * params: the factory reads it from the CLI's environment, never from params.
 */
export function callFactory<T>(
  action: FactoryActionName,
  params: Record<string, unknown> = {},
  options: { origin?: string } = {},
): Promise<T> {
  const origin = options.origin === undefined ? {} : { origin: options.origin }
  return post<T>("/factory/call", { action, params, ...origin })
}

/** The core's actions with their parameter schemas, read as the domain's typed catalogue (the schema leaves them open). */
export async function getFactoryActions(): Promise<FactoryActions> {
  return await dataOf(apiClient.GET("/api/factory/actions")) as FactoryActions
}

const taskPath = (id: string) => ({ path: { task_id: id } })

/** The backend's diff of the task's code against where it branched off its target. */
export function getFactoryTaskDiff(id: string): Promise<FactoryTaskDiff> {
  return dataOf(apiClient.GET("/api/factory/tasks/{task_id}/diff", { params: taskPath(id) }))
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
  // The schema types a file part as a string; openapi-fetch sends FormData as is, the browser sets its Content-Type
  const body = fileForm(image) as unknown as components["schemas"]["Body_post_image_api_factory_images_post"]
  const { path } = await dataOf(apiClient.POST("/api/factory/images", { body }))
  return path
}

// Factory routes: every factory action through the core (`POST /api/factory/call`), and the task previews and task
// diffs the backend serves itself (`backend/routes/factory_preview.py`, `backend/routes/factory.py`).
import { fileForm, post, request } from "./http"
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

/** The core's actions with their parameter schemas. */
export function getFactoryActions(): Promise<FactoryActions> {
  return request<FactoryActions>("/factory/actions")
}

/** The backend's diff of the task's code against where it branched off its target. */
export function getFactoryTaskDiff(id: string): Promise<FactoryTaskDiff> {
  return request<FactoryTaskDiff>(`/factory/tasks/${encodeURIComponent(id)}/diff`)
}

function previewPath(id: string): string {
  return `/factory/tasks/${encodeURIComponent(id)}/preview`
}

/** The task's preview, null when none was started. */
export function getFactoryPreview(id: string): Promise<FactoryPreview | null> {
  return request<FactoryPreview | null>(previewPath(id))
}

export function startFactoryPreview(id: string): Promise<FactoryPreview> {
  return post<FactoryPreview>(`${previewPath(id)}/start`, {})
}

export function stopFactoryPreview(id: string): Promise<FactoryPreview> {
  return post<FactoryPreview>(`${previewPath(id)}/stop`, {})
}

/** Store an image for a task's request or message on the host, resolves to its absolute path. */
export async function uploadFactoryImage(image: File): Promise<string> {
  const { path } = await request<{ path: string }>("/factory/images", { method: "POST", body: fileForm(image) })
  return path
}

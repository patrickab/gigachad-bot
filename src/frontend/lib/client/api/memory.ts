// The host's user memory through the backend relay `/api/pi/memory/*` (contract user-memory-wiring); typed by the
// backend's schema through `apiClient`. A refusal carries the plugin's `{code, message}` body, not FastAPI's `detail`,
// so it is turned into an ApiError here.
import { ApiError, apiClient, dataOf } from "../http/request"
import type { EditResult, Topic, TopicEdit, TopicNode } from "@/lib/domain/memory"

type MemoryRefusal = { code: string; message: string }

function isMemoryRefusal(body: unknown): body is MemoryRefusal {
  if (typeof body !== "object" || body === null) return false
  const { code, message } = body as Record<string, unknown>
  return typeof code === "string" && typeof message === "string"
}

/** The body of a 2xx answer; a refusal rejects with ApiError carrying the plugin's message and code. */
async function memoryData<T>(call: Promise<{ data?: T; error?: unknown; response: Response }>): Promise<T> {
  const result = await call
  if (!result.response.ok && isMemoryRefusal(result.error)) {
    throw new ApiError(result.error.message, result.response.status, result.error.code)
  }
  return dataOf(Promise.resolve(result))
}

/** The topics below `path` with all levels under them, the whole tree without it. */
export async function topicTree(path?: string): Promise<TopicNode[]> {
  return memoryData(apiClient.GET("/api/pi/memory/tree", { params: { query: { path } } }))
}

/** A topic with its facts. */
export async function readTopic(path: string): Promise<Topic> {
  return memoryData(apiClient.GET("/api/pi/memory/topic", { params: { query: { path } } }))
}

/** Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order. */
export async function editTopics(edits: TopicEdit[]): Promise<EditResult[]> {
  const { results } = await memoryData(apiClient.POST("/api/pi/memory/edit", { body: { edits } }))
  return results
}

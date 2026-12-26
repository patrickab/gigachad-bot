// The host's user memory through the backend relay `/api/pi/memory/*` (contract user-memory-wiring); typed by the
// backend's schema through `apiClient`. A refusal rejects with ApiError carrying the plugin's message and code.
import { apiClient, relayedDataOf } from "../http/request"
import type { EditResult, Topic, TopicEdit, TopicNode } from "@/lib/domain/memory"

/** The topics below `path` with all levels under them, the whole tree without it. */
export async function topicTree(path?: string): Promise<TopicNode[]> {
  return relayedDataOf(apiClient.GET("/api/pi/memory/tree", { params: { query: { path } } }))
}

/** A topic with its facts. */
export async function readTopic(path: string): Promise<Topic> {
  return relayedDataOf(apiClient.GET("/api/pi/memory/topic", { params: { query: { path } } }))
}

/** Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order. */
export async function editTopics(edits: TopicEdit[]): Promise<EditResult[]> {
  const { results } = await relayedDataOf(apiClient.POST("/api/pi/memory/edit", { body: { edits } }))
  return results
}

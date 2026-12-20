// Memory-store routes: list a level, read a memory or document, apply a batch of ops; typed by the backend's schema through `apiClient`.
import { apiClient, dataOf } from "../http/request"
import type { MemoryListing, MemoryOp, MemoryOpResult, MemoryRead } from "@/lib/domain/memory"

/** Top-level memory_stores of the root when `memoryStore` is empty, else one level of that memory_store. */
export async function listMemories(memoryStore = "", path = ""): Promise<MemoryListing> {
  const query = { memory_store: memoryStore || undefined, path: path || undefined }
  return dataOf(apiClient.GET("/api/memory/list", { params: { query } }))
}

/** A memory's description and active facts, or a document's text when `path` ends in `.md`. */
export async function readMemory(memoryStore: string, path: string): Promise<MemoryRead> {
  const query = { memory_store: memoryStore, path }
  // The domain narrows a fact's `updated` to non-null, which the schema leaves nullable
  return await dataOf(apiClient.GET("/api/memory/read", { params: { query } })) as MemoryRead
}

/** Apply `ops` in order; a failing op is reported in its result and the others still apply. */
export async function applyMemoryOps(memoryStore: string, ops: MemoryOp[]): Promise<MemoryOpResult[]> {
  const { results } = await dataOf(apiClient.POST("/api/memory/apply", { body: { memory_store: memoryStore, ops } }))
  return results
}

// Model catalog, model settings and prompt routes.
// - Paths, parameters, bodies and answers are typed by the backend's schema through `apiClient`
import { apiClient, dataOf } from "../http/request"
import type { ModelDefaults, ModelProvider, ModelsResponse, PiCatalog, PromptMeta, ReasoningLevels } from "@/lib/domain/types"

export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse> {
  return dataOf(apiClient.GET("/api/models", { signal }))
}

export async function fetchReasoningLevels(model: string, signal?: AbortSignal): Promise<ReasoningLevels> {
  return dataOf(apiClient.GET("/api/models/reasoning-levels", { params: { query: { model } }, signal }))
}

export async function saveModelProviders(providers: ModelProvider[]): Promise<ModelsResponse> {
  const catalog = Object.fromEntries(
    providers.map(({ label, provider_id, models, source }) => [label, { provider_id, models, source: source ?? null }]),
  )
  return dataOf(apiClient.PUT("/api/models/providers", { body: { providers: catalog } }))
}

export async function saveModelTabOrder(order: string[]): Promise<ModelsResponse> {
  return dataOf(apiClient.PUT("/api/models/tab-order", { body: { order } }))
}

export async function fetchPiCatalog(refresh = false): Promise<PiCatalog> {
  return dataOf(apiClient.GET("/api/models/pi", { params: { query: { refresh } } }))
}

export async function saveModelDefaults(defaults: ModelDefaults): Promise<ModelsResponse> {
  return dataOf(apiClient.PUT("/api/models/defaults", { body: defaults }))
}

export async function fetchPrompts(signal?: AbortSignal): Promise<Record<string, string>> {
  const { prompts } = await dataOf(apiClient.GET("/api/prompts", { signal }))
  return prompts
}

export async function fetchPromptList(): Promise<PromptMeta[]> {
  return dataOf(apiClient.GET("/api/prompts/list"))
}

export async function fetchPromptBlocks(): Promise<Record<string, string>> {
  return dataOf(apiClient.GET("/api/prompts/blocks"))
}

export async function fetchPromptRaw(slug: string): Promise<{ slug: string; content: string }> {
  return dataOf(apiClient.GET("/api/prompts/{slug}", { params: { path: { slug } } }))
}

/** Store the new prompt `slug`, rejected with 409 when the slug is taken. */
export async function createPrompt(slug: string, content: string): Promise<{ slug: string; name: string }> {
  return dataOf(apiClient.PUT("/api/prompts/{slug}", { params: { path: { slug } }, body: { content, create: true } }))
}

/** Save the prompt `slug`, over the stored one when it exists. */
export async function savePrompt(slug: string, content: string): Promise<{ slug: string; name: string }> {
  return dataOf(apiClient.PUT("/api/prompts/{slug}", { params: { path: { slug } }, body: { content, create: false } }))
}

export async function deletePrompt(slug: string): Promise<void> {
  // keepalive: a deletion committed while the page unloads still reaches the backend
  await dataOf(apiClient.DELETE("/api/prompts/{slug}", { params: { path: { slug } }, keepalive: true }))
}

export async function savePromptOrder(order: string[]): Promise<void> {
  await dataOf(apiClient.PUT("/api/prompt-order", { body: { order } }))
}

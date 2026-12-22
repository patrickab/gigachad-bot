// Backend config, user settings, provider usage, OCR stream, dictation and redeploy routes.
// - Typed by the backend's schema through `apiClient`; the OCR stream (SSE) stays on the core's untyped path
import type { SSEStreamResult } from "../http/sse"
import type { components } from "../generated/openapi"
import { ApiError, apiClient, dataOf, fileForm, sseStream } from "../http/request"
import type { BackendConfig, ProviderUsageReport } from "@/lib/domain/types"

/** Subscription usage per Pi login; `refresh` skips the server's 5 minute cache. */
export async function fetchProviderUsage(refresh = false): Promise<{ reports: ProviderUsageReport[] }> {
  return dataOf(apiClient.GET("/api/provider-usage", { params: { query: { refresh } } }))
}

export async function fetchBackendConfig(signal?: AbortSignal): Promise<BackendConfig> {
  return dataOf(apiClient.GET("/api/config", { signal }))
}

const REACHABILITY_TIMEOUT_MS = 3_000

/**
 * Whether the backend answers requests right now; never rejects.
 *
 * Asks an `/api` route, not `/healthz`: the dev stack over the tailnet routes only `/api` to the backend. A 4xx is still
 * an answer, a 5xx is a proxy without a backend or a backend without its database.
 */
export async function isBackendReachable(): Promise<boolean> {
  try {
    await fetchBackendConfig(AbortSignal.timeout(REACHABILITY_TIMEOUT_MS))
    return true
  } catch (error) {
    return error instanceof ApiError && error.status < 500
  }
}

export type UserSettingsData = components["schemas"]["UserSettings"]

/** The signed-in user's settings; unset ones are absent. */
export async function fetchUserSettings(signal?: AbortSignal): Promise<UserSettingsData> {
  return dataOf(apiClient.GET("/api/settings", { signal }))
}

/** Change the named settings; `null` resets one to its default. Returns the stored settings. */
export async function updateUserSettings(changes: UserSettingsData): Promise<UserSettingsData> {
  return dataOf(apiClient.PATCH("/api/settings", { body: changes }))
}

export function createOCRStream(
  imgBase64: string,
  model?: string
): SSEStreamResult {
  return sseStream("/ocr", { img_base64: imgBase64, model })
}

/** The schema types a multipart file part as a string; openapi-fetch sends a FormData body as is. */
type DictationForm = components["schemas"]["Body_dictation_api_dictation_post"]

/** Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence. */
export async function transcribeDictation(wav: Blob): Promise<string> {
  const form = fileForm(wav, "speech.wav") as unknown as DictationForm
  const { text } = await dataOf(apiClient.POST("/api/dictation", { body: form }))
  return text
}

/** Start the production redeploy, the backend restarts shortly after. Host-access logins only. */
export async function startRedeploy(): Promise<void> {
  await dataOf(apiClient.POST("/api/deploy/redeploy"))
}

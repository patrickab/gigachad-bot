// Backend config, a preview's models, user settings, provider usage, Claude accounts, OCR stream, dictation and redeploy routes.
// - Typed by the backend's schema through `apiClient`; the OCR stream (SSE) stays on the core's untyped path
import type { SSEStreamResult } from "../http/sse"
import type { components } from "../generated/openapi"
import { ApiError, apiClient, dataOf, fileForm, sseStream } from "../http/request"
import type { BackendConfig, ProviderUsageReport } from "@/lib/domain/types"

/** Subscription usage per Pi login; `refresh` skips the server's 5 minute cache. */
export async function fetchProviderUsage(refresh = false): Promise<{ reports: ProviderUsageReport[] }> {
  return dataOf(apiClient.GET("/api/provider-usage", { params: { query: { refresh } } }))
}

export type ClaudeAccounts = components["schemas"]["ClaudeAccounts"]

/** The Claude subscriptions Pi can use: the one it uses now and the others. Host-access logins only, like the calls below. */
export async function fetchClaudeAccounts(signal?: AbortSignal): Promise<ClaudeAccounts> {
  return dataOf(apiClient.GET("/api/claude-accounts", { signal }))
}

export type UsageReset = NonNullable<ProviderUsageReport["resets"]>[number]

/** Spend a banked rate-limit reset of `account`, which Pi must still use; a repeated `requestId` spends it once. */
export async function resetProviderUsage(account: string, grantId: string, requestId: string): Promise<string> {
  const body = { account, grant_id: grantId, request_id: requestId }
  return (await dataOf(apiClient.POST("/api/provider-usage/reset", { body }))).result
}

/** Have Pi use another subscription, on every host and in running threads too. */
export async function switchClaudeAccount(account: string): Promise<void> {
  await dataOf(apiClient.POST("/api/claude-accounts/switch", { body: { account } }))
}

/** Forget a subscription Pi does not use now. */
export async function removeClaudeAccount(account: string): Promise<void> {
  await dataOf(apiClient.POST("/api/claude-accounts/remove", { body: { account } }))
}

export type ApiCredit = components["schemas"]["ApiCredit"]

/** The Claude accounts with an API key and an estimate of what is left of their credits, never the keys. */
export async function fetchClaudeApiKeys(signal?: AbortSignal): Promise<ApiCredit[]> {
  return dataOf(apiClient.GET("/api/claude-api-keys", { signal }))
}

/** Store or replace the API key of `account`; its credit of `monthlyUsd` renews on `renewalDay` of each month. */
export async function saveClaudeApiKey(account: string, key: string, monthlyUsd: number, renewalDay: number): Promise<void> {
  await dataOf(apiClient.POST("/api/claude-api-keys", { body: { account, key, monthly_usd: monthlyUsd, renewal_day: renewalDay } }))
}

export async function removeClaudeApiKey(account: string): Promise<void> {
  await dataOf(apiClient.POST("/api/claude-api-keys/remove", { body: { account } }))
}

export type PreviewModels = components["schemas"]["PreviewModels"]

/** What this preview's model calls run on, as gateway ids; null outside a preview. */
export async function fetchPreviewModels(signal?: AbortSignal): Promise<PreviewModels | null> {
  return dataOf(apiClient.GET("/api/preview-models", { signal }))
}

/** Let this preview run `model`, a stored selector. Only for a pick in a model menu. */
export async function pickPreviewModel(model: string): Promise<PreviewModels> {
  return dataOf(apiClient.POST("/api/preview-models", { body: { model } }))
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

/** Change the named settings; `null` resets one to its default. Returns the stored settings. Outlives the page, for changes stored as it closes. */
export async function updateUserSettings(changes: UserSettingsData): Promise<UserSettingsData> {
  return dataOf(apiClient.PATCH("/api/settings", { body: changes, keepalive: true }))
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

export type Machine = components["schemas"]["Machine"]
export type MachineStatus = components["schemas"]["MachineStatus"]
export type HostChoice = components["schemas"]["HostChoice"]

/** Tells hosts of one name apart. */
export const hostKey = (host: HostChoice): string => host.address ?? host.name

/** The hosts of the network, each asked now whether its gigachad answers. */
export async function fetchHosts(signal?: AbortSignal): Promise<HostChoice[]> {
  return dataOf(apiClient.GET("/api/machines/hosts", { signal }))
}

/** The machines whose compute agents may use. */
export async function fetchMachines(signal?: AbortSignal): Promise<Machine[]> {
  return dataOf(apiClient.GET("/api/machines", { signal }))
}

/** Replace the whole list. */
export async function saveMachines(machines: Machine[]): Promise<Machine[]> {
  return dataOf(apiClient.PUT("/api/machines", { body: machines }))
}

/** Asks every machine now; takes seconds when one does not answer. */
export async function fetchMachineStatuses(signal?: AbortSignal): Promise<MachineStatus[]> {
  return dataOf(apiClient.GET("/api/machines/status", { signal }))
}

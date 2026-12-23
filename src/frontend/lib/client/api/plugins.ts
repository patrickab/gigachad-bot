// A project's plugins (`/api/plugins`): their list, a plugin's page and its actions.
// - An action's failure reaches the caller as an `ApiError` with the plugin's own message
import { apiClient, dataOf } from "../http/request"
import type { components } from "../generated/openapi"

export type PluginEntry = components["schemas"]["PluginEntry"]
export type PluginPage = components["schemas"]["PluginPage"]

/** The plugins of every project that has one, by project slug. */
export async function listPlugins(signal?: AbortSignal): Promise<Record<string, PluginEntry[]>> {
  return (await dataOf(apiClient.GET("/api/plugins", { signal }))).projects
}

export function loadPluginPage(slug: string, name: string, signal?: AbortSignal): Promise<PluginPage> {
  return dataOf(apiClient.GET("/api/plugins/{slug}/{name}/page", { params: { path: { slug, name } }, signal }))
}

/** The JSON result of `action`; starts the plugin's server when it is not running. */
export async function callPluginAction(slug: string, name: string, action: string, input: Record<string, unknown> = {}): Promise<unknown> {
  const params = { path: { slug, name, action } }
  return (await dataOf(apiClient.POST("/api/plugins/{slug}/{name}/actions/{action}", { params, body: { input: input as never } }))).result
}

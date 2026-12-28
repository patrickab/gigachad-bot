// Calls to the store: find, read, install and remove agents, skills and connectors, for logins with host access.
// A refusal's text can be shown as it is.
import type { components } from "../generated/openapi"
import { apiClient, dataOf } from "../http/request"

export type StoreItem = components["schemas"]["StoreItem"]
export type StoreItemDetail = components["schemas"]["StoreItemDetail"]
export type StoreItemPage = components["schemas"]["StoreItemPage"]
export type StoreItemKind = StoreItem["kind"]
/** What tells an item from every other, installed or not. */
export type StoreItemIdentity = Pick<StoreItem, "kind" | "catalogue" | "entry">

/** `source`: a catalogue's id, `installed` or `own`; absent: everything but the catalogues that only their own search reaches. */
export async function fetchStoreItems(
  request: { kind: StoreItemKind; source?: string; query?: string; cursor?: string }, signal?: AbortSignal,
): Promise<StoreItemPage> {
  return dataOf(apiClient.GET("/api/library/items", { params: { query: request }, signal }))
}

/** An item that is not installed is downloaded first, which can take over a minute; ApiError 503 when it takes too long. */
export async function fetchStoreItem({ kind, catalogue, entry }: StoreItemIdentity, signal?: AbortSignal): Promise<StoreItemDetail> {
  return dataOf(apiClient.GET("/api/library/item", { params: { query: { kind, catalogue, entry } }, signal }))
}

/** Install the item, or update it to its present version; as slow as `fetchStoreItem`. */
export async function installStoreItem({ kind, catalogue, entry }: StoreItemIdentity): Promise<StoreItemDetail> {
  return dataOf(apiClient.POST("/api/library/install", { body: { kind, catalogue, entry } }))
}

/** Install the MCP server that answers at `url`. */
export async function installConnectorAt(url: string, name?: string): Promise<StoreItemDetail> {
  return dataOf(apiClient.POST("/api/library/connectors", { body: { url, name } }))
}

export async function removeStoreItem(installedId: string): Promise<void> {
  await dataOf(apiClient.DELETE("/api/library/items/{installed_id}", { params: { path: { installed_id: installedId } } }))
}

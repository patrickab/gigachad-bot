// What the store offers and the owner installed: agents, skills and connectors (contract library-http). Host access only.
// - Typed by the backend's schema through `apiClient`; a refusal's text is one sentence meant to be shown as it is
// - Reading an item that is not installed and installing one download it: up to a minute and a half, then a 503
// - Trap: the schema's `StoreEntry` only names an item, it is not the store window's `StoreEntry`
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

export async function fetchStoreItem({ kind, catalogue, entry }: StoreItemIdentity, signal?: AbortSignal): Promise<StoreItemDetail> {
  return dataOf(apiClient.GET("/api/library/item", { params: { query: { kind, catalogue, entry } }, signal }))
}

/** Install the item, or update it to its present version. */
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

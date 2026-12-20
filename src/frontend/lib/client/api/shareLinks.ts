// Share links (`backend/routes/share_links.py`): the owner's `/shares` routes and a secret's `/shared/<secret>` routes,
// typed by the backend's schema through `apiClient`.
// - The shared content (bytes) and the shared canvas are reached by URL and endpoint, not called here
import type { components } from "../generated/openapi"
import { clientPlatform, getApiBase } from "../setup"
import type { CanvasEndpoint } from "./canvases"
import { apiClient, dataOf } from "../http/request"

type Schemas = components["schemas"]

export type ShareAccess = Schemas["ShareLink"]["access"]

/** One shareable resource of the owner: a document key or an asset path. */
export type ShareTarget = Schemas["ShareTargetRequest"]

/** What a link opens and how. Only the resource's name is shown, never the owner's key. */
export type SharedResource = Schemas["SharedResource"]

const targetQuery = ({ kind, key }: ShareTarget) => ({ query: { kind, key } })
const sharedPath = (secret: string) => `/shared/${encodeURIComponent(secret)}`

/** What the target's live link allows, null without one. */
export async function readShareAccess(target: ShareTarget): Promise<ShareAccess | null> {
  const { access } = await dataOf(apiClient.GET("/api/shares", { params: targetQuery(target) }))
  return access
}

/** Issue the target's link secret, replacing any previous link. The backend never shows it again. */
export async function createShare(target: ShareTarget): Promise<{ secret: string; access: ShareAccess }> {
  return dataOf(apiClient.POST("/api/shares", { body: target }))
}

export async function revokeShare(target: ShareTarget): Promise<void> {
  // keepalive: a revocation committed while the page unloads still reaches the backend
  await dataOf(apiClient.DELETE("/api/shares", { params: targetQuery(target), keepalive: true }))
}

export async function readSharedResource(secret: string): Promise<SharedResource> {
  return dataOf(apiClient.GET("/api/shared/{secret}", { params: { path: { secret } } }))
}

export function sharedContentUrl(secret: string): string {
  return `${getApiBase()}${sharedPath(secret)}/content`
}

export function sharedCanvasEndpoint(secret: string): CanvasEndpoint {
  return `${sharedPath(secret)}/canvas` as CanvasEndpoint
}

/** The page opening a link. The secret rides in the fragment, which browsers never send to the page's host. */
export function shareLinkUrl(secret: string): string {
  return `${clientPlatform().appOrigin()}/share#${secret}`
}

# `src/frontend/lib/client/api/shareLinks.ts`

Backend calls to create, check, revoke and open share links for documents and canvases.

Consumes:
- The owner's `/api/shares` routes and the routes below `/api/shared/<secret>`
- The platform's app origin, for the link the user copies

Provides:
- The link's access level and secret for the owner
- The shared resource, its content URL and its canvas endpoint for whoever opens the link

Invariants:
- The secret rides in the link's fragment, which browsers never send to the page's host; moving it into path or query would leak it

Facts:
- The backend shows a secret once, on creation, and creating a link replaces the previous one
- A visitor is told the resource's name and how to view it, never the owner's key

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/api/canvases.ts`](canvases.ts.md)
- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShareAccess`](#interface-ShareAccess) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:11` |
| [`ShareTarget`](#interface-ShareTarget) | type | ×1 | ×2 | One shareable resource of the owner: a document key or an asset path. | `src/frontend/lib/client/api/shareLinks.ts:14` |
| [`SharedResource`](#interface-SharedResource) | type | ×1 | ×1 | What a link opens and how. Only the resource's name is shown, never the owner's key. | `src/frontend/lib/client/api/shareLinks.ts:17` |
| [`createShare`](#interface-createShare) | function | ×1 | ×1 | Issue the target's link secret, replacing any previous link. The backend never shows it again. | `src/frontend/lib/client/api/shareLinks.ts:29-31` |
| [`readShareAccess`](#interface-readShareAccess) | function | ×1 | ×1 | What the target's live link allows, null without one. | `src/frontend/lib/client/api/shareLinks.ts:23-26` |
| [`readSharedResource`](#interface-readSharedResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:38-40` |
| [`revokeShare`](#interface-revokeShare) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:33-36` |
| [`shareLinkUrl`](#interface-shareLinkUrl) | function | ×1 | ×1 | The page opening a link. The secret rides in the fragment, which browsers never send to the page's host. | `src/frontend/lib/client/api/shareLinks.ts:51-53` |
| [`sharedCanvasEndpoint`](#interface-sharedCanvasEndpoint) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:46-48` |
| [`sharedContentUrl`](#interface-sharedContentUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:42-44` |

<a id="interface-ShareAccess"></a>

**`ShareAccess`** · `src/frontend/lib/client/api/shareLinks.ts:11` · type · ×1 files · ×1 uses

```ts
export type ShareAccess
```

<a id="interface-ShareTarget"></a>

**`ShareTarget`** · `src/frontend/lib/client/api/shareLinks.ts:14` · type · ×1 files · ×2 uses

```ts
export type ShareTarget
```

One shareable resource of the owner: a document key or an asset path.

<a id="interface-SharedResource"></a>

**`SharedResource`** · `src/frontend/lib/client/api/shareLinks.ts:17` · type · ×1 files · ×1 uses

```ts
export type SharedResource
```

What a link opens and how. Only the resource's name is shown, never the owner's key.

<a id="interface-createShare"></a>

**`createShare`** · `src/frontend/lib/client/api/shareLinks.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function createShare(target: ShareTarget): Promise<{ secret: string; access: ShareAccess }>
```

Issue the target's link secret, replacing any previous link. The backend never shows it again.

<a id="interface-readShareAccess"></a>

**`readShareAccess`** · `src/frontend/lib/client/api/shareLinks.ts:23-26` · function · ×1 files · ×1 uses

```ts
export async function readShareAccess(target: ShareTarget): Promise<ShareAccess | null>
```

What the target's live link allows, null without one.

<a id="interface-readSharedResource"></a>

**`readSharedResource`** · `src/frontend/lib/client/api/shareLinks.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function readSharedResource(secret: string): Promise<SharedResource>
```

<a id="interface-revokeShare"></a>

**`revokeShare`** · `src/frontend/lib/client/api/shareLinks.ts:33-36` · function · ×1 files · ×1 uses

```ts
export async function revokeShare(target: ShareTarget): Promise<void>
```

<a id="interface-shareLinkUrl"></a>

**`shareLinkUrl`** · `src/frontend/lib/client/api/shareLinks.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function shareLinkUrl(secret: string): string
```

The page opening a link. The secret rides in the fragment, which browsers never send to the page's host.

<a id="interface-sharedCanvasEndpoint"></a>

**`sharedCanvasEndpoint`** · `src/frontend/lib/client/api/shareLinks.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function sharedCanvasEndpoint(secret: string): CanvasEndpoint
```

<a id="interface-sharedContentUrl"></a>

**`sharedContentUrl`** · `src/frontend/lib/client/api/shareLinks.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function sharedContentUrl(secret: string): string
```

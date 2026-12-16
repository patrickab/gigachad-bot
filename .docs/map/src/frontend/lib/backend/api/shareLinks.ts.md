# `src/frontend/lib/backend/api/shareLinks.ts`

Share links (`backend/routes/share_links.py`): the owner's `/shares` routes and a secret's `/shared/<secret>` routes.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/canvases.ts`](canvases.ts.md)
- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/config.ts`](../config.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShareAccess`](#interface-ShareAccess) | type | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:7` |
| [`ShareTarget`](#interface-ShareTarget) | interface | ×1 | ×2 | One shareable resource of the owner: a document key or an asset path. | `src/frontend/lib/backend/api/shareLinks.ts:10-13` |
| [`SharedResource`](#interface-SharedResource) | interface | ×1 | ×1 | What a link opens and how. Only the resource's name is shown, never the owner's key. | `src/frontend/lib/backend/api/shareLinks.ts:16-19` |
| [`createShare`](#interface-createShare) | function | ×1 | ×1 | Issue the target's link secret, replacing any previous link. The backend never shows it again. | `src/frontend/lib/backend/api/shareLinks.ts:30-32` |
| [`readShareAccess`](#interface-readShareAccess) | function | ×1 | ×1 | What the target's live link allows, null without one. | `src/frontend/lib/backend/api/shareLinks.ts:25-27` |
| [`readSharedResource`](#interface-readSharedResource) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:38-40` |
| [`revokeShare`](#interface-revokeShare) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:34-36` |
| [`shareLinkUrl`](#interface-shareLinkUrl) | function | ×1 | ×1 | The page opening a link. The secret rides in the fragment, which browsers never send to the page's host. | `src/frontend/lib/backend/api/shareLinks.ts:51-53` |
| [`sharedCanvasEndpoint`](#interface-sharedCanvasEndpoint) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:46-48` |
| [`sharedContentUrl`](#interface-sharedContentUrl) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:42-44` |

<a id="interface-ShareAccess"></a>

**`ShareAccess`** · `src/frontend/lib/backend/api/shareLinks.ts:7` · type · ×1 files · ×1 uses

```ts
export type ShareAccess
```

<a id="interface-ShareTarget"></a>

**`ShareTarget`** · `src/frontend/lib/backend/api/shareLinks.ts:10-13` · interface · ×1 files · ×2 uses

```ts
export interface ShareTarget
```

One shareable resource of the owner: a document key or an asset path.

<a id="interface-SharedResource"></a>

**`SharedResource`** · `src/frontend/lib/backend/api/shareLinks.ts:16-19` · interface · ×1 files · ×1 uses

```ts
export interface SharedResource
```

What a link opens and how. Only the resource's name is shown, never the owner's key.

<a id="interface-createShare"></a>

**`createShare`** · `src/frontend/lib/backend/api/shareLinks.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function createShare(target: ShareTarget): Promise<{ secret: string; access: ShareAccess }>
```

Issue the target's link secret, replacing any previous link. The backend never shows it again.

<a id="interface-readShareAccess"></a>

**`readShareAccess`** · `src/frontend/lib/backend/api/shareLinks.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function readShareAccess(target: ShareTarget): Promise<ShareAccess | null>
```

What the target's live link allows, null without one.

<a id="interface-readSharedResource"></a>

**`readSharedResource`** · `src/frontend/lib/backend/api/shareLinks.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function readSharedResource(secret: string): Promise<SharedResource>
```

<a id="interface-revokeShare"></a>

**`revokeShare`** · `src/frontend/lib/backend/api/shareLinks.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function revokeShare(target: ShareTarget): Promise<void>
```

<a id="interface-shareLinkUrl"></a>

**`shareLinkUrl`** · `src/frontend/lib/backend/api/shareLinks.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function shareLinkUrl(secret: string): string
```

The page opening a link. The secret rides in the fragment, which browsers never send to the page's host.

<a id="interface-sharedCanvasEndpoint"></a>

**`sharedCanvasEndpoint`** · `src/frontend/lib/backend/api/shareLinks.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function sharedCanvasEndpoint(secret: string): CanvasEndpoint
```

<a id="interface-sharedContentUrl"></a>

**`sharedContentUrl`** · `src/frontend/lib/backend/api/shareLinks.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function sharedContentUrl(secret: string): string
```

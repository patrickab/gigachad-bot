# `pi-host/src/catalog/index.ts`

Catalog HTTP routes: session listing, search, archive/restore, pin, persisted entries, search hits of one session, and…

## Directory

- [`pi-host/src/catalog/`](../catalog.md)

## Imports

- [`pi-host/src/catalog/entries.ts`](entries.ts.md)
- [`pi-host/src/catalog/sessions.ts`](sessions.ts.md)
- [`pi-host/src/host/index.ts`](../host/index.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)
- [`pi-host/src/routes.ts`](../routes.ts.md)
- [`pi-host/src/sidecar.ts`](../sidecar.ts.md)
- [`pi-host/src/supervisor/index.ts`](../supervisor/index.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)
- [`pi-host/src/supervisor/host.ts`](../supervisor/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionInfo`](sessions.ts.md#interface-SessionInfo) | re-export | ×1 | ×1 | from pi-host/src/catalog/sessions.ts | `pi-host/src/catalog/index.ts:16` |
| [`handleCatalog`](#interface-handleCatalog) | function | ×1 | ×1 | Route a Catalog request, undefined when the route is not the Catalog's. | `pi-host/src/catalog/index.ts:142-156` |
| [`sessionInfo`](sessions.ts.md#interface-sessionInfo) | re-export | ×1 | ×1 | from pi-host/src/catalog/sessions.ts | `pi-host/src/catalog/index.ts:16` |
| [`SearchHit`](#interface-SearchHit) | type | ×0 | ×0 | One `GET /search` hit (M24). | `pi-host/src/catalog/index.ts:26` |
| [`listSessions`](sessions.ts.md#interface-listSessions) | re-export | ×0 | ×0 | from pi-host/src/catalog/sessions.ts | `pi-host/src/catalog/index.ts:16` |

<a id="interface-SessionInfo"></a>

**`SessionInfo`** · `pi-host/src/catalog/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`pi-host/src/catalog/sessions.ts`](sessions.ts.md#interface-SessionInfo)

<a id="interface-handleCatalog"></a>

**`handleCatalog`** · `pi-host/src/catalog/index.ts:142-156` · function · ×1 files · ×1 uses

```ts
export async function handleCatalog(request: Request, url: URL, live: LiveSessions, host: Host): Promise<Response | undefined>
```

Route a Catalog request, undefined when the route is not the Catalog's.

<a id="interface-sessionInfo"></a>

**`sessionInfo`** · `pi-host/src/catalog/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`pi-host/src/catalog/sessions.ts`](sessions.ts.md#interface-sessionInfo)

<a id="interface-SearchHit"></a>

**`SearchHit`** · `pi-host/src/catalog/index.ts:26` · type · ×0 files · ×0 uses

```ts
export type SearchHit
```

One `GET /search` hit (M24).

<a id="interface-listSessions"></a>

**`listSessions`** · `pi-host/src/catalog/index.ts:16` · re-export · ×0 files · ×0 uses

Defined in [`pi-host/src/catalog/sessions.ts`](sessions.ts.md#interface-listSessions)

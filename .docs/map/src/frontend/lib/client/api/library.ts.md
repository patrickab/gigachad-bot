# `src/frontend/lib/client/api/library.ts`

Calls to the store: find, read, install and remove agents, skills and connectors.

Consumes:
- The backend's `/api/library` routes, open to logins with host access

Provides:
- Typed item lists, details, install, connector install by URL and removal; a refusal's text can be shown as it is

Facts:
- The schema's `StoreEntry` only names an item (kind, catalogue, entry); it is not the store window's `StoreEntry` of `features/store`
- Reading or installing an item that is not installed downloads it first, which can take over a minute

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoreItem`](#interface-StoreItem) | type | ×2 | ×7 |  | `src/frontend/lib/client/api/library.ts:6` |
| [`StoreItemDetail`](#interface-StoreItemDetail) | type | ×2 | ×2 |  | `src/frontend/lib/client/api/library.ts:7` |
| [`StoreItemIdentity`](#interface-StoreItemIdentity) | type | ×1 | ×2 | What tells an item from every other, installed or not. | `src/frontend/lib/client/api/library.ts:11` |
| [`StoreItemKind`](#interface-StoreItemKind) | type | ×1 | ×2 |  | `src/frontend/lib/client/api/library.ts:9` |
| [`fetchStoreItem`](#interface-fetchStoreItem) | function | ×1 | ×1 | An item that is not installed is downloaded first, which can take over a minute; ApiError 503 when it takes too long. | `src/frontend/lib/client/api/library.ts:21-23` |
| [`fetchStoreItems`](#interface-fetchStoreItems) | function | ×1 | ×1 | `source`: a catalogue's id, `installed` or `own`; absent: everything but the catalogues that only their own search… | `src/frontend/lib/client/api/library.ts:14-18` |
| [`installConnectorAt`](#interface-installConnectorAt) | function | ×1 | ×1 | Install the MCP server that answers at `url`. | `src/frontend/lib/client/api/library.ts:31-33` |
| [`installStoreItem`](#interface-installStoreItem) | function | ×1 | ×1 | Install the item, or update it to its present version; as slow as `fetchStoreItem`. | `src/frontend/lib/client/api/library.ts:26-28` |
| [`removeStoreItem`](#interface-removeStoreItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/library.ts:35-37` |
| [`StoreItemPage`](#interface-StoreItemPage) | type | ×0 | ×0 |  | `src/frontend/lib/client/api/library.ts:8` |

<a id="interface-StoreItem"></a>

**`StoreItem`** · `src/frontend/lib/client/api/library.ts:6` · type · ×2 files · ×7 uses

```ts
export type StoreItem
```

<a id="interface-StoreItemDetail"></a>

**`StoreItemDetail`** · `src/frontend/lib/client/api/library.ts:7` · type · ×2 files · ×2 uses

```ts
export type StoreItemDetail
```

<a id="interface-StoreItemIdentity"></a>

**`StoreItemIdentity`** · `src/frontend/lib/client/api/library.ts:11` · type · ×1 files · ×2 uses

```ts
export type StoreItemIdentity
```

What tells an item from every other, installed or not.

<a id="interface-StoreItemKind"></a>

**`StoreItemKind`** · `src/frontend/lib/client/api/library.ts:9` · type · ×1 files · ×2 uses

```ts
export type StoreItemKind
```

<a id="interface-fetchStoreItem"></a>

**`fetchStoreItem`** · `src/frontend/lib/client/api/library.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function fetchStoreItem({ kind, catalogue, entry }: StoreItemIdentity, signal?: AbortSignal): Promise<StoreItemDetail>
```

An item that is not installed is downloaded first, which can take over a minute; ApiError 503 when it takes too long.

<a id="interface-fetchStoreItems"></a>

**`fetchStoreItems`** · `src/frontend/lib/client/api/library.ts:14-18` · function · ×1 files · ×1 uses

```ts
export async function fetchStoreItems(
  request: { kind: StoreItemKind; source?: string; query?: string; cursor?: string }, signal?: AbortSignal,
): Promise<StoreItemPage>
```

`source`: a catalogue's id, `installed` or `own`; absent: everything but the catalogues that only their own search reaches.

<a id="interface-installConnectorAt"></a>

**`installConnectorAt`** · `src/frontend/lib/client/api/library.ts:31-33` · function · ×1 files · ×1 uses

```ts
export async function installConnectorAt(url: string, name?: string): Promise<StoreItemDetail>
```

Install the MCP server that answers at `url`.

<a id="interface-installStoreItem"></a>

**`installStoreItem`** · `src/frontend/lib/client/api/library.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function installStoreItem({ kind, catalogue, entry }: StoreItemIdentity): Promise<StoreItemDetail>
```

Install the item, or update it to its present version; as slow as `fetchStoreItem`.

<a id="interface-removeStoreItem"></a>

**`removeStoreItem`** · `src/frontend/lib/client/api/library.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function removeStoreItem(installedId: string): Promise<void>
```

<a id="interface-StoreItemPage"></a>

**`StoreItemPage`** · `src/frontend/lib/client/api/library.ts:8` · type · ×0 files · ×0 uses

```ts
export type StoreItemPage
```

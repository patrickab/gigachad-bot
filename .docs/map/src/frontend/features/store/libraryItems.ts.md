# `src/frontend/features/store/libraryItems.ts`

The items of the tabs Agents, Skills and Connectors beyond one view: their details, and the installs, updates and…

## Directory

- [`src/frontend/features/store/`](../store.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/store/AddConnector.tsx`](AddConnector.tsx.md)
- [`src/frontend/features/store/LibraryDetail.tsx`](LibraryDetail.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LibraryAction`](#interface-LibraryAction) | type | ×1 | ×3 |  | `src/frontend/features/store/libraryItems.ts:13` |
| [`addConnector`](#interface-addConnector) | function | ×1 | ×1 | Install the MCP server at `url`; rejects with the refusal to show. | `src/frontend/features/store/libraryItems.ts:75-78` |
| [`libraryItemId`](#interface-libraryItemId) | function | ×1 | ×1 | An item's identity as one string, from which its detail is read. | `src/frontend/features/store/libraryItems.ts:25-27` |
| [`libraryItemResource`](#interface-libraryItemResource) | constant | ×1 | ×1 | Details by `libraryItemId`. | `src/frontend/features/store/libraryItems.ts:30` |
| [`renewComposerAgents`](#interface-renewComposerAgents) | function | ×1 | ×1 |  | `src/frontend/features/store/libraryItems.ts:32-34` |
| [`runLibraryAction`](#interface-runLibraryAction) | function | ×1 | ×1 | Run `action` on `item` unless one is under way, then call `onChanged`. A failure is kept in the item's action state. | `src/frontend/features/store/libraryItems.ts:58-72` |
| [`useLibraryAction`](#interface-useLibraryAction) | function | ×1 | ×1 |  | `src/frontend/features/store/libraryItems.ts:36-39` |
| [`LibraryActionState`](#interface-LibraryActionState) | interface | ×0 | ×0 |  | `src/frontend/features/store/libraryItems.ts:15-19` |

<a id="interface-LibraryAction"></a>

**`LibraryAction`** · `src/frontend/features/store/libraryItems.ts:13` · type · ×1 files · ×3 uses

```ts
export type LibraryAction
```

<a id="interface-addConnector"></a>

**`addConnector`** · `src/frontend/features/store/libraryItems.ts:75-78` · function · ×1 files · ×1 uses

```ts
export async function addConnector(url: string, name: string | undefined): Promise<void>
```

Install the MCP server at `url`; rejects with the refusal to show.

<a id="interface-libraryItemId"></a>

**`libraryItemId`** · `src/frontend/features/store/libraryItems.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function libraryItemId({ kind, catalogue, entry }: StoreItemIdentity): string
```

An item's identity as one string, from which its detail is read.

<a id="interface-libraryItemResource"></a>

**`libraryItemResource`** · `src/frontend/features/store/libraryItems.ts:30` · constant · ×1 files · ×1 uses

```ts
export const libraryItemResource
```

Details by `libraryItemId`.

<a id="interface-renewComposerAgents"></a>

**`renewComposerAgents`** · `src/frontend/features/store/libraryItems.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function renewComposerAgents(): void
```

<a id="interface-runLibraryAction"></a>

**`runLibraryAction`** · `src/frontend/features/store/libraryItems.ts:58-72` · function · ×1 files · ×1 uses

```ts
export async function runLibraryAction(item: StoreItem, action: LibraryAction, onChanged: () => void): Promise<void>
```

Run `action` on `item` unless one is under way, then call `onChanged`. A failure is kept in the item's action state.

<a id="interface-useLibraryAction"></a>

**`useLibraryAction`** · `src/frontend/features/store/libraryItems.ts:36-39` · function · ×1 files · ×1 uses

```ts
export function useLibraryAction(id: string): LibraryActionState
```

<a id="interface-LibraryActionState"></a>

**`LibraryActionState`** · `src/frontend/features/store/libraryItems.ts:15-19` · interface · ×0 files · ×0 uses

```ts
export interface LibraryActionState
```

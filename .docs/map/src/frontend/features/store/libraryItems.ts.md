# `src/frontend/features/store/libraryItems.ts`

Keeps the details of agents, skills and connectors and runs their installs, updates and removals.

Both live outside the views, as an install can take long: an item opened again still shows the running action and offers no second one.

Consumes:
- The backend's store calls to read, install, remove and add by address
- The shared agents resource, refreshed so the composer sees changes

Provides:
- A shared detail resource per item, identified by kind, catalogue and entry
- Running an action on an item, which does nothing while one runs and keeps a failure as state instead of throwing
- Adding a connector by address, which does throw to its caller

State:
- Running action and last error per item, and the cached details, in module-wide stores

Facts:
- Install and update are the same backend call
- A removal patches the cached detail to not installed instead of reading it again
- Skill and connector changes also refresh the agents, as they can settle an agent's issue

## Directory

- [`src/frontend/features/store/`](../store.md)

## Imports

- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/store/AddConnector.tsx`](AddConnector.tsx.md)
- [`src/frontend/features/store/LibraryDetail.tsx`](LibraryDetail.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LibraryAction`](#interface-LibraryAction) | type | ×1 | ×3 |  | `src/frontend/features/store/libraryItems.ts:11` |
| [`addConnector`](#interface-addConnector) | function | ×1 | ×1 |  | `src/frontend/features/store/libraryItems.ts:69-72` |
| [`libraryItemId`](#interface-libraryItemId) | function | ×1 | ×1 |  | `src/frontend/features/store/libraryItems.ts:21-23` |
| [`libraryItemResource`](#interface-libraryItemResource) | constant | ×1 | ×1 |  | `src/frontend/features/store/libraryItems.ts:25` |
| [`renewComposerAgents`](#interface-renewComposerAgents) | function | ×1 | ×1 | Also after a skill or connector changes: that can settle an agent's issue | `src/frontend/features/store/libraryItems.ts:28-30` |
| [`runLibraryAction`](#interface-runLibraryAction) | function | ×1 | ×1 | Does nothing while an action on `item` is under way. A failure is kept in its action state, not thrown. | `src/frontend/features/store/libraryItems.ts:53-67` |
| [`useLibraryAction`](#interface-useLibraryAction) | function | ×1 | ×1 |  | `src/frontend/features/store/libraryItems.ts:32-34` |
| [`LibraryActionState`](#interface-LibraryActionState) | interface | ×0 | ×0 |  | `src/frontend/features/store/libraryItems.ts:13-16` |

<a id="interface-LibraryAction"></a>

**`LibraryAction`** · `src/frontend/features/store/libraryItems.ts:11` · type · ×1 files · ×3 uses

```ts
export type LibraryAction
```

<a id="interface-addConnector"></a>

**`addConnector`** · `src/frontend/features/store/libraryItems.ts:69-72` · function · ×1 files · ×1 uses

```ts
export async function addConnector(url: string, name: string | undefined): Promise<void>
```

<a id="interface-libraryItemId"></a>

**`libraryItemId`** · `src/frontend/features/store/libraryItems.ts:21-23` · function · ×1 files · ×1 uses

```ts
export function libraryItemId({ kind, catalogue, entry }: StoreItemIdentity): string
```

<a id="interface-libraryItemResource"></a>

**`libraryItemResource`** · `src/frontend/features/store/libraryItems.ts:25` · constant · ×1 files · ×1 uses

```ts
export const libraryItemResource
```

<a id="interface-renewComposerAgents"></a>

**`renewComposerAgents`** · `src/frontend/features/store/libraryItems.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function renewComposerAgents(): void
```

Also after a skill or connector changes: that can settle an agent's issue

<a id="interface-runLibraryAction"></a>

**`runLibraryAction`** · `src/frontend/features/store/libraryItems.ts:53-67` · function · ×1 files · ×1 uses

```ts
export async function runLibraryAction(item: StoreItem, action: LibraryAction, onChanged: () => void): Promise<void>
```

Does nothing while an action on `item` is under way. A failure is kept in its action state, not thrown.

<a id="interface-useLibraryAction"></a>

**`useLibraryAction`** · `src/frontend/features/store/libraryItems.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function useLibraryAction(id: string): LibraryActionState
```

<a id="interface-LibraryActionState"></a>

**`LibraryActionState`** · `src/frontend/features/store/libraryItems.ts:13-16` · interface · ×0 files · ×0 uses

```ts
export interface LibraryActionState
```

# `src/frontend/features/navigation/itemKinds.ts`

Defines per kind of tab item how it is named, when two are the same, its sidebar row and its performance records.

One table keeps the per-kind rules that the tab manager, tab logic, sidebar and tab recording would otherwise branch on: canvas, document, workbench file, agent session, factory page, plugin and so on.

Consumes:
- The workspace item kinds defined with the tab context
- Factory paths, workbench file kinds and a session's sidebar row id
- The names of the performance records' surfaces and interactions (types only)

Provides:
- Whether an item holds a file, by its kind or as a view of one: opening it again switches to its tab, a rename moves it and a deletion closes it
- When two items of a kind show the same, so that opening one switches to the other's tab; null for an item that may open twice
- Which input counts as working in the tab, for the tab picker's order
- What the performance records call the shown item, and which wait starts when it opens
- The id of the sidebar row that stands for an item, and of a plugin's row
- The category and name shown for an item

Invariants:
- A new kind needs an entry here and a body in WorkspaceSurface
- Imports no components, so the tab logic and its tests stay free of UI
- A name comes from the item, its tab's title and the project's display name, never from its mounted surface: a restored tab has none until it is first shown

Facts:
- An agent item saved without a thread id is matched by its legacy session id; one of a thread not started yet may open twice
- An agent thread has no `opening` here: which record starts depends on its live state, so the tab manager starts it
- A null activity means the surface marks activity itself or never

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/items.ts`](../factory/items.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/useTabRecording.ts`](../../app/_components/useTabRecording.ts.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](TabManager.tsx.md)
- [`src/frontend/features/navigation/tabs.ts`](tabs.ts.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ITEM_KINDS`](#interface-ITEM_KINDS) | constant | ×5 | ×7 |  | `src/frontend/features/navigation/itemKinds.ts:57-151` |
| [`ShownName`](#interface-ShownName) | type | ×1 | ×1 | The display name project `slug` gives its file `path`, if any. | `src/frontend/features/navigation/itemKinds.ts:12` |
| [`holdsFile`](#interface-holdsFile) | constant | ×1 | ×3 | Whether `item` holds a file: by its kind, or as a view of one. | `src/frontend/features/navigation/itemKinds.ts:55` |
| [`pluginRowId`](#interface-pluginRowId) | constant | ×1 | ×1 | Id of the row of the project's plugin `name`. | `src/frontend/features/navigation/itemKinds.ts:38` |
| [`ItemKind`](#interface-ItemKind) | interface | ×0 | ×0 |  | `src/frontend/features/navigation/itemKinds.ts:20-35` |

<a id="interface-ITEM_KINDS"></a>

**`ITEM_KINDS`** · `src/frontend/features/navigation/itemKinds.ts:57-151` · constant · ×5 files · ×7 uses

```ts
export const ITEM_KINDS: Record<WorkspaceItem["kind"], ItemKind>
```

<a id="interface-ShownName"></a>

**`ShownName`** · `src/frontend/features/navigation/itemKinds.ts:12` · type · ×1 files · ×1 uses

```ts
export type ShownName
```

The display name project `slug` gives its file `path`, if any.

<a id="interface-holdsFile"></a>

**`holdsFile`** · `src/frontend/features/navigation/itemKinds.ts:55` · constant · ×1 files · ×3 uses

```ts
export const holdsFile
```

Whether `item` holds a file: by its kind, or as a view of one.

<a id="interface-pluginRowId"></a>

**`pluginRowId`** · `src/frontend/features/navigation/itemKinds.ts:38` · constant · ×1 files · ×1 uses

```ts
export const pluginRowId
```

Id of the row of the project's plugin `name`.

<a id="interface-ItemKind"></a>

**`ItemKind`** · `src/frontend/features/navigation/itemKinds.ts:20-35` · interface · ×0 files · ×0 uses

```ts
export interface ItemKind
```

# `src/frontend/features/navigation/itemKinds.ts`

Defines, for each kind of thing a tab can show, how it is named and whether it counts as an open file.

One table keeps the per-kind rules that the tab manager, tab strip and pickers would otherwise branch on: canvas, document, workbench file, agent session, factory board, changelog, plugin and so on.

Consumes:
- The workspace item kinds defined with the tab context
- Factory paths and workbench file kinds, to name those items

Provides:
- Whether an item holds a file, by its kind or as a view of one: opening it again switches to its tab, a rename moves it and a deletion closes it
- Which input counts as working in the tab, for the tab picker's order
- The category and name shown for an item, and its screen reader label

Invariants:
- A new kind needs an entry here, a surface in the tab context's `SURFACE_OF` and a body in WorkspaceSurface
- Imports no components, so the tab logic and its tests stay free of UI
- A label comes from the item, its tab's title and the project's display name, never from its mounted surface: a restored tab has none until it is first shown

Facts:
- Pi agent items, plugins and views need not hold a file, yet reopening one still switches to its tab: the tab logic matches them separately
- A null activity means the surface marks activity itself or never

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/items.ts`](../factory/items.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](TabManager.tsx.md)
- [`src/frontend/features/navigation/tabs.ts`](tabs.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ITEM_KINDS`](#interface-ITEM_KINDS) | constant | ×3 | ×5 |  | `src/frontend/features/navigation/itemKinds.ts:37-101` |
| [`ShownName`](#interface-ShownName) | type | ×1 | ×2 | The display name project `slug` gives its file `path`, if any. | `src/frontend/features/navigation/itemKinds.ts:10` |
| [`holdsFile`](#interface-holdsFile) | constant | ×1 | ×4 | Whether `item` holds a file: by its kind, or as a view of one. | `src/frontend/features/navigation/itemKinds.ts:35` |
| [`ItemKind`](#interface-ItemKind) | interface | ×0 | ×0 |  | `src/frontend/features/navigation/itemKinds.ts:18-27` |

<a id="interface-ITEM_KINDS"></a>

**`ITEM_KINDS`** · `src/frontend/features/navigation/itemKinds.ts:37-101` · constant · ×3 files · ×5 uses

```ts
export const ITEM_KINDS: Record<WorkspaceItem["kind"], ItemKind>
```

<a id="interface-ShownName"></a>

**`ShownName`** · `src/frontend/features/navigation/itemKinds.ts:10` · type · ×1 files · ×2 uses

```ts
export type ShownName
```

The display name project `slug` gives its file `path`, if any.

<a id="interface-holdsFile"></a>

**`holdsFile`** · `src/frontend/features/navigation/itemKinds.ts:35` · constant · ×1 files · ×4 uses

```ts
export const holdsFile
```

Whether `item` holds a file: by its kind, or as a view of one.

<a id="interface-ItemKind"></a>

**`ItemKind`** · `src/frontend/features/navigation/itemKinds.ts:18-27` · interface · ×0 files · ×0 uses

```ts
export interface ItemKind
```

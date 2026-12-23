# `src/frontend/features/navigation/itemKinds.ts`

What the workspace knows about each kind of tab item, in one table: whether it holds a file, what counts as work in it,…

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/items.ts`](../factory/items.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/navigation/tabs.ts`](tabs.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ITEM_KINDS`](#interface-ITEM_KINDS) | constant | ×2 | ×8 |  | `src/frontend/features/navigation/itemKinds.ts:33-91` |
| [`ShownName`](#interface-ShownName) | type | ×1 | ×2 | The display name project `slug` gives its file `path`, if any. | `src/frontend/features/navigation/itemKinds.ts:10` |
| [`ItemKind`](#interface-ItemKind) | interface | ×0 | ×0 |  | `src/frontend/features/navigation/itemKinds.ts:18-27` |

<a id="interface-ITEM_KINDS"></a>

**`ITEM_KINDS`** · `src/frontend/features/navigation/itemKinds.ts:33-91` · constant · ×2 files · ×8 uses

```ts
export const ITEM_KINDS: Record<WorkspaceItem["kind"], ItemKind>
```

<a id="interface-ShownName"></a>

**`ShownName`** · `src/frontend/features/navigation/itemKinds.ts:10` · type · ×1 files · ×2 uses

```ts
export type ShownName
```

The display name project `slug` gives its file `path`, if any.

<a id="interface-ItemKind"></a>

**`ItemKind`** · `src/frontend/features/navigation/itemKinds.ts:18-27` · interface · ×0 files · ×0 uses

```ts
export interface ItemKind
```

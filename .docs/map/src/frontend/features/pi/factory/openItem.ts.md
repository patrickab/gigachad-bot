# `src/frontend/features/pi/factory/openItem.ts`

The one selection of the factory's tree and graph: the entry whose page is open.

## Directory

- [`src/frontend/features/pi/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](../../factory/panel/agentWindow.ts.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](factoryPaths.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](snapFactoryView.tsx.md)

## Imported by

- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/FactoryPage.tsx`](FactoryPage.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](ThreadItemPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openItem`](#interface-openItem) | constant | ×3 | ×5 |  | `src/frontend/features/pi/factory/openItem.ts:18` |
| [`useOpenItemId`](#interface-useOpenItemId) | function | ×2 | ×3 | The id of the record or node whose page, or whose agent's page, is in front. | `src/frontend/features/pi/factory/openItem.ts:12-16` |

<a id="interface-openItem"></a>

**`openItem`** · `src/frontend/features/pi/factory/openItem.ts:18` · constant · ×3 files · ×5 uses

```ts
export const openItem
```

<a id="interface-useOpenItemId"></a>

**`useOpenItemId`** · `src/frontend/features/pi/factory/openItem.ts:12-16` · function · ×2 files · ×3 uses

```ts
export function useOpenItemId(): string | null
```

The id of the record or node whose page, or whose agent's page, is in front.

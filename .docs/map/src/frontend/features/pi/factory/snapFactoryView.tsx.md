# `src/frontend/features/pi/factory/snapFactoryView.tsx`

The factory of the front thread's repository as an overview in the left sidebar, and its plans, ideas, waves, analytics…

## Directory

- [`src/frontend/features/pi/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](../../factory/panel/FactoryDocs.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/ThreadAnalytics.tsx`](ThreadAnalytics.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](factoryPaths.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](ThreadItemPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryItemView`](#interface-factoryItemView) | constant | ×2 | ×4 | A plan, idea, wave or task, whose `path` is `itemPath`. | `src/frontend/features/pi/factory/snapFactoryView.tsx:25-32` |
| [`factoryAnalyticsView`](#interface-factoryAnalyticsView) | constant | ×1 | ×1 | What the waves cost and where they waited; `path` is the thread whose waves can be picked, "" for none. | `src/frontend/features/pi/factory/snapFactoryView.tsx:35-42` |
| [`factoryDocsView`](#interface-factoryDocsView) | constant | ×1 | ×1 | What an agent loads of the map of the repository `path`. | `src/frontend/features/pi/factory/snapFactoryView.tsx:45-52` |
| [`factoryView`](#interface-factoryView) | constant | ×0 | ×0 | `path` is a decision to show, "" for none. | `src/frontend/features/pi/factory/snapFactoryView.tsx:59-67` |

<a id="interface-factoryItemView"></a>

**`factoryItemView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:25-32` · constant · ×2 files · ×4 uses

```tsx
export const factoryItemView
```

A plan, idea, wave or task, whose `path` is `itemPath`.

<a id="interface-factoryAnalyticsView"></a>

**`factoryAnalyticsView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:35-42` · constant · ×1 files · ×1 uses

```tsx
export const factoryAnalyticsView
```

What the waves cost and where they waited; `path` is the thread whose waves can be picked, "" for none.

<a id="interface-factoryDocsView"></a>

**`factoryDocsView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:45-52` · constant · ×1 files · ×1 uses

```tsx
export const factoryDocsView
```

What an agent loads of the map of the repository `path`.

<a id="interface-factoryView"></a>

**`factoryView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:59-67` · constant · ×0 files · ×0 uses

```tsx
export const factoryView
```

`path` is a decision to show, "" for none.

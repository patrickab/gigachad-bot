# `src/frontend/features/pi/factory/snapFactoryPage.tsx`

Registers the pages beside the factory view: the graph of the repository's plans, and the factory's analytics.

## Directory

- [`src/frontend/features/pi/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/features/pi/factory/FactoryAnalyticsPage.tsx`](FactoryAnalyticsPage.tsx.md)
- [`src/frontend/features/pi/factory/FactoryPage.tsx`](FactoryPage.tsx.md)

## Imported by

- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](snapFactoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryAnalyticsView`](#interface-factoryAnalyticsView) | constant | ×1 | ×1 | One page for all sessions, so its `path` is "". | `src/frontend/features/pi/factory/snapFactoryPage.tsx:27-34` |
| [`factoryPageView`](#interface-factoryPageView) | constant | ×1 | ×1 | Follows the open factory view, so its `path` is "". | `src/frontend/features/pi/factory/snapFactoryPage.tsx:17-24` |

<a id="interface-factoryAnalyticsView"></a>

**`factoryAnalyticsView`** · `src/frontend/features/pi/factory/snapFactoryPage.tsx:27-34` · constant · ×1 files · ×1 uses

```tsx
export const factoryAnalyticsView
```

One page for all sessions, so its `path` is "".

<a id="interface-factoryPageView"></a>

**`factoryPageView`** · `src/frontend/features/pi/factory/snapFactoryPage.tsx:17-24` · constant · ×1 files · ×1 uses

```tsx
export const factoryPageView
```

Follows the open factory view, so its `path` is "".

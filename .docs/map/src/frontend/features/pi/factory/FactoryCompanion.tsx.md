# `src/frontend/features/pi/factory/FactoryCompanion.tsx`

The page beside the factory's sidebar: the work of the session in front, the graph of the repository's plans and the…

## Directory

- [`src/frontend/features/pi/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](../../factory/panel/FactoryGraphPage.tsx.md)
- [`src/frontend/features/pi/factory/ThreadAnalytics.tsx`](ThreadAnalytics.tsx.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](factoryPaths.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](snapFactoryView.tsx.md)
- [`src/frontend/features/pi/frontThread.ts`](../frontThread.ts.md)
- [`src/frontend/features/pi/projectThread.ts`](../projectThread.ts.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/useThreadWork.ts`](../useThreadWork.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/session-page/snapSessionLog.tsx`](../session-page/snapSessionLog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryCompanion`](#interface-FactoryCompanion) | function | ×0 | ×0 | Beside a chat outside the factory it is the session's work alone. | `src/frontend/features/pi/factory/FactoryCompanion.tsx:55-61` |

<a id="interface-FactoryCompanion"></a>

**`FactoryCompanion`** · `src/frontend/features/pi/factory/FactoryCompanion.tsx:55-61` · function · ×0 files · ×0 uses

```tsx
export function FactoryCompanion({ isShown }: { isShown: boolean })
```

Beside a chat outside the factory it is the session's work alone.

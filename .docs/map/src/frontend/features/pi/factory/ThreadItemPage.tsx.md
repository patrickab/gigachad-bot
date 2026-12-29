# `src/frontend/features/pi/factory/ThreadItemPage.tsx`

Shows a plan's page or the graph of all plans on behalf of a thread, whose session makes the changes.

Selected text on the page is asked about in a fork of the thread or commented on above the thread's composer.

Consumes:
- The page's path with its repository and thread, the thread's session ids and the shared factory item and graph pages

Provides:
- The content of a factory entry's page, with links to further entries

Facts:
- A page opened from a chat not started yet takes on a started thread of the same repository once one is in front
- Without a thread the page has no origin and no discussion

## Directory

- [`src/frontend/features/pi/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../../factory/panel/BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](../../factory/panel/FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../../factory/panel/FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](../../factory/panel/brainstormDocument.ts.md)
- [`src/frontend/features/pi/ThreadAsk.tsx`](../ThreadAsk.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](../composerInput.ts.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](factoryPaths.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](snapFactoryView.tsx.md)
- [`src/frontend/features/pi/frontThread.ts`](../frontThread.ts.md)
- [`src/frontend/features/pi/useThreadWork.ts`](../useThreadWork.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](snapFactoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadItemPage`](#interface-ThreadItemPage) | function | ×0 | ×0 | Opened from a chat not started yet, it becomes that chat's page once a started one of the repository is in front. | `src/frontend/features/pi/factory/ThreadItemPage.tsx:48-53` |

<a id="interface-ThreadItemPage"></a>

**`ThreadItemPage`** · `src/frontend/features/pi/factory/ThreadItemPage.tsx:48-53` · function · ×0 files · ×0 uses

```tsx
export function ThreadItemPage(props: ThreadItemPageProps)
```

Opened from a chat not started yet, it becomes that chat's page once a started one of the repository is in front.

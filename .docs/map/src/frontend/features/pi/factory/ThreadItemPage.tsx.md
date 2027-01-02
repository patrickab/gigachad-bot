# `src/frontend/features/pi/factory/ThreadItemPage.tsx`

Shows the page of one factory entry on behalf of a thread, whose session makes the changes.

An entry is a plan, idea, goal, wave or task. Selected text on the page is asked about in a fork of the thread or commented on above the thread's composer.

Consumes:
- The entry with its repository and the thread it was opened from, the thread's session ids and the shared factory entry page

Provides:
- The content of a factory entry's page, with links to further entries

Facts:
- A page opened from a chat not started yet takes on a started thread of the same repository once one is in front
- Without a thread the page has no origin and no discussion

## Directory

- [`src/frontend/features/pi/factory/`](../factory.md)

## Imports

- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../../factory/panel/BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../../factory/panel/FactoryItemPage.tsx.md)
- [`src/frontend/features/pi/ThreadAsk.tsx`](../ThreadAsk.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](../composerInput.ts.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](factoryPaths.ts.md)
- [`src/frontend/features/pi/factory/openItem.ts`](openItem.ts.md)
- [`src/frontend/features/pi/frontThread.ts`](../frontThread.ts.md)
- [`src/frontend/features/threads/useThreadWork.ts`](../../threads/useThreadWork.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](snapFactoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadItemPage`](#interface-ThreadItemPage) | function | ×0 | ×0 | Opened from a chat not started yet, it becomes that chat's page once a started one of the repository is in front. | `src/frontend/features/pi/factory/ThreadItemPage.tsx:35-40` |

<a id="interface-ThreadItemPage"></a>

**`ThreadItemPage`** · `src/frontend/features/pi/factory/ThreadItemPage.tsx:35-40` · function · ×0 files · ×0 uses

```tsx
export function ThreadItemPage(props: ThreadItemPageProps)
```

Opened from a chat not started yet, it becomes that chat's page once a started one of the repository is in front.

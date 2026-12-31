# `src/frontend/features/pi/session-page/useOverviewOnEntry.ts`

When the overview of a session stands in place of its chat.

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/session-page/shownOverviews.ts`](shownOverviews.ts.md)
- [`src/frontend/features/threads/sessionHistory.ts`](../../threads/sessionHistory.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/usePlainKeys.ts`](../../../hooks/usePlainKeys.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadView.tsx`](../ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useOverviewOnEntry`](#interface-useOverviewOnEntry) | function | ×1 | ×1 | Whether the overview is shown. Entering a session where something waits for the user opens it. Enter leads to the chat… | `src/frontend/features/pi/session-page/useOverviewOnEntry.ts:20-55` |

<a id="interface-useOverviewOnEntry"></a>

**`useOverviewOnEntry`** · `src/frontend/features/pi/session-page/useOverviewOnEntry.ts:20-55` · function · ×1 files · ×1 uses

```ts
export function useOverviewOnEntry(threadId: string, isSearching: boolean): boolean
```

Whether the overview is shown. Entering a session where something waits for the user opens it. Enter leads to the chat with its work beside it, Escape to the chat alone.
Once nothing waits any more the chat is back.
Not for a search hit (`isSearching`), which is in the chat, nor for the chat beside a file.

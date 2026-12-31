# `src/frontend/features/pi/session-page/OpenCount.tsx`

The way from a chat to what waits for the user's answer, in the composer's row.

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/session-page/shownOverviews.ts`](shownOverviews.ts.md)
- [`src/frontend/features/pi/session-page/snapSessionLog.tsx`](snapSessionLog.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](../PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OpenCount`](#interface-OpenCount) | function | ×1 | ×1 | How much waits for the user's answer while its list may be out of sight; a press shows it beside the chat. | `src/frontend/features/pi/session-page/OpenCount.tsx:11-16` |

<a id="interface-OpenCount"></a>

**`OpenCount`** · `src/frontend/features/pi/session-page/OpenCount.tsx:11-16` · function · ×1 files · ×1 uses

```tsx
export function OpenCount({ threadId }: { threadId: string })
```

How much waits for the user's answer while its list may be out of sight; a press shows it beside the chat.

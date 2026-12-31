# `src/frontend/features/pi/session-page/SessionOverview.tsx`

The calm view a session opens on while something waits for the user: only that, on the blank background.

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Spinner.tsx`](../../../components/ui/Spinner.tsx.md)
- [`src/frontend/components/ui/center.ts`](../../../components/ui/center.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/session-page/News.tsx`](News.tsx.md)
- [`src/frontend/features/pi/session-page/OpenDecisions.tsx`](OpenDecisions.tsx.md)
- [`src/frontend/features/pi/session-page/useSessionLog.ts`](useSessionLog.ts.md)
- [`src/frontend/features/threads/sessionHistory.ts`](../../threads/sessionHistory.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useElementSize.ts`](../../../hooks/useElementSize.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadView.tsx`](../ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionOverview`](#interface-SessionOverview) | function | ×0 | ×0 | In place of the chat, as wide as its `column` and without a side panel, whose tabs stay. The composer below is the… | `src/frontend/features/pi/session-page/SessionOverview.tsx:22-51` |

<a id="interface-SessionOverview"></a>

**`SessionOverview`** · `src/frontend/features/pi/session-page/SessionOverview.tsx:22-51` · function · ×0 files · ×0 uses

```tsx
export function SessionOverview({ threadId, brainstormRef, column, paddingBottom, focusComposer }: { threadId: string; brainstormRef: BrainstormRef; column: HTMLElement | null; paddingBottom: number | string; focusComposer: () => void })
```

In place of the chat, as wide as its `column` and without a side panel, whose tabs stay.
The composer below is the chat's own, so an answer goes out from here: after a click on a control it gets the focus (`focusComposer`),
or Enter would press that control again instead of sending the answer or entering the chat.

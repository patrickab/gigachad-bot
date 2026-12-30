# `src/frontend/features/pi/session-page/SessionBriefing.tsx`

The button on a session's composer that unfolds its latest report and open decisions above it.

Consumes:
- The shared briefings of all sessions and the thread's live status

Provides:
- A chevron with the number of open decisions, and nothing for a thread that never reported
- Alt+B toggles the briefing and Escape closes it

State:
- Which threads are unfolded lives in `openBriefings`; leaving the thread closes it

Facts:
- Entering a thread unfolds a report not yet answered once, unless the thread waits for an answer or its last turn failed

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/session-page/BriefingPanel.tsx`](BriefingPanel.tsx.md)
- [`src/frontend/features/pi/session-page/openBriefings.ts`](openBriefings.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/hooks/useElementSize.ts`](../../../hooks/useElementSize.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadView.tsx`](../ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BriefingChevron`](#interface-BriefingChevron) | function | ×1 | ×1 | Nothing for a thread that never reported: a plain chat stays one. | `src/frontend/features/pi/session-page/SessionBriefing.tsx:29-69` |
| [`UnfoldedBriefing`](#interface-UnfoldedBriefing) | function | ×1 | ×1 | The unfolded briefing, above everything else on the composer and as wide as the turn cards of the chat's `column`. It… | `src/frontend/features/pi/session-page/SessionBriefing.tsx:75-84` |

<a id="interface-BriefingChevron"></a>

**`BriefingChevron`** · `src/frontend/features/pi/session-page/SessionBriefing.tsx:29-69` · function · ×1 files · ×1 uses

```tsx
export function BriefingChevron({ threadId }: { threadId: string })
```

Nothing for a thread that never reported: a plain chat stays one.
- Entering the thread unfolds a report the user has not written to since, once; reports that arrive while they chat only count up
- Not while the harness asks or the last turn failed: the chat shows both

<a id="interface-UnfoldedBriefing"></a>

**`UnfoldedBriefing`** · `src/frontend/features/pi/session-page/SessionBriefing.tsx:75-84` · function · ×1 files · ×1 uses

```tsx
export function UnfoldedBriefing({ threadId, brainstormRef, column }: { threadId: string; brainstormRef: BrainstormRef; column: HTMLElement | null })
```

The unfolded briefing, above everything else on the composer and as wide as the turn cards of the chat's `column`.
It floats, so the dock keeps its height and the chat its place.

# `src/frontend/features/pi/session-page`

?

## Parent

- [`src/frontend/features/pi/`](../pi.md)

## Contents

| Name                                                         | Description |
| ------------------------------------------------------------ | --- |
| [`BriefingPanel.tsx`](session-page/BriefingPanel.tsx.md)     | What an unfolded briefing shows, looking like an answer of the chat: the newest report and the open decisions. A picked… |
| [`Orchestrators.tsx`](session-page/Orchestrators.tsx.md)     | The running orchestrators of a session: one row per wave, unfolding to the specification it builds. |
| [`SessionBriefing.tsx`](session-page/SessionBriefing.tsx.md) | The button on a session's composer that unfolds its latest report and open decisions above it. |
| [`SessionLog.tsx`](session-page/SessionLog.tsx.md)           | Shows what one session works on and did: running orchestrators, then reports, decisions and landings by day. |
| [`openBriefings.ts`](session-page/openBriefings.ts.md)       | Holds which sessions have their briefing unfolded above the composer. |
| [`sessionLog.ts`](session-page/sessionLog.ts.md)             | Sorts a session's reports, decisions and landings into days, and builds the chip that answers a decision. |
| [`snapSessionLog.tsx`](session-page/snapSessionLog.tsx.md)   | Registers a session's work and log as views that open beside the chat. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../../components/ui/snap-view.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/conversation/composer/`](../conversation/composer.md)
- [`src/frontend/features/factory/panel/`](../factory/panel.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/features/pi/factory/`](factory.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../../lib/factory-answers.md)
- [`src/frontend/packages/chat-ui/src/`](../../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/features/pi/factory/`](factory.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BriefingChevron`](session-page/SessionBriefing.tsx.md#interface-BriefingChevron) | function | ×1 | ×1 | Nothing for a thread that never reported: a plain chat stays one. | `src/frontend/features/pi/session-page/SessionBriefing.tsx:29-69` |
| [`UnfoldedBriefing`](session-page/SessionBriefing.tsx.md#interface-UnfoldedBriefing) | function | ×1 | ×1 | The unfolded briefing, above everything else on the composer and as wide as the turn cards of the chat's `column`. It… | `src/frontend/features/pi/session-page/SessionBriefing.tsx:75-84` |
| [`sessionWorkView`](session-page/snapSessionLog.tsx.md#interface-sessionWorkView) | constant | ×1 | ×1 | The factory's companion: follows the session in front, so its `path` is "". | `src/frontend/features/pi/session-page/snapSessionLog.tsx:36-43` |
| [`setBriefingOpen`](session-page/openBriefings.ts.md#interface-setBriefingOpen) | function | ×1 | ×1 |  | `src/frontend/features/pi/session-page/openBriefings.ts:6-10` |
| [`showSessionLog`](session-page/snapSessionLog.tsx.md#interface-showSessionLog) | constant | ×1 | ×1 |  | `src/frontend/features/pi/session-page/snapSessionLog.tsx:45` |

**`BriefingChevron`** · `src/frontend/features/pi/session-page/SessionBriefing.tsx:29-69` · function · ×1 files · ×1 uses

```tsx
export function BriefingChevron({ threadId }: { threadId: string })
```

Nothing for a thread that never reported: a plain chat stays one.
- Entering the thread unfolds a report the user has not written to since, once; reports that arrive while they chat only count up
- Not while the harness asks or the last turn failed: the chat shows both

**`UnfoldedBriefing`** · `src/frontend/features/pi/session-page/SessionBriefing.tsx:75-84` · function · ×1 files · ×1 uses

```tsx
export function UnfoldedBriefing({ threadId, brainstormRef, column }: { threadId: string; brainstormRef: BrainstormRef; column: HTMLElement | null })
```

The unfolded briefing, above everything else on the composer and as wide as the turn cards of the chat's `column`.
It floats, so the dock keeps its height and the chat its place.

**`sessionWorkView`** · `src/frontend/features/pi/session-page/snapSessionLog.tsx:36-43` · constant · ×1 files · ×1 uses

```tsx
export const sessionWorkView
```

The factory's companion: follows the session in front, so its `path` is "".

**`setBriefingOpen`** · `src/frontend/features/pi/session-page/openBriefings.ts:6-10` · function · ×1 files · ×1 uses

```ts
export function setBriefingOpen(threadId: string, isOpen: boolean): void
```

**`showSessionLog`** · `src/frontend/features/pi/session-page/snapSessionLog.tsx:45` · constant · ×1 files · ×1 uses

```tsx
export const showSessionLog
```

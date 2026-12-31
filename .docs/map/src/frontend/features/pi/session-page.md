# `src/frontend/features/pi/session-page`

?

## Parent

- [`src/frontend/features/pi/`](../pi.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`NewsCard.tsx`](session-page/NewsCard.tsx.md)             | The news of a session on a card of its own, looking like an answer of the chat: it waits until the user closes it or… |
| [`Orchestrators.tsx`](session-page/Orchestrators.tsx.md)   | The running orchestrators of a session: one row per wave, unfolding to the specification it builds. |
| [`SessionLog.tsx`](session-page/SessionLog.tsx.md)         | Shows what one session works on and did: running orchestrators, then reports, decisions and landings by day. |
| [`WaitingInChat.tsx`](session-page/WaitingInChat.tsx.md)   | What waits for the user at the end of a session's chat. A picked answer waits as a chip in the composer. |
| [`sessionLog.ts`](session-page/sessionLog.ts.md)           | Sorts a session's reports, decisions and landings into days, and builds the chip that answers a decision. |
| [`snapSessionLog.tsx`](session-page/snapSessionLog.tsx.md) | Registers a session's work and log as views that open beside the chat. |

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
| [`sessionWorkView`](session-page/snapSessionLog.tsx.md#interface-sessionWorkView) | constant | ×1 | ×1 | The factory's companion: follows the session in front, so its `path` is "". | `src/frontend/features/pi/session-page/snapSessionLog.tsx:36-43` |
| [`showSessionLog`](session-page/snapSessionLog.tsx.md#interface-showSessionLog) | constant | ×1 | ×1 |  | `src/frontend/features/pi/session-page/snapSessionLog.tsx:45` |

**`sessionWorkView`** · `src/frontend/features/pi/session-page/snapSessionLog.tsx:36-43` · constant · ×1 files · ×1 uses

```tsx
export const sessionWorkView
```

The factory's companion: follows the session in front, so its `path` is "".

**`showSessionLog`** · `src/frontend/features/pi/session-page/snapSessionLog.tsx:45` · constant · ×1 files · ×1 uses

```tsx
export const showSessionLog
```

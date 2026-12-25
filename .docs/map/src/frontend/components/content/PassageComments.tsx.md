# `src/frontend/components/content/PassageComments.tsx`

Point and comment: select a passage in any rendered content, then ask about it or comment on it. The one primitive for…

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/SelectionBubble.tsx`](../ui/SelectionBubble.tsx.md)
- [`src/frontend/components/ui/SelectionCard.tsx`](../ui/SelectionCard.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/useSelectionAction.ts`](../../hooks/useSelectionAction.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/conversation/answerPassage.ts`](../../features/conversation/answerPassage.ts.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PassageComments`](#interface-PassageComments) | function | ×2 | ×2 | The bubble at a selected passage and the card it opens: Enter comments, Ctrl+Enter asks. Remount it (`key`) for another… | `src/frontend/components/content/PassageComments.tsx:49-56` |
| [`passageMessage`](#interface-passageMessage) | function | ×2 | ×3 | `note` with the passage it is about, as sent to an agent. | `src/frontend/components/content/PassageComments.tsx:31-34` |
| [`Passage`](#interface-Passage) | interface | ×1 | ×1 |  | `src/frontend/components/content/PassageComments.tsx:16-23` |

<a id="interface-PassageComments"></a>

**`PassageComments`** · `src/frontend/components/content/PassageComments.tsx:49-56` · function · ×2 files · ×2 uses

```tsx
export function PassageComments({ root, read, onComment, onAsk }: PassageCommentsProps)
```

The bubble at a selected passage and the card it opens: Enter comments, Ctrl+Enter asks. Remount it (`key`) for another content.

<a id="interface-passageMessage"></a>

**`passageMessage`** · `src/frontend/components/content/PassageComments.tsx:31-34` · function · ×2 files · ×3 uses

```tsx
export function passageMessage({ text, source }: Passage, note: string): string
```

`note` with the passage it is about, as sent to an agent.

- The note leads: lists show a message by its start
- Except a note that starts with `/` or `!`: leading the message, it would run as a command, `!` once the message is taken back into the draft

<a id="interface-Passage"></a>

**`Passage`** · `src/frontend/components/content/PassageComments.tsx:16-23` · interface · ×1 files · ×1 uses

```tsx
export interface Passage
```

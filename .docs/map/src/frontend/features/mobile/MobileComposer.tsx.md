# `src/frontend/features/mobile/MobileComposer.tsx`

The phone's message field with Send and Stop, shared by agent threads and chats.

While an agent is working, sessions that allow it let the user pick between steering the running turn and holding a follow-up until it ends. The composer collects the text and that pick; the session view decides what sending and stopping mean.

Consumes:
- Send and stop handlers of the session view, whose rejections it shows as text

Provides:
- The text of a send the session view rejects is put back in front of the draft
- Texts handed back on stop, i.e. unread steers and queued or held follow-ups, are put in front of the draft
- Places for the session view's own controls and for content above the field, which can add text to the draft

Invariants:
- A session that does not allow sending into a run cannot send until the run ends
- The field is emptied when a send starts, never when it is answered: it stays editable meanwhile, and text added then must survive

State:
- The draft, the steer or follow-up pick and the last error, in component state; lost when the view unmounts

Facts:
- Enter writes a new line on purpose, as on a phone keyboard; only the button sends
- A sent text is trimmed, and comes back trimmed when the send fails
- "Take back" on a stuck follow-up runs the same handler as Stop, and is off while a queued message is being sent

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/components/ui/Composer.tsx`](../../components/ui/Composer.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/composerFiles.ts`](composerFiles.ts.md)
- [`src/frontend/features/mobile/drafts.ts`](drafts.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](new/NewSession.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](thread/ThreadConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MobileComposer`](#interface-MobileComposer) | function | ×5 | ×7 |  | `src/frontend/features/mobile/MobileComposer.tsx:74-173` |
| [`ComposerSendMode`](#interface-ComposerSendMode) | type | ×3 | ×5 | `prompt` while idle; while running the user's pick: `steer` into the turn or `followUp` after it. | `src/frontend/features/mobile/MobileComposer.tsx:19` |
| [`MobileComposerProps`](#interface-MobileComposerProps) | interface | ×0 | ×0 |  | `src/frontend/features/mobile/MobileComposer.tsx:27-52` |

<a id="interface-MobileComposer"></a>

**`MobileComposer`** · `src/frontend/features/mobile/MobileComposer.tsx:74-173` · function · ×5 files · ×7 uses

```tsx
export function MobileComposer({
  isRunning, disabled = false, onSend, onInterrupt, canSendWhileRunning = false, above, waiting = null, isSendingQueued = false, controls,
  accept, draftKey, placeholder = "Message", minRows = 1,
}: MobileComposerProps)
```

<a id="interface-ComposerSendMode"></a>

**`ComposerSendMode`** · `src/frontend/features/mobile/MobileComposer.tsx:19` · type · ×3 files · ×5 uses

```tsx
export type ComposerSendMode
```

`prompt` while idle; while running the user's pick: `steer` into the turn or `followUp` after it.

<a id="interface-MobileComposerProps"></a>

**`MobileComposerProps`** · `src/frontend/features/mobile/MobileComposer.tsx:27-52` · interface · ×0 files · ×0 uses

```tsx
export interface MobileComposerProps
```

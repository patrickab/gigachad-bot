# `src/frontend/features/mobile/MobileComposer.tsx`

The phone's message field with attachments, dictation, Send and Stop, shared by every phone screen that sends messages.

While an agent is working, sessions that allow it let the user pick between steering the running turn and holding a follow-up until it ends. The composer collects text, files and that pick; the screen showing it decides what sending and stopping mean.

Consumes:
- The draft store, which holds text, files and the message on its way per conversation and settles a send also after the screen was left
- Send and stop handlers of the screen, whose rejections it shows as text

Provides:
- A message the screen's send handler rejects is put back, text and files, in front of what was typed since
- What the stop handler hands back is put in front of the draft
- Places for the screen's own controls and for content above the field, which can add to the draft
- Records a send into an idle conversation as `send` where the screen passes `sendRecord`; the screen showing the conversation marks its steps

Invariants:
- A session that does not allow sending into a run cannot send until the run ends
- The field is emptied when a send starts, never when it is answered: it stays editable meanwhile, and text added then must survive

State:
- The draft and the last send error live in the draft store under the caller's draft key; the steer or follow-up pick and a failed stop's error in component state

Facts:
- Enter writes a new line on purpose, as on a phone keyboard; only the button sends
- "Take back" on a stuck message runs the same handler as Stop, and is off while a queued message is being sent
- Files can be attached only where the caller names accepted types, and dictation shows only where the browser offers the page media devices
- Picked files are copied before the file input is cleared, since clearing it empties its list
- Sends while a run is in progress (steer, follow-up) are not recorded; Stop cancels a running `send` record

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/components/ui/ComposerMicButton.tsx`](../../components/ui/ComposerMicButton.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/composerFiles.ts`](composerFiles.ts.md)
- [`src/frontend/features/mobile/drafts.ts`](drafts.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](ui.tsx.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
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
| [`MobileComposer`](#interface-MobileComposer) | function | ×5 | ×7 |  | `src/frontend/features/mobile/MobileComposer.tsx:68-168` |
| [`ComposerSendMode`](#interface-ComposerSendMode) | type | ×3 | ×5 | `prompt` while idle; while running the user's pick: `steer` into the turn or `followUp` after it. | `src/frontend/features/mobile/MobileComposer.tsx:16` |
| [`MobileComposerProps`](#interface-MobileComposerProps) | interface | ×0 | ×0 |  | `src/frontend/features/mobile/MobileComposer.tsx:24-46` |

<a id="interface-MobileComposer"></a>

**`MobileComposer`** · `src/frontend/features/mobile/MobileComposer.tsx:68-168` · function · ×5 files · ×7 uses

```tsx
export function MobileComposer({
  isRunning, disabled = false, onSend, onInterrupt, canSendWhileRunning = false, above, waiting = null, isSendingQueued = false, controls,
  accept, draftKey, sendRecord, placeholder, minRows = 1,
}: MobileComposerProps)
```

<a id="interface-ComposerSendMode"></a>

**`ComposerSendMode`** · `src/frontend/features/mobile/MobileComposer.tsx:16` · type · ×3 files · ×5 uses

```tsx
export type ComposerSendMode
```

`prompt` while idle; while running the user's pick: `steer` into the turn or `followUp` after it.

<a id="interface-MobileComposerProps"></a>

**`MobileComposerProps`** · `src/frontend/features/mobile/MobileComposer.tsx:24-46` · interface · ×0 files · ×0 uses

```tsx
export interface MobileComposerProps
```

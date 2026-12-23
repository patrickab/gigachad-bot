# `src/frontend/features/mobile/MobileComposer.tsx`

The phone composer (contract mobile-ui): a growing text field with Send, Stop while a run streams, and, where the…

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](thread/ThreadConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MobileComposer`](#interface-MobileComposer) | function | ×2 | ×2 |  | `src/frontend/features/mobile/MobileComposer.tsx:45-137` |
| [`ComposerSendMode`](#interface-ComposerSendMode) | type | ×1 | ×1 | `prompt` while idle; while running the user's pick: `steer` into the turn or `followUp` after it. | `src/frontend/features/mobile/MobileComposer.tsx:15` |
| [`MobileComposerProps`](#interface-MobileComposerProps) | interface | ×0 | ×0 |  | `src/frontend/features/mobile/MobileComposer.tsx:24-43` |

<a id="interface-MobileComposer"></a>

**`MobileComposer`** · `src/frontend/features/mobile/MobileComposer.tsx:45-137` · function · ×2 files · ×2 uses

```tsx
export function MobileComposer({
  isRunning, disabled = false, onSend, onInterrupt, canSendWhileRunning = false, queued = [], waiting = null, isSendingQueued = false, controls, placeholder = "Message",
}: MobileComposerProps)
```

<a id="interface-ComposerSendMode"></a>

**`ComposerSendMode`** · `src/frontend/features/mobile/MobileComposer.tsx:15` · type · ×1 files · ×1 uses

```tsx
export type ComposerSendMode
```

`prompt` while idle; while running the user's pick: `steer` into the turn or `followUp` after it.

<a id="interface-MobileComposerProps"></a>

**`MobileComposerProps`** · `src/frontend/features/mobile/MobileComposer.tsx:24-43` · interface · ×0 files · ×0 uses

```tsx
export interface MobileComposerProps
```

# `src/frontend/features/pi/HeldMessages.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/chat/messages/MessageAttachments.tsx`](../chat/messages/MessageAttachments.tsx.md)
- [`src/frontend/features/pi/outbox.ts`](outbox.ts.md)
- [`src/frontend/features/pi/toolImages.ts`](toolImages.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTranscript.tsx`](PiTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HeldMessages`](#interface-HeldMessages) | function | ×1 | ×1 | Messages sent during a run that pi-host has not confirmed yet, below the transcript. Not sent ones offer Retry and… | `src/frontend/features/pi/HeldMessages.tsx:15-41` |

<a id="interface-HeldMessages"></a>

**`HeldMessages`** · `src/frontend/features/pi/HeldMessages.tsx:15-41` · function · ×1 files · ×1 uses

```tsx
export function HeldMessages({ held, onRetry, onDelete, onOpenImage }: {
  held: readonly HeldMessage[]
  onRetry: (id: string) => void
  onDelete: (id: string) => void
  onOpenImage: (attachment: Attachment) => void
})
```

Messages sent during a run that pi-host has not confirmed yet, below the transcript. Not sent ones offer Retry and Delete; a click on an image opens it like a sent one.

# `src/frontend/features/chat/composer/AttachmentChip.tsx`

The small pill above the message box that stands for one attachment, with preview, remove and on/off.

Attachments of earlier messages stay in the chat's context until switched off, so they show here beside the draft's own. Those switched off are gathered in a "+N" pill.

Consumes:
- Attachment records with their active, missing and uploading state

Provides:
- The attachment pill and the pill gathering inactive attachments
- The common look of the attachment and text chips above the composer

Facts:
- With a context switch the icon is that switch; without one it belongs to the preview button
- An uploading chip can only be peeked at and removed

## Directory

- [`src/frontend/features/chat/composer/`](../composer.md)

## Imports

- [`src/frontend/features/chat/preview/AttachmentHoverCard.tsx`](../preview/AttachmentHoverCard.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentView.tsx`](../preview/AttachmentView.tsx.md)
- [`src/frontend/features/chat/useAttachmentLabel.ts`](../useAttachmentLabel.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/composer/ChatInput.tsx`](ChatInput.tsx.md)
- [`src/frontend/features/chat/composer/TextChip.tsx`](TextChip.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AttachmentChip`](#interface-AttachmentChip) | function | ×1 | ×3 | One attachment pill above the composer. | `src/frontend/features/chat/composer/AttachmentChip.tsx:30-85` |
| [`CHIP_CLASS`](#interface-CHIP_CLASS) | constant | ×1 | ×1 | The pill every composer chip is drawn as, `group/chip` reveals its remove button on hover. | `src/frontend/features/chat/composer/AttachmentChip.tsx:18` |
| [`CHIP_REMOVE_CLASS`](#interface-CHIP_REMOVE_CLASS) | constant | ×1 | ×1 | A chip's remove button, shown on hover or keyboard focus. | `src/frontend/features/chat/composer/AttachmentChip.tsx:21` |
| [`ContextAttachment`](#interface-ContextAttachment) | interface | ×1 | ×2 | Attachment of an earlier message, still part of the chat's context unless switched inactive. | `src/frontend/features/chat/composer/AttachmentChip.tsx:12-15` |
| [`InactiveAttachments`](#interface-InactiveAttachments) | function | ×1 | ×2 | "+N" pill that gathers the attachments out of context; hovering or focusing it opens a popover of their chips. | `src/frontend/features/chat/composer/AttachmentChip.tsx:96-129` |
| [`CHIP_BUTTON_CLASS`](#interface-CHIP_BUTTON_CLASS) | constant | ×0 | ×0 |  | `src/frontend/features/chat/composer/AttachmentChip.tsx:19` |

<a id="interface-AttachmentChip"></a>

**`AttachmentChip`** · `src/frontend/features/chat/composer/AttachmentChip.tsx:30-85` · function · ×1 files · ×3 uses

```tsx
export function AttachmentChip({ attachment, uploading, onOpen, onRemove, onToggleActive }: {
  attachment: Attachment
  uploading?: boolean
  /** Absent while uploading: there is only the peek then. */
  onOpen?: () => void
  onRemove: () => void
  onToggleActive?: () => void
})
```

One attachment pill above the composer.

- Name opens the full preview, hovering it peeks first; without `onToggleActive` the icon belongs to it
- Else the icon switches the attachment in and out of context; inactive chips are faded
- `uploading` shows a spinner in place of the icon, a reference whose file is gone (`missing`) a red crossed-out file

<a id="interface-CHIP_CLASS"></a>

**`CHIP_CLASS`** · `src/frontend/features/chat/composer/AttachmentChip.tsx:18` · constant · ×1 files · ×1 uses

```tsx
export const CHIP_CLASS
```

The pill every composer chip is drawn as, `group/chip` reveals its remove button on hover.

<a id="interface-CHIP_REMOVE_CLASS"></a>

**`CHIP_REMOVE_CLASS`** · `src/frontend/features/chat/composer/AttachmentChip.tsx:21` · constant · ×1 files · ×1 uses

```tsx
export const CHIP_REMOVE_CLASS
```

A chip's remove button, shown on hover or keyboard focus.

<a id="interface-ContextAttachment"></a>

**`ContextAttachment`** · `src/frontend/features/chat/composer/AttachmentChip.tsx:12-15` · interface · ×1 files · ×2 uses

```tsx
export interface ContextAttachment
```

Attachment of an earlier message, still part of the chat's context unless switched inactive.

<a id="interface-InactiveAttachments"></a>

**`InactiveAttachments`** · `src/frontend/features/chat/composer/AttachmentChip.tsx:96-129` · function · ×1 files · ×2 uses

```tsx
export function InactiveAttachments({ count, children }: { count: number; children: ReactNode })
```

"+N" pill that gathers the attachments out of context; hovering or focusing it opens a popover of their chips.

- Hovering a chip in the popover peeks at it like any chip, the popover stays open while the pointer is on that card
- `children` are the chips

<a id="interface-CHIP_BUTTON_CLASS"></a>

**`CHIP_BUTTON_CLASS`** · `src/frontend/features/chat/composer/AttachmentChip.tsx:19` · constant · ×0 files · ×0 uses

```tsx
export const CHIP_BUTTON_CLASS
```

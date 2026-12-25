# `src/frontend/features/conversation/composer/AttachmentChip.tsx`

The attachment chips above the message box: the draft's own and those of earlier messages, which can be switched off.

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/features/conversation/preview/AttachmentHoverCard.tsx`](../preview/AttachmentHoverCard.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](../preview/AttachmentView.tsx.md)
- [`src/frontend/features/conversation/useAttachmentLabel.ts`](../useAttachmentLabel.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/composer/ChatInput.tsx`](ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/TextChip.tsx`](TextChip.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AttachmentChip`](#interface-AttachmentChip) | function | ×1 | ×3 | One attachment pill above the composer. | `src/frontend/features/conversation/composer/AttachmentChip.tsx:31-86` |
| [`CHIP_CLASS`](#interface-CHIP_CLASS) | constant | ×1 | ×1 | The pill every composer chip is drawn as, `group/chip` reveals its remove button on hover. | `src/frontend/features/conversation/composer/AttachmentChip.tsx:19` |
| [`CHIP_REMOVE_CLASS`](#interface-CHIP_REMOVE_CLASS) | constant | ×1 | ×1 | A chip's remove button, shown on hover or keyboard focus. | `src/frontend/features/conversation/composer/AttachmentChip.tsx:22` |
| [`ContextAttachment`](#interface-ContextAttachment) | interface | ×1 | ×2 | Attachment of an earlier message, still part of the chat's context unless switched inactive. | `src/frontend/features/conversation/composer/AttachmentChip.tsx:13-16` |
| [`InactiveAttachments`](#interface-InactiveAttachments) | function | ×1 | ×2 | "+N" pill that gathers the attachments out of context; hovering or focusing it opens a popover of their chips. | `src/frontend/features/conversation/composer/AttachmentChip.tsx:97-130` |
| [`CHIP_BUTTON_CLASS`](#interface-CHIP_BUTTON_CLASS) | constant | ×0 | ×0 |  | `src/frontend/features/conversation/composer/AttachmentChip.tsx:20` |

<a id="interface-AttachmentChip"></a>

**`AttachmentChip`** · `src/frontend/features/conversation/composer/AttachmentChip.tsx:31-86` · function · ×1 files · ×3 uses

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

**`CHIP_CLASS`** · `src/frontend/features/conversation/composer/AttachmentChip.tsx:19` · constant · ×1 files · ×1 uses

```tsx
export const CHIP_CLASS
```

The pill every composer chip is drawn as, `group/chip` reveals its remove button on hover.

<a id="interface-CHIP_REMOVE_CLASS"></a>

**`CHIP_REMOVE_CLASS`** · `src/frontend/features/conversation/composer/AttachmentChip.tsx:22` · constant · ×1 files · ×1 uses

```tsx
export const CHIP_REMOVE_CLASS
```

A chip's remove button, shown on hover or keyboard focus.

<a id="interface-ContextAttachment"></a>

**`ContextAttachment`** · `src/frontend/features/conversation/composer/AttachmentChip.tsx:13-16` · interface · ×1 files · ×2 uses

```tsx
export interface ContextAttachment
```

Attachment of an earlier message, still part of the chat's context unless switched inactive.

<a id="interface-InactiveAttachments"></a>

**`InactiveAttachments`** · `src/frontend/features/conversation/composer/AttachmentChip.tsx:97-130` · function · ×1 files · ×2 uses

```tsx
export function InactiveAttachments({ count, children }: { count: number; children: ReactNode })
```

"+N" pill that gathers the attachments out of context; hovering or focusing it opens a popover of their chips.

- Hovering a chip in the popover peeks at it like any chip, the popover stays open while the pointer is on that card
- `children` are the chips

<a id="interface-CHIP_BUTTON_CLASS"></a>

**`CHIP_BUTTON_CLASS`** · `src/frontend/features/conversation/composer/AttachmentChip.tsx:20` · constant · ×0 files · ×0 uses

```tsx
export const CHIP_BUTTON_CLASS
```

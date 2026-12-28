# `src/frontend/features/conversation/composer/AttachmentChip.tsx`

The attachment chips above the message box: the draft's own and those of earlier messages, which can be taken out of…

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
| [`AttachmentChip`](#interface-AttachmentChip) | function | ×1 | ×3 | One attachment: its name opens the preview and peeks on hover, its icon switches it in and out of context where… | `src/frontend/features/conversation/composer/AttachmentChip.tsx:23-77` |
| [`CHIP_CLASS`](#interface-CHIP_CLASS) | constant | ×1 | ×1 |  | `src/frontend/features/conversation/composer/AttachmentChip.tsx:18` |
| [`CHIP_REMOVE_CLASS`](#interface-CHIP_REMOVE_CLASS) | constant | ×1 | ×1 |  | `src/frontend/features/conversation/composer/AttachmentChip.tsx:20` |
| [`ContextAttachment`](#interface-ContextAttachment) | interface | ×1 | ×2 | Attachment of an earlier message, part of the chat's context while it is active. | `src/frontend/features/conversation/composer/AttachmentChip.tsx:13-16` |
| [`InactiveAttachments`](#interface-InactiveAttachments) | function | ×1 | ×2 | "+N" pill of the attachments out of context; hovering or focusing it shows their chips, the `children`. | `src/frontend/features/conversation/composer/AttachmentChip.tsx:83-116` |
| [`CHIP_BUTTON_CLASS`](#interface-CHIP_BUTTON_CLASS) | constant | ×0 | ×0 |  | `src/frontend/features/conversation/composer/AttachmentChip.tsx:19` |

<a id="interface-AttachmentChip"></a>

**`AttachmentChip`** · `src/frontend/features/conversation/composer/AttachmentChip.tsx:23-77` · function · ×1 files · ×3 uses

```tsx
export function AttachmentChip({ attachment, uploading, onOpen, onRemove, onToggleActive }: {
  attachment: Attachment
  uploading?: boolean
  onOpen?: () => void
  onRemove: () => void
  onToggleActive?: () => void
})
```

One attachment: its name opens the preview and peeks on hover, its icon switches it in and out of context where `onToggleActive` is given.

<a id="interface-CHIP_CLASS"></a>

**`CHIP_CLASS`** · `src/frontend/features/conversation/composer/AttachmentChip.tsx:18` · constant · ×1 files · ×1 uses

```tsx
export const CHIP_CLASS
```

<a id="interface-CHIP_REMOVE_CLASS"></a>

**`CHIP_REMOVE_CLASS`** · `src/frontend/features/conversation/composer/AttachmentChip.tsx:20` · constant · ×1 files · ×1 uses

```tsx
export const CHIP_REMOVE_CLASS
```

<a id="interface-ContextAttachment"></a>

**`ContextAttachment`** · `src/frontend/features/conversation/composer/AttachmentChip.tsx:13-16` · interface · ×1 files · ×2 uses

```tsx
export interface ContextAttachment
```

Attachment of an earlier message, part of the chat's context while it is active.

<a id="interface-InactiveAttachments"></a>

**`InactiveAttachments`** · `src/frontend/features/conversation/composer/AttachmentChip.tsx:83-116` · function · ×1 files · ×2 uses

```tsx
export function InactiveAttachments({ count, children }: { count: number; children: ReactNode })
```

"+N" pill of the attachments out of context; hovering or focusing it shows their chips, the `children`.

<a id="interface-CHIP_BUTTON_CLASS"></a>

**`CHIP_BUTTON_CLASS`** · `src/frontend/features/conversation/composer/AttachmentChip.tsx:19` · constant · ×0 files · ×0 uses

```tsx
export const CHIP_BUTTON_CLASS
```

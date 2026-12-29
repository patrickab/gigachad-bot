# `src/frontend/features/conversation/composer/TextChip.tsx`

Chip for one staged text of the message box: hover to peek at it, click to edit it.

Consumes:
- The attachment hover card, given the chip as a plain text attachment
- The chip styles of attachment chips

Provides:
- Each edit reaches `onChange` at once
- The editor closes on a press outside or on Escape, which does not propagate further

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/features/conversation/composer/AttachmentChip.tsx`](AttachmentChip.tsx.md)
- [`src/frontend/features/conversation/composer/composerChips.ts`](composerChips.ts.md)
- [`src/frontend/features/conversation/preview/AttachmentHoverCard.tsx`](../preview/AttachmentHoverCard.tsx.md)

## Imported by

- [`src/frontend/features/conversation/composer/ChatInput.tsx`](ChatInput.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TextChip`](#interface-TextChip) | function | ×1 | ×1 |  | `src/frontend/features/conversation/composer/TextChip.tsx:10-52` |

<a id="interface-TextChip"></a>

**`TextChip`** · `src/frontend/features/conversation/composer/TextChip.tsx:10-52` · function · ×1 files · ×1 uses

```tsx
export function TextChip({ chip, onChange, onRemove }: { chip: ComposerChip; onChange: (text: string) => void; onRemove: () => void })
```

# `src/frontend/features/conversation/composer/TextChip.tsx`

One staged text of the message box as a chip: hovering its label peeks at the text, a click edits it.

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

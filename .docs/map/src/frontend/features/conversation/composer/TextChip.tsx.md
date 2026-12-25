# `src/frontend/features/conversation/composer/TextChip.tsx`

One staged text chip of the message box, with its peek and editor.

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
| [`TextChip`](#interface-TextChip) | function | ×1 | ×1 | One staged text chip above the composer (`composerChips`), drawn like an attachment chip. | `src/frontend/features/conversation/composer/TextChip.tsx:16-58` |

<a id="interface-TextChip"></a>

**`TextChip`** · `src/frontend/features/conversation/composer/TextChip.tsx:16-58` · function · ×1 files · ×1 uses

```tsx
export function TextChip({ chip, onChange, onRemove }: { chip: ComposerChip; onChange: (text: string) => void; onRemove: () => void })
```

One staged text chip above the composer (`composerChips`), drawn like an attachment chip.

- Hovering the label peeks at the text like an attachment
- Clicking it opens an editor above the chip, Esc or clicking outside closes it

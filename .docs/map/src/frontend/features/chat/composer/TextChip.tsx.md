# `src/frontend/features/chat/composer/TextChip.tsx`

The pill above the message box for a staged piece of text, which can be peeked at, edited and removed.

Staged text is for example a large paste, a file selection or a diff hunk that is sent along with the message.

Consumes:
- A staged text chip from the composer's chip store

Provides:
- Edits and removal of the chip, reported to the message box

Facts:
- Escape in the text field stops there, except that an active Escape layer (such as a turn focused by keyboard) takes the key before the field does

## Directory

- [`src/frontend/features/chat/composer/`](../composer.md)

## Imports

- [`src/frontend/features/chat/composer/AttachmentChip.tsx`](AttachmentChip.tsx.md)
- [`src/frontend/features/chat/composer/composerChips.ts`](composerChips.ts.md)
- [`src/frontend/features/chat/preview/AttachmentHoverCard.tsx`](../preview/AttachmentHoverCard.tsx.md)

## Imported by

- [`src/frontend/features/chat/composer/ChatInput.tsx`](ChatInput.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TextChip`](#interface-TextChip) | function | ×1 | ×1 | One staged text chip above the composer (`composerChips`), drawn like an attachment chip. | `src/frontend/features/chat/composer/TextChip.tsx:15-57` |

<a id="interface-TextChip"></a>

**`TextChip`** · `src/frontend/features/chat/composer/TextChip.tsx:15-57` · function · ×1 files · ×1 uses

```tsx
export function TextChip({ chip, onChange, onRemove }: { chip: ComposerChip; onChange: (text: string) => void; onRemove: () => void })
```

One staged text chip above the composer (`composerChips`), drawn like an attachment chip.

- Hovering the label peeks at the text like an attachment
- Clicking it opens an editor above the chip, Esc or clicking outside closes it

# `src/frontend/components/content/passages/PassageCards.tsx`

The cards at a passage: a note being written or changed, and a question with its answer streaming in.

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../ui/IconButton.tsx.md)
- [`src/frontend/components/ui/SelectionCard.tsx`](../../ui/SelectionCard.tsx.md)

## Imported by

- [`src/frontend/components/content/passages/Passages.tsx`](Passages.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/pi/ThreadAsk.tsx`](../../../features/pi/ThreadAsk.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AskCard`](#interface-AskCard) | function | ×2 | ×2 | Asks and shows the answer in place; another question may follow, the card stays until it is closed. | `src/frontend/components/content/passages/PassageCards.tsx:60-98` |
| [`NoteCard`](#interface-NoteCard) | function | ×1 | ×2 | Enter keeps the note, and so does a press beside it: what was typed is never dropped. Escape leaves it as it was. | `src/frontend/components/content/passages/PassageCards.tsx:24-47` |
| [`PassageAnswer`](#interface-PassageAnswer) | interface | ×0 | ×0 | A question's answer, as whoever answers it reports it. | `src/frontend/components/content/passages/PassageCards.tsx:50-57` |

<a id="interface-AskCard"></a>

**`AskCard`** · `src/frontend/components/content/passages/PassageCards.tsx:60-98` · function · ×2 files · ×2 uses

```tsx
export function AskCard({ answer: { answer, isStreaming, error, ask, stop }, onClose, ...card }: CardProps & { answer: PassageAnswer })
```

Asks and shows the answer in place; another question may follow, the card stays until it is closed.

<a id="interface-NoteCard"></a>

**`NoteCard`** · `src/frontend/components/content/passages/PassageCards.tsx:24-47` · function · ×1 files · ×2 uses

```tsx
export function NoteCard({ note = "", onSave, onRemove, onClose, ...card }: CardProps & { note?: string; onSave: (note: string) => void; onRemove?: () => void })
```

Enter keeps the note, and so does a press beside it: what was typed is never dropped. Escape leaves it as it was.

<a id="interface-PassageAnswer"></a>

**`PassageAnswer`** · `src/frontend/components/content/passages/PassageCards.tsx:50-57` · interface · ×0 files · ×0 uses

```tsx
export interface PassageAnswer
```

A question's answer, as whoever answers it reports it.

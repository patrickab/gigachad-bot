# `src/frontend/components/content/passages/PassageCards.tsx`

Floating cards at selected text: one to write a comment, one to ask about it and read the streamed answer.

Consumes:
- The selection card
- An answer source with ask, stop, streaming text and error, given by the caller

Provides:
- A note card and an ask card with follow-up questions

Facts:
- Enter or a press outside saves a changed, non-empty note; Escape closes without saving, so an emptied note keeps its old text
- A press outside closes the ask card only while nothing was asked or typed
- A question that was not taken goes back into the field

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
| [`AskCard`](#interface-AskCard) | function | ×2 | ×2 | Asks and shows the answer in place; another question may follow, the card stays until it is closed. | `src/frontend/components/content/passages/PassageCards.tsx:59-97` |
| [`NoteCard`](#interface-NoteCard) | function | ×1 | ×2 | Enter keeps the note, and so does a press beside it: what was typed is never dropped. Escape leaves it as it was. | `src/frontend/components/content/passages/PassageCards.tsx:24-47` |
| [`PassageAnswer`](#interface-PassageAnswer) | interface | ×0 | ×0 |  | `src/frontend/components/content/passages/PassageCards.tsx:49-56` |

<a id="interface-AskCard"></a>

**`AskCard`** · `src/frontend/components/content/passages/PassageCards.tsx:59-97` · function · ×2 files · ×2 uses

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

**`PassageAnswer`** · `src/frontend/components/content/passages/PassageCards.tsx:49-56` · interface · ×0 files · ×0 uses

```tsx
export interface PassageAnswer
```

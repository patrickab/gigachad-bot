# `src/frontend/features/latex/present/slideNotes.ts`

Extracts a slide's speaker notes from the PDF page.

Consumes:
- Text annotations of a PDF page, which is where pdfpc's note command writes speaker notes

Provides:
- The page's notes as plain text, one annotation per line, empty when there are none

## Directory

- [`src/frontend/features/latex/present/`](../present.md)

## Imported by

- [`src/frontend/features/latex/present/PresenterView.tsx`](PresenterView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`slideNotes`](#interface-slideNotes) | function | ×1 | ×1 | A page's speaker notes: the text of its `/Text` annotations (what pdfpc's `\note` writes), one per line. | `src/frontend/features/latex/present/slideNotes.ts:9-15` |

<a id="interface-slideNotes"></a>

**`slideNotes`** · `src/frontend/features/latex/present/slideNotes.ts:9-15` · function · ×1 files · ×1 uses

```ts
export function slideNotes(annotations: NoteAnnotation[]): string
```

A page's speaker notes: the text of its `/Text` annotations (what pdfpc's `\note` writes), one per line.

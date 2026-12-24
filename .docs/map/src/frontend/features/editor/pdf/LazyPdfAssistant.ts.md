# `src/frontend/features/editor/pdf/LazyPdfAssistant.ts`

Loads the PDF assistant on demand, in the browser only

Keeps the assistant and its chat out of the start page's bundle.

Provides:
- The PDF assistant as a separately loaded component without server rendering

Invariants:
- It must stay a module of its own: a static import of the assistant pulls it and its chat into the start page's bundle

## Directory

- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Imports

- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](PdfAssistant.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyPdfAssistant`](#interface-LazyPdfAssistant) | constant | ×1 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's… | `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` |

<a id="interface-LazyPdfAssistant"></a>

**`LazyPdfAssistant`** · `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` · constant · ×1 files · ×2 uses

```ts
export const LazyPdfAssistant
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's bundle.

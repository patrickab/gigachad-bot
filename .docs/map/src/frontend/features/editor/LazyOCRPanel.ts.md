# `src/frontend/features/editor/LazyOCRPanel.ts`

Loads the OCR panel on demand, since it opens only after an OCR drawing.

Consumes:
- The OCR panel's module, fetched at first render and only in the browser

Provides:
- The OCR panel with the same props, without its code in the start page's bundle

Invariants:
- Must stay a module of its own: a static import of the OCR panel by a start page module undoes the split

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/OCRPanel.tsx`](OCRPanel.tsx.md)

## Imported by

- [`src/frontend/features/conversation/composer/DrawingAttach.tsx`](../conversation/composer/DrawingAttach.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyOCRPanel`](#interface-LazyOCRPanel) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: the OCR panel opens only after an OCR drawing, a static import would put it in… | `src/frontend/features/editor/LazyOCRPanel.ts:6-9` |

<a id="interface-LazyOCRPanel"></a>

**`LazyOCRPanel`** · `src/frontend/features/editor/LazyOCRPanel.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyOCRPanel
```

Own module, like LazyAnnotatedPdfViewer: the OCR panel opens only after an OCR drawing, a static import would put it in the start page's bundle.

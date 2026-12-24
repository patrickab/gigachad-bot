# `src/frontend/features/chat/composer/LazyDrawingCanvas.ts`

Loads the drawing pad only when it is opened, keeping it out of the start page's download.

Provides:
- The drawing pad as a component loaded on demand, in the browser only

Invariants:
- Importing the drawing pad statically elsewhere puts it back into the start page's bundle

## Directory

- [`src/frontend/features/chat/composer/`](../composer.md)

## Imports

- [`src/frontend/features/chat/composer/DrawingCanvas.tsx`](DrawingCanvas.tsx.md)

## Imported by

- [`src/frontend/features/chat/composer/DrawingAttach.tsx`](DrawingAttach.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyDrawingCanvas`](#interface-LazyDrawingCanvas) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: the drawing canvas opens on demand, a static import would put it in the start… | `src/frontend/features/chat/composer/LazyDrawingCanvas.ts:6-9` |

<a id="interface-LazyDrawingCanvas"></a>

**`LazyDrawingCanvas`** · `src/frontend/features/chat/composer/LazyDrawingCanvas.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyDrawingCanvas
```

Own module, like LazyAnnotatedPdfViewer: the drawing canvas opens on demand, a static import would put it in the start page's bundle.

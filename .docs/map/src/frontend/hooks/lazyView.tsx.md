# `src/frontend/hooks/lazyView.tsx`

A view whose code is loaded when it is first rendered, and which shows as soon as that code is there.

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/components/content/LazyPdfViewer.tsx`](../components/content/LazyPdfViewer.tsx.md)
- [`src/frontend/features/editor/LazyDocumentEditor.ts`](../features/editor/LazyDocumentEditor.ts.md)
- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](../features/editor/canvas/LazyCanvas.ts.md)
- [`src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts`](../features/editor/pdf/LazyAnnotatedPdfViewer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lazyView`](#interface-lazyView) | function | ×4 | ×7 | The view that `load` fetches, rendering nothing until it arrives and on the server. | `src/frontend/hooks/lazyView.tsx:15-47` |

<a id="interface-lazyView"></a>

**`lazyView`** · `src/frontend/hooks/lazyView.tsx:15-47` · function · ×4 files · ×7 uses

```tsx
export function lazyView<Props extends object>(load: () => Promise<ComponentType<Props>>)
```

The view that `load` fetches, rendering nothing until it arrives and on the server.

- Instead of `next/dynamic`, which suspends: React reveals suspended content 300 ms late even when its code is there
- `preload` loads the code ahead; what fails there is loaded again by the view
- A view that fails to load throws into the error boundary around it

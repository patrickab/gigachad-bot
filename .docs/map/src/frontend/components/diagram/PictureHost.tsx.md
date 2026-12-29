# `src/frontend/components/diagram/PictureHost.tsx`

Box that decides whether a drawn diagram inside keeps its own height or fills the box.

Provides:
- A context telling drawn diagrams to fill their host, and the height they fill

Invariants:
- A filled box has a height of its own

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/diagram/PictureFrame.tsx`](PictureFrame.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PictureHost`](#interface-PictureHost) | function | ×3 | ×6 | A `div` that a drawn diagram inside it fills while `isFilled`; the box needs a height of its own then. | `src/frontend/components/diagram/PictureHost.tsx:18-24` |
| [`FillsHostContext`](#interface-FillsHostContext) | constant | ×1 | ×1 | Whether a drawn diagram fills its host instead of taking the size it has in a text. | `src/frontend/components/diagram/PictureHost.tsx:8` |

<a id="interface-PictureHost"></a>

**`PictureHost`** · `src/frontend/components/diagram/PictureHost.tsx:18-24` · function · ×3 files · ×6 uses

```tsx
export function PictureHost({ isFilled, className, ...divProps }: PictureHostProps)
```

A `div` that a drawn diagram inside it fills while `isFilled`; the box needs a height of its own then.

<a id="interface-FillsHostContext"></a>

**`FillsHostContext`** · `src/frontend/components/diagram/PictureHost.tsx:8` · constant · ×1 files · ×1 uses

```tsx
export const FillsHostContext
```

Whether a drawn diagram fills its host instead of taking the size it has in a text.

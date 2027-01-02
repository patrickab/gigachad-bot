# `src/frontend/features/mobile/files/PdfFileView.tsx`

Shows a PDF file on the phone in the shared PDF viewer and records when the file has appeared.

The phone has no zoom of its own for PDFs: pinch and zoom buttons are the shared viewer's.

Consumes:
- The shared PDF viewer, loaded on first use, which owns scrolling and zoom
- The backend's raw address of the file

Provides:
- A new path under the same document key keeps page and zoom; without a key the path identifies the document

State:
- Whether a page has drawn, in component state

Facts:
- It ends the measured `open_file` and `app_load` interactions once the viewer reports a drawn page
- It reports no failure, so a PDF that never draws leaves the `open_file` measurement uncancelled by this view

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imports

- [`src/frontend/components/content/LazyPdfViewer.tsx`](../../../components/content/LazyPdfViewer.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/files/FileReader.tsx`](FileReader.tsx.md)
- [`src/frontend/features/mobile/files/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfFileView`](#interface-PdfFileView) | function | ×4 | ×3 | `documentKey` names the document when its `path` changes with its content: page and zoom are kept. | `src/frontend/features/mobile/files/PdfFileView.tsx:10-14` |

<a id="interface-PdfFileView"></a>

**`PdfFileView`** · `src/frontend/features/mobile/files/PdfFileView.tsx:10-14` · function · ×4 files · ×3 uses

```tsx
export function PdfFileView({ path, documentKey = path }: { path: string; documentKey?: string })
```

`documentKey` names the document when its `path` changes with its content: page and zoom are kept.

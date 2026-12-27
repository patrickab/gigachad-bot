# `src/frontend/features/mobile/files/FileReader.tsx`

Shows a file from disk on the phone, choosing the PDF view or the general file preview by its kind.

Consumes:
- The desktop's file preview from the editor feature, loaded on first use
- The phone's PDF view
- The page's performance records

Provides:
- A file view that needs only a path and a title
- Ends `app_load.ready` once the preview shows or cannot read a non-PDF file, for a deep link to a file

Facts:
- The PDF view marks its own loading; this file marks only the preview's

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../editor/RootFileView.tsx.md)
- [`src/frontend/features/mobile/files/PdfFileView.tsx`](PdfFileView.tsx.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ShownView.tsx`](../thread/ShownView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileReader`](#interface-FileReader) | function | ×2 | ×2 |  | `src/frontend/features/mobile/files/FileReader.tsx:18-20` |

<a id="interface-FileReader"></a>

**`FileReader`** · `src/frontend/features/mobile/files/FileReader.tsx:18-20` · function · ×2 files · ×2 uses

```tsx
export function FileReader({ path, title }: { path: string; title: string })
```

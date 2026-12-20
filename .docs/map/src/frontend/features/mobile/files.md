# `src/frontend/features/mobile/files`

?

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`ArchitectureFileView.tsx`](files/ArchitectureFileView.tsx.md) | The phone's read-only view of an architecture window (`graph/&lt;slug>/&lt;source>.c4`): the view the source opens in, drawn… |
| [`MarkdownFileView.tsx`](files/MarkdownFileView.tsx.md)         | The phone's read-only view of a document file (contract mobile-ui): markdown with math and diagrams through… |
| [`PdfFileView.tsx`](files/PdfFileView.tsx.md)                   | The phone's view of a PDF file (contract mobile-ui): the shared pdf.js viewer at phone width, zoomed by pinch or by 44… |
| [`ViewControls.tsx`](files/ViewControls.tsx.md)                 | Floating touch controls of the phone's file views (zoom, fit): a bar in the view's bottom-right corner, above the safe… |
| [`architectureGeometry.ts`](files/architectureGeometry.ts.md)   | Pure geometry of the phone's read-only architecture diagram: the camera that fits a view, and where connections run. |
| [`index.ts`](files/index.ts.md)                                 | The phone's full-screen file views (contract mobile-ui), each taking only a path: shared by `/m/file` and `/m/document`. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/pdf/`](../../components/content/pdf.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/app/m/file/`](../../app/m/file.md)
- [`src/frontend/features/mobile/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MarkdownFileView`](files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | function | ×2 | ×2 | A document at full width: rendered markdown, or the figure of a plot document. | `src/frontend/features/mobile/files/MarkdownFileView.tsx:31-41` |
| [`MarkdownFileView`](files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | re-export | ×2 | ×2 | from src/frontend/features/mobile/files/MarkdownFileView.tsx | `src/frontend/features/mobile/files/index.ts:3` |
| [`PdfFileView`](files/PdfFileView.tsx.md#interface-PdfFileView) | function | ×2 | ×2 | A PDF at phone width with pinch and button zoom. | `src/frontend/features/mobile/files/PdfFileView.tsx:27-80` |
| [`PdfFileView`](files/PdfFileView.tsx.md#interface-PdfFileView) | re-export | ×2 | ×2 | from src/frontend/features/mobile/files/PdfFileView.tsx | `src/frontend/features/mobile/files/index.ts:4` |
| [`ArchitectureFileView`](files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | function | ×1 | ×1 | An architecture window's saved view, read-only, at full size. | `src/frontend/features/mobile/files/ArchitectureFileView.tsx:30-37` |
| [`ArchitectureFileView`](files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/ArchitectureFileView.tsx | `src/frontend/features/mobile/files/index.ts:2` |

**`MarkdownFileView`** · `src/frontend/features/mobile/files/MarkdownFileView.tsx:31-41` · function · ×2 files · ×2 uses

```tsx
export function MarkdownFileView({ path }: { path: string })
```

A document at full width: rendered markdown, or the figure of a plot document.

**`MarkdownFileView`** · `src/frontend/features/mobile/files/index.ts:3` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](files/MarkdownFileView.tsx.md#interface-MarkdownFileView)

**`PdfFileView`** · `src/frontend/features/mobile/files/PdfFileView.tsx:27-80` · function · ×2 files · ×2 uses

```tsx
export function PdfFileView({ path }: { path: string })
```

A PDF at phone width with pinch and button zoom.

**`PdfFileView`** · `src/frontend/features/mobile/files/index.ts:4` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/features/mobile/files/PdfFileView.tsx`](files/PdfFileView.tsx.md#interface-PdfFileView)

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/ArchitectureFileView.tsx:30-37` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureFileView({ path }: { path: string })
```

An architecture window's saved view, read-only, at full size.

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView)

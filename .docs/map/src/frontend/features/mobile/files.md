# `src/frontend/features/mobile/files`

Read-only, full-screen views of a file on the phone: architecture diagram, Markdown document, saved plot or PDF.

The phone page for a canvas attachment and the phone's workbench document page both show files through these views. The desktop's diagram editor may not be imported by the phone UI, and the shared PDF viewer offers its zoom controls only on mouse hover, so diagrams are drawn and PDFs are zoomed here with touch in mind. Each view gets a path and loads its content itself. The Markdown view follows changes of its file and replaces the shown content in place; the architecture view reads once. The PDF view does not follow its file: a caller whose PDF gets a new path with every build passes a key naming the document, and the new PDF then replaces the old one without losing the reader's place.

## Boundaries

- Must not import the desktop's architecture editor; from the shared connection routing module it takes geometry helpers and does not start the router
- Views need nothing but a path, so any phone page can show a file

## Where to change

- Make connections or the initial fit of a diagram look different on the phone: `src/frontend/features/mobile/files/architectureGeometry.ts`
- Show another kind of file on the phone: `src/frontend/features/mobile/files/MarkdownFileView.tsx`, `src/frontend/features/mobile/files/index.ts`

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`ArchitectureFileView.tsx`](files/ArchitectureFileView.tsx.md) | Shows an architecture diagram read-only on the phone, with touch pan, pinch zoom and a fit button. |
| [`DiskFileScreen.tsx`](files/DiskFileScreen.tsx.md)             | One file of a mounted folder on the phone (`/m/file?path=`): image, PDF and HTML as such, text rendered with its source… |
| [`FileBrowser.tsx`](files/FileBrowser.tsx.md)                   | The phone's files channel (`/m/files`): the mounted folders and the projects, one folder's entries, or one project's… |
| [`FileReader.tsx`](files/FileReader.tsx.md)                     | A file to look at on the phone, following it on disk: a PDF with touch zoom, image and HTML as such, other text… |
| [`MarkdownFileView.tsx`](files/MarkdownFileView.tsx.md)         | Shows a document file read-only on the phone: formatted Markdown, or a chart for a saved plot. |
| [`PdfFileView.tsx`](files/PdfFileView.tsx.md)                   | Shows a PDF on the phone at screen width, zoomed by pinch or touch buttons. |
| [`SourceEditor.tsx`](files/SourceEditor.tsx.md)                 | A text file edited in place at phone width: a plain text field with line wrapping, saved by its button. |
| [`ViewControls.tsx`](files/ViewControls.tsx.md)                 | Floating touch buttons, such as zoom and fit, for the phone's file views. |
| [`architectureGeometry.ts`](files/architectureGeometry.ts.md)   | Geometry of the phone's architecture diagram: fitting it on screen and drawing connections between boxes. |
| [`index.ts`](files/index.ts.md)                                 | The phone's full-screen file views offered to its pages: architecture, Markdown and PDF. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/pdf/`](../../components/content/pdf.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/canvas/`](canvas.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/app/m/file/`](../../app/m/file.md)
- [`src/frontend/app/m/files/`](../../app/m/files.md)
- [`src/frontend/features/mobile/thread/`](thread.md)
- [`src/frontend/features/mobile/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MarkdownFileView`](files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | function | ×2 | ×2 | A document at full width: rendered markdown, or the figure of a plot document. | `src/frontend/features/mobile/files/MarkdownFileView.tsx:51-59` |
| [`MarkdownFileView`](files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | re-export | ×2 | ×2 | from src/frontend/features/mobile/files/MarkdownFileView.tsx | `src/frontend/features/mobile/files/index.ts:3` |
| [`PdfFileView`](files/PdfFileView.tsx.md#interface-PdfFileView) | function | ×2 | ×2 | A PDF at phone width with pinch and button zoom. `documentKey` names the document when its `path` changes with its… | `src/frontend/features/mobile/files/PdfFileView.tsx:28-81` |
| [`PdfFileView`](files/PdfFileView.tsx.md#interface-PdfFileView) | re-export | ×2 | ×2 | from src/frontend/features/mobile/files/PdfFileView.tsx | `src/frontend/features/mobile/files/index.ts:4` |
| [`ArchitectureFileView`](files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | function | ×1 | ×1 | An architecture window's saved view, read-only, at full size. | `src/frontend/features/mobile/files/ArchitectureFileView.tsx:30-37` |
| [`ArchitectureFileView`](files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/ArchitectureFileView.tsx | `src/frontend/features/mobile/files/index.ts:2` |
| [`DiskFileScreen`](files/DiskFileScreen.tsx.md#interface-DiskFileScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/DiskFileScreen.tsx:19-37` |
| [`FileReader`](files/FileReader.tsx.md#interface-FileReader) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileReader.tsx:14-16` |
| [`FilesHome`](files/FileBrowser.tsx.md#interface-FilesHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:83-100` |
| [`FolderScreen`](files/FileBrowser.tsx.md#interface-FolderScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:117-123` |
| [`ProjectScreen`](files/FileBrowser.tsx.md#interface-ProjectScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:153-177` |
| [`SourceEditor`](files/SourceEditor.tsx.md#interface-SourceEditor) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/SourceEditor.tsx:38-127` |

**`MarkdownFileView`** · `src/frontend/features/mobile/files/MarkdownFileView.tsx:51-59` · function · ×2 files · ×2 uses

```tsx
export function MarkdownFileView({ path }: { path: string })
```

A document at full width: rendered markdown, or the figure of a plot document.

**`MarkdownFileView`** · `src/frontend/features/mobile/files/index.ts:3` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](files/MarkdownFileView.tsx.md#interface-MarkdownFileView)

**`PdfFileView`** · `src/frontend/features/mobile/files/PdfFileView.tsx:28-81` · function · ×2 files · ×2 uses

```tsx
export function PdfFileView({ path, documentKey = path }: { path: string; documentKey?: string })
```

A PDF at phone width with pinch and button zoom. `documentKey` names the document when its `path` changes with its content.

**`PdfFileView`** · `src/frontend/features/mobile/files/index.ts:4` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/features/mobile/files/PdfFileView.tsx`](files/PdfFileView.tsx.md#interface-PdfFileView)

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/ArchitectureFileView.tsx:30-37` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureFileView({ path }: { path: string })
```

An architecture window's saved view, read-only, at full size.

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView)

**`DiskFileScreen`** · `src/frontend/features/mobile/files/DiskFileScreen.tsx:19-37` · function · ×1 files · ×1 uses

```tsx
export function DiskFileScreen({ path }: { path: string })
```

**`FileReader`** · `src/frontend/features/mobile/files/FileReader.tsx:14-16` · function · ×1 files · ×1 uses

```tsx
export function FileReader({ path, title }: { path: string; title: string })
```

**`FilesHome`** · `src/frontend/features/mobile/files/FileBrowser.tsx:83-100` · function · ×1 files · ×1 uses

```tsx
export function FilesHome()
```

**`FolderScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:117-123` · function · ×1 files · ×1 uses

```tsx
export function FolderScreen({ path }: { path: string })
```

**`ProjectScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:153-177` · function · ×1 files · ×1 uses

```tsx
export function ProjectScreen({ slug }: { slug: string })
```

**`SourceEditor`** · `src/frontend/features/mobile/files/SourceEditor.tsx:38-127` · function · ×1 files · ×1 uses

```tsx
export function SourceEditor({ path }: { path: string })
```

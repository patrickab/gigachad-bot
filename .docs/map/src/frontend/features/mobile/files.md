# `src/frontend/features/mobile/files`

Files on the phone: browse mounted folders and projects, read a file full screen, and edit text files.

The phone's files section and its document pages are built from these parts, so a user can find, read and correct a file without the desktop app. The desktop's diagram editor may not be imported by the phone UI, and the shared PDF viewer offers its zoom controls only on mouse hover, so diagrams are drawn and PDFs are zoomed here with touch in mind.

`FileBrowser.tsx` lists the mounted folders and projects, one folder or one project, with a file search in the first two, and links to a file's page. `DiskFileScreen.tsx` is that page for a mounted file: it shows the file through `FileReader.tsx` and, for text, offers `SourceEditor.tsx` beside it. The editor saves over the text the edit began from: the backend merges changes made elsewhere in other lines and refuses the save when the same lines changed, after which the user saves again to keep their text or discards it for the file's. An unsaved edit stays on the device per file until it is saved or discarded. The Markdown view follows its file, the architecture view reads once, and the PDF view does not follow: a caller whose PDF gets a new path with every build passes a key naming the document, so the reader's place is kept.

## Boundaries

- Must not import the desktop's architecture editor; from the shared connection routing module it takes geometry helpers and does not start the router
- The file views and the source editor need nothing but a path, so any phone page can show them

## Where to change

- Make connections or the initial fit of a diagram look different on the phone: `src/frontend/features/mobile/files/architectureGeometry.ts`
- Show another kind of mounted file on the phone: `src/frontend/features/mobile/files/DiskFileScreen.tsx`, `src/frontend/features/mobile/files/FileReader.tsx`
- Change what happens to a phone edit when the file changed meanwhile: `src/frontend/features/mobile/files/SourceEditor.tsx`

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`ArchitectureFileView.tsx`](files/ArchitectureFileView.tsx.md) | Shows an architecture diagram read-only on the phone, with touch pan, pinch zoom and a fit button. |
| [`DiskFileScreen.tsx`](files/DiskFileScreen.tsx.md)             | The phone page for one file of a mounted folder: shows it, edits text files and starts an agent session beside it. |
| [`FileBrowser.tsx`](files/FileBrowser.tsx.md)                   | The phone's files screens: mounted folders and projects, one folder's entries, one project's documents, and search. |
| [`FileReader.tsx`](files/FileReader.tsx.md)                     | Shows a file from disk on the phone, choosing the PDF view or the general file preview by its kind. |
| [`MarkdownFileView.tsx`](files/MarkdownFileView.tsx.md)         | Shows a document file read-only on the phone: formatted Markdown, or a chart for a saved plot. |
| [`PdfFileView.tsx`](files/PdfFileView.tsx.md)                   | Shows a PDF on the phone at screen width, zoomed by pinch or touch buttons. |
| [`SourceEditor.tsx`](files/SourceEditor.tsx.md)                 | Plain text editor for a disk file at phone width, saved by a button. |
| [`ViewControls.tsx`](files/ViewControls.tsx.md)                 | Floating touch buttons, such as zoom and fit, for the phone's file views. |
| [`architectureGeometry.ts`](files/architectureGeometry.ts.md)   | Geometry of the phone's architecture diagram: fitting it on screen and drawing connections between boxes. |
| [`index.ts`](files/index.ts.md)                                 | The phone's full-screen file views offered to its pages: architecture, Markdown and PDF. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/markdown/`](../../components/content/markdown.md)
- [`src/frontend/components/content/pdf/`](../../components/content/pdf.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/canvas/`](canvas.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)

## Imported by

- [`src/frontend/app/m/file/`](../../app/m/file.md)
- [`src/frontend/app/m/files/`](../../app/m/files.md)
- [`src/frontend/features/mobile/thread/`](thread.md)
- [`src/frontend/features/mobile/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MarkdownFileView`](files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | function | ×2 | ×2 | A document at full width: rendered markdown, or the figure of a plot document. | `src/frontend/features/mobile/files/MarkdownFileView.tsx:51-60` |
| [`MarkdownFileView`](files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | re-export | ×2 | ×2 | from src/frontend/features/mobile/files/MarkdownFileView.tsx | `src/frontend/features/mobile/files/index.ts:3` |
| [`PdfFileView`](files/PdfFileView.tsx.md#interface-PdfFileView) | function | ×2 | ×2 | A PDF at phone width with pinch and button zoom. `documentKey` names the document when its `path` changes with its… | `src/frontend/features/mobile/files/PdfFileView.tsx:29-84` |
| [`PdfFileView`](files/PdfFileView.tsx.md#interface-PdfFileView) | re-export | ×2 | ×2 | from src/frontend/features/mobile/files/PdfFileView.tsx | `src/frontend/features/mobile/files/index.ts:4` |
| [`ArchitectureFileView`](files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | function | ×1 | ×1 | An architecture window's saved view, read-only, at full size. | `src/frontend/features/mobile/files/ArchitectureFileView.tsx:31-39` |
| [`ArchitectureFileView`](files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/ArchitectureFileView.tsx | `src/frontend/features/mobile/files/index.ts:2` |
| [`DiskFileScreen`](files/DiskFileScreen.tsx.md#interface-DiskFileScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/DiskFileScreen.tsx:19-39` |
| [`FileReader`](files/FileReader.tsx.md#interface-FileReader) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileReader.tsx:18-20` |
| [`FilesHome`](files/FileBrowser.tsx.md#interface-FilesHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:111-129` |
| [`FolderScreen`](files/FileBrowser.tsx.md#interface-FolderScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:146-154` |
| [`ProjectScreen`](files/FileBrowser.tsx.md#interface-ProjectScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:185-210` |
| [`SourceEditor`](files/SourceEditor.tsx.md#interface-SourceEditor) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/SourceEditor.tsx:29-121` |

**`MarkdownFileView`** · `src/frontend/features/mobile/files/MarkdownFileView.tsx:51-60` · function · ×2 files · ×2 uses

```tsx
export function MarkdownFileView({ path }: { path: string })
```

A document at full width: rendered markdown, or the figure of a plot document.

**`MarkdownFileView`** · `src/frontend/features/mobile/files/index.ts:3` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](files/MarkdownFileView.tsx.md#interface-MarkdownFileView)

**`PdfFileView`** · `src/frontend/features/mobile/files/PdfFileView.tsx:29-84` · function · ×2 files · ×2 uses

```tsx
export function PdfFileView({ path, documentKey = path }: { path: string; documentKey?: string })
```

A PDF at phone width with pinch and button zoom. `documentKey` names the document when its `path` changes with its content.

**`PdfFileView`** · `src/frontend/features/mobile/files/index.ts:4` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/features/mobile/files/PdfFileView.tsx`](files/PdfFileView.tsx.md#interface-PdfFileView)

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/ArchitectureFileView.tsx:31-39` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureFileView({ path }: { path: string })
```

An architecture window's saved view, read-only, at full size.

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView)

**`DiskFileScreen`** · `src/frontend/features/mobile/files/DiskFileScreen.tsx:19-39` · function · ×1 files · ×1 uses

```tsx
export function DiskFileScreen({ path }: { path: string })
```

**`FileReader`** · `src/frontend/features/mobile/files/FileReader.tsx:18-20` · function · ×1 files · ×1 uses

```tsx
export function FileReader({ path, title }: { path: string; title: string })
```

**`FilesHome`** · `src/frontend/features/mobile/files/FileBrowser.tsx:111-129` · function · ×1 files · ×1 uses

```tsx
export function FilesHome()
```

**`FolderScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:146-154` · function · ×1 files · ×1 uses

```tsx
export function FolderScreen({ path }: { path: string })
```

**`ProjectScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:185-210` · function · ×1 files · ×1 uses

```tsx
export function ProjectScreen({ slug }: { slug: string })
```

**`SourceEditor`** · `src/frontend/features/mobile/files/SourceEditor.tsx:29-121` · function · ×1 files · ×1 uses

```tsx
export function SourceEditor({ path }: { path: string })
```

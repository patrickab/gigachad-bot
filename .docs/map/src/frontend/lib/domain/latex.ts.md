# `src/frontend/lib/domain/latex.ts`

Types of the LaTeX API: builds, projects, source-to-PDF jumps, slide templates and pasted images

The LaTeX editor compiles a project, jumps between source and PDF (SyncTeX) and offers template sets for presentations. This file names those answers for the LaTeX feature and the API clients, and holds the one rule for the file name a PDF is saved under.

Consumes:
- The generated API schema for `/api/latex` and the workbench image paste, owned by the backend's models

Provides:
- LaTeX issue and slide primitive types whose defaulted fields are always present
- The PDF's file name for a LaTeX root file

Facts:
- A failed build can still carry a `pdf_path`: it is the newest PDF on disk, from an earlier build
- A project's `root` is null when no rule found the file that builds; for a `.tex` file `candidates` then feed a picker, for any other file they are empty
- Positions use different bases: a source line is 1-based, the clicked `column` is a 0-based UTF-8 byte offset, not a character index
- Pasting an image can rewrite other files: they are listed in `changed`, e.g. the root when `graphicx` was added
- A null `theme` means the root uses none of the app's presentation template sets; a presentation with another theme gets null too

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/paths.ts`](../paths.ts.md)

## Imported by

- [`src/frontend/features/editor/clipboardPaste.ts`](../../features/editor/clipboardPaste.ts.md)
- [`src/frontend/features/latex/AddSlide.tsx`](../../features/latex/AddSlide.tsx.md)
- [`src/frontend/features/latex/LatexBuildStatus.tsx`](../../features/latex/LatexBuildStatus.tsx.md)
- [`src/frontend/features/latex/LatexWorkbench.tsx`](../../features/latex/LatexWorkbench.tsx.md)
- [`src/frontend/features/latex/useLatexTemplates.ts`](../../features/latex/useLatexTemplates.ts.md)
- [`src/frontend/features/latex/useTexProject.ts`](../../features/latex/useTexProject.ts.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../../features/mobile/workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](../../features/workbench/InsertIntoDocument.tsx.md)
- [`src/frontend/hooks/useLatexBuild.ts`](../../hooks/useLatexBuild.ts.md)
- [`src/frontend/lib/client/api/latex.ts`](../client/api/latex.ts.md)
- [`src/frontend/lib/client/api/workbench.ts`](../client/api/workbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TexProject`](#interface-TexProject) | type | ×4 | ×6 | The LaTeX project a file belongs to. | `src/frontend/lib/domain/latex.ts:24` |
| [`StoredImage`](#interface-StoredImage) | type | ×3 | ×9 | A pasted image stored on disk: its absolute `path`, its `placeholder_path` (image folder and file name) relative to the… | `src/frontend/lib/domain/latex.ts:36` |
| [`LatexBuild`](#interface-LatexBuild) | type | ×2 | ×3 | `pdf_path`: the newest PDF on disk, from an earlier build when this one failed, null when none exists. | `src/frontend/lib/domain/latex.ts:15` |
| [`LatexIssue`](#interface-LatexIssue) | type | ×2 | ×2 | A TeX error: `file` (absolute) and `line` are null when the log names none. | `src/frontend/lib/domain/latex.ts:12` |
| [`LatexTemplates`](#interface-LatexTemplates) | type | ×2 | ×4 | The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty. | `src/frontend/lib/domain/latex.ts:45` |
| [`LatexPrimitive`](#interface-LatexPrimitive) | type | ×1 | ×4 | One slide primitive of a template set: `id` is `&lt;group>/&lt;name>`, `group_label` the group's heading, `summary` a… | `src/frontend/lib/domain/latex.ts:42` |
| [`SynctexClickedSource`](#interface-SynctexClickedSource) | type | ×1 | ×1 | The source spot SyncTeX finds for a double-clicked spot in the PDF, with the 0-based UTF-8 byte `column` of the clicked… | `src/frontend/lib/domain/latex.ts:30` |
| [`SynctexSource`](#interface-SynctexSource) | type | ×1 | ×1 | The source spot SyncTeX finds for a spot in the PDF: the absolute `path` of the source file and its 1-based `line`. | `src/frontend/lib/domain/latex.ts:27` |
| [`SynctexView`](#interface-SynctexView) | type | ×1 | ×1 | The PDF spot SyncTeX finds for a source line: 1-based `page`, `x`, `y` in PDF points from its top-left corner and the… | `src/frontend/lib/domain/latex.ts:33` |
| [`TemplateSetInfo`](#interface-TemplateSetInfo) | type | ×1 | ×1 | A template set a new presentation can start from: `name` goes to the create request, `label` is what the file type… | `src/frontend/lib/domain/latex.ts:39` |
| [`pdfFileNameOf`](#interface-pdfFileNameOf) | function | ×1 | ×1 | The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`. | `src/frontend/lib/domain/latex.ts:48-50` |

<a id="interface-TexProject"></a>

**`TexProject`** · `src/frontend/lib/domain/latex.ts:24` · type · ×4 files · ×6 uses

```ts
export type TexProject
```

The LaTeX project a file belongs to.

- `folder` is the project folder (the root's folder), the chat and the rebuild watch are keyed by it
- `root` is the `.tex` that builds, null when no rule found one
- `candidates` are the root `.tex` files a picker offers when `root` is null (empty for non-`.tex` files)

<a id="interface-StoredImage"></a>

**`StoredImage`** · `src/frontend/lib/domain/latex.ts:36` · type · ×3 files · ×9 uses

```ts
export type StoredImage
```

A pasted image stored on disk: its absolute `path`, its `placeholder_path` (image folder and file name) relative to the folder it is stored under, the `reference` line to insert into the open file and the `changed` absolute paths of other files the paste rewrote (the root when `graphicx` was added).

<a id="interface-LatexBuild"></a>

**`LatexBuild`** · `src/frontend/lib/domain/latex.ts:15` · type · ×2 files · ×3 uses

```ts
export type LatexBuild
```

`pdf_path`: the newest PDF on disk, from an earlier build when this one failed, null when none exists.

<a id="interface-LatexIssue"></a>

**`LatexIssue`** · `src/frontend/lib/domain/latex.ts:12` · type · ×2 files · ×2 uses

```ts
export type LatexIssue
```

A TeX error: `file` (absolute) and `line` are null when the log names none.

<a id="interface-LatexTemplates"></a>

**`LatexTemplates`** · `src/frontend/lib/domain/latex.ts:45` · type · ×2 files · ×4 uses

```ts
export type LatexTemplates
```

The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty.

<a id="interface-LatexPrimitive"></a>

**`LatexPrimitive`** · `src/frontend/lib/domain/latex.ts:42` · type · ×1 files · ×4 uses

```ts
export type LatexPrimitive
```

One slide primitive of a template set: `id` is `<group>/<name>`, `group_label` the group's heading, `summary` a one-line plain-text description, `text` the frame to insert, `preview` the version of its preview image, null without one.

<a id="interface-SynctexClickedSource"></a>

**`SynctexClickedSource`** · `src/frontend/lib/domain/latex.ts:30` · type · ×1 files · ×1 uses

```ts
export type SynctexClickedSource
```

The source spot SyncTeX finds for a double-clicked spot in the PDF, with the 0-based UTF-8 byte `column` of the clicked character in its line (0 when unknown), what Neovim's cursor takes.

<a id="interface-SynctexSource"></a>

**`SynctexSource`** · `src/frontend/lib/domain/latex.ts:27` · type · ×1 files · ×1 uses

```ts
export type SynctexSource
```

The source spot SyncTeX finds for a spot in the PDF: the absolute `path` of the source file and its 1-based `line`.

<a id="interface-SynctexView"></a>

**`SynctexView`** · `src/frontend/lib/domain/latex.ts:33` · type · ×1 files · ×1 uses

```ts
export type SynctexView
```

The PDF spot SyncTeX finds for a source line: 1-based `page`, `x`, `y` in PDF points from its top-left corner and the line's `words` to find on the page.

<a id="interface-TemplateSetInfo"></a>

**`TemplateSetInfo`** · `src/frontend/lib/domain/latex.ts:39` · type · ×1 files · ×1 uses

```ts
export type TemplateSetInfo
```

A template set a new presentation can start from: `name` goes to the create request, `label` is what the file type choice shows.

<a id="interface-pdfFileNameOf"></a>

**`pdfFileNameOf`** · `src/frontend/lib/domain/latex.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function pdfFileNameOf(root: string): string
```

The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`.

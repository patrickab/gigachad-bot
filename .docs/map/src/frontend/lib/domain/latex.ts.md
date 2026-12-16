# `src/frontend/lib/domain/latex.ts`

?

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/paths.ts`](../paths.ts.md)

## Imported by

- [`src/frontend/features/editor/clipboardPaste.ts`](../../features/editor/clipboardPaste.ts.md)
- [`src/frontend/features/latex/AddSlide.tsx`](../../features/latex/AddSlide.tsx.md)
- [`src/frontend/features/latex/LatexBuildStatus.tsx`](../../features/latex/LatexBuildStatus.tsx.md)
- [`src/frontend/features/latex/LatexWorkbench.tsx`](../../features/latex/LatexWorkbench.tsx.md)
- [`src/frontend/features/latex/useLatexBuild.ts`](../../features/latex/useLatexBuild.ts.md)
- [`src/frontend/features/latex/useLatexTemplates.ts`](../../features/latex/useLatexTemplates.ts.md)
- [`src/frontend/features/latex/useTexProject.ts`](../../features/latex/useTexProject.ts.md)
- [`src/frontend/lib/backend/api/latex.ts`](../backend/api/latex.ts.md)
- [`src/frontend/lib/backend/api/workbench.ts`](../backend/api/workbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TexProject`](#interface-TexProject) | interface | ×3 | ×6 | The LaTeX project a file belongs to. | `src/frontend/lib/domain/latex.ts:27-31` |
| [`LatexBuild`](#interface-LatexBuild) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/latex.ts:11-18` |
| [`LatexTemplates`](#interface-LatexTemplates) | interface | ×2 | ×4 | The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty. | `src/frontend/lib/domain/latex.ts:79-82` |
| [`StoredImage`](#interface-StoredImage) | interface | ×2 | ×3 | A pasted image stored on disk: its absolute `path`, its `placeholder_path` (image folder and file name) relative to the… | `src/frontend/lib/domain/latex.ts:53-58` |
| [`LatexIssue`](#interface-LatexIssue) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/latex.ts:3-9` |
| [`LatexPrimitive`](#interface-LatexPrimitive) | interface | ×1 | ×4 | One slide primitive of a template set: `id` is `&lt;group>/&lt;name>`, `group_label` the group's heading, `summary` a… | `src/frontend/lib/domain/latex.ts:67-76` |
| [`SynctexClickedSource`](#interface-SynctexClickedSource) | interface | ×1 | ×2 | The source spot SyncTeX finds for a double-clicked spot in the PDF, with the 0-based UTF-8 byte `column` of the clicked… | `src/frontend/lib/domain/latex.ts:40-42` |
| [`SynctexSource`](#interface-SynctexSource) | interface | ×1 | ×2 | The source spot SyncTeX finds for a spot in the PDF: the absolute `path` of the source file and its 1-based `line`. | `src/frontend/lib/domain/latex.ts:34-37` |
| [`SynctexView`](#interface-SynctexView) | interface | ×1 | ×2 | The PDF spot SyncTeX finds for a source line: 1-based `page`, `x`, `y` in PDF points from its top-left corner and the… | `src/frontend/lib/domain/latex.ts:45-50` |
| [`TemplateSetInfo`](#interface-TemplateSetInfo) | interface | ×1 | ×2 | A template set a new presentation can start from: `name` goes to the create request, `label` is what the file type… | `src/frontend/lib/domain/latex.ts:61-64` |
| [`pdfFileNameOf`](#interface-pdfFileNameOf) | function | ×1 | ×1 | The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`. | `src/frontend/lib/domain/latex.ts:85-87` |

<a id="interface-TexProject"></a>

**`TexProject`** · `src/frontend/lib/domain/latex.ts:27-31` · interface · ×3 files · ×6 uses

```ts
export interface TexProject
```

The LaTeX project a file belongs to.

- `folder` is the project folder (the root's folder), the chat and the rebuild watch are keyed by it
- `root` is the `.tex` that builds, null when no rule found one
- `candidates` are the root `.tex` files a picker offers when `root` is null (empty for non-`.tex` files)

<a id="interface-LatexBuild"></a>

**`LatexBuild`** · `src/frontend/lib/domain/latex.ts:11-18` · interface · ×2 files · ×3 uses

```ts
export interface LatexBuild
```

<a id="interface-LatexTemplates"></a>

**`LatexTemplates`** · `src/frontend/lib/domain/latex.ts:79-82` · interface · ×2 files · ×4 uses

```ts
export interface LatexTemplates
```

The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty.

<a id="interface-StoredImage"></a>

**`StoredImage`** · `src/frontend/lib/domain/latex.ts:53-58` · interface · ×2 files · ×3 uses

```ts
export interface StoredImage
```

A pasted image stored on disk: its absolute `path`, its `placeholder_path` (image folder and file name) relative to the folder it is stored under, the `reference` line to insert into the open file and the `changed` absolute paths of other files the paste rewrote (the root when `graphicx` was added).

<a id="interface-LatexIssue"></a>

**`LatexIssue`** · `src/frontend/lib/domain/latex.ts:3-9` · interface · ×1 files · ×1 uses

```ts
export interface LatexIssue
```

<a id="interface-LatexPrimitive"></a>

**`LatexPrimitive`** · `src/frontend/lib/domain/latex.ts:67-76` · interface · ×1 files · ×4 uses

```ts
export interface LatexPrimitive
```

One slide primitive of a template set: `id` is `<group>/<name>`, `group_label` the group's heading, `summary` a one-line plain-text description, `text` the frame to insert, `preview` the version of its preview image, null without one.

<a id="interface-SynctexClickedSource"></a>

**`SynctexClickedSource`** · `src/frontend/lib/domain/latex.ts:40-42` · interface · ×1 files · ×2 uses

```ts
export interface SynctexClickedSource extends SynctexSource
```

The source spot SyncTeX finds for a double-clicked spot in the PDF, with the 0-based UTF-8 byte `column` of the clicked character in its line (0 when unknown), what Neovim's cursor takes.

<a id="interface-SynctexSource"></a>

**`SynctexSource`** · `src/frontend/lib/domain/latex.ts:34-37` · interface · ×1 files · ×2 uses

```ts
export interface SynctexSource
```

The source spot SyncTeX finds for a spot in the PDF: the absolute `path` of the source file and its 1-based `line`.

<a id="interface-SynctexView"></a>

**`SynctexView`** · `src/frontend/lib/domain/latex.ts:45-50` · interface · ×1 files · ×2 uses

```ts
export interface SynctexView
```

The PDF spot SyncTeX finds for a source line: 1-based `page`, `x`, `y` in PDF points from its top-left corner and the line's `words` to find on the page.

<a id="interface-TemplateSetInfo"></a>

**`TemplateSetInfo`** · `src/frontend/lib/domain/latex.ts:61-64` · interface · ×1 files · ×2 uses

```ts
export interface TemplateSetInfo
```

A template set a new presentation can start from: `name` goes to the create request, `label` is what the file type choice shows.

<a id="interface-pdfFileNameOf"></a>

**`pdfFileNameOf`** · `src/frontend/lib/domain/latex.ts:85-87` · function · ×1 files · ×1 uses

```ts
export function pdfFileNameOf(root: string): string
```

The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`.

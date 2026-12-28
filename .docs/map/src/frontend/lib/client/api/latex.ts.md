# `src/frontend/lib/client/api/latex.ts`

Backend calls that build LaTeX documents, jump between source and PDF, and offer slide templates.

The jump between a line of source and a spot in the PDF uses SyncTeX, the position data a LaTeX build leaves behind.

Consumes:
- Backend routes under `/api/latex`, plus the workbench route that turns a project's workbench `.tex` into a project folder

Provides:
- Build results, project root detection and choice, SyncTeX lookups in both directions, and template sets

Invariants:
- SyncTeX calls take the absolute root `.tex`, not the included file being shown
- Pages and lines are 1-based, coordinates are PDF points from the top-left corner

Facts:
- A TeX error is a successful answer with `ok: false`; a missing TeX install rejects with 503, a file that is no `.tex` with 400, one outside the file roots with 403 and a missing one with 404
- SyncTeX puts a whole beamer frame on its end line, so the clicked word, character offset and occurrence are sent to find the real line and column
- Template preview images are bytes and are reached through `urls.ts`

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../domain/latex.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findSynctexSource`](#interface-findSynctexSource) | function | ×2 | ×2 | The source spot of a double-click in the PDF built from *root*. Rejects with ApiError 404 when there is none, 503… | `src/frontend/lib/client/api/latex.ts:20-23` |
| [`loadTexProject`](#interface-loadTexProject) | function | ×2 | ×2 | The LaTeX project the file at absolute *path* belongs to. | `src/frontend/lib/client/api/latex.ts:11-13` |
| [`buildLatex`](#interface-buildLatex) | function | ×1 | ×1 | Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError… | `src/frontend/lib/client/api/latex.ts:6-8` |
| [`chooseTexRoot`](#interface-chooseTexRoot) | function | ×1 | ×1 | Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project. | `src/frontend/lib/client/api/latex.ts:36-38` |
| [`createTexProjectFile`](#interface-createTexProjectFile) | function | ×1 | ×1 | Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path. | `src/frontend/lib/client/api/latex.ts:41-44` |
| [`findSlideEnd`](#interface-findSlideEnd) | function | ×1 | ×1 | The source line where a new slide after the one on 1-based *page* goes. Rejects with ApiError 404 when there is none,… | `src/frontend/lib/client/api/latex.ts:31-33` |
| [`findSynctexView`](#interface-findSynctexView) | function | ×1 | ×1 | The spot of 1-based *line* of *file* in the PDF built from *root*. Rejects with ApiError 404 when there is none, 403… | `src/frontend/lib/client/api/latex.ts:26-28` |
| [`loadLatexTemplates`](#interface-loadLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation. | `src/frontend/lib/client/api/latex.ts:53-55` |
| [`loadTemplateSets`](#interface-loadTemplateSets) | function | ×1 | ×1 | The template sets a new presentation can start from. | `src/frontend/lib/client/api/latex.ts:58-60` |
| [`promoteToTexProject`](#interface-promoteToTexProject) | function | ×1 | ×1 | Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder. | `src/frontend/lib/client/api/latex.ts:47-50` |

<a id="interface-findSynctexSource"></a>

**`findSynctexSource`** · `src/frontend/lib/client/api/latex.ts:20-23` · function · ×2 files · ×2 uses

```ts
export function findSynctexSource(root: string, page: number, x: number, y: number, word = "", offset = 0, occurrence = 0): Promise<SynctexClickedSource>
```

The source spot of a double-click in the PDF built from *root*. Rejects with ApiError 404 when there is none, 503 without `synctex`.
- *page* is 1-based, *x* and *y* are PDF points from its top-left corner
- *word* is the clicked word, *offset* the 0-based clicked character in it, *occurrence* its 0-based place among equal words of its line

<a id="interface-loadTexProject"></a>

**`loadTexProject`** · `src/frontend/lib/client/api/latex.ts:11-13` · function · ×2 files · ×2 uses

```ts
export function loadTexProject(path: string): Promise<TexProject>
```

The LaTeX project the file at absolute *path* belongs to.

<a id="interface-buildLatex"></a>

**`buildLatex`** · `src/frontend/lib/client/api/latex.ts:6-8` · function · ×1 files · ×1 uses

```ts
export function buildLatex(path: string): Promise<LatexBuild>
```

Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError 503.

<a id="interface-chooseTexRoot"></a>

**`chooseTexRoot`** · `src/frontend/lib/client/api/latex.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function chooseTexRoot(path: string, root: string): Promise<TexProject>
```

Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project.

<a id="interface-createTexProjectFile"></a>

**`createTexProjectFile`** · `src/frontend/lib/client/api/latex.ts:41-44` · function · ×1 files · ×1 uses

```ts
export async function createTexProjectFile(folder: string, name: string): Promise<string>
```

Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path.

<a id="interface-findSlideEnd"></a>

**`findSlideEnd`** · `src/frontend/lib/client/api/latex.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function findSlideEnd(root: string, page: number): Promise<SynctexSource>
```

The source line where a new slide after the one on 1-based *page* goes. Rejects with ApiError 404 when there is none, 403 for a file outside the file roots.

<a id="interface-findSynctexView"></a>

**`findSynctexView`** · `src/frontend/lib/client/api/latex.ts:26-28` · function · ×1 files · ×1 uses

```ts
export function findSynctexView(root: string, file: string, line: number): Promise<SynctexView>
```

The spot of 1-based *line* of *file* in the PDF built from *root*. Rejects with ApiError 404 when there is none, 403 for a file outside the file roots, 503 without `synctex`.

<a id="interface-loadLatexTemplates"></a>

**`loadLatexTemplates`** · `src/frontend/lib/client/api/latex.ts:53-55` · function · ×1 files · ×1 uses

```ts
export function loadLatexTemplates(root: string): Promise<LatexTemplates>
```

The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation.

<a id="interface-loadTemplateSets"></a>

**`loadTemplateSets`** · `src/frontend/lib/client/api/latex.ts:58-60` · function · ×1 files · ×1 uses

```ts
export function loadTemplateSets(): Promise<TemplateSetInfo[]>
```

The template sets a new presentation can start from.

<a id="interface-promoteToTexProject"></a>

**`promoteToTexProject`** · `src/frontend/lib/client/api/latex.ts:47-50` · function · ×1 files · ×1 uses

```ts
export async function promoteToTexProject(slug: string, path: string): Promise<string>
```

Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder.

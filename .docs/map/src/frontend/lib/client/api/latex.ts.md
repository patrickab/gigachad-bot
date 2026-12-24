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
| [`loadTexProject`](#interface-loadTexProject) | function | ×2 | ×2 | The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates. | `src/frontend/lib/client/api/latex.ts:14-16` |
| [`buildLatex`](#interface-buildLatex) | function | ×1 | ×1 | Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError… | `src/frontend/lib/client/api/latex.ts:9-11` |
| [`chooseTexRoot`](#interface-chooseTexRoot) | function | ×1 | ×1 | Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project. | `src/frontend/lib/client/api/latex.ts:35-37` |
| [`createTexProjectFile`](#interface-createTexProjectFile) | function | ×1 | ×1 | Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path. | `src/frontend/lib/client/api/latex.ts:40-43` |
| [`findSlideEnd`](#interface-findSlideEnd) | function | ×1 | ×1 | The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor… | `src/frontend/lib/client/api/latex.ts:30-32` |
| [`findSynctexSource`](#interface-findSynctexSource) | function | ×1 | ×1 | The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page*… | `src/frontend/lib/client/api/latex.ts:19-22` |
| [`findSynctexView`](#interface-findSynctexView) | function | ×1 | ×1 | The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root*… | `src/frontend/lib/client/api/latex.ts:25-27` |
| [`loadLatexTemplates`](#interface-loadLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation. | `src/frontend/lib/client/api/latex.ts:52-54` |
| [`loadTemplateSets`](#interface-loadTemplateSets) | function | ×1 | ×1 | The template sets a new presentation can start from. | `src/frontend/lib/client/api/latex.ts:57-59` |
| [`promoteToTexProject`](#interface-promoteToTexProject) | function | ×1 | ×1 | Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder. | `src/frontend/lib/client/api/latex.ts:46-49` |

<a id="interface-loadTexProject"></a>

**`loadTexProject`** · `src/frontend/lib/client/api/latex.ts:14-16` · function · ×2 files · ×2 uses

```ts
export function loadTexProject(path: string): Promise<TexProject>
```

The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates.

<a id="interface-buildLatex"></a>

**`buildLatex`** · `src/frontend/lib/client/api/latex.ts:9-11` · function · ×1 files · ×1 uses

```ts
export function buildLatex(path: string): Promise<LatexBuild>
```

Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError 503.

<a id="interface-chooseTexRoot"></a>

**`chooseTexRoot`** · `src/frontend/lib/client/api/latex.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function chooseTexRoot(path: string, root: string): Promise<TexProject>
```

Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project.

<a id="interface-createTexProjectFile"></a>

**`createTexProjectFile`** · `src/frontend/lib/client/api/latex.ts:40-43` · function · ×1 files · ×1 uses

```ts
export async function createTexProjectFile(folder: string, name: string): Promise<string>
```

Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path.

<a id="interface-findSlideEnd"></a>

**`findSlideEnd`** · `src/frontend/lib/client/api/latex.ts:30-32` · function · ×1 files · ×1 uses

```ts
export function findSlideEnd(root: string, page: number): Promise<SynctexSource>
```

The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor makes "Add slide" put the next frame: the slide's `\end{frame}`, or the heading of a theme's chapter slide. Rejects with ApiError 404 when there is none, 403 for a file outside the roots.

<a id="interface-findSynctexSource"></a>

**`findSynctexSource`** · `src/frontend/lib/client/api/latex.ts:19-22` · function · ×1 files · ×1 uses

```ts
export function findSynctexSource(root: string, page: number, x: number, y: number, word = "", offset = 0, occurrence = 0): Promise<SynctexClickedSource>
```

The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page* of the PDF the root at absolute *root* built. The double-clicked *word* picks its own line of a beamer frame, whose whole body SyncTeX puts on `\end{frame}`, then the clicked character's 0-based *offset* in it and the word's 0-based *occurrence* among equal words of its rendered line give the column. Rejects with ApiError 404 when there is none, 503 without `synctex`.

<a id="interface-findSynctexView"></a>

**`findSynctexView`** · `src/frontend/lib/client/api/latex.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function findSynctexView(root: string, file: string, line: number): Promise<SynctexView>
```

The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root* built. Rejects with ApiError 404 when there is none, 403 for a file outside the roots, 503 without `synctex`.

<a id="interface-loadLatexTemplates"></a>

**`loadLatexTemplates`** · `src/frontend/lib/client/api/latex.ts:52-54` · function · ×1 files · ×1 uses

```ts
export function loadLatexTemplates(root: string): Promise<LatexTemplates>
```

The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation.

<a id="interface-loadTemplateSets"></a>

**`loadTemplateSets`** · `src/frontend/lib/client/api/latex.ts:57-59` · function · ×1 files · ×1 uses

```ts
export function loadTemplateSets(): Promise<TemplateSetInfo[]>
```

The template sets a new presentation can start from.

<a id="interface-promoteToTexProject"></a>

**`promoteToTexProject`** · `src/frontend/lib/client/api/latex.ts:46-49` · function · ×1 files · ×1 uses

```ts
export async function promoteToTexProject(slug: string, path: string): Promise<string>
```

Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder.

# `src/frontend/lib/backend/api/latex.ts`

LaTeX build, SyncTeX and template routes.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../domain/latex.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`buildLatex`](#interface-buildLatex) | function | ×1 | ×1 | Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError… | `src/frontend/lib/backend/api/latex.ts:7-9` |
| [`chooseTexRoot`](#interface-chooseTexRoot) | function | ×1 | ×1 | Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project. | `src/frontend/lib/backend/api/latex.ts:32-34` |
| [`createTexProjectFile`](#interface-createTexProjectFile) | function | ×1 | ×1 | Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path. | `src/frontend/lib/backend/api/latex.ts:37-39` |
| [`findSlideEnd`](#interface-findSlideEnd) | function | ×1 | ×1 | The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor… | `src/frontend/lib/backend/api/latex.ts:27-29` |
| [`findSynctexSource`](#interface-findSynctexSource) | function | ×1 | ×1 | The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page*… | `src/frontend/lib/backend/api/latex.ts:17-19` |
| [`findSynctexView`](#interface-findSynctexView) | function | ×1 | ×1 | The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root*… | `src/frontend/lib/backend/api/latex.ts:22-24` |
| [`loadLatexTemplates`](#interface-loadLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation. | `src/frontend/lib/backend/api/latex.ts:47-49` |
| [`loadTemplateSets`](#interface-loadTemplateSets) | function | ×1 | ×1 | The template sets a new presentation can start from. | `src/frontend/lib/backend/api/latex.ts:52-54` |
| [`loadTexProject`](#interface-loadTexProject) | function | ×1 | ×1 | The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates. | `src/frontend/lib/backend/api/latex.ts:12-14` |
| [`promoteToTexProject`](#interface-promoteToTexProject) | function | ×1 | ×1 | Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder. | `src/frontend/lib/backend/api/latex.ts:42-44` |

<a id="interface-buildLatex"></a>

**`buildLatex`** · `src/frontend/lib/backend/api/latex.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function buildLatex(path: string): Promise<LatexBuild>
```

Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError 503.

<a id="interface-chooseTexRoot"></a>

**`chooseTexRoot`** · `src/frontend/lib/backend/api/latex.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function chooseTexRoot(path: string, root: string): Promise<TexProject>
```

Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project.

<a id="interface-createTexProjectFile"></a>

**`createTexProjectFile`** · `src/frontend/lib/backend/api/latex.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function createTexProjectFile(folder: string, name: string): Promise<string>
```

Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path.

<a id="interface-findSlideEnd"></a>

**`findSlideEnd`** · `src/frontend/lib/backend/api/latex.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function findSlideEnd(root: string, page: number): Promise<SynctexSource>
```

The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor makes "Add slide" put the next frame: the slide's `\end{frame}`, or the heading of a theme's chapter slide. Rejects with ApiError 404 when there is none, 403 for a file outside the roots.

<a id="interface-findSynctexSource"></a>

**`findSynctexSource`** · `src/frontend/lib/backend/api/latex.ts:17-19` · function · ×1 files · ×1 uses

```ts
export function findSynctexSource(root: string, page: number, x: number, y: number, word = "", offset = 0, occurrence = 0): Promise<SynctexClickedSource>
```

The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page* of the PDF the root at absolute *root* built. The double-clicked *word* picks its own line of a beamer frame, whose whole body SyncTeX puts on `\end{frame}`, then the clicked character's 0-based *offset* in it and the word's 0-based *occurrence* among equal words of its rendered line give the column. Rejects with ApiError 404 when there is none, 503 without `synctex`.

<a id="interface-findSynctexView"></a>

**`findSynctexView`** · `src/frontend/lib/backend/api/latex.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function findSynctexView(root: string, file: string, line: number): Promise<SynctexView>
```

The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root* built. Rejects with ApiError 404 when there is none, 403 for a file outside the roots, 503 without `synctex`.

<a id="interface-loadLatexTemplates"></a>

**`loadLatexTemplates`** · `src/frontend/lib/backend/api/latex.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function loadLatexTemplates(root: string): Promise<LatexTemplates>
```

The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation.

<a id="interface-loadTemplateSets"></a>

**`loadTemplateSets`** · `src/frontend/lib/backend/api/latex.ts:52-54` · function · ×1 files · ×1 uses

```ts
export function loadTemplateSets(): Promise<TemplateSetInfo[]>
```

The template sets a new presentation can start from.

<a id="interface-loadTexProject"></a>

**`loadTexProject`** · `src/frontend/lib/backend/api/latex.ts:12-14` · function · ×1 files · ×1 uses

```ts
export function loadTexProject(path: string): Promise<TexProject>
```

The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates.

<a id="interface-promoteToTexProject"></a>

**`promoteToTexProject`** · `src/frontend/lib/backend/api/latex.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function promoteToTexProject(slug: string, path: string): Promise<string>
```

Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder.

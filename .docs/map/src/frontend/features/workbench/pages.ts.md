# `src/frontend/features/workbench/pages.ts`

The shared styles of the workbench's pages: Neovim, the Markdown preview and the notebook.

Provides:
- One place for the pages' look, matching the PDF viewer's page

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imported by

- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EDITOR_PAGE`](#interface-EDITOR_PAGE) | constant | ×2 | ×3 | Neovim's page, like the PDF's (`.pdf-page`). | `src/frontend/features/workbench/pages.ts:4` |
| [`FRAMED_PAGE`](#interface-FRAMED_PAGE) | constant | ×2 | ×2 | A page that fills a window or panel, whose frame is its card. | `src/frontend/features/workbench/pages.ts:13` |
| [`NOTEBOOK_PAGE`](#interface-NOTEBOOK_PAGE) | constant | ×1 | ×1 | The notebook's page: Neovim's, its cells scroll inside it. | `src/frontend/features/workbench/pages.ts:10` |
| [`PREVIEW_PAGE`](#interface-PREVIEW_PAGE) | constant | ×1 | ×1 | The rendered Markdown's page. | `src/frontend/features/workbench/pages.ts:7` |

<a id="interface-EDITOR_PAGE"></a>

**`EDITOR_PAGE`** · `src/frontend/features/workbench/pages.ts:4` · constant · ×2 files · ×3 uses

```ts
export const EDITOR_PAGE
```

Neovim's page, like the PDF's (`.pdf-page`).

<a id="interface-FRAMED_PAGE"></a>

**`FRAMED_PAGE`** · `src/frontend/features/workbench/pages.ts:13` · constant · ×2 files · ×2 uses

```ts
export const FRAMED_PAGE
```

A page that fills a window or panel, whose frame is its card.

<a id="interface-NOTEBOOK_PAGE"></a>

**`NOTEBOOK_PAGE`** · `src/frontend/features/workbench/pages.ts:10` · constant · ×1 files · ×1 uses

```ts
export const NOTEBOOK_PAGE
```

The notebook's page: Neovim's, its cells scroll inside it.

<a id="interface-PREVIEW_PAGE"></a>

**`PREVIEW_PAGE`** · `src/frontend/features/workbench/pages.ts:7` · constant · ×1 files · ×1 uses

```ts
export const PREVIEW_PAGE
```

The rendered Markdown's page.

# `src/frontend/features/workbench/LazyWorkbench.ts`

Loads the Markdown and notebook workbenches and the file chat on demand, outside the start page's bundle.

Provides:
- On-demand versions of the three views, rendered in the browser only

Invariants:
- Start-page code reaches these views only through this file: a static import of one puts it back into the start page's bundle

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/features/workbench/FileChat.tsx`](FileChat.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyFileChat`](#interface-LazyFileChat) | constant | ×1 | ×2 |  | `src/frontend/features/workbench/LazyWorkbench.ts:16-19` |
| [`LazyMarkdownWorkbench`](#interface-LazyMarkdownWorkbench) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the workbench kinds and the file chat in the start… | `src/frontend/features/workbench/LazyWorkbench.ts:6-9` |
| [`LazyNotebookWorkbench`](#interface-LazyNotebookWorkbench) | constant | ×1 | ×1 |  | `src/frontend/features/workbench/LazyWorkbench.ts:11-14` |

<a id="interface-LazyFileChat"></a>

**`LazyFileChat`** · `src/frontend/features/workbench/LazyWorkbench.ts:16-19` · constant · ×1 files · ×2 uses

```ts
export const LazyFileChat
```

<a id="interface-LazyMarkdownWorkbench"></a>

**`LazyMarkdownWorkbench`** · `src/frontend/features/workbench/LazyWorkbench.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyMarkdownWorkbench
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the workbench kinds and the file chat in the start page's bundle.

<a id="interface-LazyNotebookWorkbench"></a>

**`LazyNotebookWorkbench`** · `src/frontend/features/workbench/LazyWorkbench.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const LazyNotebookWorkbench
```

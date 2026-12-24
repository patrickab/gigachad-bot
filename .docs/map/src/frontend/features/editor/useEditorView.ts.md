# `src/frontend/features/editor/useEditorView.ts`

Decides whether a text document opens as source or rendered, and recognises plots, mind maps and diagrams.

Documents written by a tool (plot, mind map, diagram) are looked at rather than edited, so they open rendered; ordinary notes open for editing. It also turns clicks on file links in a rendered preview into opening that file.

Consumes:
- The plot detection of the domain types, shared with the phone's document view
- The header and fence the diagram and mind map tools write into their Markdown

Provides:
- The current view, defaulted once per document when its text first loads and then left to the user
- The styles that make an artifact's figure fill its container

Invariants:
- Diagram detection depends on the exact header the tool writes: changing that header stops its documents from opening rendered

Facts:
- A note that merely contains a mermaid block is an ordinary note, while any mind map fence makes a document an artifact
- A plot file by name starts rendered before its text is loaded

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/editor/EditorViewSwitch.tsx`](EditorViewSwitch.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ARTIFACT_FILL`](#interface-ARTIFACT_FILL) | constant | ×2 | ×2 | Classes that let a tool artifact's figure take its container: `cqh` is the container's height, which the map and… | `src/frontend/features/editor/useEditorView.ts:24` |
| [`followFileLink`](#interface-followFileLink) | function | ×2 | ×2 | A click on a rendered `#file:&lt;path>` link hands `&lt;path>` to `onNavigate` instead of changing the URL hash. | `src/frontend/features/editor/useEditorView.ts:27-32` |
| [`EditorView`](#interface-EditorView) | type | ×1 | ×4 |  | `src/frontend/features/editor/useEditorView.ts:10` |
| [`isMarkdownArtifact`](#interface-isMarkdownArtifact) | function | ×1 | ×1 | A Markdown document the diagram or mind map tool wrote: a markmap fence, or the diagram tool's header plus a mermaid… | `src/frontend/features/editor/useEditorView.ts:14-16` |
| [`isToolArtifact`](#interface-isToolArtifact) | function | ×1 | ×1 | Plots, mind maps and diagrams open rendered, their text is the secondary view. | `src/frontend/features/editor/useEditorView.ts:19-21` |
| [`useEditorView`](#interface-useEditorView) | function | ×1 | ×1 | Edit or preview mode, defaulted once per document when its content first loads: preview for tool artifacts. | `src/frontend/features/editor/useEditorView.ts:35-42` |

<a id="interface-ARTIFACT_FILL"></a>

**`ARTIFACT_FILL`** · `src/frontend/features/editor/useEditorView.ts:24` · constant · ×2 files · ×2 uses

```ts
export const ARTIFACT_FILL
```

Classes that let a tool artifact's figure take its container: `cqh` is the container's height, which the map and diagram read as their own, instead of the inline chat size.

<a id="interface-followFileLink"></a>

**`followFileLink`** · `src/frontend/features/editor/useEditorView.ts:27-32` · function · ×2 files · ×2 uses

```ts
export function followFileLink(event: MouseEvent, onNavigate: ((path: string) => void) | undefined): void
```

A click on a rendered `#file:<path>` link hands `<path>` to `onNavigate` instead of changing the URL hash.

<a id="interface-EditorView"></a>

**`EditorView`** · `src/frontend/features/editor/useEditorView.ts:10` · type · ×1 files · ×4 uses

```ts
export type EditorView
```

<a id="interface-isMarkdownArtifact"></a>

**`isMarkdownArtifact`** · `src/frontend/features/editor/useEditorView.ts:14-16` · function · ×1 files · ×1 uses

```ts
export function isMarkdownArtifact(content: string): boolean
```

A Markdown document the diagram or mind map tool wrote: a markmap fence, or the diagram tool's header plus a mermaid fence.
 A note that merely contains a mermaid block is ordinary Markdown: it opens in edit and previews inline.

<a id="interface-isToolArtifact"></a>

**`isToolArtifact`** · `src/frontend/features/editor/useEditorView.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function isToolArtifact(path: string, content: string): boolean
```

Plots, mind maps and diagrams open rendered, their text is the secondary view.

<a id="interface-useEditorView"></a>

**`useEditorView`** · `src/frontend/features/editor/useEditorView.ts:35-42` · function · ×1 files · ×1 uses

```ts
export function useEditorView(path: string, content: string | null, loadedPath: string | null)
```

Edit or preview mode, defaulted once per document when its content first loads: preview for tool artifacts.

# `src/frontend/features/editor/useEditorView.ts`

Decides whether a text document opens as source or rendered, and follows file links in a rendered preview.

Documents written by a tool (plot, mind map, diagram) are looked at rather than edited, so they open rendered; ordinary notes open for editing. It also turns clicks on file links in a rendered preview into opening that file.

Consumes:
- The shared decision of what a text file's content is, which recognises plots, mind maps and diagrams

Provides:
- The current view, defaulted once per document when its text first loads and then left to the user

Facts:
- A .plot.json file starts rendered before its text is loaded, also one that holds no figure
- The caller has to pass no content until the text of the given path is loaded, or another document's text picks the default view

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/domain/fileContent.ts`](../../lib/domain/fileContent.ts.md)

## Imported by

- [`src/frontend/features/editor/EditorViewSwitch.tsx`](EditorViewSwitch.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ARTIFACT_FILL`](#interface-ARTIFACT_FILL) | constant | ×3 | ×3 | Classes that give a diagram its container's whole height (`PictureFrame`) instead of its size in a chat, below the… | `src/frontend/features/editor/useEditorView.ts:19` |
| [`followFileLink`](#interface-followFileLink) | function | ×2 | ×2 | A click on a rendered `#file:&lt;path>` link hands `&lt;path>` to `onNavigate` instead of changing the URL hash. | `src/frontend/features/editor/useEditorView.ts:22-27` |
| [`isToolArtifact`](#interface-isToolArtifact) | function | ×2 | ×2 | Plots, mind maps and diagrams open rendered, their text is the secondary view. | `src/frontend/features/editor/useEditorView.ts:13-16` |
| [`EditorView`](#interface-EditorView) | type | ×1 | ×4 |  | `src/frontend/features/editor/useEditorView.ts:10` |
| [`useEditorView`](#interface-useEditorView) | function | ×1 | ×1 | Edit or preview mode, defaulted once per document when its content first loads: preview for tool artifacts. | `src/frontend/features/editor/useEditorView.ts:30-37` |

<a id="interface-ARTIFACT_FILL"></a>

**`ARTIFACT_FILL`** · `src/frontend/features/editor/useEditorView.ts:19` · constant · ×3 files · ×3 uses

```ts
export const ARTIFACT_FILL
```

Classes that give a diagram its container's whole height (`PictureFrame`) instead of its size in a chat, below the heading a Mermaid document starts with.

<a id="interface-followFileLink"></a>

**`followFileLink`** · `src/frontend/features/editor/useEditorView.ts:22-27` · function · ×2 files · ×2 uses

```ts
export function followFileLink(event: MouseEvent, onNavigate: ((path: string) => void) | undefined): void
```

A click on a rendered `#file:<path>` link hands `<path>` to `onNavigate` instead of changing the URL hash.

<a id="interface-isToolArtifact"></a>

**`isToolArtifact`** · `src/frontend/features/editor/useEditorView.ts:13-16` · function · ×2 files · ×2 uses

```ts
export function isToolArtifact(path: string, content: string): boolean
```

Plots, mind maps and diagrams open rendered, their text is the secondary view.

<a id="interface-EditorView"></a>

**`EditorView`** · `src/frontend/features/editor/useEditorView.ts:10` · type · ×1 files · ×4 uses

```ts
export type EditorView
```

<a id="interface-useEditorView"></a>

**`useEditorView`** · `src/frontend/features/editor/useEditorView.ts:30-37` · function · ×1 files · ×1 uses

```ts
export function useEditorView(path: string, content: string | null, loadedPath: string | null)
```

Edit or preview mode, defaulted once per document when its content first loads: preview for tool artifacts.

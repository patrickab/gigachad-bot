# `src/frontend/features/editor/useEditorView.ts`

Decides whether a text document opens as source or rendered, and follows file links in a rendered preview.

Documents written by a tool (plot, mind map, diagram) are looked at rather than edited, so they open rendered; ordinary notes open for editing. It also turns clicks on file links in a rendered preview into opening that file.

Consumes:
- The shared decision of what a text file's content is, which recognises plots, mind maps and diagrams

Provides:
- The current view, defaulted when the content first loads and then left to the user, also across a rename
- The test for a tool-made artifact, also used by the canvas's document windows

Facts:
- A .plot.json file starts rendered before its text is loaded, also one that holds no figure
- A change of path alone does not choose again: it counts as the same document renamed, so a host showing another document must remount or pass null content in between

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/domain/fileContent.ts`](../../lib/domain/fileContent.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/EditorViewSwitch.tsx`](EditorViewSwitch.tsx.md)
- [`src/frontend/features/editor/MarkdownEditor.tsx`](MarkdownEditor.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](canvas/attachments/CanvasDocumentAttachment.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`followFileLink`](#interface-followFileLink) | function | ×2 | ×2 | A click on a rendered `#file:&lt;path>` link hands `&lt;path>` to `onNavigate` instead of changing the URL hash. | `src/frontend/features/editor/useEditorView.ts:18-23` |
| [`isToolArtifact`](#interface-isToolArtifact) | function | ×2 | ×2 | Whether the document is a plot, mind map or diagram a tool made, which opens rendered. | `src/frontend/features/editor/useEditorView.ts:12-15` |
| [`EditorView`](#interface-EditorView) | type | ×1 | ×4 |  | `src/frontend/features/editor/useEditorView.ts:9` |
| [`useEditorView`](#interface-useEditorView) | function | ×1 | ×1 | Edit or preview mode, chosen when the document's content first loads. A new `path` is the same document renamed. | `src/frontend/features/editor/useEditorView.ts:26-32` |

<a id="interface-followFileLink"></a>

**`followFileLink`** · `src/frontend/features/editor/useEditorView.ts:18-23` · function · ×2 files · ×2 uses

```ts
export function followFileLink(event: MouseEvent, onNavigate: ((path: string) => void) | undefined): void
```

A click on a rendered `#file:<path>` link hands `<path>` to `onNavigate` instead of changing the URL hash.

<a id="interface-isToolArtifact"></a>

**`isToolArtifact`** · `src/frontend/features/editor/useEditorView.ts:12-15` · function · ×2 files · ×2 uses

```ts
export function isToolArtifact(path: string, content: string): boolean
```

Whether the document is a plot, mind map or diagram a tool made, which opens rendered.

<a id="interface-EditorView"></a>

**`EditorView`** · `src/frontend/features/editor/useEditorView.ts:9` · type · ×1 files · ×4 uses

```ts
export type EditorView
```

<a id="interface-useEditorView"></a>

**`useEditorView`** · `src/frontend/features/editor/useEditorView.ts:26-32` · function · ×1 files · ×1 uses

```ts
export function useEditorView(path: string, content: string | null)
```

Edit or preview mode, chosen when the document's content first loads. A new `path` is the same document renamed.

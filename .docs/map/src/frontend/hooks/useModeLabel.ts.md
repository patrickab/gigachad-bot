# `src/frontend/hooks/useModeLabel.ts`

React hook with which an embedded view announces its current mode label to its host

Provides:
- The host hears the label when it changes or when announcing becomes enabled

Facts:
- Nothing is announced on disable or unmount, so the host keeps the last label until it clears it itself

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](../features/editor/canvas/CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasWorkspace.tsx`](../features/editor/canvas/CanvasWorkspace.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useModeLabel`](#interface-useModeLabel) | function | ×5 | ×5 | Announce `label` to the host through `onModeLabel` whenever `label` changes or `enabled` turns true. | `src/frontend/hooks/useModeLabel.ts:6-9` |

<a id="interface-useModeLabel"></a>

**`useModeLabel`** · `src/frontend/hooks/useModeLabel.ts:6-9` · function · ×5 files · ×5 uses

```ts
export function useModeLabel(label: string, enabled: boolean, onModeLabel?: (label: string) => void): void
```

Announce `label` to the host through `onModeLabel` whenever `label` changes or `enabled` turns true.

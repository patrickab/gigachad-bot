# `src/frontend/features/editor/TextDocumentEditor.tsx`

Text document editor of a workspace file, and the `.c4` architecture source editor built on it.

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../components/content/PlotElement.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/TopBarFit.tsx`](../../components/ui/TopBarFit.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/AssistedConsoleEditor.tsx`](AssistedConsoleEditor.tsx.md)
- [`src/frontend/features/editor/EditorShell.tsx`](EditorShell.tsx.md)
- [`src/frontend/features/editor/EditorViewSwitch.tsx`](EditorViewSwitch.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)
- [`src/frontend/features/editor/useEditorView.ts`](useEditorView.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useModeLabel.ts`](../../hooks/useModeLabel.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/DocumentEditor.tsx`](DocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](canvas/CanvasDocumentEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentEditorProps`](#interface-DocumentEditorProps) | interface | ×2 | ×3 |  | `src/frontend/features/editor/TextDocumentEditor.tsx:31-40` |
| [`TextDocumentEditor`](#interface-TextDocumentEditor) | function | ×2 | ×2 | Text document editor; `persistOverride` replaces the default document write. | `src/frontend/features/editor/TextDocumentEditor.tsx:55-166` |
| [`ArchitectureSourceEditor`](#interface-ArchitectureSourceEditor) | function | ×1 | ×1 | Edit a workspace's `.c4` source as text; the architecture route refuses text that no longer parses into a model. The… | `src/frontend/features/editor/TextDocumentEditor.tsx:49-52` |

<a id="interface-DocumentEditorProps"></a>

**`DocumentEditorProps`** · `src/frontend/features/editor/TextDocumentEditor.tsx:31-40` · interface · ×2 files · ×3 uses

```tsx
export interface DocumentEditorProps
```

<a id="interface-TextDocumentEditor"></a>

**`TextDocumentEditor`** · `src/frontend/features/editor/TextDocumentEditor.tsx:55-166` · function · ×2 files · ×2 uses

```tsx
export function TextDocumentEditor({ path, slug, onClose, onSaved, persistOverride, onModeLabel, onNavigate, model }: DocumentEditorProps)
```

Text document editor; `persistOverride` replaces the default document write.

<a id="interface-ArchitectureSourceEditor"></a>

**`ArchitectureSourceEditor`** · `src/frontend/features/editor/TextDocumentEditor.tsx:49-52` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureSourceEditor(props: DocumentEditorProps)
```

Edit a workspace's `.c4` source as text; the architecture route refuses text that no longer parses into a model. The answer is what every window of the project shows.

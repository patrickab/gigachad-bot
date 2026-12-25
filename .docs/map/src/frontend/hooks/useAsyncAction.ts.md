# `src/frontend/hooks/useAsyncAction.ts`

React hook that runs an async action and tracks whether it is pending and why it last failed

Provides:
- Running the action never rejects: it resolves true on success and false when the action threw, with the message kept as state
- The error is an empty string when there is none, and each run clears it first

Facts:
- Overlapping runs are not counted: the first one to finish clears the pending flag while another still runs
- An inline action or fallback gives a new run function on every render

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](../features/conversation/preview/AttachmentView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasWorkspace.tsx`](../features/editor/canvas/CanvasWorkspace.tsx.md)
- [`src/frontend/features/factory-panel/FactoryRelease.tsx`](../features/factory-panel/FactoryRelease.tsx.md)
- [`src/frontend/features/factory/AgentPanel.tsx`](../features/factory/AgentPanel.tsx.md)
- [`src/frontend/features/factory/ConfigDraft.tsx`](../features/factory/ConfigDraft.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/factory/PreviewPane.tsx`](../features/factory/PreviewPane.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../features/factory/TaskView.tsx.md)
- [`src/frontend/features/latex/LatexRootPicker.tsx`](../features/latex/LatexRootPicker.tsx.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](../features/navigation/FileMountPicker.tsx.md)
- [`src/frontend/features/navigation/useProjectActions.ts`](../features/navigation/useProjectActions.ts.md)
- [`src/frontend/features/notebook/useNotebookFile.ts`](../features/notebook/useNotebookFile.ts.md)
- [`src/frontend/features/pi/useWorkspacePreview.ts`](../features/pi/useWorkspacePreview.ts.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](../features/settings/PromptEditor.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../features/settings/SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useAsyncAction`](#interface-useAsyncAction) | function | ×19 | ×21 | Run `action` with pending and error state; `run` resolves false when it threw, `error` is "" when none. A function… | `src/frontend/hooks/useAsyncAction.ts:7-31` |

<a id="interface-useAsyncAction"></a>

**`useAsyncAction`** · `src/frontend/hooks/useAsyncAction.ts:7-31` · function · ×19 files · ×21 uses

```ts
export function useAsyncAction<A extends unknown[]>(action: (...args: A) => Promise<unknown>, fallback: string | ((...args: A) => string)): {
  run: (...args: A) => Promise<boolean>
  pending: boolean
  error: string
  setError: (message: string) => void
}
```

Run `action` with pending and error state; `run` resolves false when it threw, `error` is "" when none. A function `fallback` builds the message from the call's arguments.

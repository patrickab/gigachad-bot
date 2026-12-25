# `src/frontend/hooks/useResetOnChange.ts`

React hooks that reset a component's state during render when a value changes or a dialog opens

Provides:
- The reset happens in the render that sees the change, so no frame shows the old state as an effect would

Invariants:
- The reset runs during render, so it may only set state of the calling component

Facts:
- The first render never resets, so a dialog mounted already open has to start from correct initial state
- A value with a new identity on every render resets endlessly

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/components/ui/CommandPicker.tsx`](../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/SaveAsModal.tsx`](../components/ui/SaveAsModal.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/composer/CompletionMenu.tsx`](../features/conversation/composer/CompletionMenu.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](../features/editor/architecture/ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](../features/editor/architecture/useArchitectureView.ts.md)
- [`src/frontend/features/editor/architecture/useRemoveFromViewOffer.ts`](../features/editor/architecture/useRemoveFromViewOffer.ts.md)
- [`src/frontend/features/editor/useEditorView.ts`](../features/editor/useEditorView.ts.md)
- [`src/frontend/features/editor/useOcrStream.ts`](../features/editor/useOcrStream.ts.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](../features/navigation/FileMountPicker.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../features/pi/SessionInbox.tsx.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../features/projects/ProjectDashboard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useResetOnChange`](#interface-useResetOnChange) | function | ×14 | ×18 | Call `reset(value)` during render whenever `value` changes, the render-time alternative to an effect. | `src/frontend/hooks/useResetOnChange.ts:6-12` |
| [`useResetOnOpen`](#interface-useResetOnOpen) | function | ×5 | ×5 | Call `reset()` during render each time `open` turns true. | `src/frontend/hooks/useResetOnChange.ts:15-17` |

<a id="interface-useResetOnChange"></a>

**`useResetOnChange`** · `src/frontend/hooks/useResetOnChange.ts:6-12` · function · ×14 files · ×18 uses

```ts
export function useResetOnChange<T>(value: T, reset: (value: T) => void): void
```

Call `reset(value)` during render whenever `value` changes, the render-time alternative to an effect.

<a id="interface-useResetOnOpen"></a>

**`useResetOnOpen`** · `src/frontend/hooks/useResetOnChange.ts:15-17` · function · ×5 files · ×5 uses

```ts
export function useResetOnOpen(open: boolean, reset: () => void): void
```

Call `reset()` during render each time `open` turns true.

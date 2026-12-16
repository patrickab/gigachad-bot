# `src/frontend/contexts/tabWorkingDirectory.ts`

?

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](TabContext.tsx.md)

## Imported by

- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../features/factory/TaskView.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../features/pi/PiTab.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../features/workbench/NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../features/workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTabWorkingDirectory`](#interface-useTabWorkingDirectory) | function | ×5 | ×5 | Make `directory` the enclosing tab's working directory while the calling surface is mounted (the Pi session's cwd, a… | `src/frontend/contexts/tabWorkingDirectory.ts:34-44` |
| [`tabWorkingDirectory`](#interface-tabWorkingDirectory) | function | ×1 | ×1 | The working directory of tab `tabId`: the folder of the project its surface shows, undefined when it shows none. Read… | `src/frontend/contexts/tabWorkingDirectory.ts:19-21` |
| [`useWorkingDirectory`](#interface-useWorkingDirectory) | function | ×1 | ×1 | The working directory of tab `tabId` for rendering: re-renders when it changes, undefined without a tab or a claim. | `src/frontend/contexts/tabWorkingDirectory.ts:24-27` |

<a id="interface-useTabWorkingDirectory"></a>

**`useTabWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:34-44` · function · ×5 files · ×5 uses

```ts
export function useTabWorkingDirectory(directory: string | null | undefined): void
```

Make `directory` the enclosing tab's working directory while the calling surface is mounted (the Pi session's cwd, a factory task's worktree, a workbench file's folder).

- Null or empty claims nothing. Outside a tab it does nothing

<a id="interface-tabWorkingDirectory"></a>

**`tabWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function tabWorkingDirectory(tabId: string): string | undefined
```

The working directory of tab `tabId`: the folder of the project its surface shows, undefined when it shows none. Read when needed.

<a id="interface-useWorkingDirectory"></a>

**`useWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:24-27` · function · ×1 files · ×1 uses

```ts
export function useWorkingDirectory(tabId: string | null): string | undefined
```

The working directory of tab `tabId` for rendering: re-renders when it changes, undefined without a tab or a claim.

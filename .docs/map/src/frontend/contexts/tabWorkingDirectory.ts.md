# `src/frontend/contexts/tabWorkingDirectory.ts`

Records which folder each tab is working in, as claimed by the surface the tab shows.

An agent session, factory task or workbench file belongs to a folder. The surface showing it claims that folder for its tab while mounted, so other parts of the app can ask where the tab is working.

Consumes:
- The enclosing tab's id

Provides:
- A tab's working directory, read on demand or as a value that re-renders
- A claim that lasts as long as the claiming surface is mounted

Invariants:
- Only a surface inside a tab can claim: the claim deliberately ignores the chrome's tab

State:
- A module-level map from tab id to folder, lost on reload

Facts:
- Unmounting clears the entry only when it still holds the folder that was claimed, so a newer claim survives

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
| [`useTabWorkingDirectory`](#interface-useTabWorkingDirectory) | function | ×5 | ×5 | Makes `directory` the enclosing tab's working directory while the caller is mounted; nothing outside a tab. | `src/frontend/contexts/tabWorkingDirectory.ts:30-39` |
| [`tabWorkingDirectory`](#interface-tabWorkingDirectory) | function | ×1 | ×1 |  | `src/frontend/contexts/tabWorkingDirectory.ts:19-21` |
| [`useWorkingDirectory`](#interface-useWorkingDirectory) | function | ×1 | ×1 | `tabWorkingDirectory` that re-renders when it changes. | `src/frontend/contexts/tabWorkingDirectory.ts:24-27` |

<a id="interface-useTabWorkingDirectory"></a>

**`useTabWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:30-39` · function · ×5 files · ×5 uses

```ts
export function useTabWorkingDirectory(directory: string | null | undefined): void
```

Makes `directory` the enclosing tab's working directory while the caller is mounted; nothing outside a tab.

<a id="interface-tabWorkingDirectory"></a>

**`tabWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function tabWorkingDirectory(tabId: string): string | undefined
```

<a id="interface-useWorkingDirectory"></a>

**`useWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:24-27` · function · ×1 files · ×1 uses

```ts
export function useWorkingDirectory(tabId: string | null): string | undefined
```

`tabWorkingDirectory` that re-renders when it changes.

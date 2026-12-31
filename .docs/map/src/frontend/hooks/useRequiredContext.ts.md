# `src/frontend/hooks/useRequiredContext.ts`

React hook that reads a context and throws a clear message when its provider is missing

Consumes:
- Contexts whose default value is null, which is what marks a missing provider

Provides:
- A context value that is never null

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../features/navigation/SidebarContext.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useRequiredContext`](#interface-useRequiredContext) | function | ×7 | ×8 | Throws `message` when used outside the provider. | `src/frontend/hooks/useRequiredContext.ts:7-11` |

<a id="interface-useRequiredContext"></a>

**`useRequiredContext`** · `src/frontend/hooks/useRequiredContext.ts:7-11` · function · ×7 files · ×8 uses

```ts
export function useRequiredContext<T>(context: Context<T | null>, message: string): T
```

Throws `message` when used outside the provider.

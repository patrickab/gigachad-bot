# `src/frontend/hooks/useRequiredContext.ts`

React hook that reads a context and throws a clear message when its provider is missing

Consumes:
- Contexts whose default value is null, which is what marks a missing provider

Provides:
- A context value that is never null

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/contexts/ProjectContext.tsx`](../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/memory/MemoryViewerContext.tsx`](../features/memory/MemoryViewerContext.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/schedules/ScheduleViewerContext.tsx`](../features/schedules/ScheduleViewerContext.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useRequiredContext`](#interface-useRequiredContext) | function | ×8 | ×9 | Value of `context`, throwing `message` when used outside its provider. | `src/frontend/hooks/useRequiredContext.ts:6-10` |

<a id="interface-useRequiredContext"></a>

**`useRequiredContext`** · `src/frontend/hooks/useRequiredContext.ts:6-10` · function · ×8 files · ×9 uses

```ts
export function useRequiredContext<T>(context: Context<T | null>, message: string): T
```

Value of `context`, throwing `message` when used outside its provider.

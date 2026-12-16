# `src/frontend/features/navigation/useWorkspaceSwitch.ts`

?

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imported by

- [`src/frontend/features/navigation/TabManager.tsx`](TabManager.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WORKSPACE_SWITCH_MS`](#interface-WORKSPACE_SWITCH_MS) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/useWorkspaceSwitch.ts:5` |
| [`useWorkspaceSwitch`](#interface-useWorkspaceSwitch) | function | ×1 | ×1 | Which tab is frontmost and which one dissolves out behind it; reduced motion skips the dissolve. | `src/frontend/features/navigation/useWorkspaceSwitch.ts:18-50` |

<a id="interface-WORKSPACE_SWITCH_MS"></a>

**`WORKSPACE_SWITCH_MS`** · `src/frontend/features/navigation/useWorkspaceSwitch.ts:5` · constant · ×1 files · ×1 uses

```ts
export const WORKSPACE_SWITCH_MS
```

<a id="interface-useWorkspaceSwitch"></a>

**`useWorkspaceSwitch`** · `src/frontend/features/navigation/useWorkspaceSwitch.ts:18-50` · function · ×1 files · ×1 uses

```ts
export function useWorkspaceSwitch(initialTab: string)
```

Which tab is frontmost and which one dissolves out behind it; reduced motion skips the dissolve.

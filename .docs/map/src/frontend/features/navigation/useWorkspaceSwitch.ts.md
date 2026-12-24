# `src/frontend/features/navigation/useWorkspaceSwitch.ts`

Tracks which tab is in front and keeps the previous one visible while the two cross-fade.

Consumes:
- The CSS animation named `workspace-dissolve-in`, whose end finishes the switch
- The system's reduced motion preference

Provides:
- Each tab's phase (idle, incoming or outgoing) and whether it has to be displayed
- The switch duration, which the tab stack passes to its styles

Invariants:
- Renaming the CSS animation breaks the end of the switch: the outgoing tab would stay displayed

State:
- The front tab and the one fading out behind it

Facts:
- Reduced motion switches at once, and is assumed on the server and where `matchMedia` is missing
- If reduced motion turns on during a fade, a timer clears the outgoing tab, since the animation's end is not relied on then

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

# `src/frontend/features/navigation/useWorkspaceSwitch.ts`

Keeps the previous tab visible while the tab coming to the front cross-fades over it.

Consumes:
- The id of the tab in front, owned by the caller
- The CSS animation named `workspace-dissolve-in`, whose end finishes the switch
- The system's reduced motion preference

Provides:
- Each tab's phase (idle, incoming or outgoing) and whether it has to be displayed
- The switch duration, which the tab stack passes to its styles

Invariants:
- Renaming the CSS animation breaks the end of the switch: the outgoing tab would stay displayed

State:
- The tab fading in and the one fading out behind it

Facts:
- The switch is set during rendering, so the fade begins in the commit that brings the tab to the front
- Reduced motion switches at once, and is assumed on the server
- If reduced motion turns on during a fade, the outgoing tab is cleared on the next render, without the animation's end

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/TabManager.tsx`](TabManager.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WORKSPACE_SWITCH_MS`](#interface-WORKSPACE_SWITCH_MS) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/useWorkspaceSwitch.ts:7` |
| [`useWorkspaceSwitch`](#interface-useWorkspaceSwitch) | function | ×1 | ×1 | How the tab `activeId` dissolves in over the one in front before it. Reduced motion skips the dissolve. | `src/frontend/features/navigation/useWorkspaceSwitch.ts:16-35` |

<a id="interface-WORKSPACE_SWITCH_MS"></a>

**`WORKSPACE_SWITCH_MS`** · `src/frontend/features/navigation/useWorkspaceSwitch.ts:7` · constant · ×1 files · ×1 uses

```ts
export const WORKSPACE_SWITCH_MS
```

<a id="interface-useWorkspaceSwitch"></a>

**`useWorkspaceSwitch`** · `src/frontend/features/navigation/useWorkspaceSwitch.ts:16-35` · function · ×1 files · ×1 uses

```ts
export function useWorkspaceSwitch(activeId: string)
```

How the tab `activeId` dissolves in over the one in front before it. Reduced motion skips the dissolve.

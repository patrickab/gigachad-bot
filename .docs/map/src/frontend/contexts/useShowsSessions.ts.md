# `src/frontend/contexts/useShowsSessions.ts`

Whether the sidebar's projects list their chats, agents and worktrees.

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](SettingsContext.tsx.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/features/navigation/SidebarBody.tsx`](../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../features/settings/SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useShowsSessions`](#interface-useShowsSessions) | function | ×2 | ×2 | Until the user chose, they show unless the Neovim editor is on: its users open sessions with the pickers. | `src/frontend/contexts/useShowsSessions.ts:8-12` |

<a id="interface-useShowsSessions"></a>

**`useShowsSessions`** · `src/frontend/contexts/useShowsSessions.ts:8-12` · function · ×2 files · ×2 uses

```ts
export function useShowsSessions(): [boolean, (isShown: boolean) => void]
```

Until the user chose, they show unless the Neovim editor is on: its users open sessions with the pickers.

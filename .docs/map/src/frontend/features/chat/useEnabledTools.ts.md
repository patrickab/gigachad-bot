# `src/frontend/features/chat/useEnabledTools.ts`

Keeps which tools the model may call in each tab's chat, starting new chats with the user's last choice.

Consumes:
- The server's list of offered chat tools
- The user's saved tool choice in the user settings

Provides:
- The offered and the enabled tools of the enclosing tab's chat, and toggling one
- Seeding a tab's tools when its chat starts

State:
- Enabled tools in the tab's `config.tools`, the last choice in the user setting `enabled_tools`

Facts:
- `config.tools` is seeded only once the user settings and the offered tools are settled (a failed read counts); until then it is null unless the user toggles a tool
- `TabManager`'s `showChat` resets `config.tools` to null when another chat opens in the tab, so it is seeded again

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/tools.ts`](tools.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/ToolsMenu.tsx`](ToolsMenu.tsx.md)
- [`src/frontend/features/chat/useChatTurns.ts`](useChatTurns.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useEnabledTools`](#interface-useEnabledTools) | function | ×3 | ×3 | The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's. | `src/frontend/features/chat/useEnabledTools.ts:73-96` |
| [`useSeedEnabledTools`](#interface-useSeedEnabledTools) | function | ×1 | ×1 | Keep in the enclosing tab the tools its chat starts with, once the saved choice is known. | `src/frontend/features/chat/useEnabledTools.ts:60-70` |

<a id="interface-useEnabledTools"></a>

**`useEnabledTools`** · `src/frontend/features/chat/useEnabledTools.ts:73-96` · function · ×3 files · ×3 uses

```ts
export function useEnabledTools(): EnabledToolsState
```

The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's.

<a id="interface-useSeedEnabledTools"></a>

**`useSeedEnabledTools`** · `src/frontend/features/chat/useEnabledTools.ts:60-70` · function · ×1 files · ×1 uses

```ts
export function useSeedEnabledTools(): void
```

Keep in the enclosing tab the tools its chat starts with, once the saved choice is known.

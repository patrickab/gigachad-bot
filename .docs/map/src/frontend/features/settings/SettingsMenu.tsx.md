# `src/frontend/features/settings/SettingsMenu.tsx`

The settings menu in the sidebar: system prompt, web search guidance, theme, display switches and host actions.

Consumes:
- The current tab's configuration for the chat's system prompt, changed through the owner's callback
- Whether the web search section shows, from the owner
- Per-user settings for the glass look, the animated background, image downscaling, and web search domain filter and instructions
- The device setting whether the sidebar's projects list their chats and agents
- What the backend reports about host access and Neovim, through the settings context

Provides:
- Starting a redeploy of the app, for logins with host access
- Asking the owner to open the prompt editor and, with host access, the windows listed in `LazySettings.ts` (store, gigachad network, passkeys and secrets)
- With host access, entering the sidebar tools listed under settings

Invariants:
- The Neovim and host-access rows appear only once the backend has reported them; server address and dev mode appear only in the desktop app

Facts:
- Only the system prompt choice belongs to the tab's config; downscaling and the search fields are stored per user and apply to every chat
- A search text field stores on blur and also when it unmounts, since a field that Escape removes gets no blur
- The domain filter and system instructions reach only the chat's web search tool (`src/lib/assistant/chat_tools.py`)
- Once started, the redeploy button stays disabled for as long as the component lives

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Field.tsx`](../../components/ui/Field.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../components/ui/Switch.tsx.md)
- [`src/frontend/components/ui/controlClasses.ts`](../../components/ui/controlClasses.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/useShowsSessions.ts`](../../contexts/useShowsSessions.ts.md)
- [`src/frontend/features/settings/LazySettings.ts`](LazySettings.ts.md)
- [`src/frontend/features/settings/ServerAddress.tsx`](ServerAddress.tsx.md)
- [`src/frontend/features/settings/ThemeSection.tsx`](ThemeSection.tsx.md)
- [`src/frontend/features/settings/ThemeToggle.tsx`](ThemeToggle.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SettingsMenu`](#interface-SettingsMenu) | function | ×1 | ×1 |  | `src/frontend/features/settings/SettingsMenu.tsx:115-248` |

<a id="interface-SettingsMenu"></a>

**`SettingsMenu`** · `src/frontend/features/settings/SettingsMenu.tsx:115-248` · function · ×1 files · ×1 uses

```tsx
export function SettingsMenu({
  prompts,
  config,
  onConfigChange,
  onOpenWindow,
  searchEnabled,
}: SettingsMenuProps)
```

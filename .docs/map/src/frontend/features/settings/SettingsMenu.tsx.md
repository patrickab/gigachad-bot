# `src/frontend/features/settings/SettingsMenu.tsx`

The settings menu in the sidebar: system prompt, Deep Research and web search options, display switches, host actions.

Consumes:
- The current tab's configuration (system prompt, research and search options, image downscaling), changed through the owner's callback
- Which of Deep Research and web search the front tab's chat has enabled, from the owner
- Per-user settings for the glass look and the animated background
- What the backend reports about host access and Neovim, through the settings context
- The picker groups of the model catalog, flattened for the Deep Research model selects

Provides:
- Starting a redeploy of the app, for logins with host access
- The ways into the prompt editor and, with host access, the store and the gigachad network window
- Deep Research model selects that offer served models only

Invariants:
- The Neovim and host-access rows appear only once the backend has reported them; server address and dev mode appear only in the desktop app
- The Deep Research and Web Search sections each show only while their own tool is enabled

Facts:
- Prompt choice, research and search options and image downscaling belong to the tab's config, not to the stored user settings; glass, animated background and Neovim are user settings
- The domain filter and system instructions belong to web search: the backend's Deep Research tool does not read them
- Once started, the redeploy button stays disabled for as long as the component lives

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Field.tsx`](../../components/ui/Field.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../components/ui/Switch.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/settings/ParamSlider.tsx`](ParamSlider.tsx.md)
- [`src/frontend/features/settings/ServerAddress.tsx`](ServerAddress.tsx.md)
- [`src/frontend/features/settings/ThemeSection.tsx`](ThemeSection.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SettingsMenu`](#interface-SettingsMenu) | function | ×1 | ×1 |  | `src/frontend/features/settings/SettingsMenu.tsx:77-314` |

<a id="interface-SettingsMenu"></a>

**`SettingsMenu`** · `src/frontend/features/settings/SettingsMenu.tsx:77-314` · function · ×1 files · ×1 uses

```tsx
export function SettingsMenu({
  prompts,
  config,
  onConfigChange,
  onEditPrompts,
  onOpenStore,
  onOpenMachines,
  models,
  researchEnabled,
  searchEnabled,
}: SettingsMenuProps)
```

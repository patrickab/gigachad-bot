# `src/frontend/contexts/SettingsContext.tsx`

Provides app-wide settings: defaults for new tabs, the OCR model, the Neovim editor choice and host access.

Combines the backend's config with the user's saved settings, which it loads when the app starts. Components ask it whether a feature is available to this login instead of reading the config themselves.

Consumes:
- The shared backend config: vision model, Neovim availability, host access
- Per-user settings: last model, Neovim preference, animated background

Provides:
- The shape of a tab's chat config and the configuration every new tab starts from
- Whether Neovim is available and whether it is the user's choice
- Whether this login may use host-only features such as the factory: false until the config says so
- Whether the config has refused host access, for views that show host-only parts until then so that these do not appear late

Invariants:
- No model name is hardcoded: a new tab's model is the user's last used one, blank until known
- Neovim is available only when the backend says so; the preference alone never enables it
- A tab's `tools` start as null, filled only once the user's settings are loaded (`useEnabledTools.ts`)

Facts:
- The host access hooks read the shared config resource without loading it: the provider or another reader has to load it
- The Neovim hook answers "unavailable" outside the provider, only the full settings hook throws
- The animated background is null until a value is known, from this browser's cached copy or the server, so an effect whose off setting is cached here does not start

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imports

- [`src/frontend/hooks/useRequiredContext.ts`](../hooks/useRequiredContext.ts.md)
- [`src/frontend/hooks/useResource.ts`](../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](../app/_components/App.tsx.md)
- [`src/frontend/app/_components/AppChrome.tsx`](../app/_components/AppChrome.tsx.md)
- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](TabContext.tsx.md)
- [`src/frontend/contexts/useShowsSessions.ts`](useShowsSessions.ts.md)
- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../features/ambient/AmbientBackdrop.tsx.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/conversation/composer/ComposerControls.tsx`](../features/conversation/composer/ComposerControls.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingAttach.tsx`](../features/conversation/composer/DrawingAttach.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../features/conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](../features/editor/diff/DiffViewer.tsx.md)
- [`src/frontend/features/editor/openDocuments.ts`](../features/editor/openDocuments.ts.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](../features/mobile/files/DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../features/mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchTabs.tsx`](../features/mobile/workbench/WorkbenchTabs.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/tabs.ts`](../features/navigation/tabs.ts.md)
- [`src/frontend/features/pi/AgentPicker.tsx`](../features/pi/AgentPicker.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../features/pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](../features/pi/repo-map/RepoMapSidebar.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../features/settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../features/settings/SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useHostAccess`](#interface-useHostAccess) | function | ×16 | ×15 | False until the backend config says otherwise. | `src/frontend/contexts/SettingsContext.tsx:58-60` |
| [`useNeovimSetting`](#interface-useNeovimSetting) | function | ×7 | ×7 | Unavailable outside a `SettingsProvider`. | `src/frontend/contexts/SettingsContext.tsx:48-50` |
| [`useIsHostAccessDenied`](#interface-useIsHostAccessDenied) | function | ×6 | ×8 | For views that show host-only parts until the backend config refuses them, so that these do not appear late. | `src/frontend/contexts/SettingsContext.tsx:63-65` |
| [`TabConfig`](#interface-TabConfig) | interface | ×5 | ×8 |  | `src/frontend/contexts/SettingsContext.tsx:10-16` |
| [`DEFAULT_TAB_CONFIG`](#interface-DEFAULT_TAB_CONFIG) | constant | ×2 | ×3 | The blank model is filled with the user's last used one: never name a model here | `src/frontend/contexts/SettingsContext.tsx:19-24` |
| [`useAnimatedBackground`](#interface-useAnimatedBackground) | function | ×2 | ×2 | Null while the setting is not yet known. | `src/frontend/contexts/SettingsContext.tsx:68-71` |
| [`useSettings`](#interface-useSettings) | function | ×2 | ×2 |  | `src/frontend/contexts/SettingsContext.tsx:43-45` |
| [`NeovimSetting`](#interface-NeovimSetting) | interface | ×1 | ×1 |  | `src/frontend/contexts/SettingsContext.tsx:26-31` |
| [`SettingsProvider`](#interface-SettingsProvider) | function | ×1 | ×2 |  | `src/frontend/contexts/SettingsContext.tsx:73-94` |

<a id="interface-useHostAccess"></a>

**`useHostAccess`** · `src/frontend/contexts/SettingsContext.tsx:58-60` · function · ×16 files · ×15 uses

```tsx
export function useHostAccess(): boolean
```

False until the backend config says otherwise.

<a id="interface-useNeovimSetting"></a>

**`useNeovimSetting`** · `src/frontend/contexts/SettingsContext.tsx:48-50` · function · ×7 files · ×7 uses

```tsx
export function useNeovimSetting(): NeovimSetting
```

Unavailable outside a `SettingsProvider`.

<a id="interface-useIsHostAccessDenied"></a>

**`useIsHostAccessDenied`** · `src/frontend/contexts/SettingsContext.tsx:63-65` · function · ×6 files · ×8 uses

```tsx
export function useIsHostAccessDenied(): boolean
```

For views that show host-only parts until the backend config refuses them, so that these do not appear late.

<a id="interface-TabConfig"></a>

**`TabConfig`** · `src/frontend/contexts/SettingsContext.tsx:10-16` · interface · ×5 files · ×8 uses

```tsx
export interface TabConfig
```

<a id="interface-DEFAULT_TAB_CONFIG"></a>

**`DEFAULT_TAB_CONFIG`** · `src/frontend/contexts/SettingsContext.tsx:19-24` · constant · ×2 files · ×3 uses

```tsx
export const DEFAULT_TAB_CONFIG: TabConfig
```

The blank model is filled with the user's last used one: never name a model here

<a id="interface-useAnimatedBackground"></a>

**`useAnimatedBackground`** · `src/frontend/contexts/SettingsContext.tsx:68-71` · function · ×2 files · ×2 uses

```tsx
export function useAnimatedBackground(): boolean | null
```

Null while the setting is not yet known.

<a id="interface-useSettings"></a>

**`useSettings`** · `src/frontend/contexts/SettingsContext.tsx:43-45` · function · ×2 files · ×2 uses

```tsx
export function useSettings(): SettingsValue
```

<a id="interface-NeovimSetting"></a>

**`NeovimSetting`** · `src/frontend/contexts/SettingsContext.tsx:26-31` · interface · ×1 files · ×1 uses

```tsx
export interface NeovimSetting
```

<a id="interface-SettingsProvider"></a>

**`SettingsProvider`** · `src/frontend/contexts/SettingsContext.tsx:73-94` · function · ×1 files · ×2 uses

```tsx
export function SettingsProvider({ children }: { children: ReactNode })
```

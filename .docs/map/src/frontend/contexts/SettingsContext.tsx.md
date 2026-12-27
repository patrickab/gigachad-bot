# `src/frontend/contexts/SettingsContext.tsx`

Provides app-wide settings: defaults for new tabs, the OCR model, the Neovim editor choice and host access.

Combines the backend's config with the user's saved settings, which it loads when the app starts. Components ask it whether a feature is available to this login instead of reading the config themselves.

Consumes:
- The shared backend config: vision model, Neovim availability, host access
- Per-user settings: last model, Neovim preference, animated background
- The platform's feature list, which decides whether Neovim can be hosted at all

Provides:
- The shape of a tab's chat config and the configuration every new tab starts from
- Whether Neovim is available and whether it is the user's choice
- Whether this login may use host-only features such as the factory

Invariants:
- No model name is hardcoded: a new tab's model is the user's last used one, blank until known
- Neovim needs both the platform's support and the backend's permission; the preference alone never enables it
- A tab's `tools` start as null, filled only once the user's settings are loaded (`useEnabledTools.ts`)

Facts:
- The Neovim and host access hooks answer "unavailable" outside the provider, only the full settings hook throws
- The animated background is null until a value is known, from this browser's cached copy or the server, so an effect whose off setting is cached here does not start

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imports

- [`src/frontend/hooks/useRequiredContext.ts`](../hooks/useRequiredContext.ts.md)
- [`src/frontend/hooks/useResource.ts`](../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/platform/index.ts`](../lib/platform/index.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](../app/_components/App.tsx.md)
- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](TabContext.tsx.md)
- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../features/ambient/AmbientBackdrop.tsx.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/conversation/composer/ComposerControls.tsx`](../features/conversation/composer/ComposerControls.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingAttach.tsx`](../features/conversation/composer/DrawingAttach.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../features/conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](../features/editor/diff/DiffViewer.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/tabs.ts`](../features/navigation/tabs.ts.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/pi/AgentPicker.tsx`](../features/pi/AgentPicker.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../features/pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../features/settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../features/workbench/NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../features/workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useHostAccess`](#interface-useHostAccess) | function | ×14 | ×13 | Whether this login has host access, false outside a `SettingsProvider`. | `src/frontend/contexts/SettingsContext.tsx:67-69` |
| [`useNeovimSetting`](#interface-useNeovimSetting) | function | ×9 | ×9 | Neovim editor setting, unavailable outside a `SettingsProvider`. | `src/frontend/contexts/SettingsContext.tsx:62-64` |
| [`TabConfig`](#interface-TabConfig) | interface | ×5 | ×8 |  | `src/frontend/contexts/SettingsContext.tsx:13-22` |
| [`DEFAULT_TAB_CONFIG`](#interface-DEFAULT_TAB_CONFIG) | constant | ×2 | ×3 | Selected model starts blank and is seeded from the user's most recently used model (`last_model`) by… | `src/frontend/contexts/SettingsContext.tsx:26-34` |
| [`useAnimatedBackground`](#interface-useAnimatedBackground) | function | ×2 | ×2 | The user's animated background setting, null until a value is known (first visit of a browser, before the load answers). | `src/frontend/contexts/SettingsContext.tsx:72-75` |
| [`useSettings`](#interface-useSettings) | function | ×2 | ×2 |  | `src/frontend/contexts/SettingsContext.tsx:57-59` |
| [`NeovimSetting`](#interface-NeovimSetting) | interface | ×1 | ×1 |  | `src/frontend/contexts/SettingsContext.tsx:36-42` |
| [`SettingsProvider`](#interface-SettingsProvider) | function | ×1 | ×2 | Owns the defaults new tabs inherit, derived from the shared backend config. | `src/frontend/contexts/SettingsContext.tsx:78-100` |

<a id="interface-useHostAccess"></a>

**`useHostAccess`** · `src/frontend/contexts/SettingsContext.tsx:67-69` · function · ×14 files · ×13 uses

```tsx
export function useHostAccess(): boolean
```

Whether this login has host access, false outside a `SettingsProvider`.

<a id="interface-useNeovimSetting"></a>

**`useNeovimSetting`** · `src/frontend/contexts/SettingsContext.tsx:62-64` · function · ×9 files · ×9 uses

```tsx
export function useNeovimSetting(): NeovimSetting
```

Neovim editor setting, unavailable outside a `SettingsProvider`.

<a id="interface-TabConfig"></a>

**`TabConfig`** · `src/frontend/contexts/SettingsContext.tsx:13-22` · interface · ×5 files · ×8 uses

```tsx
export interface TabConfig
```

<a id="interface-DEFAULT_TAB_CONFIG"></a>

**`DEFAULT_TAB_CONFIG`** · `src/frontend/contexts/SettingsContext.tsx:26-34` · constant · ×2 files · ×3 uses

```tsx
export const DEFAULT_TAB_CONFIG: TabConfig
```

Selected model starts blank and is seeded from the user's most recently used model (`last_model`)
by `SettingsProvider`. Never hardcode a model name here.

<a id="interface-useAnimatedBackground"></a>

**`useAnimatedBackground`** · `src/frontend/contexts/SettingsContext.tsx:72-75` · function · ×2 files · ×2 uses

```tsx
export function useAnimatedBackground(): boolean | null
```

The user's animated background setting, null until a value is known (first visit of a browser, before the load answers).

<a id="interface-useSettings"></a>

**`useSettings`** · `src/frontend/contexts/SettingsContext.tsx:57-59` · function · ×2 files · ×2 uses

```tsx
export function useSettings(): SettingsValue
```

<a id="interface-NeovimSetting"></a>

**`NeovimSetting`** · `src/frontend/contexts/SettingsContext.tsx:36-42` · interface · ×1 files · ×1 uses

```tsx
export interface NeovimSetting
```

<a id="interface-SettingsProvider"></a>

**`SettingsProvider`** · `src/frontend/contexts/SettingsContext.tsx:78-100` · function · ×1 files · ×2 uses

```tsx
export function SettingsProvider({ children }: { children: ReactNode })
```

Owns the defaults new tabs inherit, derived from the shared backend config.

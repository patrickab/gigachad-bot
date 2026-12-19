# `src/frontend/contexts/SettingsContext.tsx`

App-wide settings: tab defaults from the backend config, the Neovim editor setting, host access and per-user toggles.

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imports

- [`src/frontend/hooks/useRequiredContext.ts`](../hooks/useRequiredContext.ts.md)
- [`src/frontend/hooks/useResource.ts`](../hooks/useResource.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/config.ts`](../lib/backend/config.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../lib/backend/resources.ts.md)
- [`src/frontend/lib/platform/index.ts`](../lib/platform/index.ts.md)
- [`src/frontend/lib/storage.ts`](../lib/storage.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](../app/_components/App.tsx.md)
- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](TabContext.tsx.md)
- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../features/ambient/AmbientBackdrop.tsx.md)
- [`src/frontend/features/chat/EnabledToolsContext.tsx`](../features/chat/EnabledToolsContext.tsx.md)
- [`src/frontend/features/chat/composer/ComposerControls.tsx`](../features/chat/composer/ComposerControls.tsx.md)
- [`src/frontend/features/chat/composer/DrawingAttach.tsx`](../features/chat/composer/DrawingAttach.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentPreview.tsx`](../features/chat/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](../features/editor/diff/DiffViewer.tsx.md)
- [`src/frontend/features/learn/LearnProvider.tsx`](../features/learn/LearnProvider.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/tabs.ts`](../features/navigation/tabs.ts.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../features/workbench/NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../features/workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useHostAccess`](#interface-useHostAccess) | function | ×9 | ×9 | Whether this login has host access, false outside a `SettingsProvider`. | `src/frontend/contexts/SettingsContext.tsx:88-90` |
| [`useNeovimSetting`](#interface-useNeovimSetting) | function | ×9 | ×9 | Neovim editor setting, unavailable outside a `SettingsProvider`. | `src/frontend/contexts/SettingsContext.tsx:83-85` |
| [`TabConfig`](#interface-TabConfig) | interface | ×5 | ×8 |  | `src/frontend/contexts/SettingsContext.tsx:15-29` |
| [`useSettings`](#interface-useSettings) | function | ×3 | ×3 |  | `src/frontend/contexts/SettingsContext.tsx:78-80` |
| [`DEFAULT_TAB_CONFIG`](#interface-DEFAULT_TAB_CONFIG) | constant | ×2 | ×3 | Selected model starts blank and is seeded from the backend's default chat model by `SettingsProvider`. Never hardcode a… | `src/frontend/contexts/SettingsContext.tsx:33-47` |
| [`useAnimatedBackground`](#interface-useAnimatedBackground) | function | ×2 | ×2 | The user's animated background setting, null outside a `SettingsProvider` and until it loaded. | `src/frontend/contexts/SettingsContext.tsx:93-95` |
| [`NeovimSetting`](#interface-NeovimSetting) | interface | ×1 | ×1 |  | `src/frontend/contexts/SettingsContext.tsx:49-55` |
| [`SettingsProvider`](#interface-SettingsProvider) | function | ×1 | ×2 | Owns the defaults new tabs inherit, derived from the shared backend config. | `src/frontend/contexts/SettingsContext.tsx:113-161` |
| [`usePiAutoResume`](#interface-usePiAutoResume) | function | ×1 | ×1 | pi-host's auto-resume setting and its setter, null outside a `SettingsProvider` and until it loaded. | `src/frontend/contexts/SettingsContext.tsx:98-101` |
| [`useSetAnimatedBackground`](#interface-useSetAnimatedBackground) | function | ×1 | ×1 | Stores the animated background setting, a no-op outside a `SettingsProvider`. | `src/frontend/contexts/SettingsContext.tsx:104-106` |

<a id="interface-useHostAccess"></a>

**`useHostAccess`** · `src/frontend/contexts/SettingsContext.tsx:88-90` · function · ×9 files · ×9 uses

```tsx
export function useHostAccess(): boolean
```

Whether this login has host access, false outside a `SettingsProvider`.

<a id="interface-useNeovimSetting"></a>

**`useNeovimSetting`** · `src/frontend/contexts/SettingsContext.tsx:83-85` · function · ×9 files · ×9 uses

```tsx
export function useNeovimSetting(): NeovimSetting
```

Neovim editor setting, unavailable outside a `SettingsProvider`.

<a id="interface-TabConfig"></a>

**`TabConfig`** · `src/frontend/contexts/SettingsContext.tsx:15-29` · interface · ×5 files · ×8 uses

```tsx
export interface TabConfig
```

<a id="interface-useSettings"></a>

**`useSettings`** · `src/frontend/contexts/SettingsContext.tsx:78-80` · function · ×3 files · ×3 uses

```tsx
export function useSettings(): SettingsValue
```

<a id="interface-DEFAULT_TAB_CONFIG"></a>

**`DEFAULT_TAB_CONFIG`** · `src/frontend/contexts/SettingsContext.tsx:33-47` · constant · ×2 files · ×3 uses

```tsx
export const DEFAULT_TAB_CONFIG: TabConfig
```

Selected model starts blank and is seeded from the backend's default chat model
by `SettingsProvider`. Never hardcode a model name here.

<a id="interface-useAnimatedBackground"></a>

**`useAnimatedBackground`** · `src/frontend/contexts/SettingsContext.tsx:93-95` · function · ×2 files · ×2 uses

```tsx
export function useAnimatedBackground(): boolean | null
```

The user's animated background setting, null outside a `SettingsProvider` and until it loaded.

<a id="interface-NeovimSetting"></a>

**`NeovimSetting`** · `src/frontend/contexts/SettingsContext.tsx:49-55` · interface · ×1 files · ×1 uses

```tsx
export interface NeovimSetting
```

<a id="interface-SettingsProvider"></a>

**`SettingsProvider`** · `src/frontend/contexts/SettingsContext.tsx:113-161` · function · ×1 files · ×2 uses

```tsx
export function SettingsProvider({ children }: { children: ReactNode })
```

Owns the defaults new tabs inherit, derived from the shared backend config.

<a id="interface-usePiAutoResume"></a>

**`usePiAutoResume`** · `src/frontend/contexts/SettingsContext.tsx:98-101` · function · ×1 files · ×1 uses

```tsx
export function usePiAutoResume(): [boolean | null, (enabled: boolean) => void]
```

pi-host's auto-resume setting and its setter, null outside a `SettingsProvider` and until it loaded.

<a id="interface-useSetAnimatedBackground"></a>

**`useSetAnimatedBackground`** · `src/frontend/contexts/SettingsContext.tsx:104-106` · function · ×1 files · ×1 uses

```tsx
export function useSetAnimatedBackground(): (enabled: boolean) => void
```

Stores the animated background setting, a no-op outside a `SettingsProvider`.

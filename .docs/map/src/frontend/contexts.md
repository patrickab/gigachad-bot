# `src/frontend/contexts`

?

## Parent

- [`src/frontend/`](../frontend.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`HostScaleContext.ts`](contexts/HostScaleContext.ts.md)       | ? |
| [`ProjectContext.tsx`](contexts/ProjectContext.tsx.md)         | ? |
| [`SettingsContext.tsx`](contexts/SettingsContext.tsx.md)       | App-wide settings: tab defaults from the backend config, the Neovim editor setting, host access and per-user toggles. |
| [`StartupReadContext.tsx`](contexts/StartupReadContext.tsx.md) | ? |
| [`TabContext.tsx`](contexts/TabContext.tsx.md)                 | ? |
| [`UndoDeleteContext.tsx`](contexts/UndoDeleteContext.tsx.md)   | ? |
| [`tabWorkingDirectory.ts`](contexts/tabWorkingDirectory.ts.md) | ? |

## Imports from

- [`src/frontend/hooks/`](hooks.md)
- [`src/frontend/lib/`](lib.md)
- [`src/frontend/lib/backend/`](lib/backend.md)
- [`src/frontend/lib/backend/api/`](lib/backend/api.md)
- [`src/frontend/lib/domain/`](lib/domain.md)
- [`src/frontend/lib/platform/`](lib/platform.md)

## Imported by

- [`src/frontend/app/_components/`](app/_components.md)
- [`src/frontend/components/content/`](components/content.md)
- [`src/frontend/components/ui/`](components/ui.md)
- [`src/frontend/features/ambient/`](features/ambient.md)
- [`src/frontend/features/chat/`](features/chat.md)
- [`src/frontend/features/chat/composer/`](features/chat/composer.md)
- [`src/frontend/features/chat/preview/`](features/chat/preview.md)
- [`src/frontend/features/conversation/`](features/conversation.md)
- [`src/frontend/features/editor/`](features/editor.md)
- [`src/frontend/features/editor/architecture/`](features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](features/editor/canvas.md)
- [`src/frontend/features/editor/canvas/attachments/`](features/editor/canvas/attachments.md)
- [`src/frontend/features/editor/diff/`](features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](features/editor/pdf.md)
- [`src/frontend/features/factory/`](features/factory.md)
- [`src/frontend/features/learn/`](features/learn.md)
- [`src/frontend/features/memory/`](features/memory.md)
- [`src/frontend/features/navigation/`](features/navigation.md)
- [`src/frontend/features/pi/`](features/pi.md)
- [`src/frontend/features/projects/`](features/projects.md)
- [`src/frontend/features/settings/`](features/settings.md)
- [`src/frontend/features/workbench/`](features/workbench.md)
- [`src/frontend/hooks/`](hooks.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceItem`](contexts/TabContext.tsx.md#interface-WorkspaceItem) | interface | ×19 | ×29 |  | `src/frontend/contexts/TabContext.tsx:11-26` |
| [`useTab`](contexts/TabContext.tsx.md#interface-useTab) | function | ×16 | ×16 | The enclosing tab; in the app's chrome the tab in front. Throws outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:124-128` |
| [`useTabActive`](contexts/TabContext.tsx.md#interface-useTabActive) | function | ×12 | ×13 | Whether the enclosing tab is frontmost; true outside a tab. | `src/frontend/contexts/TabContext.tsx:131-133` |
| [`useUndoDelete`](contexts/UndoDeleteContext.tsx.md#interface-useUndoDelete) | function | ×12 | ×12 | The app's undoable-deletion API; must be rendered under `UndoDeleteProvider`. | `src/frontend/contexts/UndoDeleteContext.tsx:99-101` |
| [`useHostAccess`](contexts/SettingsContext.tsx.md#interface-useHostAccess) | function | ×9 | ×9 | Whether this login has host access, false outside a `SettingsProvider`. | `src/frontend/contexts/SettingsContext.tsx:88-90` |
| [`useNeovimSetting`](contexts/SettingsContext.tsx.md#interface-useNeovimSetting) | function | ×9 | ×9 | Neovim editor setting, unavailable outside a `SettingsProvider`. | `src/frontend/contexts/SettingsContext.tsx:83-85` |
| [`useDisplayName`](contexts/ProjectContext.tsx.md#interface-useDisplayName) | function | ×8 | ×8 | `(slug, path)` to the display name project `slug` gives its file `path`; none outside a ProjectProvider. | `src/frontend/contexts/ProjectContext.tsx:37-40` |
| [`Tab`](contexts/TabContext.tsx.md#interface-Tab) | interface | ×5 | ×48 |  | `src/frontend/contexts/TabContext.tsx:48-58` |
| [`shownItem`](contexts/TabContext.tsx.md#interface-shownItem) | function | ×5 | ×7 | The item the tab shows; null when it shows its chat (no item, or the item is hidden behind the chat). | `src/frontend/contexts/TabContext.tsx:61-63` |
| [`useTabWorkingDirectory`](contexts/tabWorkingDirectory.ts.md#interface-useTabWorkingDirectory) | function | ×5 | ×5 | Make `directory` the enclosing tab's working directory while the calling surface is mounted (the Pi session's cwd, a… | `src/frontend/contexts/tabWorkingDirectory.ts:34-44` |
| [`TabConfig`](contexts/SettingsContext.tsx.md#interface-TabConfig) | interface | ×4 | ×6 |  | `src/frontend/contexts/SettingsContext.tsx:15-29` |
| [`useProject`](contexts/ProjectContext.tsx.md#interface-useProject) | function | ×4 | ×4 |  | `src/frontend/contexts/ProjectContext.tsx:30-32` |
| [`useTabId`](contexts/TabContext.tsx.md#interface-useTabId) | function | ×4 | ×5 | Id of the enclosing tab, for the app's chrome the tab in front, null outside both. | `src/frontend/contexts/TabContext.tsx:136-138` |
| [`fileItem`](contexts/TabContext.tsx.md#interface-fileItem) | function | ×3 | ×3 | The item that shows the file `path`: in the workbench when it is available and the file is one of its kinds, else in… | `src/frontend/contexts/TabContext.tsx:44-46` |
| [`itemOf`](contexts/TabContext.tsx.md#interface-itemOf) | function | ×3 | ×5 | The tab's shown item when it is of `kind`, else null. | `src/frontend/contexts/TabContext.tsx:77-80` |
| [`piSessionOf`](contexts/TabContext.tsx.md#interface-piSessionOf) | function | ×3 | ×6 | The Pi session the tab shows, null on any other surface. | `src/frontend/contexts/TabContext.tsx:83-85` |
| [`scratchItem`](contexts/TabContext.tsx.md#interface-scratchItem) | function | ×3 | ×3 | A new unsaved canvas of `projectSlug`. | `src/frontend/contexts/TabContext.tsx:72-74` |
| [`showingItem`](contexts/TabContext.tsx.md#interface-showingItem) | function | ×3 | ×5 | Tab fields that show `item` on its surface, in its project. | `src/frontend/contexts/TabContext.tsx:88-90` |
| [`useRenameDocument`](contexts/ProjectContext.tsx.md#interface-useRenameDocument) | function | ×3 | ×3 | Rename `path` of project `slug` (a note when empty), read the projects again so every view shows the new name, and… | `src/frontend/contexts/ProjectContext.tsx:43-54` |
| [`useSettings`](contexts/SettingsContext.tsx.md#interface-useSettings) | function | ×3 | ×3 |  | `src/frontend/contexts/SettingsContext.tsx:78-80` |
| [`DEFAULT_TAB_CONFIG`](contexts/SettingsContext.tsx.md#interface-DEFAULT_TAB_CONFIG) | constant | ×2 | ×3 | Selected model starts blank and is seeded from the backend's default chat model by `SettingsProvider`. Never hardcode a… | `src/frontend/contexts/SettingsContext.tsx:33-47` |
| [`HostScaleContext`](contexts/HostScaleContext.ts.md#interface-HostScaleContext) | constant | ×2 | ×3 | Effective zoom of the canvas an embedded viewport sits in (1 outside a canvas). Renderers deep inside an attachment… | `src/frontend/contexts/HostScaleContext.ts:6` |
| [`TabPeekContext`](contexts/TabContext.tsx.md#interface-TabPeekContext) | constant | ×2 | ×3 | Id of the tab the tab picker previews, null while it previews none. | `src/frontend/contexts/TabContext.tsx:141` |
| [`newPiItem`](contexts/TabContext.tsx.md#interface-newPiItem) | function | ×2 | ×4 | A new Pi session in `directory`: any folder, its absolute path is the session's `repo`. | `src/frontend/contexts/TabContext.tsx:38-41` |
| [`tabSurface`](contexts/TabContext.tsx.md#interface-tabSurface) | function | ×2 | ×2 | The surface the tab shows: its shown item's, else "chat". | `src/frontend/contexts/TabContext.tsx:66-69` |
| [`useAnimatedBackground`](contexts/SettingsContext.tsx.md#interface-useAnimatedBackground) | function | ×2 | ×2 | The user's animated background setting, null outside a `SettingsProvider` and until it loaded. | `src/frontend/contexts/SettingsContext.tsx:93-95` |
| [`useTabValue`](contexts/TabContext.tsx.md#interface-useTabValue) | function | ×2 | ×2 | The enclosing tab, else in the app's chrome the tab in front: a tab never reads the chrome's context, so it never… | `src/frontend/contexts/TabContext.tsx:119-121` |
| [`AppSurface`](contexts/TabContext.tsx.md#interface-AppSurface) | type | ×1 | ×1 | Top-level workspace mode of a tab. | `src/frontend/contexts/TabContext.tsx:9` |
| [`ChromeTabContext`](contexts/TabContext.tsx.md#interface-ChromeTabContext) | constant | ×1 | ×2 | Its own context: React schedules every consumer under an outer provider of the same context, so one shared with the… | `src/frontend/contexts/TabContext.tsx:116` |
| [`NeovimSetting`](contexts/SettingsContext.tsx.md#interface-NeovimSetting) | interface | ×1 | ×1 |  | `src/frontend/contexts/SettingsContext.tsx:49-55` |
| [`ProjectProvider`](contexts/ProjectContext.tsx.md#interface-ProjectProvider) | function | ×1 | ×2 | Binds the project mutations to the shared project list. Which project a chat belongs to is the tab's `projectSlug`,… | `src/frontend/contexts/ProjectContext.tsx:57-91` |
| [`SettingsProvider`](contexts/SettingsContext.tsx.md#interface-SettingsProvider) | function | ×1 | ×2 | Owns the defaults new tabs inherit, derived from the shared backend config. | `src/frontend/contexts/SettingsContext.tsx:113-161` |
| [`StartupReadProvider`](contexts/StartupReadContext.tsx.md#interface-StartupReadProvider) | function | ×1 | ×2 | Surface failed startup reads without replacing or remounting the workspace. | `src/frontend/contexts/StartupReadContext.tsx:15-44` |
| [`TabActions`](contexts/TabContext.tsx.md#interface-TabActions) | interface | ×1 | ×1 | Actions bound to one tab; each is stable for the tab's lifetime. | `src/frontend/contexts/TabContext.tsx:93-104` |
| [`TabContext`](contexts/TabContext.tsx.md#interface-TabContext) | constant | ×1 | ×2 |  | `src/frontend/contexts/TabContext.tsx:112` |
| [`TabContextValue`](contexts/TabContext.tsx.md#interface-TabContextValue) | interface | ×1 | ×2 |  | `src/frontend/contexts/TabContext.tsx:106-110` |
| [`UndoDeleteProvider`](contexts/UndoDeleteContext.tsx.md#interface-UndoDeleteProvider) | function | ×1 | ×2 | Owns the single undoable deletion and renders its notice (Undo, progress, or the refusal). | `src/frontend/contexts/UndoDeleteContext.tsx:26-96` |
| [`tabWorkingDirectory`](contexts/tabWorkingDirectory.ts.md#interface-tabWorkingDirectory) | function | ×1 | ×1 | The working directory of tab `tabId`: the folder of the project its surface shows, undefined when it shows none. Read… | `src/frontend/contexts/tabWorkingDirectory.ts:19-21` |
| [`useIsPeeked`](contexts/TabContext.tsx.md#interface-useIsPeeked) | function | ×1 | ×1 | Whether the tab picker previews the enclosing tab, never the frontmost one. | `src/frontend/contexts/TabContext.tsx:144-147` |
| [`usePiAutoResume`](contexts/SettingsContext.tsx.md#interface-usePiAutoResume) | function | ×1 | ×1 | pi-host's auto-resume setting and its setter, null outside a `SettingsProvider` and until it loaded. | `src/frontend/contexts/SettingsContext.tsx:98-101` |
| [`useSetAnimatedBackground`](contexts/SettingsContext.tsx.md#interface-useSetAnimatedBackground) | function | ×1 | ×1 | Stores the animated background setting, a no-op outside a `SettingsProvider`. | `src/frontend/contexts/SettingsContext.tsx:104-106` |
| [`useStartupRead`](contexts/StartupReadContext.tsx.md#interface-useStartupRead) | function | ×1 | ×1 | Bound one startup read and retry it without resetting its consumer's state. Keep `load` stable. | `src/frontend/contexts/StartupReadContext.tsx:47-109` |
| [`useTabVisible`](contexts/TabContext.tsx.md#interface-useTabVisible) | function | ×1 | ×1 | Whether the user can see the enclosing tab: frontmost or previewed by the tab picker; true outside a tab. | `src/frontend/contexts/TabContext.tsx:150-154` |
| [`useWorkingDirectory`](contexts/tabWorkingDirectory.ts.md#interface-useWorkingDirectory) | function | ×1 | ×1 | The working directory of tab `tabId` for rendering: re-renders when it changes, undefined without a tab or a claim. | `src/frontend/contexts/tabWorkingDirectory.ts:24-27` |

**`WorkspaceItem`** · `src/frontend/contexts/TabContext.tsx:11-26` · interface · ×19 files · ×29 uses

```tsx
export interface WorkspaceItem
```

**`useTab`** · `src/frontend/contexts/TabContext.tsx:124-128` · function · ×16 files · ×16 uses

```tsx
export function useTab(): TabContextValue
```

The enclosing tab; in the app's chrome the tab in front. Throws outside a `TabManager`.

**`useTabActive`** · `src/frontend/contexts/TabContext.tsx:131-133` · function · ×12 files · ×13 uses

```tsx
export function useTabActive(): boolean
```

Whether the enclosing tab is frontmost; true outside a tab.

**`useUndoDelete`** · `src/frontend/contexts/UndoDeleteContext.tsx:99-101` · function · ×12 files · ×12 uses

```tsx
export function useUndoDelete(): UndoDeleteContextValue
```

The app's undoable-deletion API; must be rendered under `UndoDeleteProvider`.

**`useHostAccess`** · `src/frontend/contexts/SettingsContext.tsx:88-90` · function · ×9 files · ×9 uses

```tsx
export function useHostAccess(): boolean
```

Whether this login has host access, false outside a `SettingsProvider`.

**`useNeovimSetting`** · `src/frontend/contexts/SettingsContext.tsx:83-85` · function · ×9 files · ×9 uses

```tsx
export function useNeovimSetting(): NeovimSetting
```

Neovim editor setting, unavailable outside a `SettingsProvider`.

**`useDisplayName`** · `src/frontend/contexts/ProjectContext.tsx:37-40` · function · ×8 files · ×8 uses

```tsx
export function useDisplayName(): (slug: string | null | undefined, path: string) => string | undefined
```

`(slug, path)` to the display name project `slug` gives its file `path`; none outside a ProjectProvider.

**`Tab`** · `src/frontend/contexts/TabContext.tsx:48-58` · interface · ×5 files · ×48 uses

```tsx
export interface Tab
```

**`shownItem`** · `src/frontend/contexts/TabContext.tsx:61-63` · function · ×5 files · ×7 uses

```tsx
export function shownItem(tab: Tab): WorkspaceItem | null
```

The item the tab shows; null when it shows its chat (no item, or the item is hidden behind the chat).

**`useTabWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:34-44` · function · ×5 files · ×5 uses

```ts
export function useTabWorkingDirectory(directory: string | null | undefined): void
```

Make `directory` the enclosing tab's working directory while the calling surface is mounted (the Pi session's cwd, a factory task's worktree, a workbench file's folder).

- Null or empty claims nothing. Outside a tab it does nothing

**`TabConfig`** · `src/frontend/contexts/SettingsContext.tsx:15-29` · interface · ×4 files · ×6 uses

```tsx
export interface TabConfig
```

**`useProject`** · `src/frontend/contexts/ProjectContext.tsx:30-32` · function · ×4 files · ×4 uses

```tsx
export function useProject(): ProjectContextState
```

**`useTabId`** · `src/frontend/contexts/TabContext.tsx:136-138` · function · ×4 files · ×5 uses

```tsx
export function useTabId(): string | null
```

Id of the enclosing tab, for the app's chrome the tab in front, null outside both.

**`fileItem`** · `src/frontend/contexts/TabContext.tsx:44-46` · function · ×3 files · ×3 uses

```tsx
export function fileItem(path: string, projectSlug: string | null, workbench: boolean): WorkspaceItem
```

The item that shows the file `path`: in the workbench when it is available and the file is one of its kinds, else in the document editor.

**`itemOf`** · `src/frontend/contexts/TabContext.tsx:77-80` · function · ×3 files · ×5 uses

```tsx
export function itemOf<K extends WorkspaceItem["kind"]>(tab: Tab, kind: K): (WorkspaceItem & { kind: K }) | null
```

The tab's shown item when it is of `kind`, else null.

**`piSessionOf`** · `src/frontend/contexts/TabContext.tsx:83-85` · function · ×3 files · ×6 uses

```tsx
export function piSessionOf(tab: Tab): string | null
```

The Pi session the tab shows, null on any other surface.

**`scratchItem`** · `src/frontend/contexts/TabContext.tsx:72-74` · function · ×3 files · ×3 uses

```tsx
export function scratchItem(projectSlug: string | null): WorkspaceItem
```

A new unsaved canvas of `projectSlug`.

**`showingItem`** · `src/frontend/contexts/TabContext.tsx:88-90` · function · ×3 files · ×5 uses

```tsx
export function showingItem(item: WorkspaceItem): Pick<Tab, "workspaceItem" | "projectSlug" | "itemHidden">
```

Tab fields that show `item` on its surface, in its project.

**`useRenameDocument`** · `src/frontend/contexts/ProjectContext.tsx:43-54` · function · ×3 files · ×3 uses

```tsx
export function useRenameDocument(): (slug: string, path: string, name: string) => Promise<RenamedDocument>
```

Rename `path` of project `slug` (a note when empty), read the projects again so every view shows the new name, and announce a moved file and the files rewritten to follow it.

**`useSettings`** · `src/frontend/contexts/SettingsContext.tsx:78-80` · function · ×3 files · ×3 uses

```tsx
export function useSettings(): SettingsValue
```

**`DEFAULT_TAB_CONFIG`** · `src/frontend/contexts/SettingsContext.tsx:33-47` · constant · ×2 files · ×3 uses

```tsx
export const DEFAULT_TAB_CONFIG: TabConfig
```

Selected model starts blank and is seeded from the backend's default chat model
by `SettingsProvider`. Never hardcode a model name here.

**`HostScaleContext`** · `src/frontend/contexts/HostScaleContext.ts:6` · constant · ×2 files · ×3 uses

```ts
export const HostScaleContext
```

Effective zoom of the canvas an embedded viewport sits in (1 outside a canvas).
Renderers deep inside an attachment (e.g. a markmap inside a markdown document)
read it to magnify with their host the way nested canvases and graphs do.

**`TabPeekContext`** · `src/frontend/contexts/TabContext.tsx:141` · constant · ×2 files · ×3 uses

```tsx
export const TabPeekContext
```

Id of the tab the tab picker previews, null while it previews none.

**`newPiItem`** · `src/frontend/contexts/TabContext.tsx:38-41` · function · ×2 files · ×4 uses

```tsx
export function newPiItem(directory: string, projectSlug: string | null): WorkspaceItem
```

A new Pi session in `directory`: any folder, its absolute path is the session's `repo`.

**`tabSurface`** · `src/frontend/contexts/TabContext.tsx:66-69` · function · ×2 files · ×2 uses

```tsx
export function tabSurface(tab: Tab): AppSurface
```

The surface the tab shows: its shown item's, else "chat".

**`useAnimatedBackground`** · `src/frontend/contexts/SettingsContext.tsx:93-95` · function · ×2 files · ×2 uses

```tsx
export function useAnimatedBackground(): boolean | null
```

The user's animated background setting, null outside a `SettingsProvider` and until it loaded.

**`useTabValue`** · `src/frontend/contexts/TabContext.tsx:119-121` · function · ×2 files · ×2 uses

```tsx
export function useTabValue(): TabContextValue | null
```

The enclosing tab, else in the app's chrome the tab in front: a tab never reads the chrome's context, so it never subscribes to it.

**`AppSurface`** · `src/frontend/contexts/TabContext.tsx:9` · type · ×1 files · ×1 uses

```tsx
export type AppSurface
```

Top-level workspace mode of a tab.

**`ChromeTabContext`** · `src/frontend/contexts/TabContext.tsx:116` · constant · ×1 files · ×2 uses

```tsx
export const ChromeTabContext
```

Its own context: React schedules every consumer under an outer provider of the same context, so one shared with the tabs would re-render every tab on a switch

**`NeovimSetting`** · `src/frontend/contexts/SettingsContext.tsx:49-55` · interface · ×1 files · ×1 uses

```tsx
export interface NeovimSetting
```

**`ProjectProvider`** · `src/frontend/contexts/ProjectContext.tsx:57-91` · function · ×1 files · ×2 uses

```tsx
export function ProjectProvider({ children }: { children: ReactNode })
```

Binds the project mutations to the shared project list. Which project a chat belongs to is the tab's `projectSlug`, never provider state.

**`SettingsProvider`** · `src/frontend/contexts/SettingsContext.tsx:113-161` · function · ×1 files · ×2 uses

```tsx
export function SettingsProvider({ children }: { children: ReactNode })
```

Owns the defaults new tabs inherit, derived from the shared backend config.

**`StartupReadProvider`** · `src/frontend/contexts/StartupReadContext.tsx:15-44` · function · ×1 files · ×2 uses

```tsx
export function StartupReadProvider({ children }: { children: ReactNode })
```

Surface failed startup reads without replacing or remounting the workspace.

**`TabActions`** · `src/frontend/contexts/TabContext.tsx:93-104` · interface · ×1 files · ×1 uses

```tsx
export interface TabActions
```

Actions bound to one tab; each is stable for the tab's lifetime.

**`TabContext`** · `src/frontend/contexts/TabContext.tsx:112` · constant · ×1 files · ×2 uses

```tsx
export const TabContext
```

**`TabContextValue`** · `src/frontend/contexts/TabContext.tsx:106-110` · interface · ×1 files · ×2 uses

```tsx
export interface TabContextValue extends TabActions
```

**`UndoDeleteProvider`** · `src/frontend/contexts/UndoDeleteContext.tsx:26-96` · function · ×1 files · ×2 uses

```tsx
export function UndoDeleteProvider({ children }: { children: ReactNode })
```

Owns the single undoable deletion and renders its notice (Undo, progress, or the refusal).

**`tabWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function tabWorkingDirectory(tabId: string): string | undefined
```

The working directory of tab `tabId`: the folder of the project its surface shows, undefined when it shows none. Read when needed.

**`useIsPeeked`** · `src/frontend/contexts/TabContext.tsx:144-147` · function · ×1 files · ×1 uses

```tsx
export function useIsPeeked(): boolean
```

Whether the tab picker previews the enclosing tab, never the frontmost one.

**`usePiAutoResume`** · `src/frontend/contexts/SettingsContext.tsx:98-101` · function · ×1 files · ×1 uses

```tsx
export function usePiAutoResume(): [boolean | null, (enabled: boolean) => void]
```

pi-host's auto-resume setting and its setter, null outside a `SettingsProvider` and until it loaded.

**`useSetAnimatedBackground`** · `src/frontend/contexts/SettingsContext.tsx:104-106` · function · ×1 files · ×1 uses

```tsx
export function useSetAnimatedBackground(): (enabled: boolean) => void
```

Stores the animated background setting, a no-op outside a `SettingsProvider`.

**`useStartupRead`** · `src/frontend/contexts/StartupReadContext.tsx:47-109` · function · ×1 files · ×1 uses

```tsx
export function useStartupRead<T>(label: string, load: (signal: AbortSignal) => Promise<T>, apply: (value: T) => void, enabled = true)
```

Bound one startup read and retry it without resetting its consumer's state. Keep `load` stable.

**`useTabVisible`** · `src/frontend/contexts/TabContext.tsx:150-154` · function · ×1 files · ×1 uses

```tsx
export function useTabVisible(): boolean
```

Whether the user can see the enclosing tab: frontmost or previewed by the tab picker; true outside a tab.

**`useWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:24-27` · function · ×1 files · ×1 uses

```ts
export function useWorkingDirectory(tabId: string | null): string | undefined
```

The working directory of tab `tabId` for rendering: re-renders when it changes, undefined without a tab or a claim.

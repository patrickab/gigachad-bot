# `src/frontend/contexts`

State the parts of the desktop workspace share: projects, settings, the current tab and undoable deletions.

Screens and shared interface parts read these values from React contexts, which pass a value to everything rendered inside them, so all views agree on them. Project and settings data comes from the backend through the frontend's data layer, the tab from the tab manager, which saves the open tabs in the browser's session storage; little is kept here beyond what is pending or failed at the moment.

A tab is one workspace of the desktop app: it always holds a chat and can show one item over it, such as a document, canvas or agent thread. Settings supply the defaults a new tab starts from, the tab then carries its own project, and an agent thread, factory, workbench or notebook surface claims the folder the tab works in for as long as it is mounted, while a chat, canvas or plain document claims none. Project changes go to the backend first and then re-read the shared project list, while a deletion handed in here waits out its undo time before it runs, unless another deletion is handed in or the page is hidden or left, which runs it at once, and is put back if the backend refuses it. First reads at startup that carry a label are time-limited and retried once by themselves, and those that fail again are collected in one banner whose retry leaves the workspace mounted; reads without a label and the load of the user's own settings have neither the limit nor the banner.

## Boundaries

- Imports only from the frontend's `hooks/` and `lib/`, never from `features/`, `components/` or `app/`, which all build on it
- Which project an open chat works in is stored on its tab; the project list here names each project's saved chats, not the project in use
- Components inside a tab, its top bar included, read that tab; the app's chrome (sidebar, pickers) reads the tab in front through a context of its own, and the app shell is told of it by the tab manager

## Where to change

- Let tabs show a new kind of item: `src/frontend/contexts/TabContext.tsx`
- Change what a new tab starts with, such as its model: `src/frontend/contexts/SettingsContext.tsx`
- Hide or offer a feature depending on whether the login has host access: `src/frontend/contexts/SettingsContext.tsx`

## Parent

- [`src/frontend/`](../frontend.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`HostScaleContext.ts`](contexts/HostScaleContext.ts.md)       | Tells embedded content the zoom of the canvas it sits in, so it can magnify along with it. |
| [`KeyScope.tsx`](contexts/KeyScope.tsx.md)                     | A box beside what the user works in (a canvas window over the app) whose keys are its own. |
| [`ProjectContext.tsx`](contexts/ProjectContext.tsx.md)         | Gives the app its project list and the actions to create, rename, archive and delete projects. |
| [`SettingsContext.tsx`](contexts/SettingsContext.tsx.md)       | Provides app-wide settings: defaults for new tabs, the OCR model, the Neovim editor choice and host access. |
| [`StartupReadContext.tsx`](contexts/StartupReadContext.tsx.md) | Limits how long the app's startup reads may take, retries them, and shows failures in one banner. |
| [`TabContext.tsx`](contexts/TabContext.tsx.md)                 | Defines what a workspace tab is and can show, and hands the current tab to the components inside it. |
| [`UndoDeleteContext.tsx`](contexts/UndoDeleteContext.tsx.md)   | Lets the user undo a deletion or dismissal for six seconds before it is carried out, with a notice on screen. |
| [`tabWorkingDirectory.ts`](contexts/tabWorkingDirectory.ts.md) | Records which folder each tab is working in, as claimed by the surface the tab shows. |

## Imports from

- [`src/frontend/hooks/`](hooks.md)
- [`src/frontend/lib/`](lib.md)
- [`src/frontend/lib/client/`](lib/client.md)
- [`src/frontend/lib/domain/`](lib/domain.md)
- [`src/frontend/lib/platform/`](lib/platform.md)
- [`src/frontend/lib/settings/`](lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](app/_components.md)
- [`src/frontend/app/share/`](app/share.md)
- [`src/frontend/components/content/`](components/content.md)
- [`src/frontend/components/content/passages/`](components/content/passages.md)
- [`src/frontend/components/diagram/`](components/diagram.md)
- [`src/frontend/components/ui/`](components/ui.md)
- [`src/frontend/components/ui/snap-view/`](components/ui/snap-view.md)
- [`src/frontend/features/ambient/`](features/ambient.md)
- [`src/frontend/features/chat/`](features/chat.md)
- [`src/frontend/features/conversation/`](features/conversation.md)
- [`src/frontend/features/conversation/composer/`](features/conversation/composer.md)
- [`src/frontend/features/conversation/preview/`](features/conversation/preview.md)
- [`src/frontend/features/editor/`](features/editor.md)
- [`src/frontend/features/editor/architecture/`](features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](features/editor/canvas.md)
- [`src/frontend/features/editor/canvas/attachments/`](features/editor/canvas/attachments.md)
- [`src/frontend/features/editor/diff/`](features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](features/editor/pdf.md)
- [`src/frontend/features/factory/`](features/factory.md)
- [`src/frontend/features/factory/panel/`](features/factory/panel.md)
- [`src/frontend/features/memory/`](features/memory.md)
- [`src/frontend/features/navigation/`](features/navigation.md)
- [`src/frontend/features/pi/`](features/pi.md)
- [`src/frontend/features/pi/findings/`](features/pi/findings.md)
- [`src/frontend/features/projects/`](features/projects.md)
- [`src/frontend/features/schedules/`](features/schedules.md)
- [`src/frontend/features/settings/`](features/settings.md)
- [`src/frontend/features/threads/`](features/threads.md)
- [`src/frontend/features/workbench/`](features/workbench.md)
- [`src/frontend/features/zettelkasten/`](features/zettelkasten.md)
- [`src/frontend/hooks/`](hooks.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTabActive`](contexts/TabContext.tsx.md#interface-useTabActive) | function | ×29 | ×31 | Whether the enclosing tab is frontmost; true outside a tab. | `src/frontend/contexts/TabContext.tsx:169-171` |
| [`WorkspaceItem`](contexts/TabContext.tsx.md#interface-WorkspaceItem) | interface | ×25 | ×52 |  | `src/frontend/contexts/TabContext.tsx:20-45` |
| [`useTab`](contexts/TabContext.tsx.md#interface-useTab) | function | ×17 | ×19 | The enclosing tab; in the app's chrome the tab in front. Throws outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:162-166` |
| [`useHostAccess`](contexts/SettingsContext.tsx.md#interface-useHostAccess) | function | ×14 | ×13 | Whether this login has host access, false outside a `SettingsProvider`. | `src/frontend/contexts/SettingsContext.tsx:67-69` |
| [`useUndoDelete`](contexts/UndoDeleteContext.tsx.md#interface-useUndoDelete) | function | ×14 | ×14 | The app's undoable-deletion API; must be rendered under `UndoDeleteProvider`. | `src/frontend/contexts/UndoDeleteContext.tsx:108-110` |
| [`useIsOwnKeyTarget`](contexts/KeyScope.tsx.md#interface-useIsOwnKeyTarget) | function | ×11 | ×11 | Tells whether a press on `target` belongs to the box around the calling component, or to the app outside every box. | `src/frontend/contexts/KeyScope.tsx:42-45` |
| [`threadItem`](contexts/TabContext.tsx.md#interface-threadItem) | function | ×9 | ×9 | The Pi tab item that shows the existing thread `summary`, in its folder. | `src/frontend/contexts/TabContext.tsx:73-75` |
| [`useDisplayName`](contexts/ProjectContext.tsx.md#interface-useDisplayName) | function | ×9 | ×9 | `(slug, path)` to the display name project `slug` gives its file `path`; none outside a ProjectProvider. | `src/frontend/contexts/ProjectContext.tsx:33-36` |
| [`useNeovimSetting`](contexts/SettingsContext.tsx.md#interface-useNeovimSetting) | function | ×9 | ×9 | Neovim editor setting, unavailable outside a `SettingsProvider`. | `src/frontend/contexts/SettingsContext.tsx:62-64` |
| [`useTabId`](contexts/TabContext.tsx.md#interface-useTabId) | function | ×7 | ×8 | Id of the enclosing tab, for the app's chrome the tab in front, null outside both. | `src/frontend/contexts/TabContext.tsx:183-185` |
| [`fileItem`](contexts/TabContext.tsx.md#interface-fileItem) | function | ×6 | ×5 | The item that shows the file `path`: in the workbench when it is available and the file is one of its kinds, else in… | `src/frontend/contexts/TabContext.tsx:78-80` |
| [`piThreadOf`](contexts/TabContext.tsx.md#interface-piThreadOf) | function | ×6 | ×15 | The agent thread the tab shows, null on any other surface or before its first message. | `src/frontend/contexts/TabContext.tsx:116-118` |
| [`shownItem`](contexts/TabContext.tsx.md#interface-shownItem) | function | ×6 | ×12 | The item the tab shows; null when it shows its chat (no item, or the item is hidden behind the chat). | `src/frontend/contexts/TabContext.tsx:99-101` |
| [`Tab`](contexts/TabContext.tsx.md#interface-Tab) | interface | ×5 | ×57 |  | `src/frontend/contexts/TabContext.tsx:82-96` |
| [`useTabWorkingDirectory`](contexts/tabWorkingDirectory.ts.md#interface-useTabWorkingDirectory) | function | ×5 | ×5 | Make `directory` the enclosing tab's working directory while the calling surface is mounted (the Pi session's cwd, a… | `src/frontend/contexts/tabWorkingDirectory.ts:34-44` |
| [`TabConfig`](contexts/SettingsContext.tsx.md#interface-TabConfig) | interface | ×4 | ×6 |  | `src/frontend/contexts/SettingsContext.tsx:13-22` |
| [`itemOf`](contexts/TabContext.tsx.md#interface-itemOf) | function | ×4 | ×7 | The tab's shown item when it is of `kind`, else null. | `src/frontend/contexts/TabContext.tsx:110-113` |
| [`useMarkTabActivity`](contexts/TabContext.tsx.md#interface-useMarkTabActivity) | function | ×4 | ×4 | Marks the enclosing tab as worked in, for the tab picker's order. | `src/frontend/contexts/TabContext.tsx:199-203` |
| [`useProject`](contexts/ProjectContext.tsx.md#interface-useProject) | function | ×4 | ×4 |  | `src/frontend/contexts/ProjectContext.tsx:26-28` |
| [`newPiItem`](contexts/TabContext.tsx.md#interface-newPiItem) | function | ×3 | ×3 | A new agent thread in `directory`: any folder, its absolute path is the tab's `repo`. | `src/frontend/contexts/TabContext.tsx:67-70` |
| [`showingItem`](contexts/TabContext.tsx.md#interface-showingItem) | function | ×3 | ×12 | Tab fields that show `item` on its surface, in its project. | `src/frontend/contexts/TabContext.tsx:121-123` |
| [`useTabShown`](contexts/TabContext.tsx.md#interface-useTabShown) | function | ×3 | ×3 | Whether the enclosing tab is on screen: in front or previewed by the tab picker; true outside a tab. | `src/frontend/contexts/TabContext.tsx:209-213` |
| [`useTabValue`](contexts/TabContext.tsx.md#interface-useTabValue) | function | ×3 | ×3 | The enclosing tab, else in the app's chrome the tab in front: a tab never reads the chrome's context, so it never… | `src/frontend/contexts/TabContext.tsx:157-159` |
| [`DEFAULT_TAB_CONFIG`](contexts/SettingsContext.tsx.md#interface-DEFAULT_TAB_CONFIG) | constant | ×2 | ×3 | Selected model starts blank and is seeded from the user's most recently used model (`last_model`) by… | `src/frontend/contexts/SettingsContext.tsx:26-34` |
| [`HostScaleContext`](contexts/HostScaleContext.ts.md#interface-HostScaleContext) | constant | ×2 | ×3 | Effective zoom of the canvas an embedded viewport sits in (1 outside a canvas). Renderers deep inside an attachment… | `src/frontend/contexts/HostScaleContext.ts:6` |
| [`ShowTabContext`](contexts/TabContext.tsx.md#interface-ShowTabContext) | constant | ×2 | ×3 | Brings tab `id` to the front. Null outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:188` |
| [`TabContext`](contexts/TabContext.tsx.md#interface-TabContext) | constant | ×2 | ×4 |  | `src/frontend/contexts/TabContext.tsx:150` |
| [`TabContextValue`](contexts/TabContext.tsx.md#interface-TabContextValue) | interface | ×2 | ×3 |  | `src/frontend/contexts/TabContext.tsx:144-148` |
| [`UndoDeleteProvider`](contexts/UndoDeleteContext.tsx.md#interface-UndoDeleteProvider) | function | ×2 | ×4 | Owns the single undoable deletion and renders its notice (Undo, progress, or the refusal). | `src/frontend/contexts/UndoDeleteContext.tsx:34-105` |
| [`chatProjectOf`](contexts/TabContext.tsx.md#interface-chatProjectOf) | function | ×2 | ×3 | The project of the tab's chat: a saved chat's is the one its file is in. | `src/frontend/contexts/TabContext.tsx:126-128` |
| [`keyScopeOf`](contexts/KeyScope.tsx.md#interface-keyScopeOf) | function | ×2 | ×2 | The box a press on `target` belongs to, null for the app itself. | `src/frontend/contexts/KeyScope.tsx:34-39` |
| [`tabSurface`](contexts/TabContext.tsx.md#interface-tabSurface) | function | ×2 | ×2 | The surface the tab shows: its shown item's, else "chat". | `src/frontend/contexts/TabContext.tsx:104-107` |
| [`useAnimatedBackground`](contexts/SettingsContext.tsx.md#interface-useAnimatedBackground) | function | ×2 | ×2 | The user's animated background setting, null until a value is known (first visit of a browser, before the load answers). | `src/frontend/contexts/SettingsContext.tsx:72-75` |
| [`useIsInFront`](contexts/TabContext.tsx.md#interface-useIsInFront) | function | ×2 | ×2 | Whether what the caller reads can be seen: its tab is in front, or the view it lies in shows. | `src/frontend/contexts/TabContext.tsx:177-180` |
| [`useKeyScope`](contexts/KeyScope.tsx.md#interface-useKeyScope) | constant | ×2 | ×2 | The box around a component, null for the app itself. | `src/frontend/contexts/KeyScope.tsx:14` |
| [`useSettings`](contexts/SettingsContext.tsx.md#interface-useSettings) | function | ×2 | ×2 |  | `src/frontend/contexts/SettingsContext.tsx:57-59` |
| [`AppSurface`](contexts/TabContext.tsx.md#interface-AppSurface) | type | ×1 | ×1 | Top-level workspace mode of a tab. | `src/frontend/contexts/TabContext.tsx:18` |
| [`ChromeTabContext`](contexts/TabContext.tsx.md#interface-ChromeTabContext) | constant | ×1 | ×2 | Its own context: React schedules every consumer under an outer provider of the same context, so one shared with the… | `src/frontend/contexts/TabContext.tsx:154` |
| [`ContentShownContext`](contexts/TabContext.tsx.md#interface-ContentShownContext) | constant | ×1 | ×2 | Whether a view's content, which lies outside every tab, can be seen (`SnapContentLayer`); true for everything else. | `src/frontend/contexts/TabContext.tsx:174` |
| [`DISMISSAL_WORDING`](contexts/UndoDeleteContext.tsx.md#interface-DISMISSAL_WORDING) | constant | ×1 | ×1 |  | `src/frontend/contexts/UndoDeleteContext.tsx:15` |
| [`KeyScope`](contexts/KeyScope.tsx.md#interface-KeyScope) | function | ×1 | ×4 | The box itself; `name` lets a `KeyScopeHandle` refer to it. Without `isBox` its keys belong to what is around it, for… | `src/frontend/contexts/KeyScope.tsx:60-86` |
| [`KeyScopeHandle`](contexts/KeyScope.tsx.md#interface-KeyScopeHandle) | function | ×1 | ×2 | Part of the box called `name` that lies outside it: pressed or focused, the box is the one used. | `src/frontend/contexts/KeyScope.tsx:48-57` |
| [`NeovimSetting`](contexts/SettingsContext.tsx.md#interface-NeovimSetting) | interface | ×1 | ×1 |  | `src/frontend/contexts/SettingsContext.tsx:36-42` |
| [`ProjectProvider`](contexts/ProjectContext.tsx.md#interface-ProjectProvider) | function | ×1 | ×2 | Binds the project mutations to the shared project list. Which project a chat belongs to is the tab's `projectSlug`,… | `src/frontend/contexts/ProjectContext.tsx:39-73` |
| [`SettingsProvider`](contexts/SettingsContext.tsx.md#interface-SettingsProvider) | function | ×1 | ×2 | Owns the defaults new tabs inherit, derived from the shared backend config. | `src/frontend/contexts/SettingsContext.tsx:78-100` |
| [`StartupReadProvider`](contexts/StartupReadContext.tsx.md#interface-StartupReadProvider) | function | ×1 | ×2 | Surface failed startup reads without replacing or remounting the workspace. | `src/frontend/contexts/StartupReadContext.tsx:18-47` |
| [`TabActions`](contexts/TabContext.tsx.md#interface-TabActions) | interface | ×1 | ×1 | Actions bound to one tab; each is stable for the tab's lifetime. | `src/frontend/contexts/TabContext.tsx:131-142` |
| [`TabActivityContext`](contexts/TabContext.tsx.md#interface-TabActivityContext) | constant | ×1 | ×2 | Records that the user worked in tab `id` now: what orders the tab picker. Null outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:191` |
| [`TabPeekContext`](contexts/TabContext.tsx.md#interface-TabPeekContext) | constant | ×1 | ×2 | Id of the tab the tab picker previews, null while it previews none. | `src/frontend/contexts/TabContext.tsx:206` |
| [`tabWorkingDirectory`](contexts/tabWorkingDirectory.ts.md#interface-tabWorkingDirectory) | function | ×1 | ×1 | The working directory of tab `tabId`: the folder of the project its surface shows, undefined when it shows none. Read… | `src/frontend/contexts/tabWorkingDirectory.ts:19-21` |
| [`useStartupRead`](contexts/StartupReadContext.tsx.md#interface-useStartupRead) | function | ×1 | ×1 | Bound one startup read and retry it without resetting its consumer's state. Keep `load` stable. | `src/frontend/contexts/StartupReadContext.tsx:50-121` |
| [`useWorkingDirectory`](contexts/tabWorkingDirectory.ts.md#interface-useWorkingDirectory) | function | ×1 | ×1 | The working directory of tab `tabId` for rendering: re-renders when it changes, undefined without a tab or a claim. | `src/frontend/contexts/tabWorkingDirectory.ts:24-27` |

**`useTabActive`** · `src/frontend/contexts/TabContext.tsx:169-171` · function · ×29 files · ×31 uses

```tsx
export function useTabActive(): boolean
```

Whether the enclosing tab is frontmost; true outside a tab.

**`WorkspaceItem`** · `src/frontend/contexts/TabContext.tsx:20-45` · interface · ×25 files · ×52 uses

```tsx
export interface WorkspaceItem
```

**`useTab`** · `src/frontend/contexts/TabContext.tsx:162-166` · function · ×17 files · ×19 uses

```tsx
export function useTab(): TabContextValue
```

The enclosing tab; in the app's chrome the tab in front. Throws outside a `TabManager`.

**`useHostAccess`** · `src/frontend/contexts/SettingsContext.tsx:67-69` · function · ×14 files · ×13 uses

```tsx
export function useHostAccess(): boolean
```

Whether this login has host access, false outside a `SettingsProvider`.

**`useUndoDelete`** · `src/frontend/contexts/UndoDeleteContext.tsx:108-110` · function · ×14 files · ×14 uses

```tsx
export function useUndoDelete(): UndoDeleteContextValue
```

The app's undoable-deletion API; must be rendered under `UndoDeleteProvider`.

**`useIsOwnKeyTarget`** · `src/frontend/contexts/KeyScope.tsx:42-45` · function · ×11 files · ×11 uses

```tsx
export function useIsOwnKeyTarget(): (target: EventTarget | null) => boolean
```

Tells whether a press on `target` belongs to the box around the calling component, or to the app outside every box.

**`threadItem`** · `src/frontend/contexts/TabContext.tsx:73-75` · function · ×9 files · ×9 uses

```tsx
export function threadItem(summary: Pick<ThreadSummary, "cwd" | "threadId">, projectSlug: string | null): WorkspaceItem
```

The Pi tab item that shows the existing thread `summary`, in its folder.

**`useDisplayName`** · `src/frontend/contexts/ProjectContext.tsx:33-36` · function · ×9 files · ×9 uses

```tsx
export function useDisplayName(): (slug: string | null | undefined, path: string) => string | undefined
```

`(slug, path)` to the display name project `slug` gives its file `path`; none outside a ProjectProvider.

**`useNeovimSetting`** · `src/frontend/contexts/SettingsContext.tsx:62-64` · function · ×9 files · ×9 uses

```tsx
export function useNeovimSetting(): NeovimSetting
```

Neovim editor setting, unavailable outside a `SettingsProvider`.

**`useTabId`** · `src/frontend/contexts/TabContext.tsx:183-185` · function · ×7 files · ×8 uses

```tsx
export function useTabId(): string | null
```

Id of the enclosing tab, for the app's chrome the tab in front, null outside both.

**`fileItem`** · `src/frontend/contexts/TabContext.tsx:78-80` · function · ×6 files · ×5 uses

```tsx
export function fileItem(path: string, projectSlug: string | null, workbench: boolean): WorkspaceItem
```

The item that shows the file `path`: in the workbench when it is available and the file is one of its kinds, else in the document editor.

**`piThreadOf`** · `src/frontend/contexts/TabContext.tsx:116-118` · function · ×6 files · ×15 uses

```tsx
export function piThreadOf(tab: Tab): string | null
```

The agent thread the tab shows, null on any other surface or before its first message.

**`shownItem`** · `src/frontend/contexts/TabContext.tsx:99-101` · function · ×6 files · ×12 uses

```tsx
export function shownItem(tab: Tab): WorkspaceItem | null
```

The item the tab shows; null when it shows its chat (no item, or the item is hidden behind the chat).

**`Tab`** · `src/frontend/contexts/TabContext.tsx:82-96` · interface · ×5 files · ×57 uses

```tsx
export interface Tab
```

**`useTabWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:34-44` · function · ×5 files · ×5 uses

```ts
export function useTabWorkingDirectory(directory: string | null | undefined): void
```

Make `directory` the enclosing tab's working directory while the calling surface is mounted (the Pi session's cwd, a factory task's worktree, a workbench file's folder).

- Null or empty claims nothing. Outside a tab it does nothing

**`TabConfig`** · `src/frontend/contexts/SettingsContext.tsx:13-22` · interface · ×4 files · ×6 uses

```tsx
export interface TabConfig
```

**`itemOf`** · `src/frontend/contexts/TabContext.tsx:110-113` · function · ×4 files · ×7 uses

```tsx
export function itemOf<K extends WorkspaceItem["kind"]>(tab: Tab, kind: K): (WorkspaceItem & { kind: K }) | null
```

The tab's shown item when it is of `kind`, else null.

**`useMarkTabActivity`** · `src/frontend/contexts/TabContext.tsx:199-203` · function · ×4 files · ×4 uses

```tsx
export function useMarkTabActivity(): () => void
```

Marks the enclosing tab as worked in, for the tab picker's order.

- Chats and agents: a message sent or a model turn ended
- Canvas: a keystroke; documents, notebooks and workbenches: an edit or an agent turn

**`useProject`** · `src/frontend/contexts/ProjectContext.tsx:26-28` · function · ×4 files · ×4 uses

```tsx
export function useProject(): ProjectContextState
```

**`newPiItem`** · `src/frontend/contexts/TabContext.tsx:67-70` · function · ×3 files · ×3 uses

```tsx
export function newPiItem(directory: string, projectSlug: string | null): WorkspaceItem
```

A new agent thread in `directory`: any folder, its absolute path is the tab's `repo`.

**`showingItem`** · `src/frontend/contexts/TabContext.tsx:121-123` · function · ×3 files · ×12 uses

```tsx
export function showingItem(item: WorkspaceItem): Pick<Tab, "workspaceItem" | "projectSlug" | "itemHidden">
```

Tab fields that show `item` on its surface, in its project.

**`useTabShown`** · `src/frontend/contexts/TabContext.tsx:209-213` · function · ×3 files · ×3 uses

```tsx
export function useTabShown(): boolean
```

Whether the enclosing tab is on screen: in front or previewed by the tab picker; true outside a tab.

**`useTabValue`** · `src/frontend/contexts/TabContext.tsx:157-159` · function · ×3 files · ×3 uses

```tsx
export function useTabValue(): TabContextValue | null
```

The enclosing tab, else in the app's chrome the tab in front: a tab never reads the chrome's context, so it never subscribes to it.

**`DEFAULT_TAB_CONFIG`** · `src/frontend/contexts/SettingsContext.tsx:26-34` · constant · ×2 files · ×3 uses

```tsx
export const DEFAULT_TAB_CONFIG: TabConfig
```

Selected model starts blank and is seeded from the user's most recently used model (`last_model`)
by `SettingsProvider`. Never hardcode a model name here.

**`HostScaleContext`** · `src/frontend/contexts/HostScaleContext.ts:6` · constant · ×2 files · ×3 uses

```ts
export const HostScaleContext
```

Effective zoom of the canvas an embedded viewport sits in (1 outside a canvas).
Renderers deep inside an attachment (e.g. a markmap inside a markdown document)
read it to magnify with their host the way nested canvases and graphs do.

**`ShowTabContext`** · `src/frontend/contexts/TabContext.tsx:188` · constant · ×2 files · ×3 uses

```tsx
export const ShowTabContext
```

Brings tab `id` to the front. Null outside a `TabManager`.

**`TabContext`** · `src/frontend/contexts/TabContext.tsx:150` · constant · ×2 files · ×4 uses

```tsx
export const TabContext
```

**`TabContextValue`** · `src/frontend/contexts/TabContext.tsx:144-148` · interface · ×2 files · ×3 uses

```tsx
export interface TabContextValue extends TabActions
```

**`UndoDeleteProvider`** · `src/frontend/contexts/UndoDeleteContext.tsx:34-105` · function · ×2 files · ×4 uses

```tsx
export function UndoDeleteProvider({ children }: { children: ReactNode })
```

Owns the single undoable deletion and renders its notice (Undo, progress, or the refusal).

**`chatProjectOf`** · `src/frontend/contexts/TabContext.tsx:126-128` · function · ×2 files · ×3 uses

```tsx
export function chatProjectOf(tab: Tab): string | null
```

The project of the tab's chat: a saved chat's is the one its file is in.

**`keyScopeOf`** · `src/frontend/contexts/KeyScope.tsx:34-39` · function · ×2 files · ×2 uses

```tsx
export function keyScopeOf(target: EventTarget | null): Element | null
```

The box a press on `target` belongs to, null for the app itself.

**`tabSurface`** · `src/frontend/contexts/TabContext.tsx:104-107` · function · ×2 files · ×2 uses

```tsx
export function tabSurface(tab: Tab): AppSurface
```

The surface the tab shows: its shown item's, else "chat".

**`useAnimatedBackground`** · `src/frontend/contexts/SettingsContext.tsx:72-75` · function · ×2 files · ×2 uses

```tsx
export function useAnimatedBackground(): boolean | null
```

The user's animated background setting, null until a value is known (first visit of a browser, before the load answers).

**`useIsInFront`** · `src/frontend/contexts/TabContext.tsx:177-180` · function · ×2 files · ×2 uses

```tsx
export function useIsInFront(): boolean
```

Whether what the caller reads can be seen: its tab is in front, or the view it lies in shows.

**`useKeyScope`** · `src/frontend/contexts/KeyScope.tsx:14` · constant · ×2 files · ×2 uses

```tsx
export const useKeyScope
```

The box around a component, null for the app itself.

**`useSettings`** · `src/frontend/contexts/SettingsContext.tsx:57-59` · function · ×2 files · ×2 uses

```tsx
export function useSettings(): SettingsValue
```

**`AppSurface`** · `src/frontend/contexts/TabContext.tsx:18` · type · ×1 files · ×1 uses

```tsx
export type AppSurface
```

Top-level workspace mode of a tab.

**`ChromeTabContext`** · `src/frontend/contexts/TabContext.tsx:154` · constant · ×1 files · ×2 uses

```tsx
export const ChromeTabContext
```

Its own context: React schedules every consumer under an outer provider of the same context, so one shared with the tabs would re-render every tab on a switch

**`ContentShownContext`** · `src/frontend/contexts/TabContext.tsx:174` · constant · ×1 files · ×2 uses

```tsx
export const ContentShownContext
```

Whether a view's content, which lies outside every tab, can be seen (`SnapContentLayer`); true for everything else.

**`DISMISSAL_WORDING`** · `src/frontend/contexts/UndoDeleteContext.tsx:15` · constant · ×1 files · ×1 uses

```tsx
export const DISMISSAL_WORDING: RemovalWording
```

**`KeyScope`** · `src/frontend/contexts/KeyScope.tsx:60-86` · function · ×1 files · ×4 uses

```tsx
export function KeyScope({ name = "", isBox = true, onPointerDownCapture, onFocusCapture, ...props }: ComponentProps<"div"> & { name?: string; isBox?: boolean })
```

The box itself; `name` lets a `KeyScopeHandle` refer to it. Without `isBox` its keys belong to what is around it, for content that is only sometimes in a box of its own.

**`KeyScopeHandle`** · `src/frontend/contexts/KeyScope.tsx:48-57` · function · ×1 files · ×2 uses

```tsx
export function KeyScopeHandle({ name, ...props }: ComponentProps<"div"> & { name: string })
```

Part of the box called `name` that lies outside it: pressed or focused, the box is the one used.

**`NeovimSetting`** · `src/frontend/contexts/SettingsContext.tsx:36-42` · interface · ×1 files · ×1 uses

```tsx
export interface NeovimSetting
```

**`ProjectProvider`** · `src/frontend/contexts/ProjectContext.tsx:39-73` · function · ×1 files · ×2 uses

```tsx
export function ProjectProvider({ children }: { children: ReactNode })
```

Binds the project mutations to the shared project list. Which project a chat belongs to is the tab's `projectSlug`, never provider state.

**`SettingsProvider`** · `src/frontend/contexts/SettingsContext.tsx:78-100` · function · ×1 files · ×2 uses

```tsx
export function SettingsProvider({ children }: { children: ReactNode })
```

Owns the defaults new tabs inherit, derived from the shared backend config.

**`StartupReadProvider`** · `src/frontend/contexts/StartupReadContext.tsx:18-47` · function · ×1 files · ×2 uses

```tsx
export function StartupReadProvider({ children }: { children: ReactNode })
```

Surface failed startup reads without replacing or remounting the workspace.

**`TabActions`** · `src/frontend/contexts/TabContext.tsx:131-142` · interface · ×1 files · ×1 uses

```tsx
export interface TabActions
```

Actions bound to one tab; each is stable for the tab's lifetime.

**`TabActivityContext`** · `src/frontend/contexts/TabContext.tsx:191` · constant · ×1 files · ×2 uses

```tsx
export const TabActivityContext
```

Records that the user worked in tab `id` now: what orders the tab picker. Null outside a `TabManager`.

**`TabPeekContext`** · `src/frontend/contexts/TabContext.tsx:206` · constant · ×1 files · ×2 uses

```tsx
export const TabPeekContext
```

Id of the tab the tab picker previews, null while it previews none.

**`tabWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function tabWorkingDirectory(tabId: string): string | undefined
```

The working directory of tab `tabId`: the folder of the project its surface shows, undefined when it shows none. Read when needed.

**`useStartupRead`** · `src/frontend/contexts/StartupReadContext.tsx:50-121` · function · ×1 files · ×1 uses

```tsx
export function useStartupRead<T>(label: string, load: (signal: AbortSignal) => Promise<T>, apply: (value: T) => void, enabled = true)
```

Bound one startup read and retry it without resetting its consumer's state. Keep `load` stable.

**`useWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:24-27` · function · ×1 files · ×1 uses

```ts
export function useWorkingDirectory(tabId: string | null): string | undefined
```

The working directory of tab `tabId` for rendering: re-renders when it changes, undefined without a tab or a claim.

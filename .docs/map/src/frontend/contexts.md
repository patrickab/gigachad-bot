# `src/frontend/contexts`

State the parts of the desktop workspace share: projects, settings, the current tab and undoable deletions.

Screens and shared interface parts read these values from React contexts, which pass a value to everything rendered inside them, so all views agree on them. Project and settings data comes from the backend through the frontend's data layer, the tab from the tab manager, which saves the open tabs in the browser's session storage; little is kept here beyond what is pending or failed at the moment. Smaller contexts tell content where it is shown, such as the zoom of a canvas around it or a box whose keys are its own.

A tab is one workspace of the desktop app: it always holds a chat and can show one item over it, such as a document, canvas or agent thread. Settings supply the defaults a new tab starts from, the tab then carries its own project, and an agent thread, factory, workbench or notebook surface claims the folder the tab works in for as long as it is mounted, while a chat, canvas or plain document claims none. Code that only needs to know at the time of an event whether its tab is in front reads that through `useReadTabActive`, so a tab switch does not render it (`TabContext.tsx`). Project changes go to the backend first and then re-read the shared project list, while a deletion handed in here waits out its undo time before it runs, unless another deletion is handed in or the page is hidden or left, which runs it at once, and is put back if the backend refuses it. First reads at startup that carry a label are time-limited and retried once by themselves, and those that fail again are collected in one banner whose retry leaves the workspace mounted; reads without a label and the load of the user's own settings have neither the limit nor the banner. A view can also hold reads under it back until its first paint: those that ask for it, among them the reads of `usePolling`, `useLoadWhile` and `useResourceOnMount`, while other reads start at once (`FirstPaintContext.tsx`).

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
| [`FirstPaintContext.tsx`](contexts/FirstPaintContext.tsx.md)   | Lets a view show its content before it reads what stands beside it: under `ReadsAfterFirstPaint`, reads that ask… |
| [`HostScaleContext.ts`](contexts/HostScaleContext.ts.md)       | Tells embedded content the zoom of the canvas it sits in, so it can magnify along with it. |
| [`KeyScope.tsx`](contexts/KeyScope.tsx.md)                     | Keeps keyboard shortcuts of floating boxes, such as canvas windows, apart from those of the app around them. |
| [`ProjectContext.tsx`](contexts/ProjectContext.tsx.md)         | Gives the app its project list and the actions to create, rename, archive and delete projects. |
| [`SettingsContext.tsx`](contexts/SettingsContext.tsx.md)       | Provides app-wide settings: defaults for new tabs, the OCR model, the Neovim editor choice and host access. |
| [`StartupReadContext.tsx`](contexts/StartupReadContext.tsx.md) | Limits how long the app's startup reads may take, retries them, and shows failures in one banner. |
| [`TabContext.tsx`](contexts/TabContext.tsx.md)                 | Defines what a workspace tab is and can show, and hands the current tab to the components inside it. |
| [`UndoDeleteContext.tsx`](contexts/UndoDeleteContext.tsx.md)   | Lets the user undo a deletion or dismissal for six seconds before it is carried out, with a notice on screen. |
| [`tabWorkingDirectory.ts`](contexts/tabWorkingDirectory.ts.md) | Records which folder each tab is working in, as claimed by the surface the tab shows. |
| [`useShowsSessions.ts`](contexts/useShowsSessions.ts.md)       | Whether the sidebar's projects list their chats, agents and worktrees. |

## Imports from

- [`src/frontend/hooks/`](hooks.md)
- [`src/frontend/lib/`](lib.md)
- [`src/frontend/lib/client/`](lib/client.md)
- [`src/frontend/lib/domain/`](lib/domain.md)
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
- [`src/frontend/features/mobile/`](features/mobile.md)
- [`src/frontend/features/mobile/files/`](features/mobile/files.md)
- [`src/frontend/features/mobile/new/`](features/mobile/new.md)
- [`src/frontend/features/mobile/sessions/`](features/mobile/sessions.md)
- [`src/frontend/features/mobile/workbench/`](features/mobile/workbench.md)
- [`src/frontend/features/navigation/`](features/navigation.md)
- [`src/frontend/features/pi/`](features/pi.md)
- [`src/frontend/features/pi/findings/`](features/pi/findings.md)
- [`src/frontend/features/pi/repo-map/`](features/pi/repo-map.md)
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
| [`useTabActive`](contexts/TabContext.tsx.md#interface-useTabActive) | function | ×26 | ×27 | Whether the enclosing tab is frontmost; true outside a tab. | `src/frontend/contexts/TabContext.tsx:178-180` |
| [`WorkspaceItem`](contexts/TabContext.tsx.md#interface-WorkspaceItem) | interface | ×24 | ×58 |  | `src/frontend/contexts/TabContext.tsx:11-45` |
| [`useTab`](contexts/TabContext.tsx.md#interface-useTab) | function | ×19 | ×23 | The enclosing tab; in the app's chrome the tab in front. Throws outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:171-175` |
| [`useHostAccess`](contexts/SettingsContext.tsx.md#interface-useHostAccess) | function | ×16 | ×15 | False until the backend config says otherwise. | `src/frontend/contexts/SettingsContext.tsx:58-60` |
| [`useUndoDelete`](contexts/UndoDeleteContext.tsx.md#interface-useUndoDelete) | function | ×14 | ×14 |  | `src/frontend/contexts/UndoDeleteContext.tsx:103-105` |
| [`useIsOwnKeyTarget`](contexts/KeyScope.tsx.md#interface-useIsOwnKeyTarget) | function | ×11 | ×11 | Tells whether a press on `target` belongs to the box around the calling component, or to the app outside every box. | `src/frontend/contexts/KeyScope.tsx:38-41` |
| [`threadItem`](contexts/TabContext.tsx.md#interface-threadItem) | function | ×9 | ×9 |  | `src/frontend/contexts/TabContext.tsx:56-58` |
| [`shownItem`](contexts/TabContext.tsx.md#interface-shownItem) | function | ×8 | ×13 | The item the tab shows; null when it shows its chat (no item, or the item is hidden behind the chat). | `src/frontend/contexts/TabContext.tsx:82-84` |
| [`useReadTabActive`](contexts/TabContext.tsx.md#interface-useReadTabActive) | function | ×8 | ×8 | Tells whether the enclosing tab is frontmost, at the time of the call; true outside a tab. For handlers: it renders… | `src/frontend/contexts/TabContext.tsx:160-162` |
| [`useTabId`](contexts/TabContext.tsx.md#interface-useTabId) | function | ×8 | ×9 | Id of the enclosing tab, in the app's chrome of the tab in front, null outside both. | `src/frontend/contexts/TabContext.tsx:192-194` |
| [`piThreadOf`](contexts/TabContext.tsx.md#interface-piThreadOf) | function | ×7 | ×15 | The agent thread the tab shows, null on any other surface or before its first message. | `src/frontend/contexts/TabContext.tsx:92-94` |
| [`Tab`](contexts/TabContext.tsx.md#interface-Tab) | interface | ×6 | ×59 |  | `src/frontend/contexts/TabContext.tsx:65-79` |
| [`fileItem`](contexts/TabContext.tsx.md#interface-fileItem) | function | ×6 | ×6 | `workbenches` are the kinds that can open here. | `src/frontend/contexts/TabContext.tsx:61-63` |
| [`useAreReadsDue`](contexts/FirstPaintContext.tsx.md#interface-useAreReadsDue) | constant | ×6 | ×6 | Whether a read that waits for the first paint may start. | `src/frontend/contexts/FirstPaintContext.tsx:10` |
| [`useIsHostAccessDenied`](contexts/SettingsContext.tsx.md#interface-useIsHostAccessDenied) | function | ×6 | ×8 | For views that show host-only parts until the backend config refuses them, so that these do not appear late. | `src/frontend/contexts/SettingsContext.tsx:63-65` |
| [`useNeovimSetting`](contexts/SettingsContext.tsx.md#interface-useNeovimSetting) | function | ×6 | ×6 | Unavailable outside a `SettingsProvider`. | `src/frontend/contexts/SettingsContext.tsx:48-50` |
| [`useTabWorkingDirectory`](contexts/tabWorkingDirectory.ts.md#interface-useTabWorkingDirectory) | function | ×6 | ×6 | Makes `directory` the enclosing tab's working directory while the caller is mounted; nothing outside a tab. | `src/frontend/contexts/tabWorkingDirectory.ts:26-35` |
| [`useProject`](contexts/ProjectContext.tsx.md#interface-useProject) | function | ×5 | ×5 |  | `src/frontend/contexts/ProjectContext.tsx:24-26` |
| [`TabConfig`](contexts/SettingsContext.tsx.md#interface-TabConfig) | interface | ×4 | ×6 |  | `src/frontend/contexts/SettingsContext.tsx:10-16` |
| [`newPiItem`](contexts/TabContext.tsx.md#interface-newPiItem) | function | ×4 | ×4 |  | `src/frontend/contexts/TabContext.tsx:51-54` |
| [`useDisplayName`](contexts/ProjectContext.tsx.md#interface-useDisplayName) | function | ×4 | ×4 | Looks up the name a project gives one of its files; finds none outside a `ProjectProvider`. | `src/frontend/contexts/ProjectContext.tsx:56-59` |
| [`useMarkTabActivity`](contexts/TabContext.tsx.md#interface-useMarkTabActivity) | function | ×4 | ×4 | Marks the enclosing tab as worked in, for the tab picker's order. | `src/frontend/contexts/TabContext.tsx:211-215` |
| [`useTabShown`](contexts/TabContext.tsx.md#interface-useTabShown) | function | ×4 | ×4 | Whether the enclosing tab is on screen: in front or previewed by the tab picker; true outside a tab. | `src/frontend/contexts/TabContext.tsx:221-225` |
| [`TabContextValue`](contexts/TabContext.tsx.md#interface-TabContextValue) | interface | ×3 | ×3 |  | `src/frontend/contexts/TabContext.tsx:117-121` |
| [`keyScopeOf`](contexts/KeyScope.tsx.md#interface-keyScopeOf) | function | ×3 | ×3 | The box a key or press on `target` belongs to, null for the app itself. | `src/frontend/contexts/KeyScope.tsx:29-35` |
| [`showingItem`](contexts/TabContext.tsx.md#interface-showingItem) | function | ×3 | ×13 |  | `src/frontend/contexts/TabContext.tsx:96-98` |
| [`useIsInFront`](contexts/TabContext.tsx.md#interface-useIsInFront) | function | ×3 | ×3 | Whether what the caller reads can be seen: its tab is in front, or the view it lies in shows. | `src/frontend/contexts/TabContext.tsx:186-189` |
| [`CloseTabContext`](contexts/TabContext.tsx.md#interface-CloseTabContext) | constant | ×2 | ×3 | Close a tab. Stable, unlike the tab strip's value: reading it renders nothing when the tabs change. | `src/frontend/contexts/TabContext.tsx:205` |
| [`DEFAULT_TAB_CONFIG`](contexts/SettingsContext.tsx.md#interface-DEFAULT_TAB_CONFIG) | constant | ×2 | ×3 | The blank model is filled with the user's last used one: never name a model here | `src/frontend/contexts/SettingsContext.tsx:19-24` |
| [`HostScaleContext`](contexts/HostScaleContext.ts.md#interface-HostScaleContext) | constant | ×2 | ×3 |  | `src/frontend/contexts/HostScaleContext.ts:4` |
| [`KeyScope`](contexts/KeyScope.tsx.md#interface-KeyScope) | function | ×2 | ×6 |  | `src/frontend/contexts/KeyScope.tsx:55-81` |
| [`KeyScopeHandle`](contexts/KeyScope.tsx.md#interface-KeyScopeHandle) | function | ×2 | ×4 | A part of the box `name` that lies elsewhere on the page, such as the bar of a window. | `src/frontend/contexts/KeyScope.tsx:44-53` |
| [`ShowTabContext`](contexts/TabContext.tsx.md#interface-ShowTabContext) | constant | ×2 | ×3 | Brings tab `id` to the front. Null outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:202` |
| [`UndoDeleteProvider`](contexts/UndoDeleteContext.tsx.md#interface-UndoDeleteProvider) | function | ×2 | ×4 |  | `src/frontend/contexts/UndoDeleteContext.tsx:31-101` |
| [`chatProjectOf`](contexts/TabContext.tsx.md#interface-chatProjectOf) | function | ×2 | ×3 | The project of the tab's chat: a saved chat's is the one its file is in. | `src/frontend/contexts/TabContext.tsx:101-103` |
| [`itemOf`](contexts/TabContext.tsx.md#interface-itemOf) | function | ×2 | ×2 |  | `src/frontend/contexts/TabContext.tsx:86-89` |
| [`useAnimatedBackground`](contexts/SettingsContext.tsx.md#interface-useAnimatedBackground) | function | ×2 | ×2 | Null while the setting is not yet known. | `src/frontend/contexts/SettingsContext.tsx:68-71` |
| [`useKeyScope`](contexts/KeyScope.tsx.md#interface-useKeyScope) | constant | ×2 | ×2 | The box around a component, null for the app itself. | `src/frontend/contexts/KeyScope.tsx:10` |
| [`useSettings`](contexts/SettingsContext.tsx.md#interface-useSettings) | function | ×2 | ×2 |  | `src/frontend/contexts/SettingsContext.tsx:43-45` |
| [`useShowsSessions`](contexts/useShowsSessions.ts.md#interface-useShowsSessions) | function | ×2 | ×2 | Until the user chose, they show unless the Neovim editor is on: its users open sessions with the pickers. | `src/frontend/contexts/useShowsSessions.ts:8-12` |
| [`useSteadyTab`](contexts/TabContext.tsx.md#interface-useSteadyTab) | function | ×2 | ×2 | Like `useTabValue`, for a reader that does not show whether the tab is in front. | `src/frontend/contexts/TabContext.tsx:149-155` |
| [`ChromeTabContext`](contexts/TabContext.tsx.md#interface-ChromeTabContext) | constant | ×1 | ×2 | Separate from `TabContext`: React schedules every consumer under an outer provider of the same context, so sharing one… | `src/frontend/contexts/TabContext.tsx:127` |
| [`ContentShownContext`](contexts/TabContext.tsx.md#interface-ContentShownContext) | constant | ×1 | ×2 | Whether a view's content, which lies outside every tab, can be seen; true for everything else. | `src/frontend/contexts/TabContext.tsx:183` |
| [`DISMISSAL_WORDING`](contexts/UndoDeleteContext.tsx.md#interface-DISMISSAL_WORDING) | constant | ×1 | ×1 |  | `src/frontend/contexts/UndoDeleteContext.tsx:14` |
| [`NeovimSetting`](contexts/SettingsContext.tsx.md#interface-NeovimSetting) | interface | ×1 | ×1 |  | `src/frontend/contexts/SettingsContext.tsx:26-31` |
| [`ProjectProvider`](contexts/ProjectContext.tsx.md#interface-ProjectProvider) | function | ×1 | ×2 |  | `src/frontend/contexts/ProjectContext.tsx:61-73` |
| [`ReadsAfterFirstPaint`](contexts/FirstPaintContext.tsx.md#interface-ReadsAfterFirstPaint) | function | ×1 | ×2 | Holds reads of `children` back until their first paint: those of `usePolling`, `useLoadWhile`, `useResourceOnMount` and… | `src/frontend/contexts/FirstPaintContext.tsx:17-29` |
| [`SettingsProvider`](contexts/SettingsContext.tsx.md#interface-SettingsProvider) | function | ×1 | ×2 |  | `src/frontend/contexts/SettingsContext.tsx:73-94` |
| [`StartupReadProvider`](contexts/StartupReadContext.tsx.md#interface-StartupReadProvider) | function | ×1 | ×2 |  | `src/frontend/contexts/StartupReadContext.tsx:12-41` |
| [`TabActions`](contexts/TabContext.tsx.md#interface-TabActions) | interface | ×1 | ×1 | Actions bound to one tab; each is stable for the tab's lifetime. | `src/frontend/contexts/TabContext.tsx:106-115` |
| [`TabActivityContext`](contexts/TabContext.tsx.md#interface-TabActivityContext) | constant | ×1 | ×2 | Records that the user worked in tab `id` now: what orders the tab picker. Null outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:208` |
| [`TabContext`](contexts/TabContext.tsx.md#interface-TabContext) | constant | ×1 | ×2 |  | `src/frontend/contexts/TabContext.tsx:123` |
| [`TabPeekContext`](contexts/TabContext.tsx.md#interface-TabPeekContext) | constant | ×1 | ×2 | Id of the tab the tab picker previews, null while it previews none. | `src/frontend/contexts/TabContext.tsx:218` |
| [`TabProvider`](contexts/TabContext.tsx.md#interface-TabProvider) | function | ×1 | ×2 | Puts `children` into `tab`. `actions` must be stable. | `src/frontend/contexts/TabContext.tsx:139-146` |
| [`tabWorkingDirectory`](contexts/tabWorkingDirectory.ts.md#interface-tabWorkingDirectory) | function | ×1 | ×1 |  | `src/frontend/contexts/tabWorkingDirectory.ts:15-17` |
| [`useStartupRead`](contexts/StartupReadContext.tsx.md#interface-useStartupRead) | function | ×1 | ×2 | Runs a startup read, once more by itself after a first failure, and answers why it failed. A new `load` starts it… | `src/frontend/contexts/StartupReadContext.tsx:47-87` |
| [`useTabValue`](contexts/TabContext.tsx.md#interface-useTabValue) | function | ×1 | ×1 | The enclosing tab, in the app's chrome the tab in front, null outside both. | `src/frontend/contexts/TabContext.tsx:165-168` |
| [`useWorkingDirectory`](contexts/tabWorkingDirectory.ts.md#interface-useWorkingDirectory) | function | ×1 | ×1 | `tabWorkingDirectory` that re-renders when it changes. | `src/frontend/contexts/tabWorkingDirectory.ts:20-23` |

**`useTabActive`** · `src/frontend/contexts/TabContext.tsx:178-180` · function · ×26 files · ×27 uses

```tsx
export function useTabActive(): boolean
```

Whether the enclosing tab is frontmost; true outside a tab.

**`WorkspaceItem`** · `src/frontend/contexts/TabContext.tsx:11-45` · interface · ×24 files · ×58 uses

```tsx
export interface WorkspaceItem
```

**`useTab`** · `src/frontend/contexts/TabContext.tsx:171-175` · function · ×19 files · ×23 uses

```tsx
export function useTab(): TabContextValue
```

The enclosing tab; in the app's chrome the tab in front. Throws outside a `TabManager`.

**`useHostAccess`** · `src/frontend/contexts/SettingsContext.tsx:58-60` · function · ×16 files · ×15 uses

```tsx
export function useHostAccess(): boolean
```

False until the backend config says otherwise.

**`useUndoDelete`** · `src/frontend/contexts/UndoDeleteContext.tsx:103-105` · function · ×14 files · ×14 uses

```tsx
export function useUndoDelete(): UndoDeleteContextValue
```

**`useIsOwnKeyTarget`** · `src/frontend/contexts/KeyScope.tsx:38-41` · function · ×11 files · ×11 uses

```tsx
export function useIsOwnKeyTarget(): (target: EventTarget | null) => boolean
```

Tells whether a press on `target` belongs to the box around the calling component, or to the app outside every box.

**`threadItem`** · `src/frontend/contexts/TabContext.tsx:56-58` · function · ×9 files · ×9 uses

```tsx
export function threadItem(summary: Pick<ThreadSummary, "cwd" | "threadId">, projectSlug: string | null): WorkspaceItem
```

**`shownItem`** · `src/frontend/contexts/TabContext.tsx:82-84` · function · ×8 files · ×13 uses

```tsx
export function shownItem(tab: Tab): WorkspaceItem | null
```

The item the tab shows; null when it shows its chat (no item, or the item is hidden behind the chat).

**`useReadTabActive`** · `src/frontend/contexts/TabContext.tsx:160-162` · function · ×8 files · ×8 uses

```tsx
export function useReadTabActive(): () => boolean
```

Tells whether the enclosing tab is frontmost, at the time of the call; true outside a tab. For handlers: it renders nothing on a switch.

**`useTabId`** · `src/frontend/contexts/TabContext.tsx:192-194` · function · ×8 files · ×9 uses

```tsx
export function useTabId(): string | null
```

Id of the enclosing tab, in the app's chrome of the tab in front, null outside both.

**`piThreadOf`** · `src/frontend/contexts/TabContext.tsx:92-94` · function · ×7 files · ×15 uses

```tsx
export function piThreadOf(tab: Tab): string | null
```

The agent thread the tab shows, null on any other surface or before its first message.

**`Tab`** · `src/frontend/contexts/TabContext.tsx:65-79` · interface · ×6 files · ×59 uses

```tsx
export interface Tab
```

**`fileItem`** · `src/frontend/contexts/TabContext.tsx:61-63` · function · ×6 files · ×6 uses

```tsx
export function fileItem(path: string, projectSlug: string | null, workbenches: readonly WorkbenchKind[] = WORKBENCH_KINDS): WorkspaceItem
```

`workbenches` are the kinds that can open here.

**`useAreReadsDue`** · `src/frontend/contexts/FirstPaintContext.tsx:10` · constant · ×6 files · ×6 uses

```tsx
export const useAreReadsDue
```

Whether a read that waits for the first paint may start.

**`useIsHostAccessDenied`** · `src/frontend/contexts/SettingsContext.tsx:63-65` · function · ×6 files · ×8 uses

```tsx
export function useIsHostAccessDenied(): boolean
```

For views that show host-only parts until the backend config refuses them, so that these do not appear late.

**`useNeovimSetting`** · `src/frontend/contexts/SettingsContext.tsx:48-50` · function · ×6 files · ×6 uses

```tsx
export function useNeovimSetting(): NeovimSetting
```

Unavailable outside a `SettingsProvider`.

**`useTabWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:26-35` · function · ×6 files · ×6 uses

```ts
export function useTabWorkingDirectory(directory: string | null | undefined): void
```

Makes `directory` the enclosing tab's working directory while the caller is mounted; nothing outside a tab.

**`useProject`** · `src/frontend/contexts/ProjectContext.tsx:24-26` · function · ×5 files · ×5 uses

```tsx
export function useProject(): ProjectContextState
```

**`TabConfig`** · `src/frontend/contexts/SettingsContext.tsx:10-16` · interface · ×4 files · ×6 uses

```tsx
export interface TabConfig
```

**`newPiItem`** · `src/frontend/contexts/TabContext.tsx:51-54` · function · ×4 files · ×4 uses

```tsx
export function newPiItem(directory: string, projectSlug: string | null): WorkspaceItem
```

**`useDisplayName`** · `src/frontend/contexts/ProjectContext.tsx:56-59` · function · ×4 files · ×4 uses

```tsx
export function useDisplayName(): (slug: string | null | undefined, path: string) => string | undefined
```

Looks up the name a project gives one of its files; finds none outside a `ProjectProvider`.

**`useMarkTabActivity`** · `src/frontend/contexts/TabContext.tsx:211-215` · function · ×4 files · ×4 uses

```tsx
export function useMarkTabActivity(): () => void
```

Marks the enclosing tab as worked in, for the tab picker's order.

**`useTabShown`** · `src/frontend/contexts/TabContext.tsx:221-225` · function · ×4 files · ×4 uses

```tsx
export function useTabShown(): boolean
```

Whether the enclosing tab is on screen: in front or previewed by the tab picker; true outside a tab.

**`TabContextValue`** · `src/frontend/contexts/TabContext.tsx:117-121` · interface · ×3 files · ×3 uses

```tsx
export interface TabContextValue extends TabActions
```

**`keyScopeOf`** · `src/frontend/contexts/KeyScope.tsx:29-35` · function · ×3 files · ×3 uses

```tsx
export function keyScopeOf(target: EventTarget | null): Element | null
```

The box a key or press on `target` belongs to, null for the app itself.

**`showingItem`** · `src/frontend/contexts/TabContext.tsx:96-98` · function · ×3 files · ×13 uses

```tsx
export function showingItem(item: WorkspaceItem): Pick<Tab, "workspaceItem" | "projectSlug" | "itemHidden">
```

**`useIsInFront`** · `src/frontend/contexts/TabContext.tsx:186-189` · function · ×3 files · ×3 uses

```tsx
export function useIsInFront(): boolean
```

Whether what the caller reads can be seen: its tab is in front, or the view it lies in shows.

**`CloseTabContext`** · `src/frontend/contexts/TabContext.tsx:205` · constant · ×2 files · ×3 uses

```tsx
export const CloseTabContext
```

Close a tab. Stable, unlike the tab strip's value: reading it renders nothing when the tabs change.

**`DEFAULT_TAB_CONFIG`** · `src/frontend/contexts/SettingsContext.tsx:19-24` · constant · ×2 files · ×3 uses

```tsx
export const DEFAULT_TAB_CONFIG: TabConfig
```

The blank model is filled with the user's last used one: never name a model here

**`HostScaleContext`** · `src/frontend/contexts/HostScaleContext.ts:4` · constant · ×2 files · ×3 uses

```ts
export const HostScaleContext
```

**`KeyScope`** · `src/frontend/contexts/KeyScope.tsx:55-81` · function · ×2 files · ×6 uses

```tsx
export function KeyScope({ name = "", hasOwnKeys = true, onPointerDownCapture, onFocusCapture, ...props }: ComponentProps<"div"> & { name?: string; hasOwnKeys?: boolean })
```

**`KeyScopeHandle`** · `src/frontend/contexts/KeyScope.tsx:44-53` · function · ×2 files · ×4 uses

```tsx
export function KeyScopeHandle({ name, ...props }: ComponentProps<"div"> & { name: string })
```

A part of the box `name` that lies elsewhere on the page, such as the bar of a window.

**`ShowTabContext`** · `src/frontend/contexts/TabContext.tsx:202` · constant · ×2 files · ×3 uses

```tsx
export const ShowTabContext
```

Brings tab `id` to the front. Null outside a `TabManager`.

**`UndoDeleteProvider`** · `src/frontend/contexts/UndoDeleteContext.tsx:31-101` · function · ×2 files · ×4 uses

```tsx
export function UndoDeleteProvider({ children }: { children: ReactNode })
```

**`chatProjectOf`** · `src/frontend/contexts/TabContext.tsx:101-103` · function · ×2 files · ×3 uses

```tsx
export function chatProjectOf(tab: Tab): string | null
```

The project of the tab's chat: a saved chat's is the one its file is in.

**`itemOf`** · `src/frontend/contexts/TabContext.tsx:86-89` · function · ×2 files · ×2 uses

```tsx
export function itemOf<K extends WorkspaceItem["kind"]>(tab: Tab, kind: K): (WorkspaceItem & { kind: K }) | null
```

**`useAnimatedBackground`** · `src/frontend/contexts/SettingsContext.tsx:68-71` · function · ×2 files · ×2 uses

```tsx
export function useAnimatedBackground(): boolean | null
```

Null while the setting is not yet known.

**`useKeyScope`** · `src/frontend/contexts/KeyScope.tsx:10` · constant · ×2 files · ×2 uses

```tsx
export const useKeyScope
```

The box around a component, null for the app itself.

**`useSettings`** · `src/frontend/contexts/SettingsContext.tsx:43-45` · function · ×2 files · ×2 uses

```tsx
export function useSettings(): SettingsValue
```

**`useShowsSessions`** · `src/frontend/contexts/useShowsSessions.ts:8-12` · function · ×2 files · ×2 uses

```ts
export function useShowsSessions(): [boolean, (isShown: boolean) => void]
```

Until the user chose, they show unless the Neovim editor is on: its users open sessions with the pickers.

**`useSteadyTab`** · `src/frontend/contexts/TabContext.tsx:149-155` · function · ×2 files · ×2 uses

```tsx
export function useSteadyTab(): SteadyTab | null
```

Like `useTabValue`, for a reader that does not show whether the tab is in front.

**`ChromeTabContext`** · `src/frontend/contexts/TabContext.tsx:127` · constant · ×1 files · ×2 uses

```tsx
export const ChromeTabContext
```

Separate from `TabContext`: React schedules every consumer under an outer provider of the same context, so sharing one would re-render every tab on a switch

**`ContentShownContext`** · `src/frontend/contexts/TabContext.tsx:183` · constant · ×1 files · ×2 uses

```tsx
export const ContentShownContext
```

Whether a view's content, which lies outside every tab, can be seen; true for everything else.

**`DISMISSAL_WORDING`** · `src/frontend/contexts/UndoDeleteContext.tsx:14` · constant · ×1 files · ×1 uses

```tsx
export const DISMISSAL_WORDING: RemovalWording
```

**`NeovimSetting`** · `src/frontend/contexts/SettingsContext.tsx:26-31` · interface · ×1 files · ×1 uses

```tsx
export interface NeovimSetting
```

**`ProjectProvider`** · `src/frontend/contexts/ProjectContext.tsx:61-73` · function · ×1 files · ×2 uses

```tsx
export function ProjectProvider({ children }: { children: ReactNode })
```

**`ReadsAfterFirstPaint`** · `src/frontend/contexts/FirstPaintContext.tsx:17-29` · function · ×1 files · ×2 uses

```tsx
export function ReadsAfterFirstPaint({ children }: { children: ReactNode })
```

Holds reads of `children` back until their first paint: those of `usePolling`, `useLoadWhile`, `useResourceOnMount`
and any effect that asks `useAreReadsDue`. Other reads start at once, so read what that paint shows with one of those.
After a press React runs effects before the paint, so a dozen requests started in them are waited for.

**`SettingsProvider`** · `src/frontend/contexts/SettingsContext.tsx:73-94` · function · ×1 files · ×2 uses

```tsx
export function SettingsProvider({ children }: { children: ReactNode })
```

**`StartupReadProvider`** · `src/frontend/contexts/StartupReadContext.tsx:12-41` · function · ×1 files · ×2 uses

```tsx
export function StartupReadProvider({ children }: { children: ReactNode })
```

**`TabActions`** · `src/frontend/contexts/TabContext.tsx:106-115` · interface · ×1 files · ×1 uses

```tsx
export interface TabActions
```

Actions bound to one tab; each is stable for the tab's lifetime.

**`TabActivityContext`** · `src/frontend/contexts/TabContext.tsx:208` · constant · ×1 files · ×2 uses

```tsx
export const TabActivityContext
```

Records that the user worked in tab `id` now: what orders the tab picker. Null outside a `TabManager`.

**`TabContext`** · `src/frontend/contexts/TabContext.tsx:123` · constant · ×1 files · ×2 uses

```tsx
export const TabContext
```

**`TabPeekContext`** · `src/frontend/contexts/TabContext.tsx:218` · constant · ×1 files · ×2 uses

```tsx
export const TabPeekContext
```

Id of the tab the tab picker previews, null while it previews none.

**`TabProvider`** · `src/frontend/contexts/TabContext.tsx:139-146` · function · ×1 files · ×2 uses

```tsx
export function TabProvider({ tab, isActive, actions, children }: { tab: Tab; isActive: boolean; actions: TabActions; children: ReactNode })
```

Puts `children` into `tab`. `actions` must be stable.

**`tabWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function tabWorkingDirectory(tabId: string): string | undefined
```

**`useStartupRead`** · `src/frontend/contexts/StartupReadContext.tsx:47-87` · function · ×1 files · ×2 uses

```tsx
export function useStartupRead<T>(label: string, load: (signal: AbortSignal) => Promise<T>, apply: (value: T) => void, enabled = true): string | null
```

Runs a startup read, once more by itself after a first failure, and answers why it failed.
A new `load` starts it again, so keep it stable.

**`useTabValue`** · `src/frontend/contexts/TabContext.tsx:165-168` · function · ×1 files · ×1 uses

```tsx
export function useTabValue(): TabContextValue | null
```

The enclosing tab, in the app's chrome the tab in front, null outside both.

**`useWorkingDirectory`** · `src/frontend/contexts/tabWorkingDirectory.ts:20-23` · function · ×1 files · ×1 uses

```ts
export function useWorkingDirectory(tabId: string | null): string | undefined
```

`tabWorkingDirectory` that re-renders when it changes.

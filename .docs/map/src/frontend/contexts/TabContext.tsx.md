# `src/frontend/contexts/TabContext.tsx`

Defines what a workspace tab is and can show, and hands the current tab to the components inside it.

A tab always holds a chat and can hold one item over it, such as a canvas, document, agent thread, factory board or plugin page. Surfaces read their tab here, and helpers of this file build the items for agent threads and files; other items are built by the code that opens them. The app's chrome (sidebar, pickers) gets the tab in front through a context of its own.

Consumes:
- Tab values and actions supplied by the tab manager
- The workbench's rule for which file kinds it opens
- The history file's name, which names a saved chat's project

Provides:
- The model of a tab and its items, with the mapping from item kind to surface
- The project of a tab's chat, apart from the project of the item over it
- Builders for agent thread and file items
- The enclosing tab, or in the chrome the tab in front; the enclosing tab's id alone is also offered, null in the chrome
- The rule for whether a tab is on screen (in front or previewed by the tab picker), which streamed rendering and the folder diff's polling pause on, while factory polling pauses unless the tab is in front; a view outside a tab always counts as shown
- A way to mark a tab as worked in, which orders the tab picker

Invariants:
- A tab never reads the chrome's context: a shared context would re-render every tab on each switch
- Tabs stay mounted in the background, so key listeners must check that their tab is active
- Whoever makes a tab show its chat again sets its project to the chat's; whoever creates a tab sets `chatProjectSlug`

Facts:
- `chatProjectSlug` counts only for an unsaved chat: a saved chat's project is read from its history file, so read either through `chatProjectOf`
- While an item is shown, `projectSlug` is the item's project, which a chat mounted beneath it also reads
- The meaning of an item's `path` depends on its kind: a `plugin` item holds its plugin's name and the project in `projectSlug`, a `factory` item `<repo>` or `<task id>@<repo>` (built in `features/factory/items.ts`; the comment on `path` here says `<repo>/<task id>`, which is wrong), a `diff` or `changelog` item a mounted directory
- A hidden item is still held: the chat merely covers it
- An agent item with a session id instead of a thread is a legacy form: its surface rewrites it to the session's thread, or shows a read-only transcript when no thread is listed for the session
- A renamed workbench file keeps its original path as `sessionKey`, so its editor session goes on

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](SettingsContext.tsx.md)
- [`src/frontend/lib/domain/historyFile.ts`](../lib/domain/historyFile.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md)
- [`src/frontend/lib/domain/types.ts`](../lib/domain/types.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../lib/domain/workbench.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../app/_components/AppChrome.tsx.md)
- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/FloatViewButton.tsx`](../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/deepLink.ts`](../app/_components/deepLink.ts.md)
- [`src/frontend/app/_components/useTabChat.ts`](../app/_components/useTabChat.ts.md)
- [`src/frontend/app/_components/useTabRecording.ts`](../app/_components/useTabRecording.ts.md)
- [`src/frontend/components/content/VisualActions.tsx`](../components/content/VisualActions.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/diagram/DiagramSurface.tsx`](../components/diagram/DiagramSurface.tsx.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/TabView.tsx`](../components/ui/snap-view/TabView.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](tabWorkingDirectory.ts.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/ChatPicker.tsx`](../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../features/chat/useChatPersistence.ts.md)
- [`src/frontend/features/chat/useEnabledTools.ts`](../features/chat/useEnabledTools.ts.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../features/chat/useFilePicker.ts.md)
- [`src/frontend/features/chat/useSeedModel.ts`](../features/chat/useSeedModel.ts.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/conversation/useAttachmentLabel.ts`](../features/conversation/useAttachmentLabel.ts.md)
- [`src/frontend/features/conversation/useConversationRecording.ts`](../features/conversation/useConversationRecording.ts.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](../features/editor/architecture/useNodeClipboard.ts.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../features/editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/factory/FactorySurface.tsx`](../features/factory/FactorySurface.tsx.md)
- [`src/frontend/features/factory/items.ts`](../features/factory/items.ts.md)
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](../features/factory/panel/DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/FactoryRelease.tsx`](../features/factory/panel/FactoryRelease.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](../features/navigation/itemKinds.ts.md)
- [`src/frontend/features/navigation/tabs.ts`](../features/navigation/tabs.ts.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../features/navigation/workspaceTree.ts.md)
- [`src/frontend/features/pi/LegacySessionTab.tsx`](../features/pi/LegacySessionTab.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../features/pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/frontThread.ts`](../features/pi/frontThread.ts.md)
- [`src/frontend/features/pi/searchFocus.ts`](../features/pi/searchFocus.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../features/pi/usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../features/pi/useThreadPreview.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../features/threads/threadWorkspace.ts.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../features/workbench/snapWorkbenchView.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useFactoryNotices.ts`](../hooks/useFactoryNotices.ts.md)
- [`src/frontend/hooks/useFactoryRead.ts`](../hooks/useFactoryRead.ts.md)
- [`src/frontend/hooks/useOpenAsks.ts`](../hooks/useOpenAsks.ts.md)
- [`src/frontend/hooks/usePlainKeys.ts`](../hooks/usePlainKeys.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTabActive`](#interface-useTabActive) | function | ×29 | ×31 | Whether the enclosing tab is frontmost; true outside a tab. | `src/frontend/contexts/TabContext.tsx:169-171` |
| [`WorkspaceItem`](#interface-WorkspaceItem) | interface | ×25 | ×52 |  | `src/frontend/contexts/TabContext.tsx:20-45` |
| [`useTab`](#interface-useTab) | function | ×17 | ×19 | The enclosing tab; in the app's chrome the tab in front. Throws outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:162-166` |
| [`threadItem`](#interface-threadItem) | function | ×9 | ×9 | The Pi tab item that shows the existing thread `summary`, in its folder. | `src/frontend/contexts/TabContext.tsx:73-75` |
| [`useTabId`](#interface-useTabId) | function | ×7 | ×8 | Id of the enclosing tab, for the app's chrome the tab in front, null outside both. | `src/frontend/contexts/TabContext.tsx:183-185` |
| [`fileItem`](#interface-fileItem) | function | ×6 | ×5 | The item that shows the file `path`: in the workbench when it is available and the file is one of its kinds, else in… | `src/frontend/contexts/TabContext.tsx:78-80` |
| [`piThreadOf`](#interface-piThreadOf) | function | ×6 | ×15 | The agent thread the tab shows, null on any other surface or before its first message. | `src/frontend/contexts/TabContext.tsx:116-118` |
| [`shownItem`](#interface-shownItem) | function | ×6 | ×12 | The item the tab shows; null when it shows its chat (no item, or the item is hidden behind the chat). | `src/frontend/contexts/TabContext.tsx:99-101` |
| [`Tab`](#interface-Tab) | interface | ×5 | ×57 |  | `src/frontend/contexts/TabContext.tsx:82-96` |
| [`itemOf`](#interface-itemOf) | function | ×4 | ×7 | The tab's shown item when it is of `kind`, else null. | `src/frontend/contexts/TabContext.tsx:110-113` |
| [`useMarkTabActivity`](#interface-useMarkTabActivity) | function | ×4 | ×4 | Marks the enclosing tab as worked in, for the tab picker's order. | `src/frontend/contexts/TabContext.tsx:199-203` |
| [`TabContext`](#interface-TabContext) | constant | ×3 | ×5 |  | `src/frontend/contexts/TabContext.tsx:150` |
| [`newPiItem`](#interface-newPiItem) | function | ×3 | ×3 | A new agent thread in `directory`: any folder, its absolute path is the tab's `repo`. | `src/frontend/contexts/TabContext.tsx:67-70` |
| [`showingItem`](#interface-showingItem) | function | ×3 | ×12 | Tab fields that show `item` on its surface, in its project. | `src/frontend/contexts/TabContext.tsx:121-123` |
| [`useTabShown`](#interface-useTabShown) | function | ×3 | ×3 | Whether the enclosing tab is on screen: in front or previewed by the tab picker; true outside a tab. | `src/frontend/contexts/TabContext.tsx:209-213` |
| [`useTabValue`](#interface-useTabValue) | function | ×3 | ×3 | The enclosing tab, else in the app's chrome the tab in front: a tab never reads the chrome's context, so it never… | `src/frontend/contexts/TabContext.tsx:157-159` |
| [`ShowTabContext`](#interface-ShowTabContext) | constant | ×2 | ×3 | Brings tab `id` to the front. Null outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:188` |
| [`TabContextValue`](#interface-TabContextValue) | interface | ×2 | ×3 |  | `src/frontend/contexts/TabContext.tsx:144-148` |
| [`chatProjectOf`](#interface-chatProjectOf) | function | ×2 | ×3 | The project of the tab's chat: a saved chat's is the one its file is in. | `src/frontend/contexts/TabContext.tsx:126-128` |
| [`tabSurface`](#interface-tabSurface) | function | ×2 | ×2 | The surface the tab shows: its shown item's, else "chat". | `src/frontend/contexts/TabContext.tsx:104-107` |
| [`useIsInFront`](#interface-useIsInFront) | function | ×2 | ×2 | Whether what the caller reads can be seen: its tab is in front, or the view it lies in shows. | `src/frontend/contexts/TabContext.tsx:177-180` |
| [`AppSurface`](#interface-AppSurface) | type | ×1 | ×1 | Top-level workspace mode of a tab. | `src/frontend/contexts/TabContext.tsx:18` |
| [`ChromeTabContext`](#interface-ChromeTabContext) | constant | ×1 | ×2 | Its own context: React schedules every consumer under an outer provider of the same context, so one shared with the… | `src/frontend/contexts/TabContext.tsx:154` |
| [`ContentShownContext`](#interface-ContentShownContext) | constant | ×1 | ×2 | Whether a view's content, which lies outside every tab, can be seen (`SnapContentLayer`); true for everything else. | `src/frontend/contexts/TabContext.tsx:174` |
| [`TabActions`](#interface-TabActions) | interface | ×1 | ×1 | Actions bound to one tab; each is stable for the tab's lifetime. | `src/frontend/contexts/TabContext.tsx:131-142` |
| [`TabActivityContext`](#interface-TabActivityContext) | constant | ×1 | ×2 | Records that the user worked in tab `id` now: what orders the tab picker. Null outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:191` |
| [`TabPeekContext`](#interface-TabPeekContext) | constant | ×1 | ×2 | Id of the tab the tab picker previews, null while it previews none. | `src/frontend/contexts/TabContext.tsx:206` |

<a id="interface-useTabActive"></a>

**`useTabActive`** · `src/frontend/contexts/TabContext.tsx:169-171` · function · ×29 files · ×31 uses

```tsx
export function useTabActive(): boolean
```

Whether the enclosing tab is frontmost; true outside a tab.

<a id="interface-WorkspaceItem"></a>

**`WorkspaceItem`** · `src/frontend/contexts/TabContext.tsx:20-45` · interface · ×25 files · ×52 uses

```tsx
export interface WorkspaceItem
```

<a id="interface-useTab"></a>

**`useTab`** · `src/frontend/contexts/TabContext.tsx:162-166` · function · ×17 files · ×19 uses

```tsx
export function useTab(): TabContextValue
```

The enclosing tab; in the app's chrome the tab in front. Throws outside a `TabManager`.

<a id="interface-threadItem"></a>

**`threadItem`** · `src/frontend/contexts/TabContext.tsx:73-75` · function · ×9 files · ×9 uses

```tsx
export function threadItem(summary: Pick<ThreadSummary, "cwd" | "threadId">, projectSlug: string | null): WorkspaceItem
```

The Pi tab item that shows the existing thread `summary`, in its folder.

<a id="interface-useTabId"></a>

**`useTabId`** · `src/frontend/contexts/TabContext.tsx:183-185` · function · ×7 files · ×8 uses

```tsx
export function useTabId(): string | null
```

Id of the enclosing tab, for the app's chrome the tab in front, null outside both.

<a id="interface-fileItem"></a>

**`fileItem`** · `src/frontend/contexts/TabContext.tsx:78-80` · function · ×6 files · ×5 uses

```tsx
export function fileItem(path: string, projectSlug: string | null, workbench: boolean): WorkspaceItem
```

The item that shows the file `path`: in the workbench when it is available and the file is one of its kinds, else in the document editor.

<a id="interface-piThreadOf"></a>

**`piThreadOf`** · `src/frontend/contexts/TabContext.tsx:116-118` · function · ×6 files · ×15 uses

```tsx
export function piThreadOf(tab: Tab): string | null
```

The agent thread the tab shows, null on any other surface or before its first message.

<a id="interface-shownItem"></a>

**`shownItem`** · `src/frontend/contexts/TabContext.tsx:99-101` · function · ×6 files · ×12 uses

```tsx
export function shownItem(tab: Tab): WorkspaceItem | null
```

The item the tab shows; null when it shows its chat (no item, or the item is hidden behind the chat).

<a id="interface-Tab"></a>

**`Tab`** · `src/frontend/contexts/TabContext.tsx:82-96` · interface · ×5 files · ×57 uses

```tsx
export interface Tab
```

<a id="interface-itemOf"></a>

**`itemOf`** · `src/frontend/contexts/TabContext.tsx:110-113` · function · ×4 files · ×7 uses

```tsx
export function itemOf<K extends WorkspaceItem["kind"]>(tab: Tab, kind: K): (WorkspaceItem & { kind: K }) | null
```

The tab's shown item when it is of `kind`, else null.

<a id="interface-useMarkTabActivity"></a>

**`useMarkTabActivity`** · `src/frontend/contexts/TabContext.tsx:199-203` · function · ×4 files · ×4 uses

```tsx
export function useMarkTabActivity(): () => void
```

Marks the enclosing tab as worked in, for the tab picker's order.

- Chats and agents: a message sent or a model turn ended
- Canvas: a keystroke; documents, notebooks and workbenches: an edit or an agent turn

<a id="interface-TabContext"></a>

**`TabContext`** · `src/frontend/contexts/TabContext.tsx:150` · constant · ×3 files · ×5 uses

```tsx
export const TabContext
```

<a id="interface-newPiItem"></a>

**`newPiItem`** · `src/frontend/contexts/TabContext.tsx:67-70` · function · ×3 files · ×3 uses

```tsx
export function newPiItem(directory: string, projectSlug: string | null): WorkspaceItem
```

A new agent thread in `directory`: any folder, its absolute path is the tab's `repo`.

<a id="interface-showingItem"></a>

**`showingItem`** · `src/frontend/contexts/TabContext.tsx:121-123` · function · ×3 files · ×12 uses

```tsx
export function showingItem(item: WorkspaceItem): Pick<Tab, "workspaceItem" | "projectSlug" | "itemHidden">
```

Tab fields that show `item` on its surface, in its project.

<a id="interface-useTabShown"></a>

**`useTabShown`** · `src/frontend/contexts/TabContext.tsx:209-213` · function · ×3 files · ×3 uses

```tsx
export function useTabShown(): boolean
```

Whether the enclosing tab is on screen: in front or previewed by the tab picker; true outside a tab.

<a id="interface-useTabValue"></a>

**`useTabValue`** · `src/frontend/contexts/TabContext.tsx:157-159` · function · ×3 files · ×3 uses

```tsx
export function useTabValue(): TabContextValue | null
```

The enclosing tab, else in the app's chrome the tab in front: a tab never reads the chrome's context, so it never subscribes to it.

<a id="interface-ShowTabContext"></a>

**`ShowTabContext`** · `src/frontend/contexts/TabContext.tsx:188` · constant · ×2 files · ×3 uses

```tsx
export const ShowTabContext
```

Brings tab `id` to the front. Null outside a `TabManager`.

<a id="interface-TabContextValue"></a>

**`TabContextValue`** · `src/frontend/contexts/TabContext.tsx:144-148` · interface · ×2 files · ×3 uses

```tsx
export interface TabContextValue extends TabActions
```

<a id="interface-chatProjectOf"></a>

**`chatProjectOf`** · `src/frontend/contexts/TabContext.tsx:126-128` · function · ×2 files · ×3 uses

```tsx
export function chatProjectOf(tab: Tab): string | null
```

The project of the tab's chat: a saved chat's is the one its file is in.

<a id="interface-tabSurface"></a>

**`tabSurface`** · `src/frontend/contexts/TabContext.tsx:104-107` · function · ×2 files · ×2 uses

```tsx
export function tabSurface(tab: Tab): AppSurface
```

The surface the tab shows: its shown item's, else "chat".

<a id="interface-useIsInFront"></a>

**`useIsInFront`** · `src/frontend/contexts/TabContext.tsx:177-180` · function · ×2 files · ×2 uses

```tsx
export function useIsInFront(): boolean
```

Whether what the caller reads can be seen: its tab is in front, or the view it lies in shows.

<a id="interface-AppSurface"></a>

**`AppSurface`** · `src/frontend/contexts/TabContext.tsx:18` · type · ×1 files · ×1 uses

```tsx
export type AppSurface
```

Top-level workspace mode of a tab.

<a id="interface-ChromeTabContext"></a>

**`ChromeTabContext`** · `src/frontend/contexts/TabContext.tsx:154` · constant · ×1 files · ×2 uses

```tsx
export const ChromeTabContext
```

Its own context: React schedules every consumer under an outer provider of the same context, so one shared with the tabs would re-render every tab on a switch

<a id="interface-ContentShownContext"></a>

**`ContentShownContext`** · `src/frontend/contexts/TabContext.tsx:174` · constant · ×1 files · ×2 uses

```tsx
export const ContentShownContext
```

Whether a view's content, which lies outside every tab, can be seen (`SnapContentLayer`); true for everything else.

<a id="interface-TabActions"></a>

**`TabActions`** · `src/frontend/contexts/TabContext.tsx:131-142` · interface · ×1 files · ×1 uses

```tsx
export interface TabActions
```

Actions bound to one tab; each is stable for the tab's lifetime.

<a id="interface-TabActivityContext"></a>

**`TabActivityContext`** · `src/frontend/contexts/TabContext.tsx:191` · constant · ×1 files · ×2 uses

```tsx
export const TabActivityContext
```

Records that the user worked in tab `id` now: what orders the tab picker. Null outside a `TabManager`.

<a id="interface-TabPeekContext"></a>

**`TabPeekContext`** · `src/frontend/contexts/TabContext.tsx:206` · constant · ×1 files · ×2 uses

```tsx
export const TabPeekContext
```

Id of the tab the tab picker previews, null while it previews none.

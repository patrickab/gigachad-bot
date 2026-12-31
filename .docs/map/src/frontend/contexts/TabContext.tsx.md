# `src/frontend/contexts/TabContext.tsx`

Defines what a workspace tab is and can show, and hands the current tab to the components inside it.

A tab always holds a chat and can hold one item over it, such as a document, agent thread, factory board, changelog or a registered view. Surfaces read their tab here, and helpers build the items for agent threads and files; the app's chrome gets the tab in front through a context of its own.

Consumes:
- Tab values and actions supplied by the tab manager
- The workbench's rule for which file kinds it opens
- The history file's name, which names a saved chat's project

Provides:
- The model of a tab and its items, with the mapping from each item kind to its surface
- A `view` item kind for any registered view without a surface of its own
- The project of a tab's chat, apart from the project of the item over it
- Builders for agent thread and file items
- The enclosing tab, or in the chrome the tab in front
- Whether a tab or a view's content can be seen, which streaming and polling pause on
- A way to mark a tab as worked in, which orders the tab picker

Invariants:
- A tab never reads the chrome's context: a shared context would re-render every tab on each switch
- Tabs stay mounted in the background, so key listeners must check that their tab is active
- A new item kind needs an entry in the surface mapping here

Facts:
- `chatProjectSlug` counts only for an unsaved chat: read the chat's project through `chatProjectOf`
- The meaning of an item's `path` depends on its kind: a `factory` item holds `<repo>` or `<task id>@<repo>` (features/factory/items.ts), so the comment here saying `<repo>/<task id>` is wrong; a `diff` or `changelog` item a mounted directory; a `view` item its view's path
- A hidden item is still held: the chat merely covers it
- An agent item with a session id instead of a thread is a legacy form that its surface rewrites
- A renamed workbench file keeps its original path as `sessionKey`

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
- [`src/frontend/components/ui/snap-view/Stage.tsx`](../components/ui/snap-view/Stage.tsx.md)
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
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../features/conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/conversation/useAttachmentLabel.ts`](../features/conversation/useAttachmentLabel.ts.md)
- [`src/frontend/features/conversation/useConversationRecording.ts`](../features/conversation/useConversationRecording.ts.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](../features/editor/architecture/useNodeClipboard.ts.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/editor/diff/useBranchDiff.ts`](../features/editor/diff/useBranchDiff.ts.md)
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
- [`src/frontend/features/pi/projectThread.ts`](../features/pi/projectThread.ts.md)
- [`src/frontend/features/pi/searchFocus.ts`](../features/pi/searchFocus.ts.md)
- [`src/frontend/features/pi/session-page/OpenCount.tsx`](../features/pi/session-page/OpenCount.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../features/pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../features/pi/session-page/SessionOverview.tsx.md)
- [`src/frontend/features/pi/session-page/useOverviewOnEntry.ts`](../features/pi/session-page/useOverviewOnEntry.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../features/pi/usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../features/pi/useThreadPreview.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../features/threads/threadWorkspace.ts.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../features/workbench/MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../features/workbench/WorkbenchFrame.tsx.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../features/workbench/snapWorkbenchView.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useFactoryNotices.ts`](../hooks/useFactoryNotices.ts.md)
- [`src/frontend/hooks/useFactoryRead.ts`](../hooks/useFactoryRead.ts.md)
- [`src/frontend/hooks/usePlainKeys.ts`](../hooks/usePlainKeys.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTabActive`](#interface-useTabActive) | function | ×35 | ×37 | Whether the enclosing tab is frontmost; true outside a tab. | `src/frontend/contexts/TabContext.tsx:163-165` |
| [`WorkspaceItem`](#interface-WorkspaceItem) | interface | ×25 | ×52 |  | `src/frontend/contexts/TabContext.tsx:13-47` |
| [`useTab`](#interface-useTab) | function | ×18 | ×21 | The enclosing tab; in the app's chrome the tab in front. Throws outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:156-160` |
| [`threadItem`](#interface-threadItem) | function | ×10 | ×10 |  | `src/frontend/contexts/TabContext.tsx:71-73` |
| [`useTabId`](#interface-useTabId) | function | ×9 | ×10 | Id of the enclosing tab, in the app's chrome of the tab in front, null outside both. | `src/frontend/contexts/TabContext.tsx:177-179` |
| [`piThreadOf`](#interface-piThreadOf) | function | ×8 | ×19 | The agent thread the tab shows, null on any other surface or before its first message. | `src/frontend/contexts/TabContext.tsx:112-114` |
| [`shownItem`](#interface-shownItem) | function | ×7 | ×12 | The item the tab shows; null when it shows its chat (no item, or the item is hidden behind the chat). | `src/frontend/contexts/TabContext.tsx:97-99` |
| [`fileItem`](#interface-fileItem) | function | ×6 | ×6 | `workbenches` are the kinds that can open here. | `src/frontend/contexts/TabContext.tsx:76-78` |
| [`Tab`](#interface-Tab) | interface | ×5 | ×59 |  | `src/frontend/contexts/TabContext.tsx:80-94` |
| [`newPiItem`](#interface-newPiItem) | function | ×4 | ×4 |  | `src/frontend/contexts/TabContext.tsx:66-69` |
| [`useMarkTabActivity`](#interface-useMarkTabActivity) | function | ×4 | ×4 | Marks the enclosing tab as worked in, for the tab picker's order. | `src/frontend/contexts/TabContext.tsx:193-197` |
| [`useTabShown`](#interface-useTabShown) | function | ×4 | ×4 | Whether the enclosing tab is on screen: in front or previewed by the tab picker; true outside a tab. | `src/frontend/contexts/TabContext.tsx:203-207` |
| [`useTabValue`](#interface-useTabValue) | function | ×4 | ×4 | The enclosing tab, in the app's chrome the tab in front, null outside both. | `src/frontend/contexts/TabContext.tsx:150-153` |
| [`itemOf`](#interface-itemOf) | function | ×3 | ×6 |  | `src/frontend/contexts/TabContext.tsx:106-109` |
| [`showingItem`](#interface-showingItem) | function | ×3 | ×13 |  | `src/frontend/contexts/TabContext.tsx:116-118` |
| [`ShowTabContext`](#interface-ShowTabContext) | constant | ×2 | ×3 | Brings tab `id` to the front. Null outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:187` |
| [`TabContext`](#interface-TabContext) | constant | ×2 | ×4 |  | `src/frontend/contexts/TabContext.tsx:143` |
| [`TabContextValue`](#interface-TabContextValue) | interface | ×2 | ×3 |  | `src/frontend/contexts/TabContext.tsx:137-141` |
| [`chatProjectOf`](#interface-chatProjectOf) | function | ×2 | ×3 | The project of the tab's chat: a saved chat's is the one its file is in. | `src/frontend/contexts/TabContext.tsx:121-123` |
| [`tabSurface`](#interface-tabSurface) | function | ×2 | ×2 |  | `src/frontend/contexts/TabContext.tsx:101-104` |
| [`useIsInFront`](#interface-useIsInFront) | function | ×2 | ×2 | Whether what the caller reads can be seen: its tab is in front, or the view it lies in shows. | `src/frontend/contexts/TabContext.tsx:171-174` |
| [`AppSurface`](#interface-AppSurface) | type | ×1 | ×1 |  | `src/frontend/contexts/TabContext.tsx:11` |
| [`ChromeTabContext`](#interface-ChromeTabContext) | constant | ×1 | ×2 | Separate from `TabContext`: React schedules every consumer under an outer provider of the same context, so sharing one… | `src/frontend/contexts/TabContext.tsx:147` |
| [`ContentShownContext`](#interface-ContentShownContext) | constant | ×1 | ×2 | Whether a view's content, which lies outside every tab, can be seen; true for everything else. | `src/frontend/contexts/TabContext.tsx:168` |
| [`TabActions`](#interface-TabActions) | interface | ×1 | ×1 | Actions bound to one tab; each is stable for the tab's lifetime. | `src/frontend/contexts/TabContext.tsx:126-135` |
| [`TabActivityContext`](#interface-TabActivityContext) | constant | ×1 | ×2 | Records that the user worked in tab `id` now: what orders the tab picker. Null outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:190` |
| [`TabPeekContext`](#interface-TabPeekContext) | constant | ×1 | ×2 | Id of the tab the tab picker previews, null while it previews none. | `src/frontend/contexts/TabContext.tsx:200` |
| [`useEnclosingTabId`](#interface-useEnclosingTabId) | function | ×1 | ×1 | Id of the enclosing tab, null everywhere else, the app's chrome included. | `src/frontend/contexts/TabContext.tsx:182-184` |

<a id="interface-useTabActive"></a>

**`useTabActive`** · `src/frontend/contexts/TabContext.tsx:163-165` · function · ×35 files · ×37 uses

```tsx
export function useTabActive(): boolean
```

Whether the enclosing tab is frontmost; true outside a tab.

<a id="interface-WorkspaceItem"></a>

**`WorkspaceItem`** · `src/frontend/contexts/TabContext.tsx:13-47` · interface · ×25 files · ×52 uses

```tsx
export interface WorkspaceItem
```

<a id="interface-useTab"></a>

**`useTab`** · `src/frontend/contexts/TabContext.tsx:156-160` · function · ×18 files · ×21 uses

```tsx
export function useTab(): TabContextValue
```

The enclosing tab; in the app's chrome the tab in front. Throws outside a `TabManager`.

<a id="interface-threadItem"></a>

**`threadItem`** · `src/frontend/contexts/TabContext.tsx:71-73` · function · ×10 files · ×10 uses

```tsx
export function threadItem(summary: Pick<ThreadSummary, "cwd" | "threadId">, projectSlug: string | null): WorkspaceItem
```

<a id="interface-useTabId"></a>

**`useTabId`** · `src/frontend/contexts/TabContext.tsx:177-179` · function · ×9 files · ×10 uses

```tsx
export function useTabId(): string | null
```

Id of the enclosing tab, in the app's chrome of the tab in front, null outside both.

<a id="interface-piThreadOf"></a>

**`piThreadOf`** · `src/frontend/contexts/TabContext.tsx:112-114` · function · ×8 files · ×19 uses

```tsx
export function piThreadOf(tab: Tab): string | null
```

The agent thread the tab shows, null on any other surface or before its first message.

<a id="interface-shownItem"></a>

**`shownItem`** · `src/frontend/contexts/TabContext.tsx:97-99` · function · ×7 files · ×12 uses

```tsx
export function shownItem(tab: Tab): WorkspaceItem | null
```

The item the tab shows; null when it shows its chat (no item, or the item is hidden behind the chat).

<a id="interface-fileItem"></a>

**`fileItem`** · `src/frontend/contexts/TabContext.tsx:76-78` · function · ×6 files · ×6 uses

```tsx
export function fileItem(path: string, projectSlug: string | null, workbenches: readonly WorkbenchKind[] = WORKBENCH_KINDS): WorkspaceItem
```

`workbenches` are the kinds that can open here.

<a id="interface-Tab"></a>

**`Tab`** · `src/frontend/contexts/TabContext.tsx:80-94` · interface · ×5 files · ×59 uses

```tsx
export interface Tab
```

<a id="interface-newPiItem"></a>

**`newPiItem`** · `src/frontend/contexts/TabContext.tsx:66-69` · function · ×4 files · ×4 uses

```tsx
export function newPiItem(directory: string, projectSlug: string | null): WorkspaceItem
```

<a id="interface-useMarkTabActivity"></a>

**`useMarkTabActivity`** · `src/frontend/contexts/TabContext.tsx:193-197` · function · ×4 files · ×4 uses

```tsx
export function useMarkTabActivity(): () => void
```

Marks the enclosing tab as worked in, for the tab picker's order.

<a id="interface-useTabShown"></a>

**`useTabShown`** · `src/frontend/contexts/TabContext.tsx:203-207` · function · ×4 files · ×4 uses

```tsx
export function useTabShown(): boolean
```

Whether the enclosing tab is on screen: in front or previewed by the tab picker; true outside a tab.

<a id="interface-useTabValue"></a>

**`useTabValue`** · `src/frontend/contexts/TabContext.tsx:150-153` · function · ×4 files · ×4 uses

```tsx
export function useTabValue(): TabContextValue | null
```

The enclosing tab, in the app's chrome the tab in front, null outside both.

<a id="interface-itemOf"></a>

**`itemOf`** · `src/frontend/contexts/TabContext.tsx:106-109` · function · ×3 files · ×6 uses

```tsx
export function itemOf<K extends WorkspaceItem["kind"]>(tab: Tab, kind: K): (WorkspaceItem & { kind: K }) | null
```

<a id="interface-showingItem"></a>

**`showingItem`** · `src/frontend/contexts/TabContext.tsx:116-118` · function · ×3 files · ×13 uses

```tsx
export function showingItem(item: WorkspaceItem): Pick<Tab, "workspaceItem" | "projectSlug" | "itemHidden">
```

<a id="interface-ShowTabContext"></a>

**`ShowTabContext`** · `src/frontend/contexts/TabContext.tsx:187` · constant · ×2 files · ×3 uses

```tsx
export const ShowTabContext
```

Brings tab `id` to the front. Null outside a `TabManager`.

<a id="interface-TabContext"></a>

**`TabContext`** · `src/frontend/contexts/TabContext.tsx:143` · constant · ×2 files · ×4 uses

```tsx
export const TabContext
```

<a id="interface-TabContextValue"></a>

**`TabContextValue`** · `src/frontend/contexts/TabContext.tsx:137-141` · interface · ×2 files · ×3 uses

```tsx
export interface TabContextValue extends TabActions
```

<a id="interface-chatProjectOf"></a>

**`chatProjectOf`** · `src/frontend/contexts/TabContext.tsx:121-123` · function · ×2 files · ×3 uses

```tsx
export function chatProjectOf(tab: Tab): string | null
```

The project of the tab's chat: a saved chat's is the one its file is in.

<a id="interface-tabSurface"></a>

**`tabSurface`** · `src/frontend/contexts/TabContext.tsx:101-104` · function · ×2 files · ×2 uses

```tsx
export function tabSurface(tab: Tab): AppSurface
```

<a id="interface-useIsInFront"></a>

**`useIsInFront`** · `src/frontend/contexts/TabContext.tsx:171-174` · function · ×2 files · ×2 uses

```tsx
export function useIsInFront(): boolean
```

Whether what the caller reads can be seen: its tab is in front, or the view it lies in shows.

<a id="interface-AppSurface"></a>

**`AppSurface`** · `src/frontend/contexts/TabContext.tsx:11` · type · ×1 files · ×1 uses

```tsx
export type AppSurface
```

<a id="interface-ChromeTabContext"></a>

**`ChromeTabContext`** · `src/frontend/contexts/TabContext.tsx:147` · constant · ×1 files · ×2 uses

```tsx
export const ChromeTabContext
```

Separate from `TabContext`: React schedules every consumer under an outer provider of the same context, so sharing one would re-render every tab on a switch

<a id="interface-ContentShownContext"></a>

**`ContentShownContext`** · `src/frontend/contexts/TabContext.tsx:168` · constant · ×1 files · ×2 uses

```tsx
export const ContentShownContext
```

Whether a view's content, which lies outside every tab, can be seen; true for everything else.

<a id="interface-TabActions"></a>

**`TabActions`** · `src/frontend/contexts/TabContext.tsx:126-135` · interface · ×1 files · ×1 uses

```tsx
export interface TabActions
```

Actions bound to one tab; each is stable for the tab's lifetime.

<a id="interface-TabActivityContext"></a>

**`TabActivityContext`** · `src/frontend/contexts/TabContext.tsx:190` · constant · ×1 files · ×2 uses

```tsx
export const TabActivityContext
```

Records that the user worked in tab `id` now: what orders the tab picker. Null outside a `TabManager`.

<a id="interface-TabPeekContext"></a>

**`TabPeekContext`** · `src/frontend/contexts/TabContext.tsx:200` · constant · ×1 files · ×2 uses

```tsx
export const TabPeekContext
```

Id of the tab the tab picker previews, null while it previews none.

<a id="interface-useEnclosingTabId"></a>

**`useEnclosingTabId`** · `src/frontend/contexts/TabContext.tsx:182-184` · function · ×1 files · ×1 uses

```tsx
export function useEnclosingTabId(): string | null
```

Id of the enclosing tab, null everywhere else, the app's chrome included.

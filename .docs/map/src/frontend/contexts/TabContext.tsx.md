# `src/frontend/contexts/TabContext.tsx`

Defines a workspace tab and its item (what it shows), item builders, and the React contexts giving components their tab.

A pi item names an agent thread (piThreadOf) or, legacy, a pre-thread Pi session read only by LegacySessionTab. ChromeTabContext is kept separate from TabContext so a tab switch does not re-render every tab.

Consumes:
- TabConfig from SettingsContext
- PiView and LearnView from lib/domain/types
- ThreadSummary from lib/domain/threads

Provides:
- WorkspaceItem, Tab, AppSurface
- newPiItem, threadItem, fileItem, scratchItem
- useTab, useTabActive, useTabId, useMarkTabActivity, useIsPeeked

Facts:
- useTabVisible has no caller anywhere (not even tests)

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](SettingsContext.tsx.md)
- [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md)
- [`src/frontend/lib/domain/types.ts`](../lib/domain/types.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../lib/domain/workbench.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../app/_components/AppChrome.tsx.md)
- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/deepLink.ts`](../app/_components/deepLink.ts.md)
- [`src/frontend/app/_components/useTabChat.ts`](../app/_components/useTabChat.ts.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../components/ui/CommandPicker.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](tabWorkingDirectory.ts.md)
- [`src/frontend/features/chat/ChatPicker.tsx`](../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/chat/EnabledToolsContext.tsx`](../features/chat/EnabledToolsContext.tsx.md)
- [`src/frontend/features/chat/useAttachmentLabel.ts`](../features/chat/useAttachmentLabel.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../features/chat/useChatPersistence.ts.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../features/chat/useFilePicker.ts.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](../features/editor/architecture/useNodeClipboard.ts.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasWorkspace.tsx`](../features/editor/canvas/CanvasWorkspace.tsx.md)
- [`src/frontend/features/editor/canvas/useCanvasView.ts`](../features/editor/canvas/useCanvasView.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../features/editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/factory/FactorySurface.tsx`](../features/factory/FactorySurface.tsx.md)
- [`src/frontend/features/factory/items.ts`](../features/factory/items.ts.md)
- [`src/frontend/features/factory/useTaskSession.ts`](../features/factory/useTaskSession.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](../features/factory/useTaskTimeline.ts.md)
- [`src/frontend/features/learn/LearnModel.tsx`](../features/learn/LearnModel.tsx.md)
- [`src/frontend/features/learn/LearnPlanButton.tsx`](../features/learn/LearnPlanButton.tsx.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](../features/learn/LearnSidebar.tsx.md)
- [`src/frontend/features/learn/LearnSurface.tsx`](../features/learn/LearnSurface.tsx.md)
- [`src/frontend/features/learn/items.ts`](../features/learn/items.ts.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/navigation/tabs.ts`](../features/navigation/tabs.ts.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../features/navigation/workspaceTree.ts.md)
- [`src/frontend/features/pi/LegacySessionTab.tsx`](../features/pi/LegacySessionTab.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](../features/pi/searchFocus.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../features/pi/usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../features/pi/useThreadPreview.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../hooks/useEscapeLayer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceItem`](#interface-WorkspaceItem) | interface | ×20 | ×32 |  | `src/frontend/contexts/TabContext.tsx:18-33` |
| [`useTab`](#interface-useTab) | function | ×16 | ×16 | The enclosing tab; in the app's chrome the tab in front. Throws outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:141-145` |
| [`useTabActive`](#interface-useTabActive) | function | ×13 | ×15 | Whether the enclosing tab is frontmost; true outside a tab. | `src/frontend/contexts/TabContext.tsx:148-150` |
| [`Tab`](#interface-Tab) | interface | ×5 | ×49 |  | `src/frontend/contexts/TabContext.tsx:65-75` |
| [`shownItem`](#interface-shownItem) | function | ×5 | ×7 | The item the tab shows; null when it shows its chat (no item, or the item is hidden behind the chat). | `src/frontend/contexts/TabContext.tsx:78-80` |
| [`itemOf`](#interface-itemOf) | function | ×4 | ×6 | The tab's shown item when it is of `kind`, else null. | `src/frontend/contexts/TabContext.tsx:94-97` |
| [`threadItem`](#interface-threadItem) | function | ×4 | ×4 | The Pi tab item that shows the existing thread `summary`, in its folder. | `src/frontend/contexts/TabContext.tsx:56-58` |
| [`useMarkTabActivity`](#interface-useMarkTabActivity) | function | ×4 | ×4 | Marks the enclosing tab as worked in, for the tab picker's order. | `src/frontend/contexts/TabContext.tsx:166-170` |
| [`useTabId`](#interface-useTabId) | function | ×4 | ×5 | Id of the enclosing tab, for the app's chrome the tab in front, null outside both. | `src/frontend/contexts/TabContext.tsx:153-155` |
| [`fileItem`](#interface-fileItem) | function | ×3 | ×3 | The item that shows the file `path`: in the workbench when it is available and the file is one of its kinds, else in… | `src/frontend/contexts/TabContext.tsx:61-63` |
| [`piThreadOf`](#interface-piThreadOf) | function | ×3 | ×7 | The agent thread the tab shows, null on any other surface or before its first message. | `src/frontend/contexts/TabContext.tsx:100-102` |
| [`scratchItem`](#interface-scratchItem) | function | ×3 | ×3 | A new unsaved canvas of `projectSlug`. | `src/frontend/contexts/TabContext.tsx:89-91` |
| [`showingItem`](#interface-showingItem) | function | ×3 | ×5 | Tab fields that show `item` on its surface, in its project. | `src/frontend/contexts/TabContext.tsx:105-107` |
| [`TabContext`](#interface-TabContext) | constant | ×2 | ×3 |  | `src/frontend/contexts/TabContext.tsx:129` |
| [`TabPeekContext`](#interface-TabPeekContext) | constant | ×2 | ×3 | Id of the tab the tab picker previews, null while it previews none. | `src/frontend/contexts/TabContext.tsx:173` |
| [`newPiItem`](#interface-newPiItem) | function | ×2 | ×2 | A new agent thread in `directory`: any folder, its absolute path is the tab's `repo`. | `src/frontend/contexts/TabContext.tsx:50-53` |
| [`tabSurface`](#interface-tabSurface) | function | ×2 | ×2 | The surface the tab shows: its shown item's, else "chat". | `src/frontend/contexts/TabContext.tsx:83-86` |
| [`useTabValue`](#interface-useTabValue) | function | ×2 | ×2 | The enclosing tab, else in the app's chrome the tab in front: a tab never reads the chrome's context, so it never… | `src/frontend/contexts/TabContext.tsx:136-138` |
| [`AppSurface`](#interface-AppSurface) | type | ×1 | ×1 | Top-level workspace mode of a tab. | `src/frontend/contexts/TabContext.tsx:16` |
| [`ChromeTabContext`](#interface-ChromeTabContext) | constant | ×1 | ×2 | Its own context: React schedules every consumer under an outer provider of the same context, so one shared with the… | `src/frontend/contexts/TabContext.tsx:133` |
| [`TabActions`](#interface-TabActions) | interface | ×1 | ×1 | Actions bound to one tab; each is stable for the tab's lifetime. | `src/frontend/contexts/TabContext.tsx:110-121` |
| [`TabActivityContext`](#interface-TabActivityContext) | constant | ×1 | ×2 | Records that the user worked in tab `id` now: what orders the tab picker. Null outside a `TabManager`. | `src/frontend/contexts/TabContext.tsx:158` |
| [`TabContextValue`](#interface-TabContextValue) | interface | ×1 | ×2 |  | `src/frontend/contexts/TabContext.tsx:123-127` |
| [`useIsPeeked`](#interface-useIsPeeked) | function | ×1 | ×1 | Whether the tab picker previews the enclosing tab, never the frontmost one. | `src/frontend/contexts/TabContext.tsx:176-179` |
| [`useTabVisible`](#interface-useTabVisible) | function | ×0 | ×0 | Whether the user can see the enclosing tab: frontmost or previewed by the tab picker; true outside a tab. | `src/frontend/contexts/TabContext.tsx:182-186` |

<a id="interface-WorkspaceItem"></a>

**`WorkspaceItem`** · `src/frontend/contexts/TabContext.tsx:18-33` · interface · ×20 files · ×32 uses

```tsx
export interface WorkspaceItem
```

<a id="interface-useTab"></a>

**`useTab`** · `src/frontend/contexts/TabContext.tsx:141-145` · function · ×16 files · ×16 uses

```tsx
export function useTab(): TabContextValue
```

The enclosing tab; in the app's chrome the tab in front. Throws outside a `TabManager`.

<a id="interface-useTabActive"></a>

**`useTabActive`** · `src/frontend/contexts/TabContext.tsx:148-150` · function · ×13 files · ×15 uses

```tsx
export function useTabActive(): boolean
```

Whether the enclosing tab is frontmost; true outside a tab.

<a id="interface-Tab"></a>

**`Tab`** · `src/frontend/contexts/TabContext.tsx:65-75` · interface · ×5 files · ×49 uses

```tsx
export interface Tab
```

<a id="interface-shownItem"></a>

**`shownItem`** · `src/frontend/contexts/TabContext.tsx:78-80` · function · ×5 files · ×7 uses

```tsx
export function shownItem(tab: Tab): WorkspaceItem | null
```

The item the tab shows; null when it shows its chat (no item, or the item is hidden behind the chat).

<a id="interface-itemOf"></a>

**`itemOf`** · `src/frontend/contexts/TabContext.tsx:94-97` · function · ×4 files · ×6 uses

```tsx
export function itemOf<K extends WorkspaceItem["kind"]>(tab: Tab, kind: K): (WorkspaceItem & { kind: K }) | null
```

The tab's shown item when it is of `kind`, else null.

<a id="interface-threadItem"></a>

**`threadItem`** · `src/frontend/contexts/TabContext.tsx:56-58` · function · ×4 files · ×4 uses

```tsx
export function threadItem(summary: ThreadSummary, projectSlug: string | null): WorkspaceItem
```

The Pi tab item that shows the existing thread `summary`, in its folder.

<a id="interface-useMarkTabActivity"></a>

**`useMarkTabActivity`** · `src/frontend/contexts/TabContext.tsx:166-170` · function · ×4 files · ×4 uses

```tsx
export function useMarkTabActivity(): () => void
```

Marks the enclosing tab as worked in, for the tab picker's order.

- Chats and agents: a message sent or a model turn ended
- Canvas: a keystroke; documents, notebooks and workbenches: an edit or an agent turn

<a id="interface-useTabId"></a>

**`useTabId`** · `src/frontend/contexts/TabContext.tsx:153-155` · function · ×4 files · ×5 uses

```tsx
export function useTabId(): string | null
```

Id of the enclosing tab, for the app's chrome the tab in front, null outside both.

<a id="interface-fileItem"></a>

**`fileItem`** · `src/frontend/contexts/TabContext.tsx:61-63` · function · ×3 files · ×3 uses

```tsx
export function fileItem(path: string, projectSlug: string | null, workbench: boolean): WorkspaceItem
```

The item that shows the file `path`: in the workbench when it is available and the file is one of its kinds, else in the document editor.

<a id="interface-piThreadOf"></a>

**`piThreadOf`** · `src/frontend/contexts/TabContext.tsx:100-102` · function · ×3 files · ×7 uses

```tsx
export function piThreadOf(tab: Tab): string | null
```

The agent thread the tab shows, null on any other surface or before its first message.

<a id="interface-scratchItem"></a>

**`scratchItem`** · `src/frontend/contexts/TabContext.tsx:89-91` · function · ×3 files · ×3 uses

```tsx
export function scratchItem(projectSlug: string | null): WorkspaceItem
```

A new unsaved canvas of `projectSlug`.

<a id="interface-showingItem"></a>

**`showingItem`** · `src/frontend/contexts/TabContext.tsx:105-107` · function · ×3 files · ×5 uses

```tsx
export function showingItem(item: WorkspaceItem): Pick<Tab, "workspaceItem" | "projectSlug" | "itemHidden">
```

Tab fields that show `item` on its surface, in its project.

<a id="interface-TabContext"></a>

**`TabContext`** · `src/frontend/contexts/TabContext.tsx:129` · constant · ×2 files · ×3 uses

```tsx
export const TabContext
```

<a id="interface-TabPeekContext"></a>

**`TabPeekContext`** · `src/frontend/contexts/TabContext.tsx:173` · constant · ×2 files · ×3 uses

```tsx
export const TabPeekContext
```

Id of the tab the tab picker previews, null while it previews none.

<a id="interface-newPiItem"></a>

**`newPiItem`** · `src/frontend/contexts/TabContext.tsx:50-53` · function · ×2 files · ×2 uses

```tsx
export function newPiItem(directory: string, projectSlug: string | null): WorkspaceItem
```

A new agent thread in `directory`: any folder, its absolute path is the tab's `repo`.

<a id="interface-tabSurface"></a>

**`tabSurface`** · `src/frontend/contexts/TabContext.tsx:83-86` · function · ×2 files · ×2 uses

```tsx
export function tabSurface(tab: Tab): AppSurface
```

The surface the tab shows: its shown item's, else "chat".

<a id="interface-useTabValue"></a>

**`useTabValue`** · `src/frontend/contexts/TabContext.tsx:136-138` · function · ×2 files · ×2 uses

```tsx
export function useTabValue(): TabContextValue | null
```

The enclosing tab, else in the app's chrome the tab in front: a tab never reads the chrome's context, so it never subscribes to it.

<a id="interface-AppSurface"></a>

**`AppSurface`** · `src/frontend/contexts/TabContext.tsx:16` · type · ×1 files · ×1 uses

```tsx
export type AppSurface
```

Top-level workspace mode of a tab.

<a id="interface-ChromeTabContext"></a>

**`ChromeTabContext`** · `src/frontend/contexts/TabContext.tsx:133` · constant · ×1 files · ×2 uses

```tsx
export const ChromeTabContext
```

Its own context: React schedules every consumer under an outer provider of the same context, so one shared with the tabs would re-render every tab on a switch

<a id="interface-TabActions"></a>

**`TabActions`** · `src/frontend/contexts/TabContext.tsx:110-121` · interface · ×1 files · ×1 uses

```tsx
export interface TabActions
```

Actions bound to one tab; each is stable for the tab's lifetime.

<a id="interface-TabActivityContext"></a>

**`TabActivityContext`** · `src/frontend/contexts/TabContext.tsx:158` · constant · ×1 files · ×2 uses

```tsx
export const TabActivityContext
```

Records that the user worked in tab `id` now: what orders the tab picker. Null outside a `TabManager`.

<a id="interface-TabContextValue"></a>

**`TabContextValue`** · `src/frontend/contexts/TabContext.tsx:123-127` · interface · ×1 files · ×2 uses

```tsx
export interface TabContextValue extends TabActions
```

<a id="interface-useIsPeeked"></a>

**`useIsPeeked`** · `src/frontend/contexts/TabContext.tsx:176-179` · function · ×1 files · ×1 uses

```tsx
export function useIsPeeked(): boolean
```

Whether the tab picker previews the enclosing tab, never the frontmost one.

<a id="interface-useTabVisible"></a>

**`useTabVisible`** · `src/frontend/contexts/TabContext.tsx:182-186` · function · ×0 files · ×0 uses

```tsx
export function useTabVisible(): boolean
```

Whether the user can see the enclosing tab: frontmost or previewed by the tab picker; true outside a tab.

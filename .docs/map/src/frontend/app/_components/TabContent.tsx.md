# `src/frontend/app/_components/TabContent.tsx`

The content of one tab: its chat and the item it shows, with the file panel, file pickers and save dialog.

The tab manager renders it for each tab, from the first time the tab is in front or previewed. It runs the tab's chat, passes it to the workspace surface, which decides what is visible, and lays opened files over it. In an empty chat a user with host access can pick a folder; the first message then starts an agent session there instead of a chat turn.

Consumes:
- The tab's chat state and actions from `useTabChat.ts`
- The tab context and the shell's open callbacks
- The harness (the agent program a session runs on) picked for a new session

Provides:
- The first message, its attachments, model and thinking level handed to the Pi tab when a folder is picked
- Tab activity marks when the composer sends a message and when its chat turn ends; an edited question sent again sets none
- One notice at the composer: a refused first message, else a failed turn, else a canvas or architecture that could not be attached

Invariants:
- Only the inner chat component subscribes to the messages, so a streamed token renders nothing above it
- While a reply streams into a tab that is neither in front nor previewed, the chat keeps the messages it had; the reply's end and showing the tab bring the current ones
- The tab's root stays unclipped, because a surface under the sidebar reaches left of it; the app's frame clips
- The surface's parent is the main area and the main area's parent is the tab's root: `WorkspaceSurface.tsx` measures both to run a canvas under the sidebars
- The overlay of a picked file stays mounted while the file is open, also in a hidden tab: unmounting the editor drops its unsaved text. Whatever it mounts gates its window and document listeners on the tab in front

State:
- The picked folder, the launch waiting for the Pi tab and the notice of a refused first message, in component state

Facts:
- The messages on screen can lag behind the chat store in a hidden tab: code that needs the current ones reads the store
- The active tab registers a fallback anchor for the background scene: while no lifted composer anchors it, the scene measures the main area on every drawn frame
- In an empty chat a harness other than Pi needs a folder: sending without one is refused with a notice
- The memo sits on a wrapper without hooks; the React reason its comment refers to is a fault of React 19.2 (see `AppSidebar.tsx`), the app runs React 19.3.1
- Importing Pi's memory row here is a side effect that registers it for chats, so the chat feature need not import Pi
- A document opened over the surface gets its own top bar slots, so its tools do not land in the bar of the surface below

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](useTabChat.ts.md)
- [`src/frontend/components/ui/ContentArea.tsx`](../../components/ui/ContentArea.tsx.md)
- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/components/ui/SaveAsModal.tsx`](../../components/ui/SaveAsModal.tsx.md)
- [`src/frontend/components/ui/TopBarFit.tsx`](../../components/ui/TopBarFit.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/chatStore.ts`](../../features/chat/chatStore.ts.md)
- [`src/frontend/features/chat/composer/useComposerDraft.ts`](../../features/chat/composer/useComposerDraft.ts.md)
- [`src/frontend/features/editor/DocumentPicker.tsx`](../../features/editor/DocumentPicker.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/LazyDocumentEditor.ts`](../../features/editor/LazyDocumentEditor.ts.md)
- [`src/frontend/features/editor/RawFileView.tsx`](../../features/editor/RawFileView.tsx.md)
- [`src/frontend/features/editor/canvas/useCanvasView.ts`](../../features/editor/canvas/useCanvasView.ts.md)
- [`src/frontend/features/navigation/TopBarSlots.tsx`](../../features/navigation/TopBarSlots.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../../features/pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/MemoryTool.tsx`](../../features/pi/MemoryTool.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TabContent`](#interface-TabContent) | constant | ×1 | ×1 | One tab's workspace: the chat (or canvas) with its top bar, file panel and keyboard shortcuts. Memoized on this… | `src/frontend/app/_components/TabContent.tsx:51-53` |
| [`TabChat`](#interface-TabChat) | function | ×0 | ×0 | The tab's chat on its store: the only subscriber of the messages, so a token frame renders nothing above it. | `src/frontend/app/_components/TabContent.tsx:60-66` |

<a id="interface-TabContent"></a>

**`TabContent`** · `src/frontend/app/_components/TabContent.tsx:51-53` · constant · ×1 files · ×1 uses

```tsx
export const TabContent
```

One tab's workspace: the chat (or canvas) with its top bar, file panel and keyboard shortcuts.
Memoized on this hook-free wrapper (see `AppSidebar`), so a tab switch or a history refresh re-renders only the tabs whose context changed.

<a id="interface-TabChat"></a>

**`TabChat`** · `src/frontend/app/_components/TabContent.tsx:60-66` · function · ×0 files · ×0 uses

```tsx
export function TabChat({ chat, ...props }: { chat: ChatStore } & Omit<ChatContainerProps, "messages" | "isStreaming" | "onCancel">)
```

The tab's chat on its store: the only subscriber of the messages, so a token frame renders nothing above it.

While a reply streams into a tab that is not shown, it keeps the messages it had: a hidden tab stays mounted and would render every frame.

# `src/frontend/app/_components/TabContent.tsx`

The content of one tab: its chat and the item it shows, with the file panel, file pickers and save dialog.

The tab manager renders it for each tab. It runs the tab's chat, passes it to the workspace surface, which decides what is visible, and lays opened files over it. In an empty chat the user can pick a folder; the first message then starts an agent session there instead of a chat turn.

Consumes:
- The tab's chat state and actions from `useTabChat.ts`
- The tab context and the shell's open callbacks
- The harness (the agent program a session runs on) picked for a new session

Provides:
- The first message, its attachments, model and thinking level handed to the Pi tab when a folder is picked
- The CSS variables `--under-left` and `--under-right` on the main area, which let a canvas run on under the sidebars
- Tab activity marks when a message is sent and when its turn ends

Invariants:
- Only the inner chat component subscribes to the messages, so a streamed token renders nothing above it
- The tab's root stays unclipped, because a surface under the sidebar reaches left of it; the app's frame clips

State:
- The picked folder and the launch waiting for the Pi tab, in component state

Facts:
- The chat keeps its message subscription in a background tab, so a reply streaming there renders every frame although the tab is not displayed
- `--under-left` and `--under-right` are inherited custom properties on the main area: each write restyles every element of the tab, and a sidebar drag or toggle writes them every frame on every surface, although only a canvas reads them
- The active tab always registers a fallback anchor for the background scene, so the scene measures the main area on every drawn frame
- A harness other than Pi needs a folder: sending without one is refused with a notice
- The memo sits on a wrapper without hooks, for the same React reason as in `AppSidebar.tsx`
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
- [`src/frontend/features/pi/MemoryTool.tsx`](../../features/pi/MemoryTool.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/useSkillCommands.ts`](../../features/pi/useSkillCommands.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TabContent`](#interface-TabContent) | constant | ×1 | ×1 | One tab's workspace: the chat (or canvas) with its top bar, file panel and keyboard shortcuts. Memoized on this… | `src/frontend/app/_components/TabContent.tsx:66-68` |
| [`TabChat`](#interface-TabChat) | function | ×0 | ×0 | The tab's chat on its store: the only subscriber of the messages, so a token frame renders nothing above it. | `src/frontend/app/_components/TabContent.tsx:71-75` |
| [`measureSidebarInsets`](#interface-measureSidebarInsets) | function | ×0 | ×0 | Keep `--under-left` and `--under-right` on the tab's main area: the px between it and the app's left edge (the… | `src/frontend/app/_components/TabContent.tsx:48-60` |

<a id="interface-TabContent"></a>

**`TabContent`** · `src/frontend/app/_components/TabContent.tsx:66-68` · constant · ×1 files · ×1 uses

```tsx
export const TabContent
```

One tab's workspace: the chat (or canvas) with its top bar, file panel and keyboard shortcuts.
Memoized on this hook-free wrapper (see `AppSidebar`), so a tab switch or a history refresh re-renders only the tabs whose context changed.

<a id="interface-TabChat"></a>

**`TabChat`** · `src/frontend/app/_components/TabContent.tsx:71-75` · function · ×0 files · ×0 uses

```tsx
export function TabChat({ chat, ...props }: { chat: ChatStore } & Omit<ChatContainerProps, "messages" | "isStreaming" | "onCancel">)
```

The tab's chat on its store: the only subscriber of the messages, so a token frame renders nothing above it.

<a id="interface-measureSidebarInsets"></a>

**`measureSidebarInsets`** · `src/frontend/app/_components/TabContent.tsx:48-60` · function · ×0 files · ×0 uses

```tsx
export function measureSidebarInsets(main: HTMLElement): (() => void) | undefined
```

Keep `--under-left` and `--under-right` on the tab's main area: the px between it and the app's left edge (the sidebar's share with its gutter, left of the tab stack)
and between it and the tab's right edge (the file panel's). A surface running under the sidebars (`runsUnderSidebars`) extends its body by them, the cards float over it.

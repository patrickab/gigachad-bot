# `src/frontend/app/_components/TabContent.tsx`

The content of one tab: its chat and the item it shows, with the file panel, file pickers and save dialog.

The tab manager renders it for each tab. It runs the tab's chat and passes it to the workspace surface, which decides what is visible. In an empty chat a user with host access can pick a folder, which opens the launcher for an agent session there with the chat's draft.

Consumes:
- The chat's finished props from `useTabChat.ts`, plus the values only the tab uses: pickers, turns, save dialog
- The tab context and the shell's open callbacks
- The shell's notice for a new chat, taken when it names this tab
- The harness (the agent program a session runs on) picked for a new session

Provides:
- The draft, images, model and thinking level handed to the Pi tab when a folder is picked, and the draft and images back when the folder is dropped
- Tab activity marks when the composer sends a message and when its chat turn ends
- A notice at the composer of an empty chat, from the shell or for a refused folder pick or first message, joined with the chat's own notice

Invariants:
- Only the inner chat component subscribes to the messages, so a streamed token renders nothing above it
- While a reply streams into a tab that is not shown, the chat keeps the messages it had; the reply's end and showing the tab bring the current ones
- The tab's root stays unclipped, because a surface under the sidebar reaches left of it; the app's frame clips

State:
- The draft on its way to the launcher, the images on their way back and the notice for the empty chat, in the component

Facts:
- A new prop that `TabContent` hands `TabChat` also belongs in `ChatOfTab` in `__tests__/chatStreamingRenders.test.tsx`, whose render test must wire it as the app does
- The messages on screen can lag behind the chat store in a hidden tab: code that needs the current ones reads the store
- The active tab registers a fallback anchor for the background scene, measured from the main area
- In an empty chat a harness other than Pi needs a folder: sending without one is refused with a notice
- A send answers the composer with false when refused at once, else with a promise whose rejection gives the message back
- The empty chat offers folder and host but no agent and no branch: without a folder a message starts a plain chat, which has neither
- A folder pick is refused while a file uploads or while a file other than an image is attached
- Importing Pi's memory row here is a side effect that registers it for chats, so the chat feature need not import Pi

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](useTabChat.ts.md)
- [`src/frontend/app/_components/useTabRecording.ts`](useTabRecording.ts.md)
- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/components/ui/SaveAsModal.tsx`](../../components/ui/SaveAsModal.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/chatStore.ts`](../../features/chat/chatStore.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../../features/conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/editor/DocumentPicker.tsx`](../../features/editor/DocumentPicker.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../../features/pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/MemoryTool.tsx`](../../features/pi/MemoryTool.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](../../features/pi/composerInput.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TabContent`](#interface-TabContent) | constant | ×1 | ×1 | One tab's workspace: the chat (or canvas) with its top bar, file panel and keyboard shortcuts. Memoized on this wrapper… | `src/frontend/app/_components/TabContent.tsx:53-55` |
| [`TabChat`](#interface-TabChat) | function | ×0 | ×0 | The tab's chat on its store: the only subscriber of the messages, so a token frame renders nothing above it. | `src/frontend/app/_components/TabContent.tsx:62-68` |

<a id="interface-TabContent"></a>

**`TabContent`** · `src/frontend/app/_components/TabContent.tsx:53-55` · constant · ×1 files · ×1 uses

```tsx
export const TabContent
```

One tab's workspace: the chat (or canvas) with its top bar, file panel and keyboard shortcuts.
Memoized on this wrapper that reads no context (see `AppSidebar`), so a tab switch or a history refresh re-renders only the tabs whose context changed.

<a id="interface-TabChat"></a>

**`TabChat`** · `src/frontend/app/_components/TabContent.tsx:62-68` · function · ×0 files · ×0 uses

```tsx
export function TabChat({ chat, ...props }: { chat: ChatStore } & Omit<ChatContainerProps, "messages" | "isStreaming" | "onCancel">)
```

The tab's chat on its store: the only subscriber of the messages, so a token frame renders nothing above it.

While a reply streams into a tab that is not shown, it keeps the messages it had: a hidden tab stays mounted and would render every frame.

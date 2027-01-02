# `src/frontend/app/_components/TabContent.tsx`

The content of one tab: its chat and the item it shows, with the file panel, file pickers and save dialog.

The tab manager renders it for each tab. It runs the tab's chat and passes it to the workspace surface, which decides what is visible. In an empty chat a user with host access can pick a folder, which opens the launcher for an agent session there with the chat's draft.

Consumes:
- The chat's finished props from `useTabChat.ts`, plus the values only the tab uses: pickers, turns, save dialog
- The tab context and the shell's open callbacks
- The shell's notice for a new chat, taken when it names this tab
- The harness (the agent program a session runs on) picked for a new session

Provides:
- A folder pick moves the composer's stored draft, attachments included, to the launcher and hands the Pi tab the picked model and thinking level; dropping the folder moves the draft back, attached images only
- Reports to the shell when a reply starts and ends streaming into this tab's chat
- Tab activity marks when the composer sends a message and when its chat turn ends
- A notice at the composer of an empty chat, from the shell or for a refused folder pick or first message, joined with the chat's own notice
- The editors the tab renders count as shown inside the tab's id, so saving that id saves them all

Invariants:
- Only the inner chat component subscribes to the messages, so a streamed token renders nothing above it
- While a reply streams into a tab that is not shown, the chat keeps the messages it had; the reply's end and showing the tab bring the current ones
- The tab's root stays unclipped, because a surface under the sidebar reaches left of it; the app's frame clips

State:
- The model and thinking level on their way to the launcher and the notice for the empty chat, in the component

Facts:
- A new prop that `TabContent` hands `TabChat` also belongs in `ChatOfTab` in `__tests__/chatStreamingRenders.test.tsx`, whose render test must wire it as the app does
- The messages on screen can lag behind the chat store in a hidden tab: code that needs the current ones reads the store
- The active tab registers a fallback anchor for the background scene, measured from the main area
- In an empty chat a harness other than Pi needs a folder: sending without one is refused with a notice
- A send answers the composer with false when refused at once, else with a promise whose rejection gives the message back
- The empty chat offers folder and host but no agent and no branch: without a folder a message starts a plain chat, which has neither
- A folder pick is refused while a file uploads or while a file other than an image is attached

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](useTabChat.ts.md)
- [`src/frontend/app/_components/useTabRecording.ts`](useTabRecording.ts.md)
- [`src/frontend/components/ui/CenterCard.tsx`](../../components/ui/CenterCard.tsx.md)
- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/components/ui/SaveAsModal.tsx`](../../components/ui/SaveAsModal.tsx.md)
- [`src/frontend/components/ui/snap-view/Stage.tsx`](../../components/ui/snap-view/Stage.tsx.md)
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
- [`src/frontend/features/editor/openDocuments.ts`](../../features/editor/openDocuments.ts.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../../features/pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](../../features/pi/composerInput.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NewChatNotice`](#interface-NewChatNotice) | interface | ×1 | ×1 | What the composer of the new chat in tab `tabId` tells from the start, until a message is sent or a folder picked. | `src/frontend/app/_components/TabContent.tsx:38-41` |
| [`TabContent`](#interface-TabContent) | constant | ×1 | ×1 | This wrapper reads no context, so its memo holds: a tab switch re-renders only the tabs whose context changed | `src/frontend/app/_components/TabContent.tsx:62-64` |
| [`TabChat`](#interface-TabChat) | function | ×0 | ×0 | The tab's chat. While a reply streams into a hidden tab, it keeps the messages it had. | `src/frontend/app/_components/TabContent.tsx:70-76` |

<a id="interface-NewChatNotice"></a>

**`NewChatNotice`** · `src/frontend/app/_components/TabContent.tsx:38-41` · interface · ×1 files · ×1 uses

```tsx
export interface NewChatNotice
```

What the composer of the new chat in tab `tabId` tells from the start, until a message is sent or a folder picked.

<a id="interface-TabContent"></a>

**`TabContent`** · `src/frontend/app/_components/TabContent.tsx:62-64` · constant · ×1 files · ×1 uses

```tsx
export const TabContent
```

This wrapper reads no context, so its memo holds: a tab switch re-renders only the tabs whose context changed

<a id="interface-TabChat"></a>

**`TabChat`** · `src/frontend/app/_components/TabContent.tsx:70-76` · function · ×0 files · ×0 uses

```tsx
export function TabChat({ chat, ...props }: { chat: ChatStore } & Omit<ChatContainerProps, "messages" | "isStreaming" | "onCancel">)
```

The tab's chat. While a reply streams into a hidden tab, it keeps the messages it had.
- The only subscriber of the messages: a streamed token renders nothing above it

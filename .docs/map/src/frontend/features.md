# `src/frontend/features`

The web app's screens and tools, one directory per feature: chat, coding agents, editors, phone UI and more.

The pages in `app/` decide which address shows what and mount the parts from here; the features hold the screens' behaviour, apart from what the desktop's app shell in `app/_components/` does itself, such as loading a saved chat into its tab. They reach the backend through the frontend's shared data layer and build on its shared interface parts; the terminal, Neovim and Jupyter connections are opened by `editor/` and `notebook/` themselves, at addresses from that layer.

On the desktop, `navigation/` turns what the user picks into a tab, which shows a chat, an agent thread (a conversation with a coding agent), an editor, a plugin or a screen of the agent factory (which runs coding agents in the background). Desktop chats and agent threads share one display of turns, from `conversation/`, and one message box, from `conversation/composer/`, so a change to either shows in both. The left sidebar also holds overviews whose entries open beside the tab: those of `memory/`, `zettelkasten/` and `schedules/`, and, for the agent thread in front, those of the agent factory and of the repository's findings, which `pi/` holds and draws with parts of `factory/panel/`. The phone screens in `mobile/` have a message field of their own but use the same backend data and thread state as the desktop, so an agent thread or saved chat started on one device continues on the other. Many heavy views load on demand through small modules named `Lazy…` or through `next/dynamic`, because a static import would put them in the start page's bundle.

## Boundaries

- Imported only by the pages and the app shell under `src/frontend/app/`, apart from the notebook's build loaders, which `src/frontend/next.config.mjs` uses; shared components, contexts and `lib/` do not build on it
- Heavy views are loaded through their `Lazy…` module or `next/dynamic`; lint refuses a static import of the panels listed in `src/frontend/eslint.config.mjs`, except for type-only imports and in tests, the listed panels' own files and `src/frontend/features/factory/TaskView.tsx`

## Where to change

- Change the message box of chats and agent threads, on the desktop or on the phone: `src/frontend/features/conversation/composer`, `src/frontend/features/mobile/MobileComposer.tsx`
- Change how questions, answers and tool calls look in the desktop's chats and agent threads alike: `src/frontend/features/conversation`
- Change where a picked file, chat or agent session opens, or add a kind of tab item: `src/frontend/features/navigation/TabManager.tsx`, `src/frontend/features/navigation/itemKinds.ts`, `src/frontend/features/navigation/tabs.ts`
- Change the factory overview in the left sidebar, not the factory's own board: `src/frontend/features/factory/panel/FactorySidebar.tsx`, `src/frontend/features/pi/factory`
- Change how messages to a working agent are queued and sent, on desktop and phone: `src/frontend/features/threads`
- Change the model picker used by the desktop's chats and agent threads: `src/frontend/features/settings/ModelDropdown.tsx`

## Parent

- [`src/frontend/`](../frontend.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`ambient/`](features/ambient.md)           | The desktop UI's animated background: a night ocean behind every view, or if off in the dark theme a plain grain. |
| [`chat/`](features/chat.md)                 | The chat with a language model: conversation view, chat tools, what the model reads of attachments, saved chats. |
| [`conversation/`](features/conversation.md) | What chats and agent threads share: scrolling turns, tool calls, the message box and attachment views. |
| [`editor/`](features/editor.md)             | Shared views and editors for files and documents in the desktop app: text, canvas, architecture, PDF, diffs, terminals. |
| [`factory/`](features/factory.md)           | Desktop screens of the agent factory: follow, review and steer a repository's background coding tasks and plans. |
| [`latex/`](features/latex.md)               | The desktop LaTeX workbench: edit a LaTeX project beside its live-built PDF, add slides and present the deck. |
| [`memory/`](features/memory.md)             | The Memory window: where the user reads and corrects what the assistant remembers about them, sorted by topic. |
| [`mobile/`](features/mobile.md)             | The phone UI's screens: agent sessions, chats, files, documents, canvases and factory work, built for touch. |
| [`navigation/`](features/navigation.md)     | The desktop app's navigation: the sidebar tree, the open tabs with their switcher and the usage display. |
| [`notebook/`](features/notebook.md)         | The Jupyter notebook editor: edits and runs `.ipynb` files in the app and keeps them in step with disk and Neovim. |
| [`pi/`](features/pi.md)                     | The coding-agent tab: shows and steers an agent's conversation, with panels such as browser, preview and diff. |
| [`plugins/`](features/plugins.md)           | Shows a project's plugins, small apps with a page and backend actions of their own, each in a tab of the app. |
| [`projects/`](features/projects.md)         | A project's kanban board in a floating window, with cards in Backlog, Doing and Done. |
| [`schedules/`](features/schedules.md)       | Shows the user's scheduled tasks for agents: an overview in the sidebar and a page to create or edit each. |
| [`settings/`](features/settings.md)         | The app's settings: models, reasoning, providers, system prompts, theme, server address and machines. |
| [`sharing/`](features/sharing.md)           | Public share links: the panel that creates or revokes a resource's link, and the lookup of what a link opens. |
| [`sign-in/`](features/sign-in.md)           | The shared sign-in: shows whether something is signed in, and the dialog that signs in to any service. |
| [`store/`](features/store.md)               | The store: one window for browsing and installing agents, skills, connectors and Pi packages, each kind in its own tab. |
| [`threads/`](features/threads.md)           | Gives desktop and phone views the live state of agent threads and the actions a user can take on them. |
| [`workbench/`](features/workbench.md)       | The desktop workspace for editing a file: Neovim, the rendered result and an agent chat side by side. |
| [`zettelkasten/`](features/zettelkasten.md) | The app's views of the zettelkasten, the user's notes: browse, search, follow links, read and edit them. |

## Imports from

- [`src/frontend/components/content/`](components/content.md)
- [`src/frontend/components/content/markdown/`](components/content/markdown.md)
- [`src/frontend/components/content/passages/`](components/content/passages.md)
- [`src/frontend/components/content/pdf/`](components/content/pdf.md)
- [`src/frontend/components/diagram/`](components/diagram.md)
- [`src/frontend/components/ui/`](components/ui.md)
- [`src/frontend/components/ui/file-tree/`](components/ui/file-tree.md)
- [`src/frontend/components/ui/snap-view/`](components/ui/snap-view.md)
- [`src/frontend/components/ui/top-bar/`](components/ui/top-bar.md)
- [`src/frontend/contexts/`](contexts.md)
- [`src/frontend/hooks/`](hooks.md)
- [`src/frontend/lib/`](lib.md)
- [`src/frontend/lib/client/`](lib/client.md)
- [`src/frontend/lib/domain/`](lib/domain.md)
- [`src/frontend/lib/factory-answers/`](lib/factory-answers.md)
- [`src/frontend/lib/perf/`](lib/perf.md)
- [`src/frontend/lib/platform/`](lib/platform.md)
- [`src/frontend/lib/repo-map/`](lib/repo-map.md)
- [`src/frontend/lib/settings/`](lib/settings.md)
- [`src/frontend/lib/theme/`](lib/theme.md)
- [`src/frontend/packages/chat-ui/src/`](packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/`](app.md)
- [`src/frontend/app/_components/`](app/_components.md)
- [`src/frontend/app/m/`](app/m.md)
- [`src/frontend/app/m/canvas/`](app/m/canvas.md)
- [`src/frontend/app/m/canvases/`](app/m/canvases.md)
- [`src/frontend/app/m/chat/`](app/m/chat.md)
- [`src/frontend/app/m/document/`](app/m/document.md)
- [`src/frontend/app/m/factory/`](app/m/factory.md)
- [`src/frontend/app/m/file/`](app/m/file.md)
- [`src/frontend/app/m/files/`](app/m/files.md)
- [`src/frontend/app/m/new/`](app/m/new.md)
- [`src/frontend/app/m/sessions/`](app/m/sessions.md)
- [`src/frontend/app/m/task/`](app/m/task.md)
- [`src/frontend/app/m/thread/`](app/m/thread.md)
- [`src/frontend/app/m/wave/`](app/m/wave.md)
- [`src/frontend/app/m/workbench/`](app/m/workbench.md)
- [`src/frontend/app/present/`](app/present.md)
- [`src/frontend/app/share/`](app/share.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MobileScreen`](features/mobile/MobileScreen.tsx.md#interface-MobileScreen) | function | ×9 | ×22 |  | `src/frontend/features/mobile/MobileScreen.tsx:39-83` |
| [`AlertNote`](features/mobile/ui.tsx.md#interface-AlertNote) | function | ×7 | ×14 | Why a screen has nothing to show: a failed load, or a link that names nothing. | `src/frontend/features/mobile/ui.tsx:241-243` |
| [`ChatReveal`](features/chat/ChatContainer.tsx.md#interface-ChatReveal) | interface | ×4 | ×4 | Asks the chat of `historyFile` to scroll to a pair; a new `seq` asks again. With a `hit` it scrolls to the match and… | `src/frontend/features/chat/ChatContainer.tsx:39-44` |
| [`SESSIONS_HREF`](features/mobile/routes.ts.md#interface-SESSIONS_HREF) | constant | ×3 | ×4 |  | `src/frontend/features/mobile/routes.ts:6` |
| [`saveOpenDocument`](features/editor/openDocuments.ts.md#interface-saveOpenDocument) | function | ×3 | ×4 | Save what the open editors of `path` hold unsaved. False when one could not: the document then has to stay where it is. | `src/frontend/features/editor/openDocuments.ts:21-24` |
| [`useSidebar`](features/navigation/SidebarContext.tsx.md#interface-useSidebar) | function | ×3 | ×3 |  | `src/frontend/features/navigation/SidebarContext.tsx:141-143` |
| [`AgentWindowContext`](features/factory/panel/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×2 | ×4 |  | `src/frontend/features/factory/panel/agentWindow.ts:12` |
| [`CANVASES_HREF`](features/mobile/routes.ts.md#interface-CANVASES_HREF) | constant | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:7` |
| [`ChatRevealHit`](features/chat/ChatContainer.tsx.md#interface-ChatRevealHit) | interface | ×2 | ×2 | The `ordinal`-th match of `query` in a pair's question or answer, as the chat search counts it. | `src/frontend/features/chat/ChatContainer.tsx:29-33` |
| [`ChatStore`](features/chat/chatStore.ts.md#interface-ChatStore) | interface | ×2 | ×2 |  | `src/frontend/features/chat/chatStore.ts:23-29` |
| [`FACTORY_HREF`](features/mobile/routes.ts.md#interface-FACTORY_HREF) | constant | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:10` |
| [`WORKBENCH_HREF`](features/mobile/routes.ts.md#interface-WORKBENCH_HREF) | constant | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:8` |
| [`WorkbenchTabs`](features/mobile/workbench/WorkbenchTabs.tsx.md#interface-WorkbenchTabs) | function | ×2 | ×2 |  | `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:12-23` |
| [`canvasView`](features/editor/snapViews.tsx.md#interface-canvasView) | constant | ×2 | ×5 |  | `src/frontend/features/editor/snapViews.tsx:31-38` |
| [`joinNotices`](features/chat/useChatTurns.ts.md#interface-joinNotices) | function | ×2 | ×2 | All standing notices as one text, so that an older one never hides a newer; undefined without any. | `src/frontend/features/chat/useChatTurns.ts:59-61` |
| [`newThreadSessionKey`](features/pi/composerInput.ts.md#interface-newThreadSessionKey) | function | ×2 | ×3 |  | `src/frontend/features/pi/composerInput.ts:99-101` |
| [`openAgent`](features/factory/snapAgentView.tsx.md#interface-openAgent) | function | ×2 | ×2 | Shows the agent `handle` beside the tab in front. | `src/frontend/features/factory/snapAgentView.tsx:27-29` |
| [`piDraftKey`](features/pi/composerInput.ts.md#interface-piDraftKey) | function | ×2 | ×3 | The composer's draft key of session `sessionKey`. | `src/frontend/features/pi/composerInput.ts:15-17` |
| [`useShownSurface`](features/mobile/ui.tsx.md#interface-useShownSurface) | function | ×2 | ×2 | Records what a screen shows, `count` being what it lists; `isReady` once that content is painted. | `src/frontend/features/mobile/ui.tsx:26-29` |
| [`workbenchView`](features/workbench/snapWorkbenchView.tsx.md#interface-workbenchView) | constant | ×2 | ×2 |  | `src/frontend/features/workbench/snapWorkbenchView.tsx:12-21` |
| [`AmbientBackdrop`](features/ambient/AmbientBackdrop.tsx.md#interface-AmbientBackdrop) | function | ×1 | ×1 | A fixed layer under the whole app, showing wherever the shell paints no surface of its own. | `src/frontend/features/ambient/AmbientBackdrop.tsx:42-50` |
| [`ArchitectureFileView`](features/mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/ArchitectureFileView.tsx:28-36` |
| [`ArchitectureFileView`](features/mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/ArchitectureFileView.tsx | `src/frontend/features/mobile/files/index.ts:2` |
| [`AttachMenuItem`](features/conversation/composer/ChatInput.tsx.md#interface-AttachMenuItem) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:101-105` |
| [`BranchProvider`](features/navigation/BranchContext.tsx.md#interface-BranchProvider) | function | ×1 | ×2 |  | `src/frontend/features/navigation/BranchContext.tsx:40-100` |
| [`BrowserOnly`](features/mobile/ui.tsx.md#interface-BrowserOnly) | function | ×1 | ×2 | Renders `children` in the browser only: phone screens read device storage and abilities in their first render. | `src/frontend/features/mobile/ui.tsx:49-51` |
| [`CHAT_PANEL_WIDTH_PX`](features/editor/FilePanel.tsx.md#interface-CHAT_PANEL_WIDTH_PX) | constant | ×1 | ×1 |  | `src/frontend/features/editor/FilePanel.tsx:35` |
| [`CanvasCaptureContext`](features/editor/canvas/LazyCanvas.ts.md#interface-CanvasCaptureContext) | constant | ×1 | ×2 | Receives every canvas screenshot as a PNG, e.g. to attach it to a chat. Here, so that its provider stays out of the… | `src/frontend/features/editor/canvas/LazyCanvas.ts:8` |
| [`CanvasList`](features/mobile/canvas/CanvasList.tsx.md#interface-CanvasList) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasList.tsx:26-39` |
| [`CanvasViewer`](features/mobile/canvas/CanvasViewer.tsx.md#interface-CanvasViewer) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasViewer.tsx:43-66` |
| [`CarriedDraft`](features/pi/PiTab.tsx.md#interface-CarriedDraft) | interface | ×1 | ×2 | What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store. | `src/frontend/features/pi/PiTab.tsx:59-69` |
| [`ChatContainer`](features/chat/ChatContainer.tsx.md#interface-ChatContainer) | function | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:131-375` |
| [`ChatContainerProps`](features/chat/ChatContainer.tsx.md#interface-ChatContainerProps) | interface | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:67-93` |
| [`ChatContextUsage`](features/chat/ContextUsage.tsx.md#interface-ChatContextUsage) | function | ×1 | ×1 | Reads like `12.3k \| 1%`, tokens only when the context window is unknown; hidden before the first turn. | `src/frontend/features/chat/ContextUsage.tsx:13-32` |
| [`ChatConversation`](features/mobile/chat/ChatConversation.tsx.md#interface-ChatConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/ChatConversation.tsx:123-172` |
| [`ChatInputHandle`](features/conversation/composer/ChatInput.tsx.md#interface-ChatInputHandle) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:107-117` |
| [`ChatPicker`](features/chat/ChatPicker.tsx.md#interface-ChatPicker) | function | ×1 | ×1 | Panel over every chat of the login, opened by Alt+C in the active tab. | `src/frontend/features/chat/ChatPicker.tsx:67-70` |
| [`DiskFileScreen`](features/mobile/files/DiskFileScreen.tsx.md#interface-DiskFileScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/DiskFileScreen.tsx:18-38` |
| [`DockedViews`](features/editor/DockedViews.tsx.md#interface-DockedViews) | function | ×1 | ×1 |  | `src/frontend/features/editor/DockedViews.tsx:29-37` |
| [`DocumentPicker`](features/editor/DocumentPicker.tsx.md#interface-DocumentPicker) | function | ×1 | ×1 |  | `src/frontend/features/editor/DocumentPicker.tsx:21-70` |
| [`DocumentScreen`](features/mobile/workbench/DocumentScreen.tsx.md#interface-DocumentScreen) | function | ×1 | ×1 | `listedPath` is a stored key or a disk path. | `src/frontend/features/mobile/workbench/DocumentScreen.tsx:36-105` |
| [`FactoryHome`](features/mobile/factory/FactoryHome.tsx.md#interface-FactoryHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/FactoryHome.tsx:52-61` |
| [`FilePanelProvider`](features/editor/FilePanel.tsx.md#interface-FilePanelProvider) | function | ×1 | ×2 | Holds the file panel of one app tab and the file opened in it. `onOpenInWorkbench` opens a file in the workbench of a… | `src/frontend/features/editor/FilePanel.tsx:223-434` |
| [`FilePanelSlot`](features/editor/FilePanel.tsx.md#interface-FilePanelSlot) | function | ×1 | ×1 | The panel itself. It must directly follow the tab's main surface, whose width it shares. | `src/frontend/features/editor/FilePanel.tsx:442-545` |
| [`FilePanelToggle`](features/editor/FilePanel.tsx.md#interface-FilePanelToggle) | function | ×1 | ×1 | Opens the collapsed or empty file panel; not there while the panel shows, which has its own toggle. | `src/frontend/features/editor/FilePanel.tsx:548-552` |
| [`FileViewer`](features/editor/FileViewer.tsx.md#interface-FileViewer) | function | ×1 | ×1 | ArrowRight opens the highlighted folder, ArrowLeft goes up. | `src/frontend/features/editor/FileViewer.tsx:104-192` |
| [`FilesHome`](features/mobile/files/FileBrowser.tsx.md#interface-FilesHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:101-119` |
| [`FolderScreen`](features/mobile/files/FileBrowser.tsx.md#interface-FolderScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:136-144` |
| [`HostPicker`](features/pi/HostPicker.tsx.md#interface-HostPicker) | function | ×1 | ×1 | Hidden without host access and while there is no second host. | `src/frontend/features/pi/HostPicker.tsx:19-21` |
| [`ITEM_KINDS`](features/navigation/itemKinds.ts.md#interface-ITEM_KINDS) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/itemKinds.ts:33-87` |
| [`LaunchHarness`](features/pi/PiTab.tsx.md#interface-LaunchHarness) | interface | ×1 | ×1 | The harness an empty chat's first message starts its session on, picked in the chat's bar. | `src/frontend/features/pi/PiTab.tsx:72-79` |
| [`LazyAnnotatedPdfViewer`](features/editor/pdf/LazyAnnotatedPdfViewer.ts.md#interface-LazyAnnotatedPdfViewer) | constant | ×1 | ×1 |  | `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` |
| [`LazyArchitectureWindow`](features/editor/architecture/LazyArchitectureWindow.ts.md#interface-LazyArchitectureWindow) | constant | ×1 | ×1 |  | `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` |
| [`LazyChangelogView`](features/factory/LazyFactory.ts.md#interface-LazyChangelogView) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:16-19` |
| [`LazyDiffViewer`](features/editor/diff/LazyDiffViewer.ts.md#interface-LazyDiffViewer) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` |
| [`LazyDocumentEditor`](features/editor/LazyDocumentEditor.ts.md#interface-LazyDocumentEditor) | constant | ×1 | ×2 |  | `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` |
| [`LazyFactorySurface`](features/factory/LazyFactory.ts.md#interface-LazyFactorySurface) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:6-9` |
| [`LazyFileChat`](features/workbench/LazyWorkbench.ts.md#interface-LazyFileChat) | constant | ×1 | ×2 |  | `src/frontend/features/workbench/LazyWorkbench.ts:16-19` |
| [`LazyLatexWorkbench`](features/latex/LazyLatexWorkbench.ts.md#interface-LazyLatexWorkbench) | constant | ×1 | ×1 |  | `src/frontend/features/latex/LazyLatexWorkbench.ts:6-9` |
| [`LazyMachinesWindow`](features/settings/LazySettings.ts.md#interface-LazyMachinesWindow) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:30-33` |
| [`LazyMarkdownWorkbench`](features/workbench/LazyWorkbench.ts.md#interface-LazyMarkdownWorkbench) | constant | ×1 | ×1 |  | `src/frontend/features/workbench/LazyWorkbench.ts:6-9` |
| [`LazyNotebookWorkbench`](features/workbench/LazyWorkbench.ts.md#interface-LazyNotebookWorkbench) | constant | ×1 | ×1 |  | `src/frontend/features/workbench/LazyWorkbench.ts:11-14` |
| [`LazyPdfAssistant`](features/editor/pdf/LazyPdfAssistant.ts.md#interface-LazyPdfAssistant) | constant | ×1 | ×2 |  | `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` |
| [`LazyPluginTab`](features/plugins/LazyPlugin.ts.md#interface-LazyPluginTab) | constant | ×1 | ×1 |  | `src/frontend/features/plugins/LazyPlugin.ts:6-9` |
| [`LazyProjectDashboard`](features/projects/LazyProjectDashboard.ts.md#interface-LazyProjectDashboard) | constant | ×1 | ×1 |  | `src/frontend/features/projects/LazyProjectDashboard.ts:6-9` |
| [`LazyPromptEditor`](features/settings/LazySettings.ts.md#interface-LazyPromptEditor) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:7-10` |
| [`LazySharedCanvas`](features/editor/canvas/LazyCanvas.ts.md#interface-LazySharedCanvas) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` |
| [`LazyStoreWindow`](features/settings/LazySettings.ts.md#interface-LazyStoreWindow) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:17-23` |
| [`LazyVaultAccessWindow`](features/settings/LazySettings.ts.md#interface-LazyVaultAccessWindow) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:25-28` |
| [`MarkdownFileView`](features/mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/MarkdownFileView.tsx:44-53` |
| [`MarkdownFileView`](features/mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/MarkdownFileView.tsx | `src/frontend/features/mobile/files/index.ts:3` |
| [`MobileClient`](features/mobile/MobileClient.tsx.md#interface-MobileClient) | function | ×1 | ×2 |  | `src/frontend/features/mobile/MobileClient.tsx:14-17` |
| [`MobileFileKind`](features/mobile/routes.ts.md#interface-MobileFileKind) | type | ×1 | ×3 |  | `src/frontend/features/mobile/routes.ts:4` |
| [`ModelDropdown`](features/settings/ModelDropdown.tsx.md#interface-ModelDropdown) | function | ×1 | ×3 |  | `src/frontend/features/settings/ModelDropdown.tsx:49-101` |
| [`NO_MODEL`](features/chat/useChatTurns.ts.md#interface-NO_MODEL) | constant | ×1 | ×1 |  | `src/frontend/features/chat/useChatTurns.ts:50` |
| [`NewSession`](features/mobile/new/NewSession.tsx.md#interface-NewSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/new/NewSession.tsx:63-94` |
| [`NewSessionKind`](features/mobile/routes.ts.md#interface-NewSessionKind) | type | ×1 | ×2 |  | `src/frontend/features/mobile/routes.ts:14` |
| [`PdfFileView`](features/mobile/files/PdfFileView.tsx.md#interface-PdfFileView) | function | ×1 | ×1 | `documentKey` names the document when its `path` changes with its content: page and zoom are kept. | `src/frontend/features/mobile/files/PdfFileView.tsx:22-77` |
| [`PdfFileView`](features/mobile/files/PdfFileView.tsx.md#interface-PdfFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/PdfFileView.tsx | `src/frontend/features/mobile/files/index.ts:4` |
| [`PhoneOffer`](features/mobile/PhoneOffer.tsx.md#interface-PhoneOffer) | function | ×1 | ×1 |  | `src/frontend/features/mobile/PhoneOffer.tsx:23-48` |
| [`PiInsertion`](features/pi/PiComposer.tsx.md#interface-PiInsertion) | interface | ×1 | ×1 | Text or files put into the composer from outside, e.g. a quoted selection. | `src/frontend/features/pi/PiComposer.tsx:98-108` |
| [`PiSessionPicker`](features/pi/PiSessionPicker.tsx.md#interface-PiSessionPicker) | function | ×1 | ×1 | The sessions most recently used first, the front tab's highlighted, filtered by project with Tab and by name or content… | `src/frontend/features/pi/PiSessionPicker.tsx:170-331` |
| [`PiTab`](features/pi/PiTab.tsx.md#interface-PiTab) | function | ×1 | ×2 | The thread of `view`, its Pi session, or else the new-thread launcher, with the controls in the tab's top bar `slots`.… | `src/frontend/features/pi/PiTab.tsx:115-153` |
| [`PiThinkingSelector`](features/pi/PiTopBar.tsx.md#interface-PiThinkingSelector) | function | ×1 | ×1 | The model's thinking levels as a labelled pill; nothing for a model without reasoning (`["off"]`). | `src/frontend/features/pi/PiTopBar.tsx:62-65` |
| [`PiWorkspacePicker`](features/pi/PiWorkspacePicker.tsx.md#interface-PiWorkspacePicker) | function | ×1 | ×1 | `None` is a plain chat. Offers any listed folder, also one no agent can start in; hidden without host access. | `src/frontend/features/pi/PiWorkspacePicker.tsx:57-191` |
| [`ProjectScreen`](features/mobile/files/FileBrowser.tsx.md#interface-ProjectScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:175-200` |
| [`ProviderUsagePoll`](features/navigation/ProviderUsage.tsx.md#interface-ProviderUsagePoll) | function | ×1 | ×1 | Keeps the usage current while the sidebar is open. Mount it once. | `src/frontend/features/navigation/ProviderUsage.tsx:168-173` |
| [`ReasoningSelector`](features/settings/ReasoningSelector.tsx.md#interface-ReasoningSelector) | function | ×1 | ×1 |  | `src/frontend/features/settings/ReasoningSelector.tsx:44-60` |
| [`ReplacedTexts`](features/editor/ReplacedTexts.tsx.md#interface-ReplacedTexts) | function | ×1 | ×1 | All open messages, rendered once for the whole app. | `src/frontend/features/editor/ReplacedTexts.tsx:40-48` |
| [`ServerAddressGate`](features/settings/ServerAddress.tsx.md#interface-ServerAddressGate) | function | ×1 | ×2 | Client only: the prerender knows no platform | `src/frontend/features/settings/ServerAddress.tsx:50-52` |
| [`ServerAddressPrompt`](features/settings/ServerAddress.tsx.md#interface-ServerAddressPrompt) | function | ×1 | ×1 | Renders before any backend is known: must not call one | `src/frontend/features/settings/ServerAddress.tsx:55-68` |
| [`SessionInbox`](features/pi/SessionInbox.tsx.md#interface-SessionInbox) | function | ×1 | ×1 | Unarchived sessions only, newest first in each group; nothing without one. A press on the session in front shows its… | `src/frontend/features/pi/SessionInbox.tsx:56-128` |
| [`SessionsScreen`](features/mobile/sessions/SessionsScreen.tsx.md#interface-SessionsScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/sessions/SessionsScreen.tsx:125-192` |
| [`SettingsMenu`](features/settings/SettingsMenu.tsx.md#interface-SettingsMenu) | function | ×1 | ×1 |  | `src/frontend/features/settings/SettingsMenu.tsx:66-259` |
| [`ShareButton`](features/sharing/ShareButton.tsx.md#interface-ShareButton) | function | ×1 | ×1 |  | `src/frontend/features/sharing/ShareButton.tsx:20-26` |
| [`ShellTerminals`](features/editor/ShellTerminal.tsx.md#interface-ShellTerminals) | function | ×1 | ×1 | The floating login shells of all tabs, for logins with host access. | `src/frontend/features/editor/ShellTerminal.tsx:202-244` |
| [`Sidebar`](features/navigation/Sidebar.tsx.md#interface-Sidebar) | function | ×1 | ×1 | `cover` fills the panel in the content's place, below the sidebar's head unless it brings its own (`coverHasHead`). | `src/frontend/features/navigation/Sidebar.tsx:33-62` |
| [`SidebarProvider`](features/navigation/SidebarContext.tsx.md#interface-SidebarProvider) | function | ×1 | ×2 | While a view has taken the sidebar over, collapsing concerns that view and is not remembered. | `src/frontend/features/navigation/SidebarContext.tsx:91-139` |
| [`TabManager`](features/navigation/TabManager.tsx.md#interface-TabManager) | function | ×1 | ×2 |  | `src/frontend/features/navigation/TabManager.tsx:187-492` |
| [`TabManagerHandle`](features/navigation/TabManager.tsx.md#interface-TabManagerHandle) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/TabManager.tsx:44-58` |
| [`TabPicker`](features/navigation/TabPicker.tsx.md#interface-TabPicker) | function | ×1 | ×1 | Closing the tab in front keeps the picker open. | `src/frontend/features/navigation/TabPicker.tsx:103-188` |
| [`TabStripContext`](features/navigation/tabs.ts.md#interface-TabStripContext) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/tabs.ts:216` |
| [`TaskScreen`](features/mobile/factory/TaskScreen.tsx.md#interface-TaskScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/TaskScreen.tsx:44-96` |
| [`ThemeToggle`](features/settings/ThemeToggle.tsx.md#interface-ThemeToggle) | function | ×1 | ×5 |  | `src/frontend/features/settings/ThemeToggle.tsx:10-32` |
| [`ThreadScreen`](features/mobile/thread/ThreadScreen.tsx.md#interface-ThreadScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadScreen.tsx:52-122` |
| [`UPLOAD_RUNNING`](features/pi/PiTab.tsx.md#interface-UPLOAD_RUNNING) | constant | ×1 | ×1 | Why a folder is not switched yet: the composer that uploads goes with the old one. | `src/frontend/features/pi/PiTab.tsx:56` |
| [`WaveScreen`](features/mobile/factory/WaveScreen.tsx.md#interface-WaveScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/WaveScreen.tsx:61-87` |
| [`WorkbenchList`](features/mobile/workbench/WorkbenchList.tsx.md#interface-WorkbenchList) | function | ×1 | ×1 |  | `src/frontend/features/mobile/workbench/WorkbenchList.tsx:52-75` |
| [`WorkbenchPlaces`](features/workbench/arrangement.ts.md#interface-WorkbenchPlaces) | interface | ×1 | ×1 |  | `src/frontend/features/workbench/arrangement.ts:106-110` |
| [`appendComposerDraft`](features/conversation/composer/useComposerDraft.ts.md#interface-appendComposerDraft) | function | ×1 | ×1 |  | `src/frontend/features/conversation/composer/useComposerDraft.ts:38-40` |
| [`canvasName`](features/mobile/canvas/CanvasList.tsx.md#interface-canvasName) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasList.tsx:21-24` |
| [`centered`](features/workbench/arrangement.ts.md#interface-centered) | function | ×1 | ×1 | `view` in the center, and beside it what there is room for. | `src/frontend/features/workbench/arrangement.ts:54-58` |
| [`chatUnsaved`](features/chat/useChatTurns.ts.md#interface-chatUnsaved) | constant | ×1 | ×1 |  | `src/frontend/features/chat/useChatTurns.ts:54` |
| [`createChatStore`](features/chat/chatStore.ts.md#interface-createChatStore) | function | ×1 | ×1 |  | `src/frontend/features/chat/chatStore.ts:39-118` |
| [`diagramView`](features/editor/snapViews.tsx.md#interface-diagramView) | constant | ×1 | ×1 |  | `src/frontend/features/editor/snapViews.tsx:50-57` |
| [`documentView`](features/editor/snapViews.tsx.md#interface-documentView) | constant | ×1 | ×1 | A document as its tab shows it: Markdown and text to edit, PDFs with their ink, images. | `src/frontend/features/editor/snapViews.tsx:62-73` |
| [`effectiveReasoningEffort`](features/settings/ReasoningSelector.tsx.md#interface-effectiveReasoningEffort) | function | ×1 | ×1 | The effort the model runs at; the stored choice stays as it is for the next model. | `src/frontend/features/settings/ReasoningSelector.tsx:37-42` |
| [`factoryItem`](features/factory/items.ts.md#interface-factoryItem) | function | ×1 | ×1 | The item of the board of the repo at path `repo`, with `taskId` of one of its tasks. | `src/frontend/features/factory/items.ts:8-10` |
| [`fileBackHref`](features/mobile/routes.ts.md#interface-fileBackHref) | function | ×1 | ×1 | Where Back leads from a file view whose address carries `openedFrom`: the canvases for none and for any other page. | `src/frontend/features/mobile/routes.ts:39-44` |
| [`followPickedSession`](features/pi/factory/snapFactoryView.tsx.md#interface-followPickedSession) | function | ×1 | ×1 | After the session `threadId` was picked from the factory's inbox: its own factory, or none for a session without… | `src/frontend/features/pi/factory/snapFactoryView.tsx:108-114` |
| [`forgetComposerDraft`](features/conversation/composer/useComposerDraft.ts.md#interface-forgetComposerDraft) | function | ×1 | ×1 | Drop the text, chips, attachments and comments of `draftKey`. | `src/frontend/features/conversation/composer/useComposerDraft.ts:31-36` |
| [`imagesAmong`](features/pi/PiComposer.tsx.md#interface-imagesAmong) | function | ×1 | ×3 |  | `src/frontend/features/pi/PiComposer.tsx:75-77` |
| [`isServerAddressMissing`](features/settings/ServerAddress.tsx.md#interface-isServerAddressMissing) | function | ×1 | ×2 | While true, nothing may call the backend | `src/frontend/features/settings/ServerAddress.tsx:45-47` |
| [`liveReferencePaths`](features/conversation/attachments.ts.md#interface-liveReferencePaths) | function | ×1 | ×1 | Paths a send re-reads: active references that were not missing last time. | `src/frontend/features/conversation/attachments.ts:15-17` |
| [`moveComposerDraft`](features/conversation/composer/useComposerDraft.ts.md#interface-moveComposerDraft) | function | ×1 | ×2 | Move the text, chips, attachments and comments of `from` behind those of `to`. Attachments `fitting` leaves out are… | `src/frontend/features/conversation/composer/useComposerDraft.ts:48-55` |
| [`newChatDraftKey`](features/conversation/composer/useComposerDraft.ts.md#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab. | `src/frontend/features/conversation/composer/useComposerDraft.ts:21-23` |
| [`nextTab`](features/navigation/tabs.ts.md#interface-nextTab) | function | ×1 | ×2 | A fresh chat tab with `config` over the default tab config. | `src/frontend/features/navigation/tabs.ts:16-18` |
| [`normalizeMessageAttachments`](features/chat/attachments.ts.md#interface-normalizeMessageAttachments) | function | ×1 | ×1 |  | `src/frontend/features/chat/attachments.ts:33-36` |
| [`parseFactoryPath`](features/factory/items.ts.md#interface-parseFactoryPath) | function | ×1 | ×1 |  | `src/frontend/features/factory/items.ts:12-15` |
| [`parsePresentQuery`](features/latex/present/presentParams.ts.md#interface-parsePresentQuery) | function | ×1 | ×1 | Null when the query is incomplete. | `src/frontend/features/latex/present/presentParams.ts:23-30` |
| [`pluginView`](features/plugins/snapPluginView.tsx.md#interface-pluginView) | constant | ×1 | ×1 | `path` is the plugin's name. | `src/frontend/features/plugins/snapPluginView.tsx:9-17` |
| [`projectOfMovedFile`](features/navigation/tabs.ts.md#interface-projectOfMovedFile) | function | ×1 | ×1 | The project that stores the file `path`, null for a loose note, `currentSlug` for a file on disk. | `src/frontend/features/navigation/tabs.ts:46-49` |
| [`scheduleView`](features/schedules/snapScheduleView.tsx.md#interface-scheduleView) | constant | ×1 | ×1 |  | `src/frontend/features/schedules/snapScheduleView.tsx:32-40` |
| [`startPiNotifications`](features/pi/notifications.ts.md#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the runs of the user's threads; returns the stop. | `src/frontend/features/pi/notifications.ts:61-96` |
| [`storeOldScratch`](features/editor/canvas/oldScratch.ts.md#interface-storeOldScratch) | function | ×1 | ×1 | Stores it as `Scratch &lt;date>`. It leaves `localStorage` only once the server stored it; text `parseCanvasDoc` refuses… | `src/frontend/features/editor/canvas/oldScratch.ts:14-23` |
| [`tabDraftKey`](features/conversation/composer/useComposerDraft.ts.md#interface-tabDraftKey) | function | ×1 | ×1 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/conversation/composer/useComposerDraft.ts:26-28` |
| [`tabShowingItem`](features/navigation/tabs.ts.md#interface-tabShowingItem) | function | ×1 | ×2 | The tab that holds the same file, plugin, view or Pi thread as `item`, the active one first. Undefined for items that… | `src/frontend/features/navigation/tabs.ts:99-110` |
| [`useBarePanel`](features/editor/FilePanel.tsx.md#interface-useBarePanel) | function | ×1 | ×2 | Whether a `bare` `FilePanel` is open, and its setter for the user: opening also brings an open but covered one to the… | `src/frontend/features/editor/FilePanel.tsx:170-178` |
| [`useBranchActions`](features/navigation/BranchContext.tsx.md#interface-useBranchActions) | function | ×1 | ×1 |  | `src/frontend/features/navigation/BranchContext.tsx:106-108` |
| [`useCanvasDocument`](features/mobile/canvas/useCanvasDocument.ts.md#interface-useCanvasDocument) | function | ×1 | ×1 | The document is null until loaded; mount once per key. | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:21-62` |
| [`useChatConfig`](features/chat/useChatConfig.ts.md#interface-useChatConfig) | function | ×1 | ×1 |  | `src/frontend/features/chat/useChatConfig.ts:21-25` |
| [`useChatPersistence`](features/chat/useChatPersistence.ts.md#interface-useChatPersistence) | function | ×1 | ×1 |  | `src/frontend/features/chat/useChatPersistence.ts:42-173` |
| [`useChatSession`](features/mobile/chat/useChatSession.ts.md#interface-useChatSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:73-199` |
| [`useChatTurns`](features/chat/useChatTurns.ts.md#interface-useChatTurns) | function | ×1 | ×1 | Send and edit chat turns; every answer that ends, also a stopped or failed one, is saved. | `src/frontend/features/chat/useChatTurns.ts:73-273` |
| [`useEnabledTools`](features/chat/useEnabledTools.ts.md#interface-useEnabledTools) | function | ×1 | ×1 | The enabled tools of the enclosing tab's chat; in the app's chrome, of the tab in front. | `src/frontend/features/chat/useEnabledTools.ts:63-86` |
| [`useFilePainted`](features/mobile/ui.tsx.md#interface-useFilePainted) | function | ×1 | ×1 |  | `src/frontend/features/mobile/ui.tsx:31-40` |
| [`useFilePicker`](features/chat/useFilePicker.ts.md#interface-useFilePicker) | function | ×1 | ×1 | `tell` sets the composer's notice, an empty one clears it. | `src/frontend/features/chat/useFilePicker.ts:20-60` |
| [`useHarnessModelPicking`](features/pi/PiTopBar.tsx.md#interface-useHarnessModelPicking) | function | ×1 | ×1 | A hook, so a bar that swaps between a chat's and a harness's model keeps one dropdown open across the switch | `src/frontend/features/pi/PiTopBar.tsx:117-139` |
| [`useKernelShutdown`](features/notebook/useKernelShutdown.ts.md#interface-useKernelShutdown) | function | ×1 | ×1 | Shut the kernel of a notebook down when its last tab lets go of it. Mount it once for the app, not in the editor, which… | `src/frontend/features/notebook/useKernelShutdown.ts:11-15` |
| [`useLaunchHarness`](features/pi/PiTab.tsx.md#interface-useLaunchHarness) | function | ×1 | ×1 | The harness and model a new thread starts on, from the user's `launch_model` setting. Pi without one, or when its… | `src/frontend/features/pi/PiTab.tsx:85-104` |
| [`usePreparedWorkbench`](features/workbench/usePreparedWorkbench.ts.md#interface-usePreparedWorkbench) | function | ×1 | ×1 | A stored document moves to disk, its new path goes to `onMoved`. Other paths of the same `sessionKey`, a rename or a… | `src/frontend/features/workbench/usePreparedWorkbench.ts:27-64` |
| [`useProjectDocuments`](features/chat/useProjectDocuments.ts.md#interface-useProjectDocuments) | function | ×1 | ×1 |  | `src/frontend/features/chat/useProjectDocuments.ts:20-112` |
| [`useReasoningLevels`](features/settings/ReasoningSelector.tsx.md#interface-useReasoningLevels) | function | ×1 | ×1 | `[]` when `model` can't reason, undefined while loading. | `src/frontend/features/settings/ReasoningSelector.tsx:27-29` |
| [`useSeedEnabledTools`](features/chat/useEnabledTools.ts.md#interface-useSeedEnabledTools) | function | ×1 | ×1 | Store in the enclosing tab the tools its chat starts with, once the saved choice is known. | `src/frontend/features/chat/useEnabledTools.ts:50-60` |
| [`useSeedModel`](features/chat/useSeedModel.ts.md#interface-useSeedModel) | function | ×1 | ×1 | Seed the enclosing tab's blank or gone model; `catalog` is null while it loads. | `src/frontend/features/chat/useSeedModel.ts:15-25` |
| [`useSharedResource`](features/sharing/useSharedResource.ts.md#interface-useSharedResource) | function | ×1 | ×1 | `resource` is undefined while loading or after a failed load, null for an unknown or revoked link. | `src/frontend/features/sharing/useSharedResource.ts:8-12` |
| [`useWorkbenchPlaces`](features/workbench/arrangement.ts.md#interface-useWorkbenchPlaces) | function | ×1 | ×1 | The places of the document `documentKey` names. Another document, and one opened again after null, starts from… | `src/frontend/features/workbench/arrangement.ts:128-134` |

**`MobileScreen`** · `src/frontend/features/mobile/MobileScreen.tsx:39-83` · function · ×9 files · ×22 uses

```tsx
export function MobileScreen({ title, subtitle, onTitle, back, actions, children }: MobileScreenProps)
```

**`AlertNote`** · `src/frontend/features/mobile/ui.tsx:241-243` · function · ×7 files · ×14 uses

```tsx
export function AlertNote({ children }: { children: ReactNode })
```

Why a screen has nothing to show: a failed load, or a link that names nothing.

**`ChatReveal`** · `src/frontend/features/chat/ChatContainer.tsx:39-44` · interface · ×4 files · ×4 uses

```tsx
export interface ChatReveal
```

Asks the chat of `historyFile` to scroll to a pair; a new `seq` asks again.
With a `hit` it scrolls to the match and paints the query's matches until a reveal without one, or another chat.

**`SESSIONS_HREF`** · `src/frontend/features/mobile/routes.ts:6` · constant · ×3 files · ×4 uses

```ts
export const SESSIONS_HREF
```

**`saveOpenDocument`** · `src/frontend/features/editor/openDocuments.ts:21-24` · function · ×3 files · ×4 uses

```ts
export async function saveOpenDocument(path: string): Promise<boolean>
```

Save what the open editors of `path` hold unsaved. False when one could not: the document then has to stay where it is.

**`useSidebar`** · `src/frontend/features/navigation/SidebarContext.tsx:141-143` · function · ×3 files · ×3 uses

```tsx
export function useSidebar()
```

**`AgentWindowContext`** · `src/frontend/features/factory/panel/agentWindow.ts:12` · constant · ×2 files · ×4 uses

```ts
export const AgentWindowContext
```

**`CANVASES_HREF`** · `src/frontend/features/mobile/routes.ts:7` · constant · ×2 files · ×2 uses

```ts
export const CANVASES_HREF
```

**`ChatRevealHit`** · `src/frontend/features/chat/ChatContainer.tsx:29-33` · interface · ×2 files · ×2 uses

```tsx
export interface ChatRevealHit
```

The `ordinal`-th match of `query` in a pair's question or answer, as the chat search counts it.

**`ChatStore`** · `src/frontend/features/chat/chatStore.ts:23-29` · interface · ×2 files · ×2 uses

```ts
export interface ChatStore extends Pick<Store<ChatState>, "get" | "subscribe">
```

**`FACTORY_HREF`** · `src/frontend/features/mobile/routes.ts:10` · constant · ×2 files · ×2 uses

```ts
export const FACTORY_HREF
```

**`WORKBENCH_HREF`** · `src/frontend/features/mobile/routes.ts:8` · constant · ×2 files · ×2 uses

```ts
export const WORKBENCH_HREF
```

**`WorkbenchTabs`** · `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:12-23` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchTabs({ current }: { current: string })
```

**`canvasView`** · `src/frontend/features/editor/snapViews.tsx:31-38` · constant · ×2 files · ×5 uses

```tsx
export const canvasView
```

**`joinNotices`** · `src/frontend/features/chat/useChatTurns.ts:59-61` · function · ×2 files · ×2 uses

```ts
export function joinNotices(...notices: (string | null)[]): string | undefined
```

All standing notices as one text, so that an older one never hides a newer; undefined without any.

**`newThreadSessionKey`** · `src/frontend/features/pi/composerInput.ts:99-101` · function · ×2 files · ×3 uses

```ts
export function newThreadSessionKey(repo: string): string
```

**`openAgent`** · `src/frontend/features/factory/snapAgentView.tsx:27-29` · function · ×2 files · ×2 uses

```tsx
export function openAgent(handle: string)
```

Shows the agent `handle` beside the tab in front.

**`piDraftKey`** · `src/frontend/features/pi/composerInput.ts:15-17` · function · ×2 files · ×3 uses

```ts
export function piDraftKey(sessionKey: string): string
```

The composer's draft key of session `sessionKey`.

**`useShownSurface`** · `src/frontend/features/mobile/ui.tsx:26-29` · function · ×2 files · ×2 uses

```tsx
export function useShownSurface(surface: Surface, { count, isReady }: { count?: number; isReady: boolean })
```

Records what a screen shows, `count` being what it lists; `isReady` once that content is painted.

**`workbenchView`** · `src/frontend/features/workbench/snapWorkbenchView.tsx:12-21` · constant · ×2 files · ×2 uses

```tsx
export const workbenchView
```

**`AmbientBackdrop`** · `src/frontend/features/ambient/AmbientBackdrop.tsx:42-50` · function · ×1 files · ×1 uses

```tsx
export function AmbientBackdrop()
```

A fixed layer under the whole app, showing wherever the shell paints no surface of its own.

- The scene follows the newest `anchorScene` on screen and stays where that left it
- Stands still for reduced motion, while the window has no focus and where the browser draws without a graphics card
- Hidden while it has no picture, so the page color shows

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/ArchitectureFileView.tsx:28-36` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureFileView({ path }: { path: string })
```

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](features/mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView)

**`AttachMenuItem`** · `src/frontend/features/conversation/composer/ChatInput.tsx:101-105` · interface · ×1 files · ×1 uses

```tsx
export interface AttachMenuItem
```

**`BranchProvider`** · `src/frontend/features/navigation/BranchContext.tsx:40-100` · function · ×1 files · ×2 uses

```tsx
export function BranchProvider({ onFileClick, onHistoriesMoved, children }: {
  onFileClick: (file: string, qaIndex?: number) => void
  onHistoriesMoved?: (newPathByOldPath: ReadonlyMap<string, string>) => void
  children: ReactNode
})
```

**`BrowserOnly`** · `src/frontend/features/mobile/ui.tsx:49-51` · function · ×1 files · ×2 uses

```tsx
export function BrowserOnly({ children }: { children: ReactNode })
```

Renders `children` in the browser only: phone screens read device storage and abilities in their first render.

**`CHAT_PANEL_WIDTH_PX`** · `src/frontend/features/editor/FilePanel.tsx:35` · constant · ×1 files · ×1 uses

```tsx
export const CHAT_PANEL_WIDTH_PX
```

**`CanvasCaptureContext`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:8` · constant · ×1 files · ×2 uses

```ts
export const CanvasCaptureContext
```

Receives every canvas screenshot as a PNG, e.g. to attach it to a chat. Here, so that its provider stays out of the canvas bundle.

**`CanvasList`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:26-39` · function · ×1 files · ×1 uses

```tsx
export function CanvasList()
```

**`CanvasViewer`** · `src/frontend/features/mobile/canvas/CanvasViewer.tsx:43-66` · function · ×1 files · ×1 uses

```tsx
export function CanvasViewer({ canvasKey, document }: { canvasKey: string; document: CanvasDocument })
```

**`CarriedDraft`** · `src/frontend/features/pi/PiTab.tsx:59-69` · interface · ×1 files · ×2 uses

```tsx
export interface CarriedDraft
```

What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store.

**`ChatContainer`** · `src/frontend/features/chat/ChatContainer.tsx:131-375` · function · ×1 files · ×1 uses

```tsx
export function ChatContainer({
  chatId,
  draftKey,
  historyFile = null,
  messages,
  historyLoading = false,
  loadFailure = null,
  isStreaming,
  onSend,
  onCancel,
  onEditPair,
  onBranch,
  reveal,
  branchMessageIdx,
  slug = null,
  extracting,
  chatInputRef,
  attachmentActions,
  attachMenuItems,
  composerLeading,
  composerNotice,
}: ChatContainerProps)
```

**`ChatContainerProps`** · `src/frontend/features/chat/ChatContainer.tsx:67-93` · interface · ×1 files · ×1 uses

```tsx
export interface ChatContainerProps
```

**`ChatContextUsage`** · `src/frontend/features/chat/ContextUsage.tsx:13-32` · function · ×1 files · ×1 uses

```tsx
export function ChatContextUsage({ chat, model }: { chat: ChatStore; model: string })
```

Reads like `12.3k | 1%`, tokens only when the context window is unknown; hidden before the first turn.

**`ChatConversation`** · `src/frontend/features/mobile/chat/ChatConversation.tsx:123-172` · function · ×1 files · ×1 uses

```tsx
export function ChatConversation({ session }: { session: ChatSession })
```

**`ChatInputHandle`** · `src/frontend/features/conversation/composer/ChatInput.tsx:107-117` · interface · ×1 files · ×1 uses

```tsx
export interface ChatInputHandle
```

**`ChatPicker`** · `src/frontend/features/chat/ChatPicker.tsx:67-70` · function · ×1 files · ×1 uses

```tsx
export function ChatPicker({ onOpenChat }: { onOpenChat: OpenChat })
```

Panel over every chat of the login, opened by Alt+C in the active tab.

- Tab / Shift+Tab cycles the project filter
- A query lists the chats whose title holds every word, then the content hits of the others
- Picking a hit opens its chat at the match

**`DiskFileScreen`** · `src/frontend/features/mobile/files/DiskFileScreen.tsx:18-38` · function · ×1 files · ×1 uses

```tsx
export function DiskFileScreen({ path }: { path: string })
```

**`DockedViews`** · `src/frontend/features/editor/DockedViews.tsx:29-37` · function · ×1 files · ×1 uses

```tsx
export function DockedViews()
```

**`DocumentPicker`** · `src/frontend/features/editor/DocumentPicker.tsx:21-70` · function · ×1 files · ×1 uses

```tsx
export function DocumentPicker({
  projectSlug,
  projectDocuments,
  allDocuments,
  onAttach,
  onAddToProject,
  onClose,
}: DocumentPickerProps)
```

**`DocumentScreen`** · `src/frontend/features/mobile/workbench/DocumentScreen.tsx:36-105` · function · ×1 files · ×1 uses

```tsx
export function DocumentScreen({ listedPath }: { listedPath: string })
```

`listedPath` is a stored key or a disk path.

**`FactoryHome`** · `src/frontend/features/mobile/factory/FactoryHome.tsx:52-61` · function · ×1 files · ×1 uses

```tsx
export function FactoryHome()
```

**`FilePanelProvider`** · `src/frontend/features/editor/FilePanel.tsx:223-434` · function · ×1 files · ×2 uses

```tsx
export function FilePanelProvider({ onOpenInWorkbench, children }: { onOpenInWorkbench?: (path: string) => void; children: ReactNode })
```

Holds the file panel of one app tab and the file opened in it. `onOpenInWorkbench` opens a file in the workbench of a tab of its own.

**`FilePanelSlot`** · `src/frontend/features/editor/FilePanel.tsx:442-545` · function · ×1 files · ×1 uses

```tsx
export function FilePanelSlot()
```

The panel itself. It must directly follow the tab's main surface, whose width it shares.

**`FilePanelToggle`** · `src/frontend/features/editor/FilePanel.tsx:548-552` · function · ×1 files · ×1 uses

```tsx
export function FilePanelToggle()
```

Opens the collapsed or empty file panel; not there while the panel shows, which has its own toggle.

**`FileViewer`** · `src/frontend/features/editor/FileViewer.tsx:104-192` · function · ×1 files · ×1 uses

```tsx
export function FileViewer({
  files,
  onSelect,
  onClose,
  placeholder = "Search files…",
  emptyLabel = "No files",
  statusLabel,
  renderRowSuffix,
  onArrowLeft,
  nameOf = baseName,
  kind = "files",
  rowState,
}: FileViewerProps)
```

ArrowRight opens the highlighted folder, ArrowLeft goes up.

**`FilesHome`** · `src/frontend/features/mobile/files/FileBrowser.tsx:101-119` · function · ×1 files · ×1 uses

```tsx
export function FilesHome()
```

**`FolderScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:136-144` · function · ×1 files · ×1 uses

```tsx
export function FolderScreen({ path }: { path: string })
```

**`HostPicker`** · `src/frontend/features/pi/HostPicker.tsx:19-21` · function · ×1 files · ×1 uses

```tsx
export function HostPicker(props: HostPickerProps)
```

Hidden without host access and while there is no second host.

**`ITEM_KINDS`** · `src/frontend/features/navigation/itemKinds.ts:33-87` · constant · ×1 files · ×1 uses

```ts
export const ITEM_KINDS: Record<WorkspaceItem["kind"], ItemKind>
```

**`LaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:72-79` · interface · ×1 files · ×1 uses

```tsx
export interface LaunchHarness
```

The harness an empty chat's first message starts its session on, picked in the chat's bar.

**`LazyAnnotatedPdfViewer`** · `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyAnnotatedPdfViewer
```

**`LazyArchitectureWindow`** · `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyArchitectureWindow
```

**`LazyChangelogView`** · `src/frontend/features/factory/LazyFactory.ts:16-19` · constant · ×1 files · ×1 uses

```ts
export const LazyChangelogView
```

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyDiffViewer
```

**`LazyDocumentEditor`** · `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` · constant · ×1 files · ×2 uses

```ts
export const LazyDocumentEditor
```

**`LazyFactorySurface`** · `src/frontend/features/factory/LazyFactory.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyFactorySurface
```

**`LazyFileChat`** · `src/frontend/features/workbench/LazyWorkbench.ts:16-19` · constant · ×1 files · ×2 uses

```ts
export const LazyFileChat
```

**`LazyLatexWorkbench`** · `src/frontend/features/latex/LazyLatexWorkbench.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyLatexWorkbench
```

**`LazyMachinesWindow`** · `src/frontend/features/settings/LazySettings.ts:30-33` · constant · ×1 files · ×1 uses

```ts
export const LazyMachinesWindow
```

**`LazyMarkdownWorkbench`** · `src/frontend/features/workbench/LazyWorkbench.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyMarkdownWorkbench
```

**`LazyNotebookWorkbench`** · `src/frontend/features/workbench/LazyWorkbench.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const LazyNotebookWorkbench
```

**`LazyPdfAssistant`** · `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` · constant · ×1 files · ×2 uses

```ts
export const LazyPdfAssistant
```

**`LazyPluginTab`** · `src/frontend/features/plugins/LazyPlugin.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyPluginTab
```

**`LazyProjectDashboard`** · `src/frontend/features/projects/LazyProjectDashboard.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyProjectDashboard
```

**`LazyPromptEditor`** · `src/frontend/features/settings/LazySettings.ts:7-10` · constant · ×1 files · ×1 uses

```ts
export const LazyPromptEditor
```

**`LazySharedCanvas`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` · constant · ×1 files · ×1 uses

```ts
export const LazySharedCanvas
```

**`LazyStoreWindow`** · `src/frontend/features/settings/LazySettings.ts:17-23` · constant · ×1 files · ×1 uses

```ts
export const LazyStoreWindow
```

**`LazyVaultAccessWindow`** · `src/frontend/features/settings/LazySettings.ts:25-28` · constant · ×1 files · ×1 uses

```ts
export const LazyVaultAccessWindow
```

**`MarkdownFileView`** · `src/frontend/features/mobile/files/MarkdownFileView.tsx:44-53` · function · ×1 files · ×1 uses

```tsx
export function MarkdownFileView({ path }: { path: string })
```

**`MarkdownFileView`** · `src/frontend/features/mobile/files/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](features/mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView)

**`MobileClient`** · `src/frontend/features/mobile/MobileClient.tsx:14-17` · function · ×1 files · ×2 uses

```tsx
export function MobileClient({ children }: { children: ReactNode })
```

**`MobileFileKind`** · `src/frontend/features/mobile/routes.ts:4` · type · ×1 files · ×3 uses

```ts
export type MobileFileKind
```

**`ModelDropdown`** · `src/frontend/features/settings/ModelDropdown.tsx:49-101` · function · ×1 files · ×3 uses

```tsx
export function ModelDropdown({ models, pickModels, loadError, selectedModel: storedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, settingsView, harnessChoice }: ModelDropdownProps)
```

**`NO_MODEL`** · `src/frontend/features/chat/useChatTurns.ts:50` · constant · ×1 files · ×1 uses

```ts
export const NO_MODEL
```

**`NewSession`** · `src/frontend/features/mobile/new/NewSession.tsx:63-94` · function · ×1 files · ×1 uses

```tsx
export function NewSession({ kind: firstKind, repo, text }: NewSessionProps)
```

**`NewSessionKind`** · `src/frontend/features/mobile/routes.ts:14` · type · ×1 files · ×2 uses

```ts
export type NewSessionKind
```

**`PdfFileView`** · `src/frontend/features/mobile/files/PdfFileView.tsx:22-77` · function · ×1 files · ×1 uses

```tsx
export function PdfFileView({ path, documentKey = path }: { path: string; documentKey?: string })
```

`documentKey` names the document when its `path` changes with its content: page and zoom are kept.

**`PdfFileView`** · `src/frontend/features/mobile/files/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/PdfFileView.tsx`](features/mobile/files/PdfFileView.tsx.md#interface-PdfFileView)

**`PhoneOffer`** · `src/frontend/features/mobile/PhoneOffer.tsx:23-48` · function · ×1 files · ×1 uses

```tsx
export function PhoneOffer()
```

**`PiInsertion`** · `src/frontend/features/pi/PiComposer.tsx:98-108` · interface · ×1 files · ×1 uses

```tsx
export interface PiInsertion
```

Text or files put into the composer from outside, e.g. a quoted selection.

**`PiSessionPicker`** · `src/frontend/features/pi/PiSessionPicker.tsx:170-331` · function · ×1 files · ×1 uses

```tsx
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

The sessions most recently used first, the front tab's highlighted, filtered by project with Tab and by name or content when typing.

- Ctrl+P pins the highlighted row, with the panel closed the front tab's thread
- Delete arms a row: Delete again deletes it, `a` archives it, any other key disarms
- Picking an archived session restores it

**`PiTab`** · `src/frontend/features/pi/PiTab.tsx:115-153` · function · ×1 files · ×2 uses

```tsx
export function PiTab({ view, onViewChange, modelProps, slots = NO_SLOTS, carried = null, onCarriedTaken, onFolder, onOpenThread }: {
  view: PiView
  onViewChange: (view: PiView) => void
  modelProps: PiCatalogProps
  slots?: PiTopBarSlots
  carried?: CarriedDraft | null
  onCarriedTaken?: () => void
  onFolder: (folder: string | null, draft: CarriedDraft) => void
  onOpenThread: (thread: ThreadSummary) => void
})
```

The thread of `view`, its Pi session, or else the new-thread launcher, with the controls in the tab's top bar `slots`.
`carried` goes into the launcher once, then `onCarriedTaken`; `onFolder` takes a folder picked there (null: back to the chat).

**`PiThinkingSelector`** · `src/frontend/features/pi/PiTopBar.tsx:62-65` · function · ×1 files · ×1 uses

```tsx
export function PiThinkingSelector({ controls }: { controls: PiModelControls })
```

The model's thinking levels as a labelled pill; nothing for a model without reasoning (`["off"]`).

**`PiWorkspacePicker`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:57-191` · function · ×1 files · ×1 uses

```tsx
export function PiWorkspacePicker({ folder, onChange, onOpenThread }: {
  folder: string | null
  onChange: (folder: string | null) => void
  onOpenThread: (thread: ThreadSummary) => void
})
```

`None` is a plain chat. Offers any listed folder, also one no agent can start in; hidden without host access.

**`ProjectScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:175-200` · function · ×1 files · ×1 uses

```tsx
export function ProjectScreen({ slug }: { slug: string })
```

**`ProviderUsagePoll`** · `src/frontend/features/navigation/ProviderUsage.tsx:168-173` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsagePoll()
```

Keeps the usage current while the sidebar is open. Mount it once.

**`ReasoningSelector`** · `src/frontend/features/settings/ReasoningSelector.tsx:44-60` · function · ×1 files · ×1 uses

```tsx
export function ReasoningSelector({ levels, reasoningEffort, onReasoningChange }: ReasoningSelectorProps)
```

**`ReplacedTexts`** · `src/frontend/features/editor/ReplacedTexts.tsx:40-48` · function · ×1 files · ×1 uses

```tsx
export function ReplacedTexts()
```

All open messages, rendered once for the whole app.

**`ServerAddressGate`** · `src/frontend/features/settings/ServerAddress.tsx:50-52` · function · ×1 files · ×2 uses

```tsx
export function ServerAddressGate({ children }: { children: ReactNode })
```

Client only: the prerender knows no platform

**`ServerAddressPrompt`** · `src/frontend/features/settings/ServerAddress.tsx:55-68` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressPrompt()
```

Renders before any backend is known: must not call one

**`SessionInbox`** · `src/frontend/features/pi/SessionInbox.tsx:56-128` · function · ×1 files · ×1 uses

```tsx
export function SessionInbox({ onOpenItem }: { onOpenItem?: (item: WorkspaceItem, isSupervisor: boolean) => void })
```

Unarchived sessions only, newest first in each group; nothing without one. A press on the session in front shows its work, for a factory session with its factory.

**`SessionsScreen`** · `src/frontend/features/mobile/sessions/SessionsScreen.tsx:125-192` · function · ×1 files · ×1 uses

```tsx
export function SessionsScreen()
```

**`SettingsMenu`** · `src/frontend/features/settings/SettingsMenu.tsx:66-259` · function · ×1 files · ×1 uses

```tsx
export function SettingsMenu({
  prompts,
  config,
  onConfigChange,
  onEditPrompts,
  onOpenSchedules,
  onOpenStore,
  onOpenMachines,
  onOpenVaultAccess,
  searchEnabled,
}: SettingsMenuProps)
```

**`ShareButton`** · `src/frontend/features/sharing/ShareButton.tsx:20-26` · function · ×1 files · ×1 uses

```tsx
export function ShareButton({ target, className }: { target: ShareTarget; className?: string })
```

**`ShellTerminals`** · `src/frontend/features/editor/ShellTerminal.tsx:202-244` · function · ×1 files · ×1 uses

```tsx
export function ShellTerminals({ activeTabId, tabIds }: { activeTabId: string | null; tabIds: readonly string[] })
```

The floating login shells of all tabs, for logins with host access.

- `t` outside a text field opens the active tab's shell. It starts in the folder of the session, task or file the tab shows, else in the home directory
- Esc at the prompt or a click beside the window hides it. The shell keeps running and `t` shows it again
- `exit` or closing the tab ends the shell
- `openAgentTerminal` replaces it with the thread's running processes

**`Sidebar`** · `src/frontend/features/navigation/Sidebar.tsx:33-62` · function · ×1 files · ×1 uses

```tsx
export function Sidebar({ cover, coverHasHead = false, ...props }: SidebarBodyProps & { cover?: ReactNode; coverHasHead?: boolean })
```

`cover` fills the panel in the content's place, below the sidebar's head unless it brings its own (`coverHasHead`).

**`SidebarProvider`** · `src/frontend/features/navigation/SidebarContext.tsx:91-139` · function · ×1 files · ×2 uses

```tsx
export function SidebarProvider({ children }: { children: ReactNode })
```

While a view has taken the sidebar over, collapsing concerns that view and is not remembered.

**`TabManager`** · `src/frontend/features/navigation/TabManager.tsx:187-492` · function · ×1 files · ×2 uses

```tsx
export function TabManager({ children, chrome, busyTabs = "", onTabsChange, onCloseTab, onActiveTabChange, onTabsRestored, defaultConfig = DEFAULT_TAB_CONFIG, saveMarkdown, ref }: TabManagerProps)
```

**`TabManagerHandle`** · `src/frontend/features/navigation/TabManager.tsx:44-58` · interface · ×1 files · ×1 uses

```tsx
export interface TabManagerHandle
```

**`TabPicker`** · `src/frontend/features/navigation/TabPicker.tsx:103-188` · function · ×1 files · ×1 uses

```tsx
export function TabPicker()
```

Closing the tab in front keeps the picker open.

**`TabStripContext`** · `src/frontend/features/navigation/tabs.ts:216` · constant · ×1 files · ×1 uses

```ts
export const TabStripContext
```

**`TaskScreen`** · `src/frontend/features/mobile/factory/TaskScreen.tsx:44-96` · function · ×1 files · ×1 uses

```tsx
export function TaskScreen({ repo, taskId }: { repo: string; taskId: string })
```

**`ThemeToggle`** · `src/frontend/features/settings/ThemeToggle.tsx:10-32` · function · ×1 files · ×5 uses

```tsx
export function ThemeToggle()
```

**`ThreadScreen`** · `src/frontend/features/mobile/thread/ThreadScreen.tsx:52-122` · function · ×1 files · ×1 uses

```tsx
export function ThreadScreen({ threadId }: { threadId: string })
```

**`UPLOAD_RUNNING`** · `src/frontend/features/pi/PiTab.tsx:56` · constant · ×1 files · ×1 uses

```tsx
export const UPLOAD_RUNNING
```

Why a folder is not switched yet: the composer that uploads goes with the old one.

**`WaveScreen`** · `src/frontend/features/mobile/factory/WaveScreen.tsx:61-87` · function · ×1 files · ×1 uses

```tsx
export function WaveScreen({ repo, waveId }: { repo: string; waveId: string })
```

**`WorkbenchList`** · `src/frontend/features/mobile/workbench/WorkbenchList.tsx:52-75` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchList()
```

**`WorkbenchPlaces`** · `src/frontend/features/workbench/arrangement.ts:106-110` · interface · ×1 files · ×1 uses

```ts
export interface WorkbenchPlaces
```

**`appendComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

**`canvasName`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:21-24` · function · ×1 files · ×1 uses

```tsx
export function canvasName(nameOrPath: string): string
```

**`centered`** · `src/frontend/features/workbench/arrangement.ts:54-58` · function · ×1 files · ×1 uses

```ts
export function centered(view: CenterView, from: Arrangement): Arrangement
```

`view` in the center, and beside it what there is room for.

**`chatUnsaved`** · `src/frontend/features/chat/useChatTurns.ts:54` · constant · ×1 files · ×1 uses

```ts
export const chatUnsaved
```

**`createChatStore`** · `src/frontend/features/chat/chatStore.ts:39-118` · function · ×1 files · ×1 uses

```ts
export function createChatStore(): ChatStore
```

**`diagramView`** · `src/frontend/features/editor/snapViews.tsx:50-57` · constant · ×1 files · ×1 uses

```tsx
export const diagramView
```

**`documentView`** · `src/frontend/features/editor/snapViews.tsx:62-73` · constant · ×1 files · ×1 uses

```tsx
export const documentView
```

A document as its tab shows it: Markdown and text to edit, PDFs with their ink, images.

**`effectiveReasoningEffort`** · `src/frontend/features/settings/ReasoningSelector.tsx:37-42` · function · ×1 files · ×1 uses

```tsx
export function effectiveReasoningEffort(levels: string[] | undefined, storedEffort: string): string
```

The effort the model runs at; the stored choice stays as it is for the next model.

 - Model can't reason -> `none`
 - Level the model lacks -> `medium` if offered, else the next higher offered level, else the next lower one
 - Levels still loading -> stored effort

**`factoryItem`** · `src/frontend/features/factory/items.ts:8-10` · function · ×1 files · ×1 uses

```ts
export function factoryItem(repo: string, taskId?: string): WorkspaceItem
```

The item of the board of the repo at path `repo`, with `taskId` of one of its tasks.

**`fileBackHref`** · `src/frontend/features/mobile/routes.ts:39-44` · function · ×1 files · ×1 uses

```ts
export function fileBackHref(openedFrom: string | null): string
```

Where Back leads from a file view whose address carries `openedFrom`: the canvases for none and for any other page.

**`followPickedSession`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:108-114` · function · ×1 files · ×1 uses

```tsx
export function followPickedSession(threadId: string | null, isSupervisor: boolean)
```

After the session `threadId` was picked from the factory's inbox: its own factory, or none for a session without factory work.

**`forgetComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:31-36` · function · ×1 files · ×1 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the text, chips, attachments and comments of `draftKey`.

**`imagesAmong`** · `src/frontend/features/pi/PiComposer.tsx:75-77` · function · ×1 files · ×3 uses

```tsx
export function imagesAmong(attachments: Attachment[]): Attachment[]
```

**`isServerAddressMissing`** · `src/frontend/features/settings/ServerAddress.tsx:45-47` · function · ×1 files · ×2 uses

```tsx
export function isServerAddressMissing(): boolean
```

While true, nothing may call the backend

**`liveReferencePaths`** · `src/frontend/features/conversation/attachments.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function liveReferencePaths(attachments: Attachment[]): string[]
```

Paths a send re-reads: active references that were not missing last time.

**`moveComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:48-55` · function · ×1 files · ×2 uses

```ts
export function moveComposerDraft(from: string, to: string, fitting?: (attachments: Attachment[]) => Attachment[]): void
```

Move the text, chips, attachments and comments of `from` behind those of `to`. Attachments `fitting` leaves out are dropped: not every composer can send what another took.

**`newChatDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:21-23` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab.

**`nextTab`** · `src/frontend/features/navigation/tabs.ts:16-18` · function · ×1 files · ×2 uses

```ts
export function nextTab(config?: Partial<TabConfig>): Tab
```

A fresh chat tab with `config` over the default tab config.

**`normalizeMessageAttachments`** · `src/frontend/features/chat/attachments.ts:33-36` · function · ×1 files · ×1 uses

```ts
export function normalizeMessageAttachments(msg: Message, chatId: string | null, slug: string | null): Message
```

**`parseFactoryPath`** · `src/frontend/features/factory/items.ts:12-15` · function · ×1 files · ×1 uses

```ts
export function parseFactoryPath(path: string): { repo: string; taskId: string | null }
```

**`parsePresentQuery`** · `src/frontend/features/latex/present/presentParams.ts:23-30` · function · ×1 files · ×1 uses

```ts
export function parsePresentQuery(search: string): PresentParams | null
```

Null when the query is incomplete.

**`pluginView`** · `src/frontend/features/plugins/snapPluginView.tsx:9-17` · constant · ×1 files · ×1 uses

```tsx
export const pluginView
```

`path` is the plugin's name.

**`projectOfMovedFile`** · `src/frontend/features/navigation/tabs.ts:46-49` · function · ×1 files · ×1 uses

```ts
export function projectOfMovedFile(path: string, currentSlug: string | null): string | null
```

The project that stores the file `path`, null for a loose note, `currentSlug` for a file on disk.

**`scheduleView`** · `src/frontend/features/schedules/snapScheduleView.tsx:32-40` · constant · ×1 files · ×1 uses

```tsx
export const scheduleView
```

**`startPiNotifications`** · `src/frontend/features/pi/notifications.ts:61-96` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the runs of the user's threads; returns the stop.

**`storeOldScratch`** · `src/frontend/features/editor/canvas/oldScratch.ts:14-23` · function · ×1 files · ×1 uses

```ts
export async function storeOldScratch(): Promise<void>
```

Stores it as `Scratch <date>`. It leaves `localStorage` only once the server stored it; text `parseCanvasDoc` refuses stays.

**`tabDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:26-28` · function · ×1 files · ×1 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

**`tabShowingItem`** · `src/frontend/features/navigation/tabs.ts:99-110` · function · ×1 files · ×2 uses

```ts
export function tabShowingItem(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined
```

The tab that holds the same file, plugin, view or Pi thread as `item`, the active one first. Undefined for items that may open twice.

**`useBarePanel`** · `src/frontend/features/editor/FilePanel.tsx:170-178` · function · ×1 files · ×2 uses

```tsx
export function useBarePanel(isOpenFromStart: boolean): [isOpen: boolean, setOpenByUser: (isOpen: boolean) => void]
```

Whether a `bare` `FilePanel` is open, and its setter for the user: opening also brings an open but covered one to the front. One open from the start was opened by the app.

**`useBranchActions`** · `src/frontend/features/navigation/BranchContext.tsx:106-108` · function · ×1 files · ×1 uses

```tsx
export function useBranchActions()
```

**`useCanvasDocument`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:21-62` · function · ×1 files · ×1 uses

```ts
export function useCanvasDocument(canvasKey: string): CanvasLoad
```

The document is null until loaded; mount once per key.

**`useChatConfig`** · `src/frontend/features/chat/useChatConfig.ts:21-25` · function · ×1 files · ×1 uses

```ts
export function useChatConfig()
```

**`useChatPersistence`** · `src/frontend/features/chat/useChatPersistence.ts:42-173` · function · ×1 files · ×1 uses

```ts
export function useChatPersistence({
  tab,
  projectSlug,
  chat,
  chatId,
  refreshAll,
  setHistoryFile,
  setTitle,
}: {
  tab: Tab
  projectSlug: string | null
  chat: ChatStore
  chatId: string
  refreshAll: () => Promise<void>
  setHistoryFile: (historyFile: string) => void
  setTitle: (title: string) => void
})
```

**`useChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:73-199` · function · ×1 files · ×1 uses

```ts
export function useChatSession(historyFile: string): ChatSession
```

**`useChatTurns`** · `src/frontend/features/chat/useChatTurns.ts:73-273` · function · ×1 files · ×1 uses

```ts
export function useChatTurns({
  chat,
  chatId,
  projectSlug,
  config,
  reasoningEffort,
  prompts,
  historyLoading,
  track,
  save,
}: {
  chat: ChatStore
  chatId: string
  projectSlug: string | null
  config: TabConfig
  reasoningEffort: string
  prompts: Record<string, string>
  /** The chat's saved history has not arrived, also after a failed load: nothing is sent, the reply would be saved over it. */
  historyLoading: boolean
  track: <T>(work: () => Promise<T>) => Promise<T>
  save: (messages: Message[], usage: Usage) => Promise<void>
})
```

Send and edit chat turns; every answer that ends, also a stopped or failed one, is saved.

- `track` counts a send as busy while its attachments are read and extracted
- `save` writes the chat's file, a no-op without one, and rejects when it fails
- `turnError` says why the last send, edit or autosave did not go through, until a later one does

**`useEnabledTools`** · `src/frontend/features/chat/useEnabledTools.ts:63-86` · function · ×1 files · ×1 uses

```ts
export function useEnabledTools(): EnabledToolsState
```

The enabled tools of the enclosing tab's chat; in the app's chrome, of the tab in front.

**`useFilePainted`** · `src/frontend/features/mobile/ui.tsx:31-40` · function · ×1 files · ×1 uses

```tsx
export function useFilePainted(isPainted: boolean, hasFailed = false)
```

**`useFilePicker`** · `src/frontend/features/chat/useFilePicker.ts:20-60` · function · ×1 files · ×1 uses

```ts
export function useFilePicker({ hasMessages, chatInputRef, track, tell, onOpenItem }: {
  hasMessages: boolean
  chatInputRef: RefObject<ChatInputHandle | null>
  track: <T>(work: () => Promise<T>) => Promise<T>
  tell: (notice: string) => void
  onOpenItem: (item: WorkspaceItem) => void
})
```

`tell` sets the composer's notice, an empty one clears it.

**`useHarnessModelPicking`** · `src/frontend/features/pi/PiTopBar.tsx:117-139` · function · ×1 files · ×1 uses

```tsx
export function useHarnessModelPicking(controls: PiModelControls | null | undefined, harnessChoice: HarnessChoice | undefined, catalog: ModelsResponse | null)
```

A hook, so a bar that swaps between a chat's and a harness's model keeps one dropdown open across the switch

**`useKernelShutdown`** · `src/frontend/features/notebook/useKernelShutdown.ts:11-15` · function · ×1 files · ×1 uses

```ts
export function useKernelShutdown(): void
```

Shut the kernel of a notebook down when its last tab lets go of it. Mount it once for the app, not in the editor, which can go
away while the tab stays.

**`useLaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:85-104` · function · ×1 files · ×1 uses

```tsx
export function useLaunchHarness(): LaunchHarness
```

The harness and model a new thread starts on, from the user's `launch_model` setting.
Pi without one, or when its harness is no longer offered.

**`usePreparedWorkbench`** · `src/frontend/features/workbench/usePreparedWorkbench.ts:27-64` · function · ×1 files · ×1 uses

```ts
export function usePreparedWorkbench(path: string, onMoved: (path: string) => void, sessionKey?: string)
```

A stored document moves to disk, its new path goes to `onMoved`.
Other paths of the same `sessionKey`, a rename or a LaTeX buffer switch, stay ready.

**`useProjectDocuments`** · `src/frontend/features/chat/useProjectDocuments.ts:20-112` · function · ×1 files · ×1 uses

```ts
export function useProjectDocuments({
  isActive,
  chatShown,
  projectSlug,
  chatId,
  chatInputRef,
  track,
}: {
  isActive: boolean
  chatShown: boolean
  projectSlug: string | null
  chatId: string
  chatInputRef: RefObject<ChatInputHandle | null>
  track: <T>(work: () => Promise<T>) => Promise<T>
})
```

**`useReasoningLevels`** · `src/frontend/features/settings/ReasoningSelector.tsx:27-29` · function · ×1 files · ×1 uses

```tsx
export function useReasoningLevels(model: string): string[] | undefined
```

`[]` when `model` can't reason, undefined while loading.

**`useSeedEnabledTools`** · `src/frontend/features/chat/useEnabledTools.ts:50-60` · function · ×1 files · ×1 uses

```ts
export function useSeedEnabledTools(): void
```

Store in the enclosing tab the tools its chat starts with, once the saved choice is known.

**`useSeedModel`** · `src/frontend/features/chat/useSeedModel.ts:15-25` · function · ×1 files · ×1 uses

```ts
export function useSeedModel(catalog: ModelsResponse | null): void
```

Seed the enclosing tab's blank or gone model; `catalog` is null while it loads.

**`useSharedResource`** · `src/frontend/features/sharing/useSharedResource.ts:8-12` · function · ×1 files · ×1 uses

```ts
export function useSharedResource(secret: string): { resource: SharedResource | null | undefined; hasFailed: boolean }
```

`resource` is undefined while loading or after a failed load, null for an unknown or revoked link.

**`useWorkbenchPlaces`** · `src/frontend/features/workbench/arrangement.ts:128-134` · function · ×1 files · ×1 uses

```ts
export function useWorkbenchPlaces(documentKey: string | null): WorkbenchPlaces
```

The places of the document `documentKey` names. Another document, and one opened again after null, starts from `FIRST_ARRANGEMENT`.

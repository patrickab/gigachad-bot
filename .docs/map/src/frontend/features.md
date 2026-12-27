# `src/frontend/features`

The web app's screens and tools, one directory per feature: chat, coding agents, editors, phone UI and more.

The pages in `app/` decide which address shows what and mount the parts from here; the features hold the actual behaviour, except what the desktop's app shell in `app/_components/` does itself, such as loading a saved chat into its tab. They reach the backend through the frontend's shared data layer, except for the terminal, Neovim and Jupyter connections, which `editor/` and `notebook/` open themselves at addresses from that layer, and build on its shared interface parts.

On the desktop, `navigation/` turns what the user picks into a tab, and the tab shows a chat, an agent thread (a conversation with a coding agent), an editor, a plugin or a factory screen; beside an agent thread that `pi/` shows, the panel in `factory/panel/` shows the plans, analytics and docs of the agent factory, which runs coding agents in the background. The sidebar also opens the window of `schedules/`, where the user sets up tasks that run an agent at set times and follows their runs. Many heavy views load on demand through small modules named `Lazy…` or through `next/dynamic`, because a static import would put them in the start page's bundle. Desktop chats and agent threads share one message box, from `conversation/composer/`, and one display of turns, from `conversation/`, so a change to either shows in both. The phone screens in `mobile/` have a message field of their own but use the same backend data and thread state as the desktop, so an agent thread or a saved chat started on one device continues on the other. A desktop chat that was never saved stays in its tab. In a saved chat open on both devices, each adds its new turns after those stored meanwhile, and the desktop refuses an edit of an earlier turn once the chat was continued elsewhere.

## Boundaries

- Imported only by the pages and the app shell under `src/frontend/app/`, apart from the notebook's build loaders, which `src/frontend/next.config.mjs` uses; shared components, contexts and `lib/` do not build on it
- Heavy views are loaded through their `Lazy…` module or `next/dynamic`; lint refuses a static import of the panels listed in `src/frontend/eslint.config.mjs`, except for type-only imports and in tests, the listed panels' own files and `src/frontend/features/factory/TaskView.tsx`

## Where to change

- Change the message box of chats and agent threads, on the desktop or on the phone: `src/frontend/features/conversation/composer`, `src/frontend/features/mobile/MobileComposer.tsx`
- Change how questions, answers and tool calls look in the desktop's chats and agent threads alike: `src/frontend/features/conversation`
- Change where a picked file, chat or agent session opens, or add a kind of tab item: `src/frontend/features/navigation/TabManager.tsx`, `src/frontend/features/navigation/itemKinds.ts`, `src/frontend/features/navigation/tabs.ts`
- Change the factory panel beside an agent's conversation, not the factory's own board: `src/frontend/features/factory/panel/FactorySidebar.tsx`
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
| [`schedules/`](features/schedules.md)       | ? |
| [`settings/`](features/settings.md)         | The app's settings: models, reasoning, providers, system prompts, theme, server address and machines. |
| [`sharing/`](features/sharing.md)           | Public share links: the panel that creates or revokes a resource's link, and the lookup of what a link opens. |
| [`sign-in/`](features/sign-in.md)           | The shared sign-in: shows whether something is signed in, and the dialog that signs in to any service. |
| [`store/`](features/store.md)               | The store: one window for browsing and installing agents, skills, connectors and Pi packages, each kind in its own tab. |
| [`threads/`](features/threads.md)           | Gives desktop and phone views the live state of agent threads and the actions a user can take on them. |
| [`workbench/`](features/workbench.md)       | The desktop workspace for editing a file: Neovim, the rendered result and an agent chat side by side. |
| [`zettelkasten/`](features/zettelkasten.md) | ? |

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
| [`MobileScreen`](features/mobile/MobileScreen.tsx.md#interface-MobileScreen) | function | ×9 | ×22 | One phone page: header, a self-scrolling body, and the channel nav when it has no back link. | `src/frontend/features/mobile/MobileScreen.tsx:55-99` |
| [`ChatReveal`](features/chat/ChatContainer.tsx.md#interface-ChatReveal) | interface | ×4 | ×4 | Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires… | `src/frontend/features/chat/ChatContainer.tsx:44-49` |
| [`CANVASES_HREF`](features/mobile/routes.ts.md#interface-CANVASES_HREF) | constant | ×3 | ×4 |  | `src/frontend/features/mobile/routes.ts:9` |
| [`EmptyNote`](features/mobile/ui.tsx.md#interface-EmptyNote) | function | ×3 | ×6 |  | `src/frontend/features/mobile/ui.tsx:250-252` |
| [`SESSIONS_HREF`](features/mobile/routes.ts.md#interface-SESSIONS_HREF) | constant | ×3 | ×4 |  | `src/frontend/features/mobile/routes.ts:8` |
| [`ChatRevealHit`](features/chat/ChatContainer.tsx.md#interface-ChatRevealHit) | interface | ×2 | ×2 | A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it. | `src/frontend/features/chat/ChatContainer.tsx:34-38` |
| [`ChatStore`](features/chat/chatStore.ts.md#interface-ChatStore) | interface | ×2 | ×2 |  | `src/frontend/features/chat/chatStore.ts:13-26` |
| [`FACTORY_HREF`](features/mobile/routes.ts.md#interface-FACTORY_HREF) | constant | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:12` |
| [`WORKBENCH_HREF`](features/mobile/routes.ts.md#interface-WORKBENCH_HREF) | constant | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:10` |
| [`WorkbenchTabs`](features/mobile/workbench/WorkbenchTabs.tsx.md#interface-WorkbenchTabs) | function | ×2 | ×2 |  | `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:12-23` |
| [`canvasView`](features/editor/snapViews.tsx.md#interface-canvasView) | constant | ×2 | ×3 |  | `src/frontend/features/editor/snapViews.tsx:31-38` |
| [`newThreadSessionKey`](features/pi/PiTab.tsx.md#interface-newThreadSessionKey) | function | ×2 | ×3 | The composer key of the launcher in `repo`. | `src/frontend/features/pi/PiTab.tsx:126-128` |
| [`piDraftKey`](features/pi/composerInput.ts.md#interface-piDraftKey) | function | ×2 | ×3 | The draft key of Pi session `sessionKey`, also its chips' key. | `src/frontend/features/pi/composerInput.ts:23-25` |
| [`saveOpenDocument`](features/editor/openDocuments.ts.md#interface-saveOpenDocument) | function | ×2 | ×2 | Save what the open editors of `path` hold unsaved. False when one could not: the document then has to stay where it is. | `src/frontend/features/editor/openDocuments.ts:22-25` |
| [`useShownSurface`](features/mobile/ui.tsx.md#interface-useShownSurface) | function | ×2 | ×2 | Report what a screen shows, with the `count` of what it lists; once `isReady` its content is painted, which ends… | `src/frontend/features/mobile/ui.tsx:29-32` |
| [`useSidebar`](features/navigation/SidebarContext.tsx.md#interface-useSidebar) | function | ×2 | ×2 |  | `src/frontend/features/navigation/SidebarContext.tsx:43-45` |
| [`workbenchView`](features/workbench/snapWorkbenchView.tsx.md#interface-workbenchView) | constant | ×2 | ×2 |  | `src/frontend/features/workbench/snapWorkbenchView.tsx:14-23` |
| [`AgentWindowContext`](features/factory/panel/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×1 | ×2 |  | `src/frontend/features/factory/panel/agentWindow.ts:10` |
| [`AmbientBackdrop`](features/ambient/AmbientBackdrop.tsx.md#interface-AmbientBackdrop) | function | ×1 | ×1 | The night ocean of `deepfocus-ambient` behind the whole app, in the theme's colors. | `src/frontend/features/ambient/AmbientBackdrop.tsx:52-60` |
| [`ArchitectureFileView`](features/mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | function | ×1 | ×1 | An architecture window's saved view, read-only, at full size. | `src/frontend/features/mobile/files/ArchitectureFileView.tsx:31-39` |
| [`ArchitectureFileView`](features/mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/ArchitectureFileView.tsx | `src/frontend/features/mobile/files/index.ts:2` |
| [`AttachMenuItem`](features/conversation/composer/ChatInput.tsx.md#interface-AttachMenuItem) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:79-83` |
| [`BranchProvider`](features/navigation/BranchContext.tsx.md#interface-BranchProvider) | function | ×1 | ×2 | Owns chat history list and branch metadata. | `src/frontend/features/navigation/BranchContext.tsx:42-106` |
| [`BrowserOnly`](features/mobile/ui.tsx.md#interface-BrowserOnly) | function | ×1 | ×2 | Renders `children` in the browser only. The phone's screens read this device's storage (drafts, last picks) and… | `src/frontend/features/mobile/ui.tsx:56-59` |
| [`CanvasCaptureContext`](features/editor/canvas/LazyCanvas.ts.md#interface-CanvasCaptureContext) | constant | ×1 | ×2 | Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not… | `src/frontend/features/editor/canvas/LazyCanvas.ts:7` |
| [`CanvasList`](features/mobile/canvas/CanvasList.tsx.md#interface-CanvasList) | function | ×1 | ×1 | Every global and project canvas, grouped by project. | `src/frontend/features/mobile/canvas/CanvasList.tsx:31-44` |
| [`CanvasViewer`](features/mobile/canvas/CanvasViewer.tsx.md#interface-CanvasViewer) | function | ×1 | ×1 | One canvas, read-only, fitted to the screen on first show. | `src/frontend/features/mobile/canvas/CanvasViewer.tsx:51-129` |
| [`CarriedDraft`](features/pi/PiTab.tsx.md#interface-CarriedDraft) | interface | ×1 | ×2 | What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store. | `src/frontend/features/pi/PiTab.tsx:72-83` |
| [`ChatContainer`](features/chat/ChatContainer.tsx.md#interface-ChatContainer) | function | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:146-387` |
| [`ChatContainerProps`](features/chat/ChatContainer.tsx.md#interface-ChatContainerProps) | interface | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:75-106` |
| [`ChatContextUsage`](features/chat/ContextUsage.tsx.md#interface-ChatContextUsage) | function | ×1 | ×1 | A chat's readout, `12.3k \| 1%`: the last turn's tokens against the selected model's context window, tokens only when it… | `src/frontend/features/chat/ContextUsage.tsx:13-32` |
| [`ChatConversation`](features/mobile/chat/ChatConversation.tsx.md#interface-ChatConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/ChatConversation.tsx:155-204` |
| [`ChatInputHandle`](features/conversation/composer/ChatInput.tsx.md#interface-ChatInputHandle) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:85-96` |
| [`ChatPicker`](features/chat/ChatPicker.tsx.md#interface-ChatPicker) | function | ×1 | ×1 | Panel over every chat of the login, opened by Alt+C in the active tab and docked under the top bar, the active tab's… | `src/frontend/features/chat/ChatPicker.tsx:68-71` |
| [`DiskFileScreen`](features/mobile/files/DiskFileScreen.tsx.md#interface-DiskFileScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/DiskFileScreen.tsx:19-39` |
| [`DockedViews`](features/editor/DockedViews.tsx.md#interface-DockedViews) | function | ×1 | ×1 |  | `src/frontend/features/editor/DockedViews.tsx:29-37` |
| [`DocumentPicker`](features/editor/DocumentPicker.tsx.md#interface-DocumentPicker) | function | ×1 | ×1 | Searchable document list scoped to the project or all documents. Left arrow toggles scope. | `src/frontend/features/editor/DocumentPicker.tsx:23-73` |
| [`DocumentScreen`](features/mobile/workbench/DocumentScreen.tsx.md#interface-DocumentScreen) | function | ×1 | ×1 | One workbench document by its listed path (stored key or disk path). | `src/frontend/features/mobile/workbench/DocumentScreen.tsx:48-117` |
| [`FactoryHome`](features/mobile/factory/FactoryHome.tsx.md#interface-FactoryHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/FactoryHome.tsx:67-76` |
| [`FilePanelProvider`](features/editor/FilePanel.tsx.md#interface-FilePanelProvider) | function | ×1 | ×2 | Own one tab's right file panel, which shares the width with the chat. | `src/frontend/features/editor/FilePanel.tsx:209-382` |
| [`FilePanelSlot`](features/editor/FilePanel.tsx.md#interface-FilePanelSlot) | function | ×1 | ×1 | The panel itself, placed right after the tab's main surface: the right `SidePanel`. | `src/frontend/features/editor/FilePanel.tsx:392-437` |
| [`FilePanelToggle`](features/editor/FilePanel.tsx.md#interface-FilePanelToggle) | function | ×1 | ×1 | Top bar toggle opening the collapsed or empty file panel. Expanded, the panel's own corner holds the toggle. | `src/frontend/features/editor/FilePanel.tsx:440-444` |
| [`FileViewer`](features/editor/FileViewer.tsx.md#interface-FileViewer) | function | ×1 | ×1 | File picker with fuzzy search, directory drill-down (ArrowRight in, ArrowLeft up) and the highlighted file previewed in… | `src/frontend/features/editor/FileViewer.tsx:105-196` |
| [`FilesHome`](features/mobile/files/FileBrowser.tsx.md#interface-FilesHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:111-129` |
| [`FolderScreen`](features/mobile/files/FileBrowser.tsx.md#interface-FolderScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:146-154` |
| [`HostPicker`](features/pi/HostPicker.tsx.md#interface-HostPicker) | function | ×1 | ×1 |  | `src/frontend/features/pi/HostPicker.tsx:22-24` |
| [`ITEM_KINDS`](features/navigation/itemKinds.ts.md#interface-ITEM_KINDS) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/itemKinds.ts:33-91` |
| [`LaunchHarness`](features/pi/PiTab.tsx.md#interface-LaunchHarness) | interface | ×1 | ×1 | The harness an empty chat's first message starts its session on, picked in the chat's bar. | `src/frontend/features/pi/PiTab.tsx:86-93` |
| [`LazyAgentWindow`](features/factory/LazyFactory.ts.md#interface-LazyAgentWindow) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:14-17` |
| [`LazyAnnotatedPdfViewer`](features/editor/pdf/LazyAnnotatedPdfViewer.ts.md#interface-LazyAnnotatedPdfViewer) | constant | ×1 | ×1 | Own module, like LazyPdfViewer: a static import would pull react-pdf and pdf.js into every importer's bundle. | `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` |
| [`LazyArchitectureWindow`](features/editor/architecture/LazyArchitectureWindow.ts.md#interface-LazyArchitectureWindow) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would pull React Flow, libavoid and the diagram surface into… | `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` |
| [`LazyChangelogView`](features/factory/LazyFactory.ts.md#interface-LazyChangelogView) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:19-22` |
| [`LazyDiffViewer`](features/editor/diff/LazyDiffViewer.ts.md#interface-LazyDiffViewer) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surfaces in the start page's… | `src/frontend/features/editor/diff/LazyDiffViewer.ts:7-10` |
| [`LazyDocumentEditor`](features/editor/LazyDocumentEditor.ts.md#interface-LazyDocumentEditor) | constant | ×1 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would put every document viewer and editor in the start page's… | `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` |
| [`LazyFactorySurface`](features/factory/LazyFactory.ts.md#interface-LazyFactorySurface) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the board, task view and dialogs in the start page's… | `src/frontend/features/factory/LazyFactory.ts:9-12` |
| [`LazyFileChat`](features/workbench/LazyWorkbench.ts.md#interface-LazyFileChat) | constant | ×1 | ×2 |  | `src/frontend/features/workbench/LazyWorkbench.ts:16-19` |
| [`LazyLatexWorkbench`](features/latex/LazyLatexWorkbench.ts.md#interface-LazyLatexWorkbench) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the LaTeX workbench in the start page's bundle. | `src/frontend/features/latex/LazyLatexWorkbench.ts:6-9` |
| [`LazyMachinesWindow`](features/settings/LazySettings.ts.md#interface-LazyMachinesWindow) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:27-30` |
| [`LazyMarkdownWorkbench`](features/workbench/LazyWorkbench.ts.md#interface-LazyMarkdownWorkbench) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the workbench kinds and the file chat in the start… | `src/frontend/features/workbench/LazyWorkbench.ts:6-9` |
| [`LazyNotebookWorkbench`](features/workbench/LazyWorkbench.ts.md#interface-LazyNotebookWorkbench) | constant | ×1 | ×1 |  | `src/frontend/features/workbench/LazyWorkbench.ts:11-14` |
| [`LazyPdfAssistant`](features/editor/pdf/LazyPdfAssistant.ts.md#interface-LazyPdfAssistant) | constant | ×1 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's… | `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` |
| [`LazyPluginTab`](features/plugins/LazyPlugin.ts.md#interface-LazyPluginTab) | constant | ×1 | ×1 |  | `src/frontend/features/plugins/LazyPlugin.ts:6-9` |
| [`LazyProjectDashboard`](features/projects/LazyProjectDashboard.ts.md#interface-LazyProjectDashboard) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: the dashboard opens on demand, a static import would put it in the start… | `src/frontend/features/projects/LazyProjectDashboard.ts:6-9` |
| [`LazyPromptEditor`](features/settings/LazySettings.ts.md#interface-LazyPromptEditor) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:9-12` |
| [`LazySharedCanvas`](features/editor/canvas/LazyCanvas.ts.md#interface-LazySharedCanvas) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` |
| [`LazyStoreWindow`](features/settings/LazySettings.ts.md#interface-LazyStoreWindow) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:19-25` |
| [`MarkdownFileView`](features/mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | function | ×1 | ×1 | A document at full width: rendered markdown, or the figure of a plot document. | `src/frontend/features/mobile/files/MarkdownFileView.tsx:51-60` |
| [`MarkdownFileView`](features/mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/MarkdownFileView.tsx | `src/frontend/features/mobile/files/index.ts:3` |
| [`MemoryViewer`](features/memory/MemoryViewer.tsx.md#interface-MemoryViewer) | function | ×1 | ×1 |  | `src/frontend/features/memory/MemoryViewer.tsx:12-15` |
| [`MemoryViewerProvider`](features/memory/MemoryViewerContext.tsx.md#interface-MemoryViewerProvider) | function | ×1 | ×2 | Owns whether the central memory window is open. | `src/frontend/features/memory/MemoryViewerContext.tsx:19-26` |
| [`MobileFileKind`](features/mobile/routes.ts.md#interface-MobileFileKind) | type | ×1 | ×3 |  | `src/frontend/features/mobile/routes.ts:6` |
| [`ModelDropdown`](features/settings/ModelDropdown.tsx.md#interface-ModelDropdown) | function | ×1 | ×3 |  | `src/frontend/features/settings/ModelDropdown.tsx:55-108` |
| [`NO_MODEL`](features/chat/useChatTurns.ts.md#interface-NO_MODEL) | constant | ×1 | ×1 | What the reader is told when a chat without a model is asked to send. | `src/frontend/features/chat/useChatTurns.ts:55` |
| [`NewSession`](features/mobile/new/NewSession.tsx.md#interface-NewSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/new/NewSession.tsx:74-105` |
| [`NewSessionKind`](features/mobile/routes.ts.md#interface-NewSessionKind) | type | ×1 | ×2 | What the new-session screen starts. | `src/frontend/features/mobile/routes.ts:16` |
| [`PdfFileView`](features/mobile/files/PdfFileView.tsx.md#interface-PdfFileView) | function | ×1 | ×1 | A PDF at phone width with pinch and button zoom. `documentKey` names the document when its `path` changes with its… | `src/frontend/features/mobile/files/PdfFileView.tsx:29-84` |
| [`PdfFileView`](features/mobile/files/PdfFileView.tsx.md#interface-PdfFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/PdfFileView.tsx | `src/frontend/features/mobile/files/index.ts:4` |
| [`PhoneOffer`](features/mobile/PhoneOffer.tsx.md#interface-PhoneOffer) | function | ×1 | ×1 | Banner offering the phone UI on phone-sized screens, until dismissed. | `src/frontend/features/mobile/PhoneOffer.tsx:26-51` |
| [`PiInsertion`](features/pi/PiComposer.tsx.md#interface-PiInsertion) | interface | ×1 | ×1 | Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from… | `src/frontend/features/pi/PiComposer.tsx:117-123` |
| [`PiSessionPicker`](features/pi/PiSessionPicker.tsx.md#interface-PiSessionPicker) | function | ×1 | ×1 | Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first,… | `src/frontend/features/pi/PiSessionPicker.tsx:186-345` |
| [`PiTab`](features/pi/PiTab.tsx.md#interface-PiTab) | function | ×1 | ×2 | A Pi tab: one agent thread in `view.repo`, laid out like a chat, with its controls in the tab's top bar `slots` where a… | `src/frontend/features/pi/PiTab.tsx:143-182` |
| [`PiThinkingSelector`](features/pi/PiTopBar.tsx.md#interface-PiThinkingSelector) | function | ×1 | ×1 | The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model… | `src/frontend/features/pi/PiTopBar.tsx:72-75` |
| [`PiWorkspacePicker`](features/pi/PiWorkspacePicker.tsx.md#interface-PiWorkspacePicker) | function | ×1 | ×1 | Dropdown that picks the directory a Pi session starts in, `None` is a plain chat. | `src/frontend/features/pi/PiWorkspacePicker.tsx:70-206` |
| [`ProjectScreen`](features/mobile/files/FileBrowser.tsx.md#interface-ProjectScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:185-210` |
| [`ProviderUsagePoll`](features/navigation/ProviderUsage.tsx.md#interface-ProviderUsagePoll) | function | ×1 | ×1 | Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it… | `src/frontend/features/navigation/ProviderUsage.tsx:94-98` |
| [`ReasoningSelector`](features/settings/ReasoningSelector.tsx.md#interface-ReasoningSelector) | function | ×1 | ×1 |  | `src/frontend/features/settings/ReasoningSelector.tsx:49-65` |
| [`ScheduleViewer`](features/schedules/ScheduleViewer.tsx.md#interface-ScheduleViewer) | function | ×1 | ×1 |  | `src/frontend/features/schedules/ScheduleViewer.tsx:10-13` |
| [`ScheduleViewerProvider`](features/schedules/ScheduleViewerContext.tsx.md#interface-ScheduleViewerProvider) | function | ×1 | ×2 | Owns whether the scheduled tasks' window is open. | `src/frontend/features/schedules/ScheduleViewerContext.tsx:22-33` |
| [`ServerAddressGate`](features/settings/ServerAddress.tsx.md#interface-ServerAddressGate) | function | ×1 | ×2 | The phone UI, or the prompt while the app has no server address; for the browser only, the prerender knows no platform. | `src/frontend/features/settings/ServerAddress.tsx:60-62` |
| [`ServerAddressPrompt`](features/settings/ServerAddress.tsx.md#interface-ServerAddressPrompt) | function | ×1 | ×1 | Full-window prompt for the server address, shown by the desktop app before it reaches any backend. | `src/frontend/features/settings/ServerAddress.tsx:65-78` |
| [`SessionsScreen`](features/mobile/sessions/SessionsScreen.tsx.md#interface-SessionsScreen) | function | ×1 | ×1 | Agent sessions and chats under their groups, newest first in each, searchable across both and narrowed by kind and… | `src/frontend/features/mobile/sessions/SessionsScreen.tsx:143-209` |
| [`SettingsMenu`](features/settings/SettingsMenu.tsx.md#interface-SettingsMenu) | function | ×1 | ×1 |  | `src/frontend/features/settings/SettingsMenu.tsx:67-239` |
| [`ShareButton`](features/sharing/ShareButton.tsx.md#interface-ShareButton) | function | ×1 | ×1 | Opens the share panel of one resource: create, copy, replace or revoke its link. `className` matches the trigger to its… | `src/frontend/features/sharing/ShareButton.tsx:20-26` |
| [`ShellTerminals`](features/editor/ShellTerminal.tsx.md#interface-ShellTerminals) | function | ×1 | ×1 | Floating login shells on the backend host, one per tab, for logins with host access on a platform that hosts a terminal. | `src/frontend/features/editor/ShellTerminal.tsx:206-248` |
| [`Sidebar`](features/navigation/Sidebar.tsx.md#interface-Sidebar) | function | ×1 | ×1 |  | `src/frontend/features/navigation/Sidebar.tsx:37-64` |
| [`SidebarProvider`](features/navigation/SidebarContext.tsx.md#interface-SidebarProvider) | function | ×1 | ×2 | Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device.… | `src/frontend/features/navigation/SidebarContext.tsx:23-41` |
| [`TabManager`](features/navigation/TabManager.tsx.md#interface-TabManager) | function | ×1 | ×2 |  | `src/frontend/features/navigation/TabManager.tsx:203-498` |
| [`TabManagerHandle`](features/navigation/TabManager.tsx.md#interface-TabManagerHandle) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/TabManager.tsx:42-56` |
| [`TabPicker`](features/navigation/TabPicker.tsx.md#interface-TabPicker) | function | ×1 | ×1 | Picker over every open tab, opened by Space: most recently active first, the highlight starting on the tab in front,… | `src/frontend/features/navigation/TabPicker.tsx:106-195` |
| [`TabStripContext`](features/navigation/tabs.ts.md#interface-TabStripContext) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/tabs.ts:219` |
| [`TaskScreen`](features/mobile/factory/TaskScreen.tsx.md#interface-TaskScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/TaskScreen.tsx:47-118` |
| [`ThemeToggle`](features/settings/ThemeToggle.tsx.md#interface-ThemeToggle) | function | ×1 | ×4 |  | `src/frontend/features/settings/ThemeToggle.tsx:10-32` |
| [`ThreadScreen`](features/mobile/thread/ThreadScreen.tsx.md#interface-ThreadScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadScreen.tsx:59-125` |
| [`UPLOAD_RUNNING`](features/pi/PiTab.tsx.md#interface-UPLOAD_RUNNING) | constant | ×1 | ×1 | Why a folder is not switched yet: the composer that uploads goes with the old one. | `src/frontend/features/pi/PiTab.tsx:69` |
| [`WaveScreen`](features/mobile/factory/WaveScreen.tsx.md#interface-WaveScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/WaveScreen.tsx:65-111` |
| [`WorkbenchList`](features/mobile/workbench/WorkbenchList.tsx.md#interface-WorkbenchList) | function | ×1 | ×1 | Every active project's workbench documents and the LaTeX in its folder, grouped by project. | `src/frontend/features/mobile/workbench/WorkbenchList.tsx:61-84` |
| [`appendComposerDraft`](features/conversation/composer/useComposerDraft.ts.md#interface-appendComposerDraft) | function | ×1 | ×1 | Put `text` behind the draft of `draftKey`. | `src/frontend/features/conversation/composer/useComposerDraft.ts:57-60` |
| [`canvasName`](features/mobile/canvas/CanvasList.tsx.md#interface-canvasName) | function | ×1 | ×1 | A canvas's name as listed: its display name without the `.canvas` extension. | `src/frontend/features/mobile/canvas/CanvasList.tsx:25-28` |
| [`chatUnsaved`](features/chat/useChatTurns.ts.md#interface-chatUnsaved) | constant | ×1 | ×1 | What the reader is told when saving the chat to its file failed. | `src/frontend/features/chat/useChatTurns.ts:61` |
| [`createChatStore`](features/chat/chatStore.ts.md#interface-createChatStore) | function | ×1 | ×1 | A chat's messages and usage, and the one assistant reply streaming into them at a time. | `src/frontend/features/chat/chatStore.ts:37-104` |
| [`diagramView`](features/editor/snapViews.tsx.md#interface-diagramView) | constant | ×1 | ×1 |  | `src/frontend/features/editor/snapViews.tsx:50-57` |
| [`documentView`](features/editor/snapViews.tsx.md#interface-documentView) | constant | ×1 | ×1 | A document as its tab shows it: Markdown and text to edit, PDFs with their ink, images. | `src/frontend/features/editor/snapViews.tsx:62-73` |
| [`effectiveReasoningEffort`](features/settings/ReasoningSelector.tsx.md#interface-effectiveReasoningEffort) | function | ×1 | ×1 | Effort actually used for the model, derived so the stored choice survives model switches. | `src/frontend/features/settings/ReasoningSelector.tsx:42-47` |
| [`factoryItem`](features/factory/items.ts.md#interface-factoryItem) | function | ×1 | ×1 | Workspace item that shows the factory board of the repo at path `repo`, or one of its tasks when `taskId` is given. | `src/frontend/features/factory/items.ts:7-9` |
| [`forgetComposerDraft`](features/conversation/composer/useComposerDraft.ts.md#interface-forgetComposerDraft) | function | ×1 | ×1 | Drop the stored draft, chips, attachments and comments of `draftKey`, e.g. a new chat's once its tab is closed. | `src/frontend/features/conversation/composer/useComposerDraft.ts:49-54` |
| [`imagesAmong`](features/pi/PiComposer.tsx.md#interface-imagesAmong) | function | ×1 | ×3 |  | `src/frontend/features/pi/PiComposer.tsx:82-84` |
| [`isServerAddressMissing`](features/settings/ServerAddress.tsx.md#interface-isServerAddressMissing) | function | ×1 | ×2 | Whether this is the app before its first server address: nothing may call the backend yet. | `src/frontend/features/settings/ServerAddress.tsx:55-57` |
| [`liveReferencePaths`](features/conversation/attachments.ts.md#interface-liveReferencePaths) | function | ×1 | ×1 | Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its… | `src/frontend/features/conversation/attachments.ts:17-19` |
| [`moveComposerDraft`](features/conversation/composer/useComposerDraft.ts.md#interface-moveComposerDraft) | function | ×1 | ×2 | Move the unsent text, chips, attachments and comments of `from` behind those of `to`, e.g. when a new chat gets its… | `src/frontend/features/conversation/composer/useComposerDraft.ts:63-71` |
| [`newChatDraftKey`](features/conversation/composer/useComposerDraft.ts.md#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like… | `src/frontend/features/conversation/composer/useComposerDraft.ts:39-41` |
| [`nextTab`](features/navigation/tabs.ts.md#interface-nextTab) | function | ×1 | ×2 | A fresh chat tab with `config` over the default tab config. | `src/frontend/features/navigation/tabs.ts:13-15` |
| [`normalizeMessageAttachments`](features/chat/attachments.ts.md#interface-normalizeMessageAttachments) | function | ×1 | ×1 |  | `src/frontend/features/chat/attachments.ts:39-42` |
| [`parseFactoryPath`](features/factory/items.ts.md#interface-parseFactoryPath) | function | ×1 | ×1 | Repo path and task a factory item's path names. | `src/frontend/features/factory/items.ts:12-15` |
| [`parsePresentQuery`](features/latex/present/presentParams.ts.md#interface-parsePresentQuery) | function | ×1 | ×1 | The presentation window a `/present` query string describes, null when it is incomplete. | `src/frontend/features/latex/present/presentParams.ts:23-30` |
| [`pluginView`](features/plugins/snapPluginView.tsx.md#interface-pluginView) | constant | ×1 | ×1 | A plugin's page; its `path` is the plugin's name. | `src/frontend/features/plugins/snapPluginView.tsx:8-16` |
| [`projectOfMovedFile`](features/navigation/tabs.ts.md#interface-projectOfMovedFile) | function | ×1 | ×1 | The project that stores the file `path`, null for a loose note. A file on disk names none and stays in `currentSlug`. | `src/frontend/features/navigation/tabs.ts:43-46` |
| [`startPiNotifications`](features/pi/notifications.ts.md#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the runs of the user's threads; returns the stop. | `src/frontend/features/pi/notifications.ts:71-107` |
| [`storeOldScratch`](features/editor/canvas/oldScratch.ts.md#interface-storeOldScratch) | function | ×1 | ×1 | Store the old scratch canvas as `Scratch &lt;date>` under the general canvases. | `src/frontend/features/editor/canvas/oldScratch.ts:20-29` |
| [`tabDraftKey`](features/conversation/composer/useComposerDraft.ts.md#interface-tabDraftKey) | function | ×1 | ×1 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/conversation/composer/useComposerDraft.ts:44-46` |
| [`tabShowingItem`](features/navigation/tabs.ts.md#interface-tabShowingItem) | function | ×1 | ×2 | The tab already showing file, plugin or Pi thread `item`, the active one first: opening it again switches there instead… | `src/frontend/features/navigation/tabs.ts:96-103` |
| [`useBranchActions`](features/navigation/BranchContext.tsx.md#interface-useBranchActions) | function | ×1 | ×1 |  | `src/frontend/features/navigation/BranchContext.tsx:112-114` |
| [`useCanvasDocument`](features/mobile/canvas/useCanvasDocument.ts.md#interface-useCanvasDocument) | function | ×1 | ×1 | Canvas `canvasKey` as stored now, null until loaded; mount it once per key. | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:25-66` |
| [`useChatConfig`](features/chat/useChatConfig.ts.md#interface-useChatConfig) | function | ×1 | ×1 | The model and prompt config every tab shares. | `src/frontend/features/chat/useChatConfig.ts:22-26` |
| [`useChatPersistence`](features/chat/useChatPersistence.ts.md#interface-useChatPersistence) | function | ×1 | ×1 | Save a tab's chat: explicit save-as, quick save, and autosaves once it has a history file. | `src/frontend/features/chat/useChatPersistence.ts:49-181` |
| [`useChatSession`](features/mobile/chat/useChatSession.ts.md#interface-useChatSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:82-206` |
| [`useChatTurns`](features/chat/useChatTurns.ts.md#interface-useChatTurns) | function | ×1 | ×1 | Send and edit chat turns: attachment intake, autosave, pair edit, and undoable attachment removal. | `src/frontend/features/chat/useChatTurns.ts:74-287` |
| [`useEnabledTools`](features/chat/useEnabledTools.ts.md#interface-useEnabledTools) | function | ×1 | ×1 | The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's. | `src/frontend/features/chat/useEnabledTools.ts:73-96` |
| [`useFilePainted`](features/mobile/ui.tsx.md#interface-useFilePainted) | function | ×1 | ×1 | A file's content is painted: the end of its opening, or of the app's load. A failed load drops the opening. | `src/frontend/features/mobile/ui.tsx:35-44` |
| [`useFilePicker`](features/chat/useFilePicker.ts.md#interface-useFilePicker) | function | ×1 | ×1 | Own the mounted-file picker: the root file listing, opening in an empty chat, and staging on the composer otherwise. | `src/frontend/features/chat/useFilePicker.ts:19-56` |
| [`useFreePanelFront`](features/editor/FilePanel.tsx.md#interface-useFreePanelFront) | function | ×1 | ×1 | Expand the panel and take the front from its pinned tab, for a click that opens something there: a `bare` `FilePanel`,… | `src/frontend/features/editor/FilePanel.tsx:153-155` |
| [`useHarnessModelPicking`](features/pi/PiTopBar.tsx.md#interface-useHarnessModelPicking) | function | ×1 | ×1 | What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a… | `src/frontend/features/pi/PiTopBar.tsx:147-170` |
| [`useKernelShutdown`](features/notebook/useKernelShutdown.ts.md#interface-useKernelShutdown) | function | ×1 | ×1 | Shut the kernel of a notebook down when its last tab lets go of it: the tab closed, the file was deleted or the tab… | `src/frontend/features/notebook/useKernelShutdown.ts:14-18` |
| [`useLaunchHarness`](features/pi/PiTab.tsx.md#interface-useLaunchHarness) | function | ×1 | ×1 | The harness and model a new thread starts on, picked in the model dropdown's Manage models. | `src/frontend/features/pi/PiTab.tsx:104-123` |
| [`usePreparedWorkbench`](features/workbench/usePreparedWorkbench.ts.md#interface-usePreparedWorkbench) | function | ×1 | ×1 | Get the workbench item at `path` ready before it mounts: a stored document moves to disk, its new path goes to… | `src/frontend/features/workbench/usePreparedWorkbench.ts:39-76` |
| [`useProjectDocuments`](features/chat/useProjectDocuments.ts.md#interface-useProjectDocuments) | function | ×1 | ×1 | Own the document picker: project and global lists, selection into chat attachments, and the Alt+X shortcut. | `src/frontend/features/chat/useProjectDocuments.ts:22-111` |
| [`useReasoningLevels`](features/settings/ReasoningSelector.tsx.md#interface-useReasoningLevels) | function | ×1 | ×1 | Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading. | `src/frontend/features/settings/ReasoningSelector.tsx:32-34` |
| [`useSeedEnabledTools`](features/chat/useEnabledTools.ts.md#interface-useSeedEnabledTools) | function | ×1 | ×1 | Keep in the enclosing tab the tools its chat starts with, once the saved choice is known. | `src/frontend/features/chat/useEnabledTools.ts:60-70` |
| [`useSeedModel`](features/chat/useSeedModel.ts.md#interface-useSeedModel) | function | ×1 | ×1 | Seed the enclosing tab's blank or gone model; `catalog` is null while it loads. A served model picked in the tab stays. | `src/frontend/features/chat/useSeedModel.ts:17-27` |
| [`useSharedResource`](features/sharing/useSharedResource.ts.md#interface-useSharedResource) | function | ×1 | ×1 | `resource` is undefined while loading or after a failed load, null for a link that opens nothing. | `src/frontend/features/sharing/useSharedResource.ts:9-13` |

**`MobileScreen`** · `src/frontend/features/mobile/MobileScreen.tsx:55-99` · function · ×9 files · ×22 uses

```tsx
export function MobileScreen({ title, subtitle, onTitle, back, actions, children }: MobileScreenProps)
```

One phone page: header, a self-scrolling body, and the channel nav when it has no back link.

**`ChatReveal`** · `src/frontend/features/chat/ChatContainer.tsx:44-49` · interface · ×4 files · ×4 uses

```tsx
export interface ChatReveal
```

Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires it for the same index.
With a `hit` it scrolls to the match and paints the query's matches until a reveal without one, or another chat.

**`CANVASES_HREF`** · `src/frontend/features/mobile/routes.ts:9` · constant · ×3 files · ×4 uses

```ts
export const CANVASES_HREF
```

**`EmptyNote`** · `src/frontend/features/mobile/ui.tsx:250-252` · function · ×3 files · ×6 uses

```tsx
export function EmptyNote({ children }: { children: ReactNode })
```

**`SESSIONS_HREF`** · `src/frontend/features/mobile/routes.ts:8` · constant · ×3 files · ×4 uses

```ts
export const SESSIONS_HREF
```

**`ChatRevealHit`** · `src/frontend/features/chat/ChatContainer.tsx:34-38` · interface · ×2 files · ×2 uses

```tsx
export interface ChatRevealHit
```

A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it.

**`ChatStore`** · `src/frontend/features/chat/chatStore.ts:13-26` · interface · ×2 files · ×2 uses

```ts
export interface ChatStore extends Pick<Store<ChatState>, "get" | "subscribe">
```

**`FACTORY_HREF`** · `src/frontend/features/mobile/routes.ts:12` · constant · ×2 files · ×2 uses

```ts
export const FACTORY_HREF
```

**`WORKBENCH_HREF`** · `src/frontend/features/mobile/routes.ts:10` · constant · ×2 files · ×2 uses

```ts
export const WORKBENCH_HREF
```

**`WorkbenchTabs`** · `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:12-23` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchTabs({ current }: { current: string })
```

**`canvasView`** · `src/frontend/features/editor/snapViews.tsx:31-38` · constant · ×2 files · ×3 uses

```tsx
export const canvasView
```

**`newThreadSessionKey`** · `src/frontend/features/pi/PiTab.tsx:126-128` · function · ×2 files · ×3 uses

```tsx
export function newThreadSessionKey(repo: string): string
```

The composer key of the launcher in `repo`.

**`piDraftKey`** · `src/frontend/features/pi/composerInput.ts:23-25` · function · ×2 files · ×3 uses

```ts
export function piDraftKey(sessionKey: string): string
```

The draft key of Pi session `sessionKey`, also its chips' key.

**`saveOpenDocument`** · `src/frontend/features/editor/openDocuments.ts:22-25` · function · ×2 files · ×2 uses

```ts
export async function saveOpenDocument(path: string): Promise<boolean>
```

Save what the open editors of `path` hold unsaved. False when one could not: the document then has to stay where it is.

**`useShownSurface`** · `src/frontend/features/mobile/ui.tsx:29-32` · function · ×2 files · ×2 uses

```tsx
export function useShownSurface(surface: Surface, { count, isReady }: { count?: number; isReady: boolean })
```

Report what a screen shows, with the `count` of what it lists; once `isReady` its content is painted, which ends `app_load`.

**`useSidebar`** · `src/frontend/features/navigation/SidebarContext.tsx:43-45` · function · ×2 files · ×2 uses

```tsx
export function useSidebar()
```

**`workbenchView`** · `src/frontend/features/workbench/snapWorkbenchView.tsx:14-23` · constant · ×2 files · ×2 uses

```tsx
export const workbenchView
```

**`AgentWindowContext`** · `src/frontend/features/factory/panel/agentWindow.ts:10` · constant · ×1 files · ×2 uses

```ts
export const AgentWindowContext
```

**`AmbientBackdrop`** · `src/frontend/features/ambient/AmbientBackdrop.tsx:52-60` · function · ×1 files · ×1 uses

```tsx
export function AmbientBackdrop()
```

The night ocean of `deepfocus-ambient` behind the whole app, in the theme's colors.

- Drawn in `--ink` and `--paper`: by night in the dark theme, by day in the light theme (a white sun in haze over a darker sea)
- One fixed canvas under everything: it shows wherever the shell paints no surface of its own
- The scene follows the newest `anchorScene` on screen (an empty conversation's composer) and stays where that left it
- Reduced motion gets a still sea. A window without focus too, until the focus is back, to spare CPU and GPU
- The canvas is hidden while it has no picture (before the first frame, after a lost graphics context), the page color shows. A context that stays lost gets a fresh canvas,
  and a canvas the browser gives no context (WebGL refused after a GPU reset) is retried with a growing wait

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/ArchitectureFileView.tsx:31-39` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureFileView({ path }: { path: string })
```

An architecture window's saved view, read-only, at full size.

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](features/mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView)

**`AttachMenuItem`** · `src/frontend/features/conversation/composer/ChatInput.tsx:79-83` · interface · ×1 files · ×1 uses

```tsx
export interface AttachMenuItem
```

**`BranchProvider`** · `src/frontend/features/navigation/BranchContext.tsx:42-106` · function · ×1 files · ×2 uses

```tsx
export function BranchProvider({ onFileClick, onHistoriesMoved, children }: {
  onFileClick: (file: string, qaIndex?: number) => void
  onHistoriesMoved?: (moves: ReadonlyMap<string, string>) => void
  children: ReactNode
})
```

Owns chat history list and branch metadata.

**`BrowserOnly`** · `src/frontend/features/mobile/ui.tsx:56-59` · function · ×1 files · ×2 uses

```tsx
export function BrowserOnly({ children }: { children: ReactNode })
```

Renders `children` in the browser only. The phone's screens read this device's storage (drafts, last picks) and abilities
(microphone) in their first render, which the prerendered page cannot know.

**`CanvasCaptureContext`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:7` · constant · ×1 files · ×2 uses

```ts
export const CanvasCaptureContext
```

Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not beside the screenshot code, so its provider stays out of the canvas bundle.

**`CanvasList`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:31-44` · function · ×1 files · ×1 uses

```tsx
export function CanvasList()
```

Every global and project canvas, grouped by project.

**`CanvasViewer`** · `src/frontend/features/mobile/canvas/CanvasViewer.tsx:51-129` · function · ×1 files · ×1 uses

```tsx
export function CanvasViewer({ document }: { document: CanvasDocument })
```

One canvas, read-only, fitted to the screen on first show.

**`CarriedDraft`** · `src/frontend/features/pi/PiTab.tsx:72-83` · interface · ×1 files · ×2 uses

```tsx
export interface CarriedDraft
```

What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store.

**`ChatContainer`** · `src/frontend/features/chat/ChatContainer.tsx:146-387` · function · ×1 files · ×1 uses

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

**`ChatContainerProps`** · `src/frontend/features/chat/ChatContainer.tsx:75-106` · interface · ×1 files · ×1 uses

```tsx
export interface ChatContainerProps
```

**`ChatContextUsage`** · `src/frontend/features/chat/ContextUsage.tsx:13-32` · function · ×1 files · ×1 uses

```tsx
export function ChatContextUsage({ chat, model }: { chat: ChatStore; model: string })
```

A chat's readout, `12.3k | 1%`: the last turn's tokens against the selected model's context window, tokens only when it is unknown. Hidden before the first turn. Styled like the model chip's label.

**`ChatConversation`** · `src/frontend/features/mobile/chat/ChatConversation.tsx:155-204` · function · ×1 files · ×1 uses

```tsx
export function ChatConversation({ session }: { session: ChatSession })
```

**`ChatInputHandle`** · `src/frontend/features/conversation/composer/ChatInput.tsx:85-96` · interface · ×1 files · ×1 uses

```tsx
export interface ChatInputHandle
```

**`ChatPicker`** · `src/frontend/features/chat/ChatPicker.tsx:68-71` · function · ×1 files · ×1 uses

```tsx
export function ChatPicker({ onOpenChat }: { onOpenChat: OpenChat })
```

Panel over every chat of the login, opened by Alt+C in the active tab and docked under the top bar, the active tab's chat highlighted.

- Tab / Shift+Tab cycles the project filter: All, then projects by their newest chat
- No query: the chats grouped by project, the group with the newest chat first, chats newest first
- A query: chats whose title holds every word, each followed by its own content hits, then every content hit of the other chats, one row each
- Picking a chat opens it in the active tab, picking a hit reveals its pair and paints its match (`onOpenChat`)

**`DiskFileScreen`** · `src/frontend/features/mobile/files/DiskFileScreen.tsx:19-39` · function · ×1 files · ×1 uses

```tsx
export function DiskFileScreen({ path }: { path: string })
```

**`DockedViews`** · `src/frontend/features/editor/DockedViews.tsx:29-37` · function · ×1 files · ×1 uses

```tsx
export function DockedViews()
```

**`DocumentPicker`** · `src/frontend/features/editor/DocumentPicker.tsx:23-73` · function · ×1 files · ×1 uses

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

Searchable document list scoped to the project or all documents. Left arrow toggles scope.

**`DocumentScreen`** · `src/frontend/features/mobile/workbench/DocumentScreen.tsx:48-117` · function · ×1 files · ×1 uses

```tsx
export function DocumentScreen({ listedPath }: { listedPath: string })
```

One workbench document by its listed path (stored key or disk path).

**`FactoryHome`** · `src/frontend/features/mobile/factory/FactoryHome.tsx:67-76` · function · ×1 files · ×1 uses

```tsx
export function FactoryHome()
```

**`FilePanelProvider`** · `src/frontend/features/editor/FilePanel.tsx:209-382` · function · ×1 files · ×2 uses

```tsx
export function FilePanelProvider({ onOpenInWorkbench, children }: { onOpenInWorkbench?: (path: string) => void; children: ReactNode })
```

Own one tab's right file panel, which shares the width with the chat.

- One `FilePanel` shows at a time, opening another closes the shown one
- Each `PinnedPanel` adds a tab before it, the header then switches between them
- `openFile` shows a file root path, e.g. a file link in a Pi answer. With Neovim a text file opened while one is shown becomes another buffer of its session
- Collapsing hides the panel and keeps its content (Neovim keeps running), opening something expands it

**`FilePanelSlot`** · `src/frontend/features/editor/FilePanel.tsx:392-437` · function · ×1 files · ×1 uses

```tsx
export function FilePanelSlot()
```

The panel itself, placed right after the tab's main surface: the right `SidePanel`.

- Opens at the share of the width the two share last dragged on this device (half at first), never wider than the drag limit
- Closed or collapsed it eases shut and stays mounted, so the slot keeps its portal content
- The owner's slot comes before the pinned tabs': while a pinned tab shows, only the owner's header stays in it
- Without an owner the header is the slot's own, so a button in it keeps the focus while the tabs change

**`FilePanelToggle`** · `src/frontend/features/editor/FilePanel.tsx:440-444` · function · ×1 files · ×1 uses

```tsx
export function FilePanelToggle()
```

Top bar toggle opening the collapsed or empty file panel. Expanded, the panel's own corner holds the toggle.

**`FileViewer`** · `src/frontend/features/editor/FileViewer.tsx:105-196` · function · ×1 files · ×1 uses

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
  isLoading,
}: FileViewerProps)
```

File picker with fuzzy search, directory drill-down (ArrowRight in, ArrowLeft up) and the highlighted file previewed in the picker's window.

**`FilesHome`** · `src/frontend/features/mobile/files/FileBrowser.tsx:111-129` · function · ×1 files · ×1 uses

```tsx
export function FilesHome()
```

**`FolderScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:146-154` · function · ×1 files · ×1 uses

```tsx
export function FolderScreen({ path }: { path: string })
```

**`HostPicker`** · `src/frontend/features/pi/HostPicker.tsx:22-24` · function · ×1 files · ×1 uses

```tsx
export function HostPicker(props: HostPickerProps)
```

**`ITEM_KINDS`** · `src/frontend/features/navigation/itemKinds.ts:33-91` · constant · ×1 files · ×1 uses

```ts
export const ITEM_KINDS: Record<WorkspaceItem["kind"], ItemKind>
```

**`LaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:86-93` · interface · ×1 files · ×1 uses

```tsx
export interface LaunchHarness
```

The harness an empty chat's first message starts its session on, picked in the chat's bar.

**`LazyAgentWindow`** · `src/frontend/features/factory/LazyFactory.ts:14-17` · constant · ×1 files · ×1 uses

```ts
export const LazyAgentWindow
```

**`LazyAnnotatedPdfViewer`** · `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyAnnotatedPdfViewer
```

Own module, like LazyPdfViewer: a static import would pull react-pdf and pdf.js into every importer's bundle.

**`LazyArchitectureWindow`** · `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyArchitectureWindow
```

Own module, like LazyAnnotatedPdfViewer: a static import would pull React Flow, libavoid and the diagram surface into every importer's bundle.

**`LazyChangelogView`** · `src/frontend/features/factory/LazyFactory.ts:19-22` · constant · ×1 files · ×1 uses

```ts
export const LazyChangelogView
```

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:7-10` · constant · ×1 files · ×1 uses

```ts
export const LazyDiffViewer
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surfaces in the start page's bundle.

**`LazyDocumentEditor`** · `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` · constant · ×1 files · ×2 uses

```ts
export const LazyDocumentEditor
```

Own module, like LazyAnnotatedPdfViewer: a static import would put every document viewer and editor in the start page's bundle.

**`LazyFactorySurface`** · `src/frontend/features/factory/LazyFactory.ts:9-12` · constant · ×1 files · ×1 uses

```ts
export const LazyFactorySurface
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the board, task view and dialogs in the start page's bundle.

**`LazyFileChat`** · `src/frontend/features/workbench/LazyWorkbench.ts:16-19` · constant · ×1 files · ×2 uses

```ts
export const LazyFileChat
```

**`LazyLatexWorkbench`** · `src/frontend/features/latex/LazyLatexWorkbench.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyLatexWorkbench
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the LaTeX workbench in the start page's bundle.

**`LazyMachinesWindow`** · `src/frontend/features/settings/LazySettings.ts:27-30` · constant · ×1 files · ×1 uses

```ts
export const LazyMachinesWindow
```

**`LazyMarkdownWorkbench`** · `src/frontend/features/workbench/LazyWorkbench.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyMarkdownWorkbench
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the workbench kinds and the file chat in the start page's bundle.

**`LazyNotebookWorkbench`** · `src/frontend/features/workbench/LazyWorkbench.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const LazyNotebookWorkbench
```

**`LazyPdfAssistant`** · `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` · constant · ×1 files · ×2 uses

```ts
export const LazyPdfAssistant
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's bundle.

**`LazyPluginTab`** · `src/frontend/features/plugins/LazyPlugin.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyPluginTab
```

**`LazyProjectDashboard`** · `src/frontend/features/projects/LazyProjectDashboard.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyProjectDashboard
```

Own module, like LazyAnnotatedPdfViewer: the dashboard opens on demand, a static import would put it in the start page's bundle.

**`LazyPromptEditor`** · `src/frontend/features/settings/LazySettings.ts:9-12` · constant · ×1 files · ×1 uses

```ts
export const LazyPromptEditor
```

**`LazySharedCanvas`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` · constant · ×1 files · ×1 uses

```ts
export const LazySharedCanvas
```

**`LazyStoreWindow`** · `src/frontend/features/settings/LazySettings.ts:19-25` · constant · ×1 files · ×1 uses

```ts
export const LazyStoreWindow
```

**`MarkdownFileView`** · `src/frontend/features/mobile/files/MarkdownFileView.tsx:51-60` · function · ×1 files · ×1 uses

```tsx
export function MarkdownFileView({ path }: { path: string })
```

A document at full width: rendered markdown, or the figure of a plot document.

**`MarkdownFileView`** · `src/frontend/features/mobile/files/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](features/mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView)

**`MemoryViewer`** · `src/frontend/features/memory/MemoryViewer.tsx:12-15` · function · ×1 files · ×1 uses

```tsx
export function MemoryViewer()
```

**`MemoryViewerProvider`** · `src/frontend/features/memory/MemoryViewerContext.tsx:19-26` · function · ×1 files · ×2 uses

```tsx
export function MemoryViewerProvider({ children }: { children: ReactNode })
```

Owns whether the central memory window is open.

**`MobileFileKind`** · `src/frontend/features/mobile/routes.ts:6` · type · ×1 files · ×3 uses

```ts
export type MobileFileKind
```

**`ModelDropdown`** · `src/frontend/features/settings/ModelDropdown.tsx:55-108` · function · ×1 files · ×3 uses

```tsx
export function ModelDropdown({ models, pickModels, loadError, selectedModel: storedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, placement = "above", settingsView, harnessChoice }: ModelDropdownProps)
```

**`NO_MODEL`** · `src/frontend/features/chat/useChatTurns.ts:55` · constant · ×1 files · ×1 uses

```ts
export const NO_MODEL
```

What the reader is told when a chat without a model is asked to send.

**`NewSession`** · `src/frontend/features/mobile/new/NewSession.tsx:74-105` · function · ×1 files · ×1 uses

```tsx
export function NewSession({ kind: firstKind, repo, text }: NewSessionProps)
```

**`NewSessionKind`** · `src/frontend/features/mobile/routes.ts:16` · type · ×1 files · ×2 uses

```ts
export type NewSessionKind
```

What the new-session screen starts.

**`PdfFileView`** · `src/frontend/features/mobile/files/PdfFileView.tsx:29-84` · function · ×1 files · ×1 uses

```tsx
export function PdfFileView({ path, documentKey = path }: { path: string; documentKey?: string })
```

A PDF at phone width with pinch and button zoom. `documentKey` names the document when its `path` changes with its content.

**`PdfFileView`** · `src/frontend/features/mobile/files/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/PdfFileView.tsx`](features/mobile/files/PdfFileView.tsx.md#interface-PdfFileView)

**`PhoneOffer`** · `src/frontend/features/mobile/PhoneOffer.tsx:26-51` · function · ×1 files · ×1 uses

```tsx
export function PhoneOffer()
```

Banner offering the phone UI on phone-sized screens, until dismissed.

**`PiInsertion`** · `src/frontend/features/pi/PiComposer.tsx:117-123` · interface · ×1 files · ×1 uses

```tsx
export interface PiInsertion
```

Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from the next.

- `text` with a `label` is staged as a composer chip, without one it is appended to the draft
- `files` are attached like pasted files, images go to Pi as image blocks, videos are mentioned like pasted ones
- `attachments` are stored already and become chips as they are

**`PiSessionPicker`** · `src/frontend/features/pi/PiSessionPicker.tsx:186-345` · function · ×1 files · ×1 uses

```tsx
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first, the front tab's thread highlighted; a hovered session previews its transcript.

- Tab / Shift+Tab cycles the project filter: All, then projects (repositories) by last use
- Typing filters by title and directory and searches the threads' transcripts, matches show their snippet
- A content match lists the thread's hits, picking one opens the thread at that hit (`focusThreadSearchHit`)
- Picking a session opens it, or switches to the tab already showing it
- Ctrl+P pins or unpins the highlighted row, with the panel closed the front tab's thread; a pinned one stays in the sidebar's inbox
- Delete at the search's end arms the highlighted row: Delete again deletes it, `a` archives it, any other key disarms. The front tab showing it falls back to the start page, the picker stays open
- The last Tab stop, Archive, lists the archived sessions; picking one restores it (back to the other stops) and opens it

**`PiTab`** · `src/frontend/features/pi/PiTab.tsx:143-182` · function · ×1 files · ×2 uses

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

A Pi tab: one agent thread in `view.repo`, laid out like a chat, with its controls in the tab's top bar `slots` where a chat has its own.

- A tab with a thread shows it (`ThreadTab`); one still naming a Pi session from before agent threads shows `LegacySessionTab`
- A tab without either is the new-thread launcher (`NewThreadTab`); its first send creates the thread, reports it through
  `onViewChange` and is sent once the thread is read
- `carried` goes into the launcher once, then `onCarriedTaken`; `onFolder` takes a folder picked there (null: back to the chat), with the images to carry

**`PiThinkingSelector`** · `src/frontend/features/pi/PiTopBar.tsx:72-75` · function · ×1 files · ×1 uses

```tsx
export function PiThinkingSelector({ controls }: { controls: PiModelControls })
```

The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model pills beside it.
Nothing for a model without reasoning (`["off"]`).

**`PiWorkspacePicker`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:70-206` · function · ×1 files · ×1 uses

```tsx
export function PiWorkspacePicker({ folder, onChange, onOpenThread }: {
  folder: string | null
  onChange: (folder: string | null) => void
  onOpenThread: (thread: ThreadSummary) => void
})
```

Dropdown that picks the directory a Pi session starts in, `None` is a plain chat.

- Lists the checkouts under `~/git` (`/api/pi/repos`) and the file mounts, the most recently used first by their coding sessions, searched with a fuzzy finder
- A row shows how long ago its newest session ran, hovering it lists its newest sessions beside the list, a click on one opens its thread (importing a file first)
- Picks any listed folder, the caller refuses one Pi cannot start in (a mount outside `~/git`)
- Hidden without host access, Pi needs it

**`ProjectScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:185-210` · function · ×1 files · ×1 uses

```tsx
export function ProjectScreen({ slug }: { slug: string })
```

**`ProviderUsagePoll`** · `src/frontend/features/navigation/ProviderUsage.tsx:94-98` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsagePoll()
```

Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it once.

**`ReasoningSelector`** · `src/frontend/features/settings/ReasoningSelector.tsx:49-65` · function · ×1 files · ×1 uses

```tsx
export function ReasoningSelector({ levels, reasoningEffort, onReasoningChange, placement = "above" }: ReasoningSelectorProps)
```

**`ScheduleViewer`** · `src/frontend/features/schedules/ScheduleViewer.tsx:10-13` · function · ×1 files · ×1 uses

```tsx
export function ScheduleViewer({ onOpenItem }: { onOpenItem: (item: WorkspaceItem) => void })
```

**`ScheduleViewerProvider`** · `src/frontend/features/schedules/ScheduleViewerContext.tsx:22-33` · function · ×1 files · ×2 uses

```tsx
export function ScheduleViewerProvider({ children }: { children: ReactNode })
```

Owns whether the scheduled tasks' window is open.

**`ServerAddressGate`** · `src/frontend/features/settings/ServerAddress.tsx:60-62` · function · ×1 files · ×2 uses

```tsx
export function ServerAddressGate({ children }: { children: ReactNode })
```

The phone UI, or the prompt while the app has no server address; for the browser only, the prerender knows no platform.

**`ServerAddressPrompt`** · `src/frontend/features/settings/ServerAddress.tsx:65-78` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressPrompt()
```

Full-window prompt for the server address, shown by the desktop app before it reaches any backend.

**`SessionsScreen`** · `src/frontend/features/mobile/sessions/SessionsScreen.tsx:143-209` · function · ×1 files · ×1 uses

```tsx
export function SessionsScreen()
```

Agent sessions and chats under their groups, newest first in each, searchable across both and narrowed by kind and project.

**`SettingsMenu`** · `src/frontend/features/settings/SettingsMenu.tsx:67-239` · function · ×1 files · ×1 uses

```tsx
export function SettingsMenu({
  prompts,
  config,
  onConfigChange,
  onEditPrompts,
  onOpenStore,
  onOpenMachines,
  searchEnabled,
}: SettingsMenuProps)
```

**`ShareButton`** · `src/frontend/features/sharing/ShareButton.tsx:20-26` · function · ×1 files · ×1 uses

```tsx
export function ShareButton({ target, className }: { target: ShareTarget; className?: string })
```

Opens the share panel of one resource: create, copy, replace or revoke its link. `className` matches the trigger to its neighbors.

**`ShellTerminals`** · `src/frontend/features/editor/ShellTerminal.tsx:206-248` · function · ×1 files · ×1 uses

```tsx
export function ShellTerminals({ activeTabId, tabIds }: { activeTabId: string | null; tabIds: readonly string[] })
```

Floating login shells on the backend host, one per tab, for logins with host access on a platform that hosts a terminal.

- A shell starts in the tab's working directory (`useTabWorkingDirectory`: the Pi session, factory task or workbench file the tab shows), else in the home directory
- `t` outside a text field opens the active tab's shell, 2/3 of the screen wide and high. Another tab shows its own shell, or none
- Esc at the prompt or a click beside it hides it, the shell keeps running and `t` shows it again. While a program runs (vim,
  less) Esc is the program's, a double Esc hides the window
- `exit` ends the shell and closes the window, closing its tab hangs it up
- `openAgentTerminal(threadId)` replaces it with the thread's running processes (their tmux session), `t` then shows them again

**`Sidebar`** · `src/frontend/features/navigation/Sidebar.tsx:37-64` · function · ×1 files · ×1 uses

```tsx
export function Sidebar({ cover, ...props }: SidebarBodyProps & { cover?: ReactNode })
```

**`SidebarProvider`** · `src/frontend/features/navigation/SidebarContext.tsx:23-41` · function · ×1 files · ×2 uses

```tsx
export function SidebarProvider({ children }: { children: ReactNode })
```

Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device.
While a view has taken the sidebar over, open or shut is that view's and nothing of it is remembered.

**`TabManager`** · `src/frontend/features/navigation/TabManager.tsx:203-498` · function · ×1 files · ×2 uses

```tsx
export function TabManager({ children, chrome, busyTabs = "", onTabsChange, onCloseTab, onActiveTabChange, defaultConfig = DEFAULT_TAB_CONFIG, ref }: TabManagerProps)
```

**`TabManagerHandle`** · `src/frontend/features/navigation/TabManager.tsx:42-56` · interface · ×1 files · ×1 uses

```tsx
export interface TabManagerHandle
```

**`TabPicker`** · `src/frontend/features/navigation/TabPicker.tsx:106-195` · function · ×1 files · ×1 uses

```tsx
export function TabPicker()
```

Picker over every open tab, opened by Space: most recently active first, the highlight starting on the tab in front, the highlighted background tab shown live in the preview window. Closing the front tab leaves the start page in its place and keeps the picker open.

**`TabStripContext`** · `src/frontend/features/navigation/tabs.ts:219` · constant · ×1 files · ×1 uses

```ts
export const TabStripContext
```

**`TaskScreen`** · `src/frontend/features/mobile/factory/TaskScreen.tsx:47-118` · function · ×1 files · ×1 uses

```tsx
export function TaskScreen({ repo, taskId }: { repo: string; taskId: string })
```

**`ThemeToggle`** · `src/frontend/features/settings/ThemeToggle.tsx:10-32` · function · ×1 files · ×4 uses

```tsx
export function ThemeToggle()
```

**`ThreadScreen`** · `src/frontend/features/mobile/thread/ThreadScreen.tsx:59-125` · function · ×1 files · ×1 uses

```tsx
export function ThreadScreen({ threadId }: { threadId: string })
```

**`UPLOAD_RUNNING`** · `src/frontend/features/pi/PiTab.tsx:69` · constant · ×1 files · ×1 uses

```tsx
export const UPLOAD_RUNNING
```

Why a folder is not switched yet: the composer that uploads goes with the old one.

**`WaveScreen`** · `src/frontend/features/mobile/factory/WaveScreen.tsx:65-111` · function · ×1 files · ×1 uses

```tsx
export function WaveScreen({ repo, waveId }: { repo: string; waveId: string })
```

**`WorkbenchList`** · `src/frontend/features/mobile/workbench/WorkbenchList.tsx:61-84` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchList()
```

Every active project's workbench documents and the LaTeX in its folder, grouped by project.

**`appendComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:57-60` · function · ×1 files · ×1 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

Put `text` behind the draft of `draftKey`.

**`canvasName`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:25-28` · function · ×1 files · ×1 uses

```tsx
export function canvasName(nameOrPath: string): string
```

A canvas's name as listed: its display name without the `.canvas` extension.

**`chatUnsaved`** · `src/frontend/features/chat/useChatTurns.ts:61` · constant · ×1 files · ×1 uses

```ts
export const chatUnsaved
```

What the reader is told when saving the chat to its file failed.

**`createChatStore`** · `src/frontend/features/chat/chatStore.ts:37-104` · function · ×1 files · ×1 uses

```ts
export function createChatStore(): ChatStore
```

A chat's messages and usage, and the one assistant reply streaming into them at a time.

**`diagramView`** · `src/frontend/features/editor/snapViews.tsx:50-57` · constant · ×1 files · ×1 uses

```tsx
export const diagramView
```

**`documentView`** · `src/frontend/features/editor/snapViews.tsx:62-73` · constant · ×1 files · ×1 uses

```tsx
export const documentView
```

A document as its tab shows it: Markdown and text to edit, PDFs with their ink, images.

**`effectiveReasoningEffort`** · `src/frontend/features/settings/ReasoningSelector.tsx:42-47` · function · ×1 files · ×1 uses

```tsx
export function effectiveReasoningEffort(levels: string[] | undefined, storedEffort: string): string
```

Effort actually used for the model, derived so the stored choice survives model switches.

 - Model can't reason -> `none`, stored effort untouched for the next reasoning model
 - Level the model lacks -> `medium` if offered, else the next higher offered level, else the next lower one
 - Levels still loading -> stored effort, the backend drops unsupported params

**`factoryItem`** · `src/frontend/features/factory/items.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function factoryItem(repo: string, taskId?: string): WorkspaceItem
```

Workspace item that shows the factory board of the repo at path `repo`, or one of its tasks when `taskId` is given.

**`forgetComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:49-54` · function · ×1 files · ×1 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the stored draft, chips, attachments and comments of `draftKey`, e.g. a new chat's once its tab is closed.

**`imagesAmong`** · `src/frontend/features/pi/PiComposer.tsx:82-84` · function · ×1 files · ×3 uses

```tsx
export function imagesAmong(attachments: Attachment[]): Attachment[]
```

**`isServerAddressMissing`** · `src/frontend/features/settings/ServerAddress.tsx:55-57` · function · ×1 files · ×2 uses

```tsx
export function isServerAddressMissing(): boolean
```

Whether this is the app before its first server address: nothing may call the backend yet.

**`liveReferencePaths`** · `src/frontend/features/conversation/attachments.ts:17-19` · function · ×1 files · ×1 uses

```ts
export function liveReferencePaths(attachments: Attachment[]): string[]
```

Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its last known text.

**`moveComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:63-71` · function · ×1 files · ×2 uses

```ts
export function moveComposerDraft(from: string, to: string, fitting?: (attachments: Attachment[]) => Attachment[]): void
```

Move the unsent text, chips, attachments and comments of `from` behind those of `to`, e.g. when a new chat gets its file. Attachments `fitting` leaves out are dropped: not every composer can send what another took.

**`newChatDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:39-41` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like any other draft.

**`nextTab`** · `src/frontend/features/navigation/tabs.ts:13-15` · function · ×1 files · ×2 uses

```ts
export function nextTab(config?: Partial<TabConfig>): Tab
```

A fresh chat tab with `config` over the default tab config.

**`normalizeMessageAttachments`** · `src/frontend/features/chat/attachments.ts:39-42` · function · ×1 files · ×1 uses

```ts
export function normalizeMessageAttachments(msg: Message, chatId: string | null, slug: string | null): Message
```

**`parseFactoryPath`** · `src/frontend/features/factory/items.ts:12-15` · function · ×1 files · ×1 uses

```ts
export function parseFactoryPath(path: string): { repo: string; taskId: string | null }
```

Repo path and task a factory item's path names.

**`parsePresentQuery`** · `src/frontend/features/latex/present/presentParams.ts:23-30` · function · ×1 files · ×1 uses

```ts
export function parsePresentQuery(search: string): PresentParams | null
```

The presentation window a `/present` query string describes, null when it is incomplete.

**`pluginView`** · `src/frontend/features/plugins/snapPluginView.tsx:8-16` · constant · ×1 files · ×1 uses

```tsx
export const pluginView
```

A plugin's page; its `path` is the plugin's name.

**`projectOfMovedFile`** · `src/frontend/features/navigation/tabs.ts:43-46` · function · ×1 files · ×1 uses

```ts
export function projectOfMovedFile(path: string, currentSlug: string | null): string | null
```

The project that stores the file `path`, null for a loose note. A file on disk names none and stays in `currentSlug`.

**`startPiNotifications`** · `src/frontend/features/pi/notifications.ts:71-107` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the runs of the user's threads; returns the stop.

**`storeOldScratch`** · `src/frontend/features/editor/canvas/oldScratch.ts:20-29` · function · ×1 files · ×1 uses

```ts
export async function storeOldScratch(): Promise<void>
```

Store the old scratch canvas as `Scratch <date>` under the general canvases.

- It leaves `localStorage` only once the server stored it: a failure, or another tab storing it at the same moment
  under the same name, keeps it for the next start
- A text that is no canvas stays untouched

**`tabDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:44-46` · function · ×1 files · ×1 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

**`tabShowingItem`** · `src/frontend/features/navigation/tabs.ts:96-103` · function · ×1 files · ×2 uses

```ts
export function tabShowingItem(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined
```

The tab already showing file, plugin or Pi thread `item`, the active one first: opening it again switches there instead of duplicating it. Reads the held item, shown or not.

**`useBranchActions`** · `src/frontend/features/navigation/BranchContext.tsx:112-114` · function · ×1 files · ×1 uses

```tsx
export function useBranchActions()
```

**`useCanvasDocument`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:25-66` · function · ×1 files · ×1 uses

```ts
export function useCanvasDocument(canvasKey: string): CanvasLoad
```

Canvas `canvasKey` as stored now, null until loaded; mount it once per key.

**`useChatConfig`** · `src/frontend/features/chat/useChatConfig.ts:22-26` · function · ×1 files · ×1 uses

```ts
export function useChatConfig()
```

The model and prompt config every tab shares.

**`useChatPersistence`** · `src/frontend/features/chat/useChatPersistence.ts:49-181` · function · ×1 files · ×1 uses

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

Save a tab's chat: explicit save-as, quick save, and autosaves once it has a history file.

**`useChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:82-206` · function · ×1 files · ×1 uses

```ts
export function useChatSession(historyFile: string): ChatSession
```

**`useChatTurns`** · `src/frontend/features/chat/useChatTurns.ts:74-287` · function · ×1 files · ×1 uses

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
  /** The chat's saved history has not arrived, also after a failed load. */
  historyLoading: boolean
  track: <T>(work: () => Promise<T>) => Promise<T>
  save: (messages: Message[], usage: Usage) => Promise<void>
})
```

Send and edit chat turns: attachment intake, autosave, pair edit, and undoable attachment removal.

- `track` counts a send as busy while its attachments are read and extracted
- `save` writes the file the chat has by then (a no-op without one); it rejects when it fails
- `turnError`: why the last edit left its pair in place or the last autosave failed, null once a later edit or a send
  goes through. The tab reports a failed branch or save there too (`setTurnError`)

**`useEnabledTools`** · `src/frontend/features/chat/useEnabledTools.ts:73-96` · function · ×1 files · ×1 uses

```ts
export function useEnabledTools(): EnabledToolsState
```

The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's.

**`useFilePainted`** · `src/frontend/features/mobile/ui.tsx:35-44` · function · ×1 files · ×1 uses

```tsx
export function useFilePainted(isPainted: boolean, hasFailed = false)
```

A file's content is painted: the end of its opening, or of the app's load. A failed load drops the opening.

**`useFilePicker`** · `src/frontend/features/chat/useFilePicker.ts:19-56` · function · ×1 files · ×1 uses

```ts
export function useFilePicker({ hasMessages, chatInputRef, track, onOpenItem }: {
  hasMessages: boolean
  chatInputRef: RefObject<ChatInputHandle | null>
  track: <T>(work: () => Promise<T>) => Promise<T>
  onOpenItem: (item: WorkspaceItem) => void
})
```

Own the mounted-file picker: the root file listing, opening in an empty chat, and staging on the composer otherwise.

**`useFreePanelFront`** · `src/frontend/features/editor/FilePanel.tsx:153-155` · function · ×1 files · ×1 uses

```tsx
export function useFreePanelFront(): () => void
```

Expand the panel and take the front from its pinned tab, for a click that opens something there: a `bare` `FilePanel`, a `PinnedPanel` or `useRevealPanelTab`. What opens by itself must not call it.

**`useHarnessModelPicking`** · `src/frontend/features/pi/PiTopBar.tsx:147-170` · function · ×1 files · ×1 uses

```tsx
export function useHarnessModelPicking(controls: PiModelControls | null | undefined, harnessChoice: HarnessChoice | undefined, catalog: ModelsResponse | null)
```

What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a proprietary
harness, its own Manage models. Null without controls, and without models unless the harness can still be switched away.

A hook, not a component, so a bar that swaps between a chat's model and a harness's keeps one dropdown, open across the switch.

**`useKernelShutdown`** · `src/frontend/features/notebook/useKernelShutdown.ts:14-18` · function · ×1 files · ×1 uses

```ts
export function useKernelShutdown(): void
```

Shut the kernel of a notebook down when its last tab lets go of it: the tab closed, the file was deleted or the tab opened another file.

- Mounted once for the app, so it also hears the closing of a notebook whose editor was already unmounted (its tab stayed, showing the chat)
- A rename moves the kernel on the backend first, so the old path then has none to shut down
- An editor that goes away with its tab still open (switching tabs, reloading the page) leaves the kernel to the backend's idle cull

**`useLaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:104-123` · function · ×1 files · ×1 uses

```tsx
export function useLaunchHarness(): LaunchHarness
```

The harness and model a new thread starts on, picked in the model dropdown's Manage models.

The pick is the user's `launch_model` setting: every launcher on every device shares it, and it stays until another harness is picked. Pi is the default.
A kept harness the engine no longer offers falls back to Pi; a kept Claude harness choice starts on Pi's listed `anthropic/<slug>`
(`choiceOnServedHarness`), the setting itself stays until the user picks.

**`usePreparedWorkbench`** · `src/frontend/features/workbench/usePreparedWorkbench.ts:39-76` · function · ×1 files · ×1 uses

```ts
export function usePreparedWorkbench(path: string, onMoved: (path: string) => void, sessionKey?: string)
```

Get the workbench item at `path` ready before it mounts: a stored document moves to disk, its new path goes to `onMoved`.

- `ready` is false until the backend answers
- The path `onMoved` hands back counts as prepared, so the item's new path does not prepare again
- A renamed file stays prepared: its item keeps the path it was opened under as `sessionKey`, and `path` is its current path
- Another file of the same session (`sessionKey`, a LaTeX project's buffer switch) stays prepared too, whatever path the session was prepared under
- `error` says why preparing `path` failed, `retry` asks again. Another path clears it

**`useProjectDocuments`** · `src/frontend/features/chat/useProjectDocuments.ts:22-111` · function · ×1 files · ×1 uses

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

Own the document picker: project and global lists, selection into chat attachments, and the Alt+X shortcut.

**`useReasoningLevels`** · `src/frontend/features/settings/ReasoningSelector.tsx:32-34` · function · ×1 files · ×1 uses

```tsx
export function useReasoningLevels(model: string): string[] | undefined
```

Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading.

**`useSeedEnabledTools`** · `src/frontend/features/chat/useEnabledTools.ts:60-70` · function · ×1 files · ×1 uses

```ts
export function useSeedEnabledTools(): void
```

Keep in the enclosing tab the tools its chat starts with, once the saved choice is known.

**`useSeedModel`** · `src/frontend/features/chat/useSeedModel.ts:17-27` · function · ×1 files · ×1 uses

```ts
export function useSeedModel(catalog: ModelsResponse | null): void
```

Seed the enclosing tab's blank or gone model; `catalog` is null while it loads. A served model picked in the tab stays.

**`useSharedResource`** · `src/frontend/features/sharing/useSharedResource.ts:9-13` · function · ×1 files · ×1 uses

```ts
export function useSharedResource(secret: string): { resource: SharedResource | null | undefined; hasFailed: boolean }
```

`resource` is undefined while loading or after a failed load, null for a link that opens nothing.

# `src/frontend/features`

The web app's screens and tools, one directory per feature: chat, coding agents, editors, phone UI and more.

The pages in `app/` decide which address shows what and mount the parts from here; the features hold the actual behaviour, except what the desktop's app shell in `app/_components/` does itself, such as loading a saved chat into its tab. They reach the backend through the frontend's shared data layer, except for the terminal, Neovim and Jupyter connections, which `editor/` and `notebook/` open themselves at addresses from that layer, and build on its shared interface parts.

On the desktop, `navigation/` turns what the user picks into a tab, and the tab shows a chat, an agent thread (a conversation with a coding agent), an editor, a plugin or a factory screen; beside an agent thread, `factory-panel/` shows the plans, analytics and docs of the agent factory, which runs coding agents in the background. Many heavy views load on demand through small modules named `Lazy…` or through `next/dynamic`, because a static import would put them in the start page's bundle. Desktop chats and agent threads share one message box and one display of turns, both from `conversation/`, so a change there shows in both. The phone screens in `mobile/` have a message field of their own but use the same backend data and thread state as the desktop, so an agent thread or a saved chat started on one device continues on the other. A desktop chat that was never saved stays in its tab. In a saved chat open on both devices, each adds its new turns after those stored meanwhile, and the desktop refuses an edit of an earlier turn once the chat was continued elsewhere.

## Boundaries

- Imported only by the pages and the app shell under `src/frontend/app/`, apart from the notebook's build loaders, which `src/frontend/next.config.mjs` uses; shared components, contexts and `lib/` do not build on it
- Heavy views are loaded through their `Lazy…` module or `next/dynamic`; lint refuses a static import of the panels listed in `src/frontend/eslint.config.mjs`, except for type-only imports and in tests, the listed panels' own files and `src/frontend/features/factory/TaskView.tsx`

## Where to change

- Change the message box of chats and agent threads, on the desktop or on the phone: `src/frontend/features/conversation/composer`, `src/frontend/features/mobile/MobileComposer.tsx`
- Change how questions, answers and tool calls look in the desktop's chats and agent threads alike: `src/frontend/features/conversation`
- Change where a picked file, chat or agent session opens, or add a kind of tab item: `src/frontend/features/navigation/TabManager.tsx`, `src/frontend/features/navigation/itemKinds.ts`, `src/frontend/features/navigation/tabs.ts`
- Change the factory panel beside an agent's conversation, not the factory's own board: `src/frontend/features/factory-panel`
- Change how messages to a working agent are queued and sent, on desktop and phone: `src/frontend/features/threads`
- Change the model picker used by the desktop's chats and agent threads: `src/frontend/features/settings/ModelDropdown.tsx`

## Parent

- [`src/frontend/`](../frontend.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`ambient/`](features/ambient.md)           | The desktop UI's animated background: a night ocean behind every view, or if off in the dark theme a plain grain. |
| [`chat/`](features/chat.md)                 | The chat with a language model: conversation view, message box, attachments, tools, saving and finding saved chats. |
| [`conversation/`](features/conversation.md) | Desktop display of a conversation, shared by chats and agent threads: scrolling turns, their actions and tool calls. |
| [`editor/`](features/editor.md)             | Shared views and editors for files and documents in the desktop app: text, canvas, architecture, PDF, diffs, terminals. |
| [`factory/`](features/factory.md)           | Desktop screens of the agent factory: start, follow, review and steer a repository's background coding tasks. |
| [`latex/`](features/latex.md)               | The desktop LaTeX workbench: edit a LaTeX project beside its live-built PDF, add slides and present the deck. |
| [`memory/`](features/memory.md)             | The Memory window: where the user reads and corrects what the assistant remembers about them, sorted by topic. |
| [`mobile/`](features/mobile.md)             | The phone UI's screens: agent sessions, chats, files, documents, canvases and factory work, built for touch. |
| [`navigation/`](features/navigation.md)     | The desktop app's navigation: the sidebar tree, the open tabs with their switcher, the top bar and the usage display. |
| [`notebook/`](features/notebook.md)         | The Jupyter notebook editor: edits and runs `.ipynb` files in the app and keeps them in step with disk and Neovim. |
| [`pi/`](features/pi.md)                     | The coding-agent tab: shows and steers an agent's conversation, with panels such as browser, preview and diff. |
| [`plugins/`](features/plugins.md)           | Shows a project's plugins, small apps with a page and backend actions of their own, each in a tab of the app. |
| [`projects/`](features/projects.md)         | A project's kanban board in a floating window, with cards in Backlog, Doing and Done. |
| [`settings/`](features/settings.md)         | The app's settings: models, reasoning, providers, system prompts, theme, server address, Pi packages and machines. |
| [`sharing/`](features/sharing.md)           | Public share links: the panel that creates or revokes a resource's link, and the lookup of what a link opens. |
| [`threads/`](features/threads.md)           | Gives desktop and phone views the live state of agent threads and the actions a user can take on them. |
| [`workbench/`](features/workbench.md)       | The desktop workspace for editing a file: Neovim, the rendered result and an agent chat side by side. |

## Imports from

- [`src/frontend/components/content/`](components/content.md)
- [`src/frontend/components/content/markdown/`](components/content/markdown.md)
- [`src/frontend/components/content/pdf/`](components/content/pdf.md)
- [`src/frontend/components/diagram/`](components/diagram.md)
- [`src/frontend/components/ui/`](components/ui.md)
- [`src/frontend/components/ui/file-tree/`](components/ui/file-tree.md)
- [`src/frontend/contexts/`](contexts.md)
- [`src/frontend/hooks/`](hooks.md)
- [`src/frontend/lib/`](lib.md)
- [`src/frontend/lib/client/`](lib/client.md)
- [`src/frontend/lib/domain/`](lib/domain.md)
- [`src/frontend/lib/factory-answers/`](lib/factory-answers.md)
- [`src/frontend/lib/platform/`](lib/platform.md)
- [`src/frontend/lib/settings/`](lib/settings.md)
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
| [`MobileScreen`](features/mobile/MobileScreen.tsx.md#interface-MobileScreen) | function | ×9 | ×22 | One phone page: header, a self-scrolling body, and the channel nav when it has no back link. | `src/frontend/features/mobile/MobileScreen.tsx:51-94` |
| [`ChatReveal`](features/chat/ChatContainer.tsx.md#interface-ChatReveal) | interface | ×4 | ×4 | Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires… | `src/frontend/features/chat/ChatContainer.tsx:38-43` |
| [`CANVASES_HREF`](features/mobile/routes.ts.md#interface-CANVASES_HREF) | constant | ×3 | ×4 |  | `src/frontend/features/mobile/routes.ts:9` |
| [`EmptyNote`](features/mobile/ui.tsx.md#interface-EmptyNote) | function | ×3 | ×6 |  | `src/frontend/features/mobile/ui.tsx:197-199` |
| [`SESSIONS_HREF`](features/mobile/routes.ts.md#interface-SESSIONS_HREF) | constant | ×3 | ×4 |  | `src/frontend/features/mobile/routes.ts:8` |
| [`ChatRevealHit`](features/chat/ChatContainer.tsx.md#interface-ChatRevealHit) | interface | ×2 | ×2 | A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it. | `src/frontend/features/chat/ChatContainer.tsx:28-32` |
| [`ChatStore`](features/chat/chatStore.ts.md#interface-ChatStore) | interface | ×2 | ×2 |  | `src/frontend/features/chat/chatStore.ts:13-26` |
| [`FACTORY_HREF`](features/mobile/routes.ts.md#interface-FACTORY_HREF) | constant | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:12` |
| [`LazyDocumentEditor`](features/editor/LazyDocumentEditor.ts.md#interface-LazyDocumentEditor) | constant | ×2 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would put every document viewer and editor in the start page's… | `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` |
| [`WORKBENCH_HREF`](features/mobile/routes.ts.md#interface-WORKBENCH_HREF) | constant | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:10` |
| [`WorkbenchTabs`](features/mobile/workbench/WorkbenchTabs.tsx.md#interface-WorkbenchTabs) | function | ×2 | ×2 |  | `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:12-23` |
| [`newThreadSessionKey`](features/pi/PiTab.tsx.md#interface-newThreadSessionKey) | function | ×2 | ×3 | The composer key of the launcher in `repo`. | `src/frontend/features/pi/PiTab.tsx:117-119` |
| [`piDraftKey`](features/chat/composer/useComposerDraft.ts.md#interface-piDraftKey) | function | ×2 | ×3 | The draft key of Pi session `sessionKey`, also its chips' key. | `src/frontend/features/chat/composer/useComposerDraft.ts:45-47` |
| [`useCanvasView`](features/editor/canvas/useCanvasView.ts.md#interface-useCanvasView) | function | ×2 | ×2 | Own which canvas or architecture a tab's canvas mode shows; selecting one clears the other. | `src/frontend/features/editor/canvas/useCanvasView.ts:24-49` |
| [`AgentWindowContext`](features/pi/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×1 | ×2 |  | `src/frontend/features/pi/agentWindow.ts:10` |
| [`AmbientBackdrop`](features/ambient/AmbientBackdrop.tsx.md#interface-AmbientBackdrop) | function | ×1 | ×1 | The night ocean of `deepfocus-ambient` behind the whole app, in the theme's colors. | `src/frontend/features/ambient/AmbientBackdrop.tsx:46-53` |
| [`ArchitectureFileView`](features/mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | function | ×1 | ×1 | An architecture window's saved view, read-only, at full size. | `src/frontend/features/mobile/files/ArchitectureFileView.tsx:30-37` |
| [`ArchitectureFileView`](features/mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/ArchitectureFileView.tsx | `src/frontend/features/mobile/files/index.ts:2` |
| [`AttachMenuItem`](features/chat/composer/ChatInput.tsx.md#interface-AttachMenuItem) | interface | ×1 | ×1 |  | `src/frontend/features/chat/composer/ChatInput.tsx:77-81` |
| [`BranchProvider`](features/navigation/BranchContext.tsx.md#interface-BranchProvider) | function | ×1 | ×2 | Owns chat history list and branch metadata. | `src/frontend/features/navigation/BranchContext.tsx:42-106` |
| [`BrowserOnly`](features/mobile/ui.tsx.md#interface-BrowserOnly) | function | ×1 | ×2 | Renders `children` in the browser only. The phone's screens read this device's storage (drafts, last picks) and… | `src/frontend/features/mobile/ui.tsx:30-33` |
| [`CanvasCaptureContext`](features/editor/canvas/LazyCanvas.ts.md#interface-CanvasCaptureContext) | constant | ×1 | ×2 | Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not… | `src/frontend/features/editor/canvas/LazyCanvas.ts:7` |
| [`CanvasList`](features/mobile/canvas/CanvasList.tsx.md#interface-CanvasList) | function | ×1 | ×1 | Every global and project canvas, grouped by project. | `src/frontend/features/mobile/canvas/CanvasList.tsx:30-42` |
| [`CanvasViewer`](features/mobile/canvas/CanvasViewer.tsx.md#interface-CanvasViewer) | function | ×1 | ×1 | One canvas, read-only, fitted to the screen on first show. | `src/frontend/features/mobile/canvas/CanvasViewer.tsx:50-128` |
| [`CarriedDraft`](features/pi/PiTab.tsx.md#interface-CarriedDraft) | interface | ×1 | ×2 | What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store. | `src/frontend/features/pi/PiTab.tsx:65-74` |
| [`ChatContainer`](features/chat/ChatContainer.tsx.md#interface-ChatContainer) | function | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:137-346` |
| [`ChatContainerProps`](features/chat/ChatContainer.tsx.md#interface-ChatContainerProps) | interface | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:69-102` |
| [`ChatContextUsage`](features/chat/ContextUsage.tsx.md#interface-ChatContextUsage) | function | ×1 | ×1 | A chat's readout, `12.3k \| 1%`: the last turn's tokens against the selected model's context window, tokens only when it… | `src/frontend/features/chat/ContextUsage.tsx:23-42` |
| [`ChatConversation`](features/mobile/chat/ChatConversation.tsx.md#interface-ChatConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/ChatConversation.tsx:101-145` |
| [`ChatInputHandle`](features/chat/composer/ChatInput.tsx.md#interface-ChatInputHandle) | interface | ×1 | ×1 |  | `src/frontend/features/chat/composer/ChatInput.tsx:83-94` |
| [`ChatPicker`](features/chat/ChatPicker.tsx.md#interface-ChatPicker) | function | ×1 | ×1 | Panel over every chat of the login, opened by Alt+C in the active tab and docked under the top bar, the active tab's… | `src/frontend/features/chat/ChatPicker.tsx:68-71` |
| [`DiskFileScreen`](features/mobile/files/DiskFileScreen.tsx.md#interface-DiskFileScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/DiskFileScreen.tsx:19-37` |
| [`DocumentPicker`](features/editor/DocumentPicker.tsx.md#interface-DocumentPicker) | function | ×1 | ×1 | Searchable document list scoped to the project or all documents. Left arrow toggles scope. | `src/frontend/features/editor/DocumentPicker.tsx:21-70` |
| [`DocumentScreen`](features/mobile/workbench/DocumentScreen.tsx.md#interface-DocumentScreen) | function | ×1 | ×1 | One workbench document by its listed path (stored key or disk path). | `src/frontend/features/mobile/workbench/DocumentScreen.tsx:48-115` |
| [`EnabledToolsProvider`](features/chat/EnabledToolsContext.tsx.md#interface-EnabledToolsProvider) | function | ×1 | ×2 |  | `src/frontend/features/chat/EnabledToolsContext.tsx:70-111` |
| [`FactoryHome`](features/mobile/factory/FactoryHome.tsx.md#interface-FactoryHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/FactoryHome.tsx:65-74` |
| [`FilePanelProvider`](features/editor/FilePanel.tsx.md#interface-FilePanelProvider) | function | ×1 | ×2 | Own one tab's right file panel, which shares the width with the chat. | `src/frontend/features/editor/FilePanel.tsx:137-221` |
| [`FilePanelSlot`](features/editor/FilePanel.tsx.md#interface-FilePanelSlot) | function | ×1 | ×1 | The panel itself, placed right after the tab's main surface: the right `SidePanel`. | `src/frontend/features/editor/FilePanel.tsx:231-276` |
| [`FilePanelToggle`](features/editor/FilePanel.tsx.md#interface-FilePanelToggle) | function | ×1 | ×1 | Top bar toggle opening the collapsed or empty file panel. Expanded, the panel's own corner holds the toggle. | `src/frontend/features/editor/FilePanel.tsx:279-283` |
| [`FileViewer`](features/editor/FileViewer.tsx.md#interface-FileViewer) | function | ×1 | ×1 | File picker with fuzzy search, directory drill-down (ArrowRight in, ArrowLeft up) and the highlighted file previewed in… | `src/frontend/features/editor/FileViewer.tsx:93-180` |
| [`FilesHome`](features/mobile/files/FileBrowser.tsx.md#interface-FilesHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:83-100` |
| [`FolderScreen`](features/mobile/files/FileBrowser.tsx.md#interface-FolderScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:117-123` |
| [`HostPicker`](features/pi/HostPicker.tsx.md#interface-HostPicker) | function | ×1 | ×1 |  | `src/frontend/features/pi/HostPicker.tsx:17-19` |
| [`ITEM_KINDS`](features/navigation/itemKinds.ts.md#interface-ITEM_KINDS) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/itemKinds.ts:33-97` |
| [`LaunchHarness`](features/pi/PiTab.tsx.md#interface-LaunchHarness) | interface | ×1 | ×1 | The harness an empty chat's first message starts its session on, picked in the chat's bar. | `src/frontend/features/pi/PiTab.tsx:77-84` |
| [`LazyAgentWindow`](features/factory/LazyFactory.ts.md#interface-LazyAgentWindow) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:14-17` |
| [`LazyAnnotatedPdfViewer`](features/editor/pdf/LazyAnnotatedPdfViewer.ts.md#interface-LazyAnnotatedPdfViewer) | constant | ×1 | ×1 | Own module, like LazyPdfViewer: a static import would pull react-pdf and pdf.js into every importer's bundle. | `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` |
| [`LazyArchitectureWindow`](features/editor/architecture/LazyArchitectureWindow.ts.md#interface-LazyArchitectureWindow) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would pull React Flow, libavoid and the diagram surface into… | `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` |
| [`LazyCanvasWorkspace`](features/editor/canvas/LazyCanvas.ts.md#interface-LazyCanvasWorkspace) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would pull the canvas editor (ink, camera, attachments,… | `src/frontend/features/editor/canvas/LazyCanvas.ts:10-13` |
| [`LazyChangelogView`](features/factory/LazyFactory.ts.md#interface-LazyChangelogView) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:19-22` |
| [`LazyDiffViewer`](features/editor/diff/LazyDiffViewer.ts.md#interface-LazyDiffViewer) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surfaces in the start page's… | `src/frontend/features/editor/diff/LazyDiffViewer.ts:7-10` |
| [`LazyFactorySurface`](features/factory/LazyFactory.ts.md#interface-LazyFactorySurface) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the board, task view and dialogs in the start page's… | `src/frontend/features/factory/LazyFactory.ts:9-12` |
| [`LazyFileChat`](features/workbench/LazyWorkbench.ts.md#interface-LazyFileChat) | constant | ×1 | ×2 |  | `src/frontend/features/workbench/LazyWorkbench.ts:16-19` |
| [`LazyLatexWorkbench`](features/latex/LazyLatexWorkbench.ts.md#interface-LazyLatexWorkbench) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the LaTeX workbench in the start page's bundle. | `src/frontend/features/latex/LazyLatexWorkbench.ts:6-9` |
| [`LazyMachinesWindow`](features/settings/LazySettings.ts.md#interface-LazyMachinesWindow) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:21-24` |
| [`LazyMarkdownWorkbench`](features/workbench/LazyWorkbench.ts.md#interface-LazyMarkdownWorkbench) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the workbench kinds and the file chat in the start… | `src/frontend/features/workbench/LazyWorkbench.ts:6-9` |
| [`LazyNotebookWorkbench`](features/workbench/LazyWorkbench.ts.md#interface-LazyNotebookWorkbench) | constant | ×1 | ×1 |  | `src/frontend/features/workbench/LazyWorkbench.ts:11-14` |
| [`LazyPdfAssistant`](features/editor/pdf/LazyPdfAssistant.ts.md#interface-LazyPdfAssistant) | constant | ×1 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's… | `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` |
| [`LazyPiPackageGallery`](features/settings/LazySettings.ts.md#interface-LazyPiPackageGallery) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:16-19` |
| [`LazyPluginTab`](features/plugins/LazyPlugin.ts.md#interface-LazyPluginTab) | constant | ×1 | ×1 |  | `src/frontend/features/plugins/LazyPlugin.ts:6-9` |
| [`LazyProjectDashboard`](features/projects/LazyProjectDashboard.ts.md#interface-LazyProjectDashboard) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: the dashboard opens on demand, a static import would put it in the start… | `src/frontend/features/projects/LazyProjectDashboard.ts:6-9` |
| [`LazyPromptEditor`](features/settings/LazySettings.ts.md#interface-LazyPromptEditor) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: these open on demand, a static import would put them in the start page's… | `src/frontend/features/settings/LazySettings.ts:6-9` |
| [`LazySharedCanvas`](features/editor/canvas/LazyCanvas.ts.md#interface-LazySharedCanvas) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` |
| [`MarkdownFileView`](features/mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | function | ×1 | ×1 | A document at full width: rendered markdown, or the figure of a plot document. | `src/frontend/features/mobile/files/MarkdownFileView.tsx:51-59` |
| [`MarkdownFileView`](features/mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/MarkdownFileView.tsx | `src/frontend/features/mobile/files/index.ts:3` |
| [`MemoryViewer`](features/memory/MemoryViewer.tsx.md#interface-MemoryViewer) | function | ×1 | ×1 |  | `src/frontend/features/memory/MemoryViewer.tsx:12-15` |
| [`MemoryViewerProvider`](features/memory/MemoryViewerContext.tsx.md#interface-MemoryViewerProvider) | function | ×1 | ×2 | Owns whether the central memory window is open. | `src/frontend/features/memory/MemoryViewerContext.tsx:19-26` |
| [`MobileFileKind`](features/mobile/routes.ts.md#interface-MobileFileKind) | type | ×1 | ×3 |  | `src/frontend/features/mobile/routes.ts:6` |
| [`ModelDropdown`](features/settings/ModelDropdown.tsx.md#interface-ModelDropdown) | function | ×1 | ×3 |  | `src/frontend/features/settings/ModelDropdown.tsx:80-130` |
| [`NewSession`](features/mobile/new/NewSession.tsx.md#interface-NewSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/new/NewSession.tsx:66-96` |
| [`NewSessionKind`](features/mobile/routes.ts.md#interface-NewSessionKind) | type | ×1 | ×2 | What the new-session screen starts. | `src/frontend/features/mobile/routes.ts:16` |
| [`PdfFileView`](features/mobile/files/PdfFileView.tsx.md#interface-PdfFileView) | function | ×1 | ×1 | A PDF at phone width with pinch and button zoom. `documentKey` names the document when its `path` changes with its… | `src/frontend/features/mobile/files/PdfFileView.tsx:28-81` |
| [`PdfFileView`](features/mobile/files/PdfFileView.tsx.md#interface-PdfFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/PdfFileView.tsx | `src/frontend/features/mobile/files/index.ts:4` |
| [`PhoneOffer`](features/mobile/PhoneOffer.tsx.md#interface-PhoneOffer) | function | ×1 | ×1 | Banner offering the phone UI on phone-sized screens, until dismissed. | `src/frontend/features/mobile/PhoneOffer.tsx:26-51` |
| [`PiInsertion`](features/pi/PiComposer.tsx.md#interface-PiInsertion) | interface | ×1 | ×1 | Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from… | `src/frontend/features/pi/PiComposer.tsx:104-110` |
| [`PiSessionPicker`](features/pi/PiSessionPicker.tsx.md#interface-PiSessionPicker) | function | ×1 | ×1 | Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first,… | `src/frontend/features/pi/PiSessionPicker.tsx:171-295` |
| [`PiTab`](features/pi/PiTab.tsx.md#interface-PiTab) | function | ×1 | ×2 | A Pi tab: one agent thread in `view.repo`, laid out like a chat, with its controls in the tab's top bar `slots` where a… | `src/frontend/features/pi/PiTab.tsx:151-190` |
| [`PiThinkingSelector`](features/pi/PiTopBar.tsx.md#interface-PiThinkingSelector) | function | ×1 | ×1 | The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model… | `src/frontend/features/pi/PiTopBar.tsx:73-76` |
| [`PiWorkspacePicker`](features/pi/PiWorkspacePicker.tsx.md#interface-PiWorkspacePicker) | function | ×1 | ×1 | Dropdown that picks the directory a Pi session starts in, `None` is a plain chat. | `src/frontend/features/pi/PiWorkspacePicker.tsx:69-205` |
| [`ProjectScreen`](features/mobile/files/FileBrowser.tsx.md#interface-ProjectScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:153-177` |
| [`ProviderUsagePoll`](features/navigation/ProviderUsage.tsx.md#interface-ProviderUsagePoll) | function | ×1 | ×1 | Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it… | `src/frontend/features/navigation/ProviderUsage.tsx:83-87` |
| [`RawFileView`](features/editor/RawFileView.tsx.md#interface-RawFileView) | function | ×1 | ×1 | Image and PDF render from the raw file URL, the way the file finder previews them. | `src/frontend/features/editor/RawFileView.tsx:12-22` |
| [`ReasoningSelector`](features/settings/ReasoningSelector.tsx.md#interface-ReasoningSelector) | function | ×1 | ×1 |  | `src/frontend/features/settings/ReasoningSelector.tsx:49-65` |
| [`ServerAddressPrompt`](features/settings/ServerAddress.tsx.md#interface-ServerAddressPrompt) | function | ×1 | ×1 | Full-window prompt for the server address, shown by the desktop app before it reaches any backend. | `src/frontend/features/settings/ServerAddress.tsx:54-67` |
| [`SessionsScreen`](features/mobile/sessions/SessionsScreen.tsx.md#interface-SessionsScreen) | function | ×1 | ×1 | Agent sessions and chats under their groups, newest first in each, searchable across both and narrowed by kind and… | `src/frontend/features/mobile/sessions/SessionsScreen.tsx:115-172` |
| [`SettingsMenu`](features/settings/SettingsMenu.tsx.md#interface-SettingsMenu) | function | ×1 | ×1 |  | `src/frontend/features/settings/SettingsMenu.tsx:76-304` |
| [`ShareButton`](features/sharing/ShareButton.tsx.md#interface-ShareButton) | function | ×1 | ×1 | Opens the share panel of one resource: create, copy, replace or revoke its link. `className` matches the trigger to its… | `src/frontend/features/sharing/ShareButton.tsx:20-26` |
| [`ShellTerminals`](features/editor/ShellTerminal.tsx.md#interface-ShellTerminals) | function | ×1 | ×1 | Floating login shells on the backend host, one per tab, for logins with host access on a platform that hosts a terminal. | `src/frontend/features/editor/ShellTerminal.tsx:231-273` |
| [`Sidebar`](features/navigation/Sidebar.tsx.md#interface-Sidebar) | function | ×1 | ×1 |  | `src/frontend/features/navigation/Sidebar.tsx:35-59` |
| [`SidebarProvider`](features/navigation/SidebarContext.tsx.md#interface-SidebarProvider) | function | ×1 | ×2 | Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device. | `src/frontend/features/navigation/SidebarContext.tsx:18-30` |
| [`TabManager`](features/navigation/TabManager.tsx.md#interface-TabManager) | function | ×1 | ×2 |  | `src/frontend/features/navigation/TabManager.tsx:139-367` |
| [`TabManagerHandle`](features/navigation/TabManager.tsx.md#interface-TabManagerHandle) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/TabManager.tsx:30-42` |
| [`TabPicker`](features/navigation/TabPicker.tsx.md#interface-TabPicker) | function | ×1 | ×1 | Picker over every open tab, opened by Space: most recently active first, the highlight starting on the tab in front,… | `src/frontend/features/navigation/TabPicker.tsx:103-191` |
| [`TaskScreen`](features/mobile/factory/TaskScreen.tsx.md#interface-TaskScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/TaskScreen.tsx:37-103` |
| [`ThemeToggle`](features/settings/ThemeToggle.tsx.md#interface-ThemeToggle) | function | ×1 | ×4 |  | `src/frontend/features/settings/ThemeToggle.tsx:10-32` |
| [`ThreadScreen`](features/mobile/thread/ThreadScreen.tsx.md#interface-ThreadScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadScreen.tsx:42-96` |
| [`TopBar`](features/navigation/TopBar.tsx.md#interface-TopBar) | function | ×1 | ×1 | Single-row app toolbar floating over the workspace, so content scrolls on underneath it. | `src/frontend/features/navigation/TopBar.tsx:161-186` |
| [`TopBarPill`](features/navigation/TopBar.tsx.md#interface-TopBarPill) | function | ×1 | ×19 | Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a… | `src/frontend/features/navigation/TopBar.tsx:191-195` |
| [`TopBarSlot`](features/navigation/TopBarSlots.tsx.md#interface-TopBarSlot) | function | ×1 | ×22 | Registers the element `children` puts `ref` on as the `name` slot of the nearest provider. | `src/frontend/features/navigation/TopBarSlots.tsx:31-35` |
| [`TopBarSlotProvider`](features/navigation/TopBarSlots.tsx.md#interface-TopBarSlotProvider) | function | ×1 | ×4 | A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer… | `src/frontend/features/navigation/TopBarSlots.tsx:20-28` |
| [`TopBarTransparent`](features/navigation/TopBar.tsx.md#interface-TopBarTransparent) | function | ×1 | ×11 | Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot.… | `src/frontend/features/navigation/TopBar.tsx:198-200` |
| [`UPLOAD_RUNNING`](features/pi/PiTab.tsx.md#interface-UPLOAD_RUNNING) | constant | ×1 | ×1 | Why a folder is not switched yet: the composer that uploads goes with the old one. | `src/frontend/features/pi/PiTab.tsx:62` |
| [`WaveScreen`](features/mobile/factory/WaveScreen.tsx.md#interface-WaveScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/WaveScreen.tsx:39-99` |
| [`WorkbenchList`](features/mobile/workbench/WorkbenchList.tsx.md#interface-WorkbenchList) | function | ×1 | ×1 | Every active project's workbench documents and the LaTeX in its linked folder, grouped by project. | `src/frontend/features/mobile/workbench/WorkbenchList.tsx:60-82` |
| [`appendComposerDraft`](features/chat/composer/useComposerDraft.ts.md#interface-appendComposerDraft) | function | ×1 | ×1 | Put `text` behind the draft of `draftKey`. | `src/frontend/features/chat/composer/useComposerDraft.ts:56-59` |
| [`canvasName`](features/mobile/canvas/CanvasList.tsx.md#interface-canvasName) | function | ×1 | ×1 | A canvas's name as listed: its display name without the `.canvas` extension. | `src/frontend/features/mobile/canvas/CanvasList.tsx:24-27` |
| [`chatUnsaved`](features/chat/useChatTurns.ts.md#interface-chatUnsaved) | constant | ×1 | ×1 | What the reader is told when saving the chat to its file failed. | `src/frontend/features/chat/useChatTurns.ts:67` |
| [`createChatStore`](features/chat/chatStore.ts.md#interface-createChatStore) | function | ×1 | ×1 | A chat's messages and usage, and the one assistant reply streaming into them at a time. | `src/frontend/features/chat/chatStore.ts:37-104` |
| [`effectiveReasoningEffort`](features/settings/ReasoningSelector.tsx.md#interface-effectiveReasoningEffort) | function | ×1 | ×1 | Effort actually used for the model, derived so the stored choice survives model switches. | `src/frontend/features/settings/ReasoningSelector.tsx:42-47` |
| [`forgetComposerDraft`](features/chat/composer/useComposerDraft.ts.md#interface-forgetComposerDraft) | function | ×1 | ×1 | Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed. | `src/frontend/features/chat/composer/useComposerDraft.ts:50-53` |
| [`imagesAmong`](features/pi/PiComposer.tsx.md#interface-imagesAmong) | function | ×1 | ×2 |  | `src/frontend/features/pi/PiComposer.tsx:69-71` |
| [`liveReferencePaths`](features/chat/attachments.ts.md#interface-liveReferencePaths) | function | ×1 | ×1 | Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its… | `src/frontend/features/chat/attachments.ts:167-169` |
| [`moveComposerDraft`](features/chat/composer/useComposerDraft.ts.md#interface-moveComposerDraft) | function | ×1 | ×1 | Move the unsent text and chips of `from` behind those of `to`, e.g. when a new chat gets its file. | `src/frontend/features/chat/composer/useComposerDraft.ts:62-68` |
| [`newChatDraftKey`](features/chat/composer/useComposerDraft.ts.md#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like… | `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` |
| [`nextTab`](features/navigation/tabs.ts.md#interface-nextTab) | function | ×1 | ×2 | A fresh chat tab with `config` over the default tab config. | `src/frontend/features/navigation/tabs.ts:13-15` |
| [`normalizeMessageAttachments`](features/chat/attachments.ts.md#interface-normalizeMessageAttachments) | function | ×1 | ×1 |  | `src/frontend/features/chat/attachments.ts:72-75` |
| [`parsePresentQuery`](features/latex/present/presentParams.ts.md#interface-parsePresentQuery) | function | ×1 | ×1 | The presentation window a `/present` query string describes, null when it is incomplete. | `src/frontend/features/latex/present/presentParams.ts:23-30` |
| [`startPiNotifications`](features/pi/notifications.ts.md#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the runs of the user's threads; returns the stop. | `src/frontend/features/pi/notifications.ts:76-120` |
| [`tabDraftKey`](features/chat/composer/useComposerDraft.ts.md#interface-tabDraftKey) | function | ×1 | ×1 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/chat/composer/useComposerDraft.ts:40-42` |
| [`tabShowingItem`](features/navigation/tabs.ts.md#interface-tabShowingItem) | function | ×1 | ×1 | The tab already showing file, plugin or Pi thread `item`, the active one first: opening it again switches there instead… | `src/frontend/features/navigation/tabs.ts:96-103` |
| [`useBranchActions`](features/navigation/BranchContext.tsx.md#interface-useBranchActions) | function | ×1 | ×1 |  | `src/frontend/features/navigation/BranchContext.tsx:112-114` |
| [`useCanvasDocument`](features/mobile/canvas/useCanvasDocument.ts.md#interface-useCanvasDocument) | function | ×1 | ×1 | Canvas `canvasKey` as stored now, null until loaded; mount it once per key. | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:25-66` |
| [`useChatConfig`](features/chat/useChatConfig.ts.md#interface-useChatConfig) | function | ×1 | ×1 | The model and prompt config every tab shares. | `src/frontend/features/chat/useChatConfig.ts:22-26` |
| [`useChatPersistence`](features/chat/useChatPersistence.ts.md#interface-useChatPersistence) | function | ×1 | ×1 | Save a tab's chat: explicit save-as, quick save, and autosaves once it has a history file. | `src/frontend/features/chat/useChatPersistence.ts:49-182` |
| [`useChatSession`](features/mobile/chat/useChatSession.ts.md#interface-useChatSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:82-206` |
| [`useChatTurns`](features/chat/useChatTurns.ts.md#interface-useChatTurns) | function | ×1 | ×1 | Send and edit chat turns: attachment intake, tool artifacts, autosave, pair edit, and undoable attachment removal. | `src/frontend/features/chat/useChatTurns.ts:80-294` |
| [`useEnabledTools`](features/chat/EnabledToolsContext.tsx.md#interface-useEnabledTools) | function | ×1 | ×1 | The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's: a toggle stays in its chat. | `src/frontend/features/chat/EnabledToolsContext.tsx:40-53` |
| [`useFilePicker`](features/chat/useFilePicker.ts.md#interface-useFilePicker) | function | ×1 | ×1 | Own the mounted-file picker: the root file listing, standalone opening in an empty chat, and staging on the composer… | `src/frontend/features/chat/useFilePicker.ts:21-71` |
| [`useHarnessModelPicking`](features/pi/PiTopBar.tsx.md#interface-useHarnessModelPicking) | function | ×1 | ×1 | What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a… | `src/frontend/features/pi/PiTopBar.tsx:149-172` |
| [`useKernelShutdown`](features/notebook/useKernelShutdown.ts.md#interface-useKernelShutdown) | function | ×1 | ×1 | Shut the kernel of a notebook down when its last tab lets go of it: the tab closed, the file was deleted or the tab… | `src/frontend/features/notebook/useKernelShutdown.ts:14-18` |
| [`useLaunchHarness`](features/pi/PiTab.tsx.md#interface-useLaunchHarness) | function | ×1 | ×1 | The harness and model a new thread starts on, picked in the model dropdown's Manage models. | `src/frontend/features/pi/PiTab.tsx:95-114` |
| [`usePreparedWorkbench`](features/workbench/usePreparedWorkbench.ts.md#interface-usePreparedWorkbench) | function | ×1 | ×1 | Get the workbench item at `path` ready before it mounts: a stored document moves to disk, its new path goes to… | `src/frontend/features/workbench/usePreparedWorkbench.ts:39-76` |
| [`useProjectDocuments`](features/chat/useProjectDocuments.ts.md#interface-useProjectDocuments) | function | ×1 | ×1 | Own the document picker: project and global lists, selection into chat attachments, and the Alt+X shortcut. | `src/frontend/features/chat/useProjectDocuments.ts:22-111` |
| [`useReasoningLevels`](features/settings/ReasoningSelector.tsx.md#interface-useReasoningLevels) | function | ×1 | ×1 | Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading. | `src/frontend/features/settings/ReasoningSelector.tsx:32-34` |
| [`useSharedResource`](features/sharing/useSharedResource.ts.md#interface-useSharedResource) | function | ×1 | ×1 | `resource` is undefined while loading or after a failed load, null for a link that opens nothing. | `src/frontend/features/sharing/useSharedResource.ts:9-13` |
| [`useSidebar`](features/navigation/SidebarContext.tsx.md#interface-useSidebar) | function | ×1 | ×1 |  | `src/frontend/features/navigation/SidebarContext.tsx:32-34` |
| [`useTopBarSlot`](features/navigation/TopBarSlots.tsx.md#interface-useTopBarSlot) | function | ×1 | ×3 | The element registered as the `name` slot, null while none is mounted. | `src/frontend/features/navigation/TopBarSlots.tsx:38-40` |

**`MobileScreen`** · `src/frontend/features/mobile/MobileScreen.tsx:51-94` · function · ×9 files · ×22 uses

```tsx
export function MobileScreen({ title, subtitle, onTitle, back, actions, children }: MobileScreenProps)
```

One phone page: header, a self-scrolling body, and the channel nav when it has no back link.

**`ChatReveal`** · `src/frontend/features/chat/ChatContainer.tsx:38-43` · interface · ×4 files · ×4 uses

```tsx
export interface ChatReveal
```

Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires it for the same index.
With a `hit` it scrolls to the match and paints the query's matches until a reveal without one, or another chat.

**`CANVASES_HREF`** · `src/frontend/features/mobile/routes.ts:9` · constant · ×3 files · ×4 uses

```ts
export const CANVASES_HREF
```

**`EmptyNote`** · `src/frontend/features/mobile/ui.tsx:197-199` · function · ×3 files · ×6 uses

```tsx
export function EmptyNote({ children }: { children: ReactNode })
```

**`SESSIONS_HREF`** · `src/frontend/features/mobile/routes.ts:8` · constant · ×3 files · ×4 uses

```ts
export const SESSIONS_HREF
```

**`ChatRevealHit`** · `src/frontend/features/chat/ChatContainer.tsx:28-32` · interface · ×2 files · ×2 uses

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

**`LazyDocumentEditor`** · `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` · constant · ×2 files · ×2 uses

```ts
export const LazyDocumentEditor
```

Own module, like LazyAnnotatedPdfViewer: a static import would put every document viewer and editor in the start page's bundle.

**`WORKBENCH_HREF`** · `src/frontend/features/mobile/routes.ts:10` · constant · ×2 files · ×2 uses

```ts
export const WORKBENCH_HREF
```

**`WorkbenchTabs`** · `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:12-23` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchTabs({ current }: { current: string })
```

**`newThreadSessionKey`** · `src/frontend/features/pi/PiTab.tsx:117-119` · function · ×2 files · ×3 uses

```tsx
export function newThreadSessionKey(repo: string): string
```

The composer key of the launcher in `repo`.

**`piDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:45-47` · function · ×2 files · ×3 uses

```ts
export function piDraftKey(sessionKey: string): string
```

The draft key of Pi session `sessionKey`, also its chips' key.

**`useCanvasView`** · `src/frontend/features/editor/canvas/useCanvasView.ts:24-49` · function · ×2 files · ×2 uses

```ts
export function useCanvasView(): CanvasViewState
```

Own which canvas or architecture a tab's canvas mode shows; selecting one clears the other.

**`AgentWindowContext`** · `src/frontend/features/pi/agentWindow.ts:10` · constant · ×1 files · ×2 uses

```ts
export const AgentWindowContext
```

**`AmbientBackdrop`** · `src/frontend/features/ambient/AmbientBackdrop.tsx:46-53` · function · ×1 files · ×1 uses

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

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/ArchitectureFileView.tsx:30-37` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureFileView({ path }: { path: string })
```

An architecture window's saved view, read-only, at full size.

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](features/mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView)

**`AttachMenuItem`** · `src/frontend/features/chat/composer/ChatInput.tsx:77-81` · interface · ×1 files · ×1 uses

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

**`BrowserOnly`** · `src/frontend/features/mobile/ui.tsx:30-33` · function · ×1 files · ×2 uses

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

**`CanvasList`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:30-42` · function · ×1 files · ×1 uses

```tsx
export function CanvasList()
```

Every global and project canvas, grouped by project.

**`CanvasViewer`** · `src/frontend/features/mobile/canvas/CanvasViewer.tsx:50-128` · function · ×1 files · ×1 uses

```tsx
export function CanvasViewer({ document }: { document: CanvasDocument })
```

One canvas, read-only, fitted to the screen on first show.

**`CarriedDraft`** · `src/frontend/features/pi/PiTab.tsx:65-74` · interface · ×1 files · ×2 uses

```tsx
export interface CarriedDraft
```

What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store.

**`ChatContainer`** · `src/frontend/features/chat/ChatContainer.tsx:137-346` · function · ×1 files · ×1 uses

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
  onChatColumnChange,
}: ChatContainerProps)
```

**`ChatContainerProps`** · `src/frontend/features/chat/ChatContainer.tsx:69-102` · interface · ×1 files · ×1 uses

```tsx
export interface ChatContainerProps
```

**`ChatContextUsage`** · `src/frontend/features/chat/ContextUsage.tsx:23-42` · function · ×1 files · ×1 uses

```tsx
export function ChatContextUsage({ chat, model }: { chat: ChatStore; model: string })
```

A chat's readout, `12.3k | 1%`: the last turn's tokens against the selected model's context window, tokens only when it is unknown. Hidden before the first turn. Styled like the model chip's label.

**`ChatConversation`** · `src/frontend/features/mobile/chat/ChatConversation.tsx:101-145` · function · ×1 files · ×1 uses

```tsx
export function ChatConversation({ session }: { session: ChatSession })
```

**`ChatInputHandle`** · `src/frontend/features/chat/composer/ChatInput.tsx:83-94` · interface · ×1 files · ×1 uses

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

**`DiskFileScreen`** · `src/frontend/features/mobile/files/DiskFileScreen.tsx:19-37` · function · ×1 files · ×1 uses

```tsx
export function DiskFileScreen({ path }: { path: string })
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

Searchable document list scoped to the project or all documents. Left arrow toggles scope.

**`DocumentScreen`** · `src/frontend/features/mobile/workbench/DocumentScreen.tsx:48-115` · function · ×1 files · ×1 uses

```tsx
export function DocumentScreen({ listedPath }: { listedPath: string })
```

One workbench document by its listed path (stored key or disk path).

**`EnabledToolsProvider`** · `src/frontend/features/chat/EnabledToolsContext.tsx:70-111` · function · ×1 files · ×2 uses

```tsx
export function EnabledToolsProvider({ children }: { children: ReactNode })
```

**`FactoryHome`** · `src/frontend/features/mobile/factory/FactoryHome.tsx:65-74` · function · ×1 files · ×1 uses

```tsx
export function FactoryHome()
```

**`FilePanelProvider`** · `src/frontend/features/editor/FilePanel.tsx:137-221` · function · ×1 files · ×2 uses

```tsx
export function FilePanelProvider({ children }: { children: ReactNode })
```

Own one tab's right file panel, which shares the width with the chat.

- One `FilePanel` shows at a time, opening another closes the shown one
- Each `PinnedPanel` adds a tab before it, the header then switches between them
- `openFile` shows a file root path, e.g. a file link in a Pi answer. With Neovim a text file opened while one is shown becomes another buffer of its session
- Collapsing hides the panel and keeps its content (Neovim keeps running), opening something expands it

**`FilePanelSlot`** · `src/frontend/features/editor/FilePanel.tsx:231-276` · function · ×1 files · ×1 uses

```tsx
export function FilePanelSlot()
```

The panel itself, placed right after the tab's main surface: the right `SidePanel`.

- Opens at the share of the width the two share last dragged on this device (half at first), never wider than the drag limit
- Closed or collapsed it eases shut and stays mounted, so the slot keeps its portal content
- The owner's slot comes before the pinned tabs': while a pinned tab shows, only the owner's header stays in it
- Without an owner the header is the slot's own, so a button in it keeps the focus while the tabs change

**`FilePanelToggle`** · `src/frontend/features/editor/FilePanel.tsx:279-283` · function · ×1 files · ×1 uses

```tsx
export function FilePanelToggle()
```

Top bar toggle opening the collapsed or empty file panel. Expanded, the panel's own corner holds the toggle.

**`FileViewer`** · `src/frontend/features/editor/FileViewer.tsx:93-180` · function · ×1 files · ×1 uses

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
}: FileViewerProps)
```

File picker with fuzzy search, directory drill-down (ArrowRight in, ArrowLeft up) and the highlighted file previewed in the picker's window.

**`FilesHome`** · `src/frontend/features/mobile/files/FileBrowser.tsx:83-100` · function · ×1 files · ×1 uses

```tsx
export function FilesHome()
```

**`FolderScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:117-123` · function · ×1 files · ×1 uses

```tsx
export function FolderScreen({ path }: { path: string })
```

**`HostPicker`** · `src/frontend/features/pi/HostPicker.tsx:17-19` · function · ×1 files · ×1 uses

```tsx
export function HostPicker(props: HostPickerProps)
```

**`ITEM_KINDS`** · `src/frontend/features/navigation/itemKinds.ts:33-97` · constant · ×1 files · ×1 uses

```ts
export const ITEM_KINDS: Record<WorkspaceItem["kind"], ItemKind>
```

**`LaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:77-84` · interface · ×1 files · ×1 uses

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

**`LazyCanvasWorkspace`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:10-13` · constant · ×1 files · ×1 uses

```ts
export const LazyCanvasWorkspace
```

Own module, like LazyAnnotatedPdfViewer: a static import would pull the canvas editor (ink, camera, attachments, mutation sync) into every importer's bundle.

**`LazyChangelogView`** · `src/frontend/features/factory/LazyFactory.ts:19-22` · constant · ×1 files · ×1 uses

```ts
export const LazyChangelogView
```

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:7-10` · constant · ×1 files · ×1 uses

```ts
export const LazyDiffViewer
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surfaces in the start page's bundle.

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

**`LazyMachinesWindow`** · `src/frontend/features/settings/LazySettings.ts:21-24` · constant · ×1 files · ×1 uses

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

**`LazyPiPackageGallery`** · `src/frontend/features/settings/LazySettings.ts:16-19` · constant · ×1 files · ×1 uses

```ts
export const LazyPiPackageGallery
```

**`LazyPluginTab`** · `src/frontend/features/plugins/LazyPlugin.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyPluginTab
```

**`LazyProjectDashboard`** · `src/frontend/features/projects/LazyProjectDashboard.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyProjectDashboard
```

Own module, like LazyAnnotatedPdfViewer: the dashboard opens on demand, a static import would put it in the start page's bundle.

**`LazyPromptEditor`** · `src/frontend/features/settings/LazySettings.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyPromptEditor
```

Own module, like LazyAnnotatedPdfViewer: these open on demand, a static import would put them in the start page's bundle.

**`LazySharedCanvas`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` · constant · ×1 files · ×1 uses

```ts
export const LazySharedCanvas
```

**`MarkdownFileView`** · `src/frontend/features/mobile/files/MarkdownFileView.tsx:51-59` · function · ×1 files · ×1 uses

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

**`ModelDropdown`** · `src/frontend/features/settings/ModelDropdown.tsx:80-130` · function · ×1 files · ×3 uses

```tsx
export function ModelDropdown({ models, pickModels, loadError, selectedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, placement = "above", chatColumn, settingsView, harnessChoice }: ModelDropdownProps)
```

**`NewSession`** · `src/frontend/features/mobile/new/NewSession.tsx:66-96` · function · ×1 files · ×1 uses

```tsx
export function NewSession({ kind: firstKind, repo, text }: NewSessionProps)
```

**`NewSessionKind`** · `src/frontend/features/mobile/routes.ts:16` · type · ×1 files · ×2 uses

```ts
export type NewSessionKind
```

What the new-session screen starts.

**`PdfFileView`** · `src/frontend/features/mobile/files/PdfFileView.tsx:28-81` · function · ×1 files · ×1 uses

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

**`PiInsertion`** · `src/frontend/features/pi/PiComposer.tsx:104-110` · interface · ×1 files · ×1 uses

```tsx
export interface PiInsertion
```

Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from the next.

- `text` with a `label` is staged as a composer chip, without one it is appended to the draft
- `files` are attached like pasted files, images go to Pi as image blocks, videos are mentioned like pasted ones
- `attachments` are stored already and become chips as they are

**`PiSessionPicker`** · `src/frontend/features/pi/PiSessionPicker.tsx:171-295` · function · ×1 files · ×1 uses

```tsx
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first, the front tab's thread highlighted; a hovered session previews its transcript.

- Tab / Shift+Tab cycles the project filter: All, then projects (repositories) by last use
- Typing filters by title and directory and searches the threads' transcripts, matches show their snippet
- A content match lists the thread's hits, picking one opens the thread at that hit (`focusThreadSearchHit`)
- Picking a session opens it, or switches to the tab already showing it
- Delete at the search's end arms the highlighted row: Delete again deletes it, `a` archives it, any other key disarms. The front tab showing it falls back to the start page, the picker stays open
- The last Tab stop, Archive, lists the archived sessions; picking one restores it (back to the other stops) and opens it

**`PiTab`** · `src/frontend/features/pi/PiTab.tsx:151-190` · function · ×1 files · ×2 uses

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

**`PiThinkingSelector`** · `src/frontend/features/pi/PiTopBar.tsx:73-76` · function · ×1 files · ×1 uses

```tsx
export function PiThinkingSelector({ controls }: { controls: PiModelControls })
```

The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model pills beside it.
Nothing for a model without reasoning (`["off"]`).

**`PiWorkspacePicker`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:69-205` · function · ×1 files · ×1 uses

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

**`ProjectScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:153-177` · function · ×1 files · ×1 uses

```tsx
export function ProjectScreen({ slug }: { slug: string })
```

**`ProviderUsagePoll`** · `src/frontend/features/navigation/ProviderUsage.tsx:83-87` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsagePoll()
```

Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it once.

**`RawFileView`** · `src/frontend/features/editor/RawFileView.tsx:12-22` · function · ×1 files · ×1 uses

```tsx
export function RawFileView({ path, kind }: { path: string; kind: "image" | "pdf" })
```

Image and PDF render from the raw file URL, the way the file finder previews them.

**`ReasoningSelector`** · `src/frontend/features/settings/ReasoningSelector.tsx:49-65` · function · ×1 files · ×1 uses

```tsx
export function ReasoningSelector({ levels, reasoningEffort, onReasoningChange, placement = "above" }: ReasoningSelectorProps)
```

**`ServerAddressPrompt`** · `src/frontend/features/settings/ServerAddress.tsx:54-67` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressPrompt()
```

Full-window prompt for the server address, shown by the desktop app before it reaches any backend.

**`SessionsScreen`** · `src/frontend/features/mobile/sessions/SessionsScreen.tsx:115-172` · function · ×1 files · ×1 uses

```tsx
export function SessionsScreen()
```

Agent sessions and chats under their groups, newest first in each, searchable across both and narrowed by kind and project.

**`SettingsMenu`** · `src/frontend/features/settings/SettingsMenu.tsx:76-304` · function · ×1 files · ×1 uses

```tsx
export function SettingsMenu({
  prompts,
  config,
  onConfigChange,
  onEditPrompts,
  onOpenPackages,
  onOpenMachines,
  models,
  researchEnabled,
  searchEnabled,
}: SettingsMenuProps)
```

**`ShareButton`** · `src/frontend/features/sharing/ShareButton.tsx:20-26` · function · ×1 files · ×1 uses

```tsx
export function ShareButton({ target, className }: { target: ShareTarget; className?: string })
```

Opens the share panel of one resource: create, copy, replace or revoke its link. `className` matches the trigger to its neighbors.

**`ShellTerminals`** · `src/frontend/features/editor/ShellTerminal.tsx:231-273` · function · ×1 files · ×1 uses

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

**`Sidebar`** · `src/frontend/features/navigation/Sidebar.tsx:35-59` · function · ×1 files · ×1 uses

```tsx
export function Sidebar(props: SidebarBodyProps)
```

**`SidebarProvider`** · `src/frontend/features/navigation/SidebarContext.tsx:18-30` · function · ×1 files · ×2 uses

```tsx
export function SidebarProvider({ children }: { children: ReactNode })
```

Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device.

**`TabManager`** · `src/frontend/features/navigation/TabManager.tsx:139-367` · function · ×1 files · ×2 uses

```tsx
export function TabManager({ children, chrome, onTabsChange, onActiveTabChange, defaultConfig = DEFAULT_TAB_CONFIG, ref }: TabManagerProps)
```

**`TabManagerHandle`** · `src/frontend/features/navigation/TabManager.tsx:30-42` · interface · ×1 files · ×1 uses

```tsx
export interface TabManagerHandle
```

**`TabPicker`** · `src/frontend/features/navigation/TabPicker.tsx:103-191` · function · ×1 files · ×1 uses

```tsx
export function TabPicker()
```

Picker over every open tab, opened by Space: most recently active first, the highlight starting on the tab in front, the highlighted background tab shown live in the preview window. Closing the front tab leaves the start page in its place and keeps the picker open.

**`TaskScreen`** · `src/frontend/features/mobile/factory/TaskScreen.tsx:37-103` · function · ×1 files · ×1 uses

```tsx
export function TaskScreen({ repo, taskId }: { repo: string; taskId: string })
```

**`ThemeToggle`** · `src/frontend/features/settings/ThemeToggle.tsx:10-32` · function · ×1 files · ×4 uses

```tsx
export function ThemeToggle()
```

**`ThreadScreen`** · `src/frontend/features/mobile/thread/ThreadScreen.tsx:42-96` · function · ×1 files · ×1 uses

```tsx
export function ThreadScreen({ threadId }: { threadId: string })
```

**`TopBar`** · `src/frontend/features/navigation/TopBar.tsx:161-186` · function · ×1 files · ×1 uses

```tsx
export function TopBar({ left, center, right, raised = false, adaptive = false, onFit }: {
  left?: ReactNode
  center?: ReactNode
  right?: ReactNode
  raised?: boolean
  adaptive?: boolean
  onFit?: (fit: TopBarFit) => void
})
```

Single-row app toolbar floating over the workspace, so content scrolls on underneath it.

Wrap every control in one of two containers:
- `TopBarPill` -> solid page-colored pill, for selectors and readouts (model, reasoning, tokens)
- `TopBarTransparent` -> no backing, for icon toggles (sidebar expanders, wide mode)

Examples
--------
>>> <TopBar
...   left={<>
...     <TopBarTransparent>{sidebarToggle}</TopBarTransparent>
...     <TopBarPill><ModelDropdown … /></TopBarPill>
...   </>}
...   right={<TopBarPill><ChatContextUsage … /></TopBarPill>}
... />

`center` sits in the middle of the bar between two equal side columns, so it stays centered and the left and right items
keep their places. Only when a side outgrows its half does the middle move over, nothing ever overlaps.

`adaptive` (a conversation's bar) fits the bar against the cards under it, see `TopBarFit`, and reports it to `onFit`:
1. Nothing covers the column: the bar floats as it is.
2. Names would: the model name and the context collapse and the pills get a brighter fill (`data-fit="compact"`).
3. Even collapsed they would: the bar keeps only its pills, in full and without a card behind them (`data-fit="card"`).
   The surface below starts under the bar and the column clips its cards there with an edge rounded like their corners, so nothing scrolls under the controls.

**`TopBarPill`** · `src/frontend/features/navigation/TopBar.tsx:191-195` · function · ×1 files · ×19 uses

```tsx
export function TopBarPill({ children, ref }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; raised?: boolean })
```

Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a portal slot.

**`TopBarSlot`** · `src/frontend/features/navigation/TopBarSlots.tsx:31-35` · function · ×1 files · ×22 uses

```tsx
export function TopBarSlot({ name, children }: { name: TopBarSlotName; children: (ref: RefCallback<HTMLElement>) => ReactNode })
```

Registers the element `children` puts `ref` on as the `name` slot of the nearest provider.

**`TopBarSlotProvider`** · `src/frontend/features/navigation/TopBarSlots.tsx:20-28` · function · ×1 files · ×4 uses

```tsx
export function TopBarSlotProvider({ children }: { children: ReactNode })
```

A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer ones.

**`TopBarTransparent`** · `src/frontend/features/navigation/TopBar.tsx:198-200` · function · ×1 files · ×11 uses

```tsx
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean })
```

Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot. `fitIgnore` marks one that is invisible until hovered, so `TopBar` does not count its room.

**`UPLOAD_RUNNING`** · `src/frontend/features/pi/PiTab.tsx:62` · constant · ×1 files · ×1 uses

```tsx
export const UPLOAD_RUNNING
```

Why a folder is not switched yet: the composer that uploads goes with the old one.

**`WaveScreen`** · `src/frontend/features/mobile/factory/WaveScreen.tsx:39-99` · function · ×1 files · ×1 uses

```tsx
export function WaveScreen({ repo, waveId }: { repo: string; waveId: string })
```

**`WorkbenchList`** · `src/frontend/features/mobile/workbench/WorkbenchList.tsx:60-82` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchList()
```

Every active project's workbench documents and the LaTeX in its linked folder, grouped by project.

**`appendComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:56-59` · function · ×1 files · ×1 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

Put `text` behind the draft of `draftKey`.

**`canvasName`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:24-27` · function · ×1 files · ×1 uses

```tsx
export function canvasName(nameOrPath: string): string
```

A canvas's name as listed: its display name without the `.canvas` extension.

**`chatUnsaved`** · `src/frontend/features/chat/useChatTurns.ts:67` · constant · ×1 files · ×1 uses

```ts
export const chatUnsaved
```

What the reader is told when saving the chat to its file failed.

**`createChatStore`** · `src/frontend/features/chat/chatStore.ts:37-104` · function · ×1 files · ×1 uses

```ts
export function createChatStore(): ChatStore
```

A chat's messages and usage, and the one assistant reply streaming into them at a time.

**`effectiveReasoningEffort`** · `src/frontend/features/settings/ReasoningSelector.tsx:42-47` · function · ×1 files · ×1 uses

```tsx
export function effectiveReasoningEffort(levels: string[] | undefined, storedEffort: string): string
```

Effort actually used for the model, derived so the stored choice survives model switches.

 - Model can't reason -> `none`, stored effort untouched for the next reasoning model
 - Level the model lacks -> `medium` if offered, else the next higher offered level, else the next lower one
 - Levels still loading -> stored effort, the backend drops unsupported params

**`forgetComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:50-53` · function · ×1 files · ×1 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed.

**`imagesAmong`** · `src/frontend/features/pi/PiComposer.tsx:69-71` · function · ×1 files · ×2 uses

```tsx
export function imagesAmong(attachments: Attachment[]): Attachment[]
```

**`liveReferencePaths`** · `src/frontend/features/chat/attachments.ts:167-169` · function · ×1 files · ×1 uses

```ts
export function liveReferencePaths(attachments: Attachment[]): string[]
```

Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its last known text.

**`moveComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:62-68` · function · ×1 files · ×1 uses

```ts
export function moveComposerDraft(from: string, to: string): void
```

Move the unsent text and chips of `from` behind those of `to`, e.g. when a new chat gets its file.

**`newChatDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like any other draft.

**`nextTab`** · `src/frontend/features/navigation/tabs.ts:13-15` · function · ×1 files · ×2 uses

```ts
export function nextTab(config?: Partial<TabConfig>): Tab
```

A fresh chat tab with `config` over the default tab config.

**`normalizeMessageAttachments`** · `src/frontend/features/chat/attachments.ts:72-75` · function · ×1 files · ×1 uses

```ts
export function normalizeMessageAttachments(msg: Message, chatId: string | null, slug: string | null): Message
```

**`parsePresentQuery`** · `src/frontend/features/latex/present/presentParams.ts:23-30` · function · ×1 files · ×1 uses

```ts
export function parsePresentQuery(search: string): PresentParams | null
```

The presentation window a `/present` query string describes, null when it is incomplete.

**`startPiNotifications`** · `src/frontend/features/pi/notifications.ts:76-120` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the runs of the user's threads; returns the stop.

**`tabDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

**`tabShowingItem`** · `src/frontend/features/navigation/tabs.ts:96-103` · function · ×1 files · ×1 uses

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

**`useChatPersistence`** · `src/frontend/features/chat/useChatPersistence.ts:49-182` · function · ×1 files · ×1 uses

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

**`useChatTurns`** · `src/frontend/features/chat/useChatTurns.ts:80-294` · function · ×1 files · ×1 uses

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
  save: (messages: Message[], usage: Usage, ready?: Promise<unknown>) => Promise<void>
})
```

Send and edit chat turns: attachment intake, tool artifacts, autosave, pair edit, and undoable attachment removal.

- `track` counts a send as busy while its attachments are read and extracted
- `save` writes the file the chat has by then (a no-op without one), once `ready` is settled; it rejects when it fails
- `turnError`: why the last edit left its pair in place or the last autosave failed, null once a later edit or a send
  goes through. The tab reports a failed branch or save there too (`setTurnError`)

**`useEnabledTools`** · `src/frontend/features/chat/EnabledToolsContext.tsx:40-53` · function · ×1 files · ×1 uses

```tsx
export function useEnabledTools(): EnabledToolsState
```

The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's: a toggle stays in its chat.

**`useFilePicker`** · `src/frontend/features/chat/useFilePicker.ts:21-71` · function · ×1 files · ×1 uses

```ts
export function useFilePicker({ hasMessages, chatInputRef, track, onOpenItem }: {
  hasMessages: boolean
  chatInputRef: RefObject<ChatInputHandle | null>
  track: <T>(work: () => Promise<T>) => Promise<T>
  /** Opens a picked notebook in a tab, it has no overlay form. */
  onOpenItem: (item: WorkspaceItem) => void
})
```

Own the mounted-file picker: the root file listing, standalone opening in an empty chat, and staging on the composer otherwise.

**`useHarnessModelPicking`** · `src/frontend/features/pi/PiTopBar.tsx:149-172` · function · ×1 files · ×1 uses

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

**`useLaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:95-114` · function · ×1 files · ×1 uses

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

**`useSharedResource`** · `src/frontend/features/sharing/useSharedResource.ts:9-13` · function · ×1 files · ×1 uses

```ts
export function useSharedResource(secret: string): { resource: SharedResource | null | undefined; hasFailed: boolean }
```

`resource` is undefined while loading or after a failed load, null for a link that opens nothing.

**`useSidebar`** · `src/frontend/features/navigation/SidebarContext.tsx:32-34` · function · ×1 files · ×1 uses

```tsx
export function useSidebar()
```

**`useTopBarSlot`** · `src/frontend/features/navigation/TopBarSlots.tsx:38-40` · function · ×1 files · ×3 uses

```tsx
export function useTopBarSlot(name: TopBarSlotName): HTMLElement | null
```

The element registered as the `name` slot, null while none is mounted.

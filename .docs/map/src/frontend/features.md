# `src/frontend/features`

?

## Parent

- [`src/frontend/`](../frontend.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`ambient/`](features/ambient.md)           | ? |
| [`chat/`](features/chat.md)                 | ? |
| [`conversation/`](features/conversation.md) | ? |
| [`editor/`](features/editor.md)             | ? |
| [`factory/`](features/factory.md)           | ? |
| [`latex/`](features/latex.md)               | ? |
| [`learn/`](features/learn.md)               | ? |
| [`memory/`](features/memory.md)             | ? |
| [`navigation/`](features/navigation.md)     | ? |
| [`notebook/`](features/notebook.md)         | ? |
| [`pi/`](features/pi.md)                     | ? |
| [`projects/`](features/projects.md)         | ? |
| [`settings/`](features/settings.md)         | ? |
| [`sharing/`](features/sharing.md)           | ? |
| [`workbench/`](features/workbench.md)       | ? |

## Imports from

- [`src/frontend/components/content/`](components/content.md)
- [`src/frontend/components/content/pdf/`](components/content/pdf.md)
- [`src/frontend/components/ui/`](components/ui.md)
- [`src/frontend/components/ui/file-tree/`](components/ui/file-tree.md)
- [`src/frontend/contexts/`](contexts.md)
- [`src/frontend/hooks/`](hooks.md)
- [`src/frontend/lib/`](lib.md)
- [`src/frontend/lib/backend/`](lib/backend.md)
- [`src/frontend/lib/backend/api/`](lib/backend/api.md)
- [`src/frontend/lib/domain/`](lib/domain.md)
- [`src/frontend/lib/factory-answers/`](lib/factory-answers.md)
- [`src/frontend/lib/platform/`](lib/platform.md)
- [`src/frontend/packages/chat-ui/src/`](packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](app/_components.md)
- [`src/frontend/app/present/`](app/present.md)
- [`src/frontend/app/share/`](app/share.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatReveal`](features/chat/ChatContainer.tsx.md#interface-ChatReveal) | interface | ×4 | ×4 | Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires… | `src/frontend/features/chat/ChatContainer.tsx:27-32` |
| [`ChatRevealHit`](features/chat/ChatContainer.tsx.md#interface-ChatRevealHit) | interface | ×3 | ×3 | A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it. | `src/frontend/features/chat/ChatContainer.tsx:17-21` |
| [`ChatStore`](features/chat/chatStore.ts.md#interface-ChatStore) | interface | ×2 | ×2 |  | `src/frontend/features/chat/chatStore.ts:13-24` |
| [`LazyDocumentEditor`](features/editor/LazyDocumentEditor.ts.md#interface-LazyDocumentEditor) | constant | ×2 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would put every document viewer and editor in the start page's… | `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` |
| [`PiLaunch`](features/pi/PiTab.tsx.md#interface-PiLaunch) | interface | ×2 | ×2 | First message of a Pi tab started from a chat, sent once the tab's session is ready. | `src/frontend/features/pi/PiTab.tsx:45-51` |
| [`newChatDraftKey`](features/chat/composer/useComposerDraft.ts.md#interface-newChatDraftKey) | function | ×2 | ×2 | The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like… | `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` |
| [`useCanvasView`](features/editor/canvas/useCanvasView.ts.md#interface-useCanvasView) | function | ×2 | ×2 | Own which canvas or architecture a tab's canvas mode shows; selecting one clears the other. | `src/frontend/features/editor/canvas/useCanvasView.ts:24-49` |
| [`AgentWindowContext`](features/pi/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×1 | ×2 |  | `src/frontend/features/pi/agentWindow.ts:10` |
| [`AmbientBackdrop`](features/ambient/AmbientBackdrop.tsx.md#interface-AmbientBackdrop) | function | ×1 | ×1 | The night ocean of `deepfocus-ambient` behind the whole app, in the theme's colors. | `src/frontend/features/ambient/AmbientBackdrop.tsx:40-47` |
| [`AttachMenuItem`](features/chat/composer/ChatInput.tsx.md#interface-AttachMenuItem) | interface | ×1 | ×1 |  | `src/frontend/features/chat/composer/ChatInput.tsx:70-74` |
| [`BranchProvider`](features/navigation/BranchContext.tsx.md#interface-BranchProvider) | function | ×1 | ×2 | Owns chat history list and branch metadata. | `src/frontend/features/navigation/BranchContext.tsx:45-109` |
| [`CanvasCaptureContext`](features/editor/canvas/LazyCanvas.ts.md#interface-CanvasCaptureContext) | constant | ×1 | ×2 | Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not… | `src/frontend/features/editor/canvas/LazyCanvas.ts:7` |
| [`ChatContainer`](features/chat/ChatContainer.tsx.md#interface-ChatContainer) | function | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:122-310` |
| [`ChatContainerProps`](features/chat/ChatContainer.tsx.md#interface-ChatContainerProps) | interface | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:55-87` |
| [`ChatContextUsage`](features/chat/ContextUsage.tsx.md#interface-ChatContextUsage) | function | ×1 | ×1 | A chat's readout, `12.3k \| 1%`: the last turn's tokens against the selected model's context window, tokens only when it… | `src/frontend/features/chat/ContextUsage.tsx:22-41` |
| [`ChatInputHandle`](features/chat/composer/ChatInput.tsx.md#interface-ChatInputHandle) | interface | ×1 | ×1 |  | `src/frontend/features/chat/composer/ChatInput.tsx:76-83` |
| [`ChatPicker`](features/chat/ChatPicker.tsx.md#interface-ChatPicker) | function | ×1 | ×1 | Panel over every chat of the login, opened by Alt+C in the active tab and docked under the top bar, the active tab's… | `src/frontend/features/chat/ChatPicker.tsx:71-74` |
| [`DocumentPicker`](features/editor/DocumentPicker.tsx.md#interface-DocumentPicker) | function | ×1 | ×1 | Searchable document list scoped to the project or all documents. Left arrow toggles scope. | `src/frontend/features/editor/DocumentPicker.tsx:21-70` |
| [`EnabledToolsProvider`](features/chat/EnabledToolsContext.tsx.md#interface-EnabledToolsProvider) | function | ×1 | ×2 |  | `src/frontend/features/chat/EnabledToolsContext.tsx:95-129` |
| [`FilePanelProvider`](features/editor/FilePanel.tsx.md#interface-FilePanelProvider) | function | ×1 | ×2 | Own one tab's right file panel, which shares the width with the chat. | `src/frontend/features/editor/FilePanel.tsx:97-165` |
| [`FilePanelSlot`](features/editor/FilePanel.tsx.md#interface-FilePanelSlot) | function | ×1 | ×1 | The panel itself, placed right after the tab's main surface: the right `SidePanel`. | `src/frontend/features/editor/FilePanel.tsx:174-212` |
| [`FilePanelToggle`](features/editor/FilePanel.tsx.md#interface-FilePanelToggle) | function | ×1 | ×1 | Top bar toggle reopening the collapsed file panel. Expanded, the panel's own corner holds the toggle. | `src/frontend/features/editor/FilePanel.tsx:215-219` |
| [`FileViewer`](features/editor/FileViewer.tsx.md#interface-FileViewer) | function | ×1 | ×1 | File picker with fuzzy search, directory drill-down (ArrowRight in, ArrowLeft up) and the highlighted file previewed in… | `src/frontend/features/editor/FileViewer.tsx:86-172` |
| [`LazyAgentWindow`](features/factory/LazyFactory.ts.md#interface-LazyAgentWindow) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:14-17` |
| [`LazyAnnotatedPdfViewer`](features/editor/pdf/LazyAnnotatedPdfViewer.ts.md#interface-LazyAnnotatedPdfViewer) | constant | ×1 | ×1 | Own module, like LazyPdfViewer: a static import would pull react-pdf and pdf.js into every importer's bundle. | `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` |
| [`LazyArchitectureWindow`](features/editor/architecture/LazyArchitectureWindow.ts.md#interface-LazyArchitectureWindow) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would pull React Flow, libavoid and the diagram surface into… | `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` |
| [`LazyCanvasWorkspace`](features/editor/canvas/LazyCanvas.ts.md#interface-LazyCanvasWorkspace) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would pull the canvas editor (ink, camera, attachments,… | `src/frontend/features/editor/canvas/LazyCanvas.ts:10-13` |
| [`LazyDiffViewer`](features/editor/diff/LazyDiffViewer.ts.md#interface-LazyDiffViewer) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surface in the start page's… | `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` |
| [`LazyFactorySurface`](features/factory/LazyFactory.ts.md#interface-LazyFactorySurface) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the board, task view and dialogs in the start page's… | `src/frontend/features/factory/LazyFactory.ts:9-12` |
| [`LazyFileChat`](features/workbench/LazyWorkbench.ts.md#interface-LazyFileChat) | constant | ×1 | ×2 |  | `src/frontend/features/workbench/LazyWorkbench.ts:16-19` |
| [`LazyLatexWorkbench`](features/latex/LazyLatexWorkbench.ts.md#interface-LazyLatexWorkbench) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the LaTeX workbench in the start page's bundle. | `src/frontend/features/latex/LazyLatexWorkbench.ts:6-9` |
| [`LazyLearnModelSelector`](features/learn/LazyLearn.ts.md#interface-LazyLearnModelSelector) | constant | ×1 | ×1 |  | `src/frontend/features/learn/LazyLearn.ts:11-14` |
| [`LazyLearnPlanButton`](features/learn/LazyLearn.ts.md#interface-LazyLearnPlanButton) | constant | ×1 | ×1 |  | `src/frontend/features/learn/LazyLearn.ts:21-24` |
| [`LazyLearnReasoningSelector`](features/learn/LazyLearn.ts.md#interface-LazyLearnReasoningSelector) | constant | ×1 | ×1 |  | `src/frontend/features/learn/LazyLearn.ts:16-19` |
| [`LazyLearnSurface`](features/learn/LazyLearn.ts.md#interface-LazyLearnSurface) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: only a learn tab shows these, a static import would put them in the start… | `src/frontend/features/learn/LazyLearn.ts:6-9` |
| [`LazyMarkdownWorkbench`](features/workbench/LazyWorkbench.ts.md#interface-LazyMarkdownWorkbench) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the workbench kinds and the file chat in the start… | `src/frontend/features/workbench/LazyWorkbench.ts:6-9` |
| [`LazyNotebookWorkbench`](features/workbench/LazyWorkbench.ts.md#interface-LazyNotebookWorkbench) | constant | ×1 | ×1 |  | `src/frontend/features/workbench/LazyWorkbench.ts:11-14` |
| [`LazyPdfAssistant`](features/editor/pdf/LazyPdfAssistant.ts.md#interface-LazyPdfAssistant) | constant | ×1 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's… | `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` |
| [`LazyPiPackageGallery`](features/settings/LazySettings.ts.md#interface-LazyPiPackageGallery) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:16-19` |
| [`LazyProjectDashboard`](features/projects/LazyProjectDashboard.ts.md#interface-LazyProjectDashboard) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: the dashboard opens on demand, a static import would put it in the start… | `src/frontend/features/projects/LazyProjectDashboard.ts:6-9` |
| [`LazyPromptEditor`](features/settings/LazySettings.ts.md#interface-LazyPromptEditor) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: these open on demand, a static import would put them in the start page's… | `src/frontend/features/settings/LazySettings.ts:6-9` |
| [`LazySharedCanvas`](features/editor/canvas/LazyCanvas.ts.md#interface-LazySharedCanvas) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` |
| [`LearnProvider`](features/learn/LearnProvider.tsx.md#interface-LearnProvider) | function | ×1 | ×2 | Own LearnHarness's single frame, shared by every learn tab. | `src/frontend/features/learn/LearnProvider.tsx:124-234` |
| [`MemoryViewer`](features/memory/MemoryViewer.tsx.md#interface-MemoryViewer) | function | ×1 | ×1 |  | `src/frontend/features/memory/MemoryViewer.tsx:12-15` |
| [`MemoryViewerProvider`](features/memory/MemoryViewerContext.tsx.md#interface-MemoryViewerProvider) | function | ×1 | ×2 | Owns whether the central memory window is open. | `src/frontend/features/memory/MemoryViewerContext.tsx:19-26` |
| [`ModelDropdown`](features/settings/ModelDropdown.tsx.md#interface-ModelDropdown) | function | ×1 | ×3 |  | `src/frontend/features/settings/ModelDropdown.tsx:67-112` |
| [`PiInsertion`](features/pi/PiComposer.tsx.md#interface-PiInsertion) | interface | ×1 | ×1 | Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from… | `src/frontend/features/pi/PiComposer.tsx:72-77` |
| [`PiSessionPicker`](features/pi/PiSessionPicker.tsx.md#interface-PiSessionPicker) | function | ×1 | ×1 | Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first,… | `src/frontend/features/pi/PiSessionPicker.tsx:90-189` |
| [`PiSessionsProvider`](features/pi/sessionStore.ts.md#interface-PiSessionsProvider) | function | ×1 | ×2 | Mounted once in `AppShell`: follows the run state of every session the page attaches, and unread marks other tabs set. | `src/frontend/features/pi/sessionStore.ts:285-300` |
| [`PiTab`](features/pi/PiTab.tsx.md#interface-PiTab) | function | ×1 | ×1 | A Pi tab: the session `view` names in its repo, laid out like a chat, with its controls in the tab's top bar `slots`… | `src/frontend/features/pi/PiTab.tsx:443-638` |
| [`PiWorkspacePicker`](features/pi/PiWorkspacePicker.tsx.md#interface-PiWorkspacePicker) | function | ×1 | ×1 | Dropdown that picks the directory a chat's first message starts a Pi session in, `None` keeps a plain chat. | `src/frontend/features/pi/PiWorkspacePicker.tsx:64-201` |
| [`ProviderUsagePoll`](features/navigation/ProviderUsage.tsx.md#interface-ProviderUsagePoll) | function | ×1 | ×1 | Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it… | `src/frontend/features/navigation/ProviderUsage.tsx:66-70` |
| [`RawFileView`](features/editor/RawFileView.tsx.md#interface-RawFileView) | function | ×1 | ×1 | Image and PDF render from the raw file URL, the way the file finder previews them. | `src/frontend/features/editor/RawFileView.tsx:6-14` |
| [`ReasoningSelector`](features/settings/ReasoningSelector.tsx.md#interface-ReasoningSelector) | function | ×1 | ×1 |  | `src/frontend/features/settings/ReasoningSelector.tsx:43-59` |
| [`ServerAddressPrompt`](features/settings/ServerAddress.tsx.md#interface-ServerAddressPrompt) | function | ×1 | ×1 | Full-window prompt for the server address, shown by the desktop app before it reaches any backend. | `src/frontend/features/settings/ServerAddress.tsx:52-65` |
| [`SettingsMenu`](features/settings/SettingsMenu.tsx.md#interface-SettingsMenu) | function | ×1 | ×1 |  | `src/frontend/features/settings/SettingsMenu.tsx:71-283` |
| [`ShellTerminals`](features/editor/ShellTerminal.tsx.md#interface-ShellTerminals) | function | ×1 | ×1 | Floating login shells on the backend host, one per tab, for logins with host access on a platform that hosts a terminal. | `src/frontend/features/editor/ShellTerminal.tsx:206-248` |
| [`Sidebar`](features/navigation/Sidebar.tsx.md#interface-Sidebar) | function | ×1 | ×1 |  | `src/frontend/features/navigation/Sidebar.tsx:47-181` |
| [`SidebarProvider`](features/navigation/SidebarContext.tsx.md#interface-SidebarProvider) | function | ×1 | ×2 | Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab. | `src/frontend/features/navigation/SidebarContext.tsx:17-29` |
| [`TabManager`](features/navigation/TabManager.tsx.md#interface-TabManager) | function | ×1 | ×2 |  | `src/frontend/features/navigation/TabManager.tsx:122-338` |
| [`TabManagerHandle`](features/navigation/TabManager.tsx.md#interface-TabManagerHandle) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/TabManager.tsx:26-37` |
| [`TabPicker`](features/navigation/TabPicker.tsx.md#interface-TabPicker) | function | ×1 | ×1 | Picker over every open tab, opened by Space: grouped by project, the highlighted background tab shown live in the… | `src/frontend/features/navigation/TabPicker.tsx:100-160` |
| [`ThemeToggle`](features/settings/ThemeToggle.tsx.md#interface-ThemeToggle) | function | ×1 | ×5 |  | `src/frontend/features/settings/ThemeToggle.tsx:9-36` |
| [`TopBar`](features/navigation/TopBar.tsx.md#interface-TopBar) | function | ×1 | ×1 | Single-row app toolbar floating over the workspace, so content scrolls on underneath it. | `src/frontend/features/navigation/TopBar.tsx:161-186` |
| [`TopBarPill`](features/navigation/TopBar.tsx.md#interface-TopBarPill) | function | ×1 | ×23 | Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a… | `src/frontend/features/navigation/TopBar.tsx:191-195` |
| [`TopBarSlot`](features/navigation/TopBarSlots.tsx.md#interface-TopBarSlot) | function | ×1 | ×24 | Registers the element `children` puts `ref` on as the `name` slot of the nearest provider. | `src/frontend/features/navigation/TopBarSlots.tsx:31-35` |
| [`TopBarSlotProvider`](features/navigation/TopBarSlots.tsx.md#interface-TopBarSlotProvider) | function | ×1 | ×4 | A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer… | `src/frontend/features/navigation/TopBarSlots.tsx:20-28` |
| [`TopBarTransparent`](features/navigation/TopBar.tsx.md#interface-TopBarTransparent) | function | ×1 | ×13 | Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot.… | `src/frontend/features/navigation/TopBar.tsx:198-200` |
| [`canvasLead`](features/workbench/fileLead.ts.md#interface-canvasLead) | function | ×1 | ×1 | The line that names canvas `key` to a new session: its file name. The session sees the canvas through screenshots only. | `src/frontend/features/workbench/fileLead.ts:15-17` |
| [`createChatStore`](features/chat/chatStore.ts.md#interface-createChatStore) | function | ×1 | ×1 | A chat's messages and usage, and the one assistant reply streaming into them at a time. | `src/frontend/features/chat/chatStore.ts:53-164` |
| [`effectiveReasoningEffort`](features/settings/ReasoningSelector.tsx.md#interface-effectiveReasoningEffort) | function | ×1 | ×1 | Effort actually used for the model, derived so the stored choice survives model switches. | `src/frontend/features/settings/ReasoningSelector.tsx:37-41` |
| [`forgetComposerDraft`](features/chat/composer/useComposerDraft.ts.md#interface-forgetComposerDraft) | function | ×1 | ×1 | Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed. | `src/frontend/features/chat/composer/useComposerDraft.ts:45-48` |
| [`liveReferencePaths`](features/chat/attachments.ts.md#interface-liveReferencePaths) | function | ×1 | ×1 | Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its… | `src/frontend/features/chat/attachments.ts:130-132` |
| [`markPiSessionRead`](features/pi/sessionStore.ts.md#interface-markPiSessionRead) | function | ×1 | ×1 | Clear the unread mark of `sessionId`, e.g. while it is in view. | `src/frontend/features/pi/sessionStore.ts:199-203` |
| [`nextTab`](features/navigation/tabs.ts.md#interface-nextTab) | function | ×1 | ×1 | A fresh chat tab with `config` over the default tab config. | `src/frontend/features/navigation/tabs.ts:17-19` |
| [`normalizeMessageAttachments`](features/chat/attachments.ts.md#interface-normalizeMessageAttachments) | function | ×1 | ×1 |  | `src/frontend/features/chat/attachments.ts:63-66` |
| [`parsePresentQuery`](features/latex/present/presentParams.ts.md#interface-parsePresentQuery) | function | ×1 | ×1 | The presentation window a `/present` query string describes, null when it is incomplete. | `src/frontend/features/latex/present/presentParams.ts:23-30` |
| [`piSessionItem`](features/pi/usePiSidebar.tsx.md#interface-piSessionItem) | function | ×1 | ×1 | The workspace item opening `session` in a pi tab of checkout `repo`. | `src/frontend/features/pi/usePiSidebar.tsx:60-62` |
| [`startPiNotifications`](features/pi/notifications.ts.md#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the run events of the sessions this page attached; returns the stop. | `src/frontend/features/pi/notifications.ts:47-91` |
| [`tabLabel`](features/navigation/tabs.ts.md#interface-tabLabel) | function | ×1 | ×1 | Activity description of `tab` for screen readers; a chat and the scratch canvas show their latest mode label. | `src/frontend/features/navigation/tabs.ts:170-181` |
| [`useBranchActions`](features/navigation/BranchContext.tsx.md#interface-useBranchActions) | function | ×1 | ×1 |  | `src/frontend/features/navigation/BranchContext.tsx:115-117` |
| [`useChatConfig`](features/chat/useChatConfig.ts.md#interface-useChatConfig) | function | ×1 | ×1 | The model and prompt config every tab shares. | `src/frontend/features/chat/useChatConfig.ts:22-26` |
| [`useChatPersistence`](features/chat/useChatPersistence.ts.md#interface-useChatPersistence) | function | ×1 | ×1 | Save a tab's chat: explicit save-as, quick save, and chained autosaves once it has a history file. | `src/frontend/features/chat/useChatPersistence.ts:14-79` |
| [`useChatTurns`](features/chat/useChatTurns.ts.md#interface-useChatTurns) | function | ×1 | ×1 | Send and edit chat turns: attachment intake, tool artifacts, autosave, pair delete and edit, and undoable attachment… | `src/frontend/features/chat/useChatTurns.ts:65-255` |
| [`useEnabledTools`](features/chat/EnabledToolsContext.tsx.md#interface-useEnabledTools) | function | ×1 | ×1 | The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's: a toggle stays in its chat. | `src/frontend/features/chat/EnabledToolsContext.tsx:34-41` |
| [`useFilePicker`](features/chat/useFilePicker.ts.md#interface-useFilePicker) | function | ×1 | ×1 | Own the mounted-file picker: the root file listing, standalone opening in an empty chat, and staging on the composer… | `src/frontend/features/chat/useFilePicker.ts:21-71` |
| [`useKernelShutdown`](features/notebook/useKernelShutdown.ts.md#interface-useKernelShutdown) | function | ×1 | ×1 | Shut the kernel of a notebook down when its last tab lets go of it: the tab closed, the file was deleted or the tab… | `src/frontend/features/notebook/useKernelShutdown.ts:14-18` |
| [`usePreparedWorkbench`](features/workbench/usePreparedWorkbench.ts.md#interface-usePreparedWorkbench) | function | ×1 | ×1 | Get the workbench item at `path` ready before it mounts: a stored document moves to disk, its new path goes to… | `src/frontend/features/workbench/usePreparedWorkbench.ts:38-75` |
| [`useProjectDocuments`](features/chat/useProjectDocuments.ts.md#interface-useProjectDocuments) | function | ×1 | ×1 | Own the document picker: project and global lists, selection into chat attachments, and the Alt+X shortcut. | `src/frontend/features/chat/useProjectDocuments.ts:20-104` |
| [`useReasoningLevels`](features/settings/ReasoningSelector.tsx.md#interface-useReasoningLevels) | function | ×1 | ×1 | Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading. | `src/frontend/features/settings/ReasoningSelector.tsx:27-29` |
| [`useSharedResource`](features/sharing/useSharedResource.ts.md#interface-useSharedResource) | function | ×1 | ×1 | What a share link opens: undefined while loading, null for an unknown, rotated or revoked link. | `src/frontend/features/sharing/useSharedResource.ts:7-10` |
| [`useSidebar`](features/navigation/SidebarContext.tsx.md#interface-useSidebar) | function | ×1 | ×1 |  | `src/frontend/features/navigation/SidebarContext.tsx:31-33` |
| [`useTopBarSlot`](features/navigation/TopBarSlots.tsx.md#interface-useTopBarSlot) | function | ×1 | ×4 | The element registered as the `name` slot, null while none is mounted. | `src/frontend/features/navigation/TopBarSlots.tsx:38-40` |

**`ChatReveal`** · `src/frontend/features/chat/ChatContainer.tsx:27-32` · interface · ×4 files · ×4 uses

```tsx
export interface ChatReveal
```

Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires it for the same index.
With a `hit` it scrolls to the match and paints the query's matches until a reveal without one, or another chat.

**`ChatRevealHit`** · `src/frontend/features/chat/ChatContainer.tsx:17-21` · interface · ×3 files · ×3 uses

```tsx
export interface ChatRevealHit
```

A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it.

**`ChatStore`** · `src/frontend/features/chat/chatStore.ts:13-24` · interface · ×2 files · ×2 uses

```ts
export interface ChatStore extends Pick<Store<ChatState>, "get" | "subscribe">
```

**`LazyDocumentEditor`** · `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` · constant · ×2 files · ×2 uses

```ts
export const LazyDocumentEditor
```

Own module, like LazyAnnotatedPdfViewer: a static import would put every document viewer and editor in the start page's bundle.

**`PiLaunch`** · `src/frontend/features/pi/PiTab.tsx:45-51` · interface · ×2 files · ×2 uses

```tsx
export interface PiLaunch
```

First message of a Pi tab started from a chat, sent once the tab's session is ready.

**`newChatDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` · function · ×2 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like any other draft.

**`useCanvasView`** · `src/frontend/features/editor/canvas/useCanvasView.ts:24-49` · function · ×2 files · ×2 uses

```ts
export function useCanvasView(): CanvasViewState
```

Own which canvas or architecture a tab's canvas mode shows; selecting one clears the other.

**`AgentWindowContext`** · `src/frontend/features/pi/agentWindow.ts:10` · constant · ×1 files · ×2 uses

```ts
export const AgentWindowContext
```

**`AmbientBackdrop`** · `src/frontend/features/ambient/AmbientBackdrop.tsx:40-47` · function · ×1 files · ×1 uses

```tsx
export function AmbientBackdrop()
```

The night ocean of `deepfocus-ambient` behind the whole app, in the theme's colors.

- Drawn in `--ink` and `--paper`: by night in the dark theme, by day in the light theme (a white sun in haze over a darker sea)
- One fixed canvas under everything: it shows wherever the shell paints no surface of its own
- The scene follows the newest `anchorScene` on screen (an empty conversation's composer) and stays where that left it
- Reduced motion gets a still sea
- The canvas is hidden while it has no picture (before the first frame, after a lost graphics context), the page color shows. A context that stays lost gets a fresh canvas,
  and a canvas the browser gives no context (WebGL refused after a GPU reset) is retried with a growing wait

**`AttachMenuItem`** · `src/frontend/features/chat/composer/ChatInput.tsx:70-74` · interface · ×1 files · ×1 uses

```tsx
export interface AttachMenuItem
```

**`BranchProvider`** · `src/frontend/features/navigation/BranchContext.tsx:45-109` · function · ×1 files · ×2 uses

```tsx
export function BranchProvider({ onFileClick, onHistoriesMoved, children }: {
  onFileClick: (file: string, qaIndex?: number) => void
  onHistoriesMoved?: (moves: ReadonlyMap<string, string>) => void
  children: ReactNode
})
```

Owns chat history list and branch metadata.

**`CanvasCaptureContext`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:7` · constant · ×1 files · ×2 uses

```ts
export const CanvasCaptureContext
```

Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not beside the screenshot code, so its provider stays out of the canvas bundle.

**`ChatContainer`** · `src/frontend/features/chat/ChatContainer.tsx:122-310` · function · ×1 files · ×1 uses

```tsx
export function ChatContainer({
  chatId,
  draftKey,
  historyFile = null,
  messages,
  historyLoading = false,
  isStreaming,
  onSend,
  onCancel,
  onDeletePair,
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

**`ChatContainerProps`** · `src/frontend/features/chat/ChatContainer.tsx:55-87` · interface · ×1 files · ×1 uses

```tsx
export interface ChatContainerProps
```

**`ChatContextUsage`** · `src/frontend/features/chat/ContextUsage.tsx:22-41` · function · ×1 files · ×1 uses

```tsx
export function ChatContextUsage({ chat, model }: { chat: ChatStore; model: string })
```

A chat's readout, `12.3k | 1%`: the last turn's tokens against the selected model's context window, tokens only when it is unknown. Hidden before the first turn. Styled like the model chip's label.

**`ChatInputHandle`** · `src/frontend/features/chat/composer/ChatInput.tsx:76-83` · interface · ×1 files · ×1 uses

```tsx
export interface ChatInputHandle
```

**`ChatPicker`** · `src/frontend/features/chat/ChatPicker.tsx:71-74` · function · ×1 files · ×1 uses

```tsx
export function ChatPicker({ onOpenChat }: { onOpenChat: OpenChat })
```

Panel over every chat of the login, opened by Alt+C in the active tab and docked under the top bar, the active tab's chat highlighted.

- Tab / Shift+Tab cycles the project filter: All, then projects by their newest chat
- No query: the chats grouped by project, the group with the newest chat first, chats newest first
- A query: chats whose title holds every word, each followed by its own content hits, then every content hit of the other chats, one row each
- Picking a chat opens it in the active tab, picking a hit reveals its pair and paints its match (`onOpenChat`)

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

**`EnabledToolsProvider`** · `src/frontend/features/chat/EnabledToolsContext.tsx:95-129` · function · ×1 files · ×2 uses

```tsx
export function EnabledToolsProvider({ children }: { children: ReactNode })
```

**`FilePanelProvider`** · `src/frontend/features/editor/FilePanel.tsx:97-165` · function · ×1 files · ×2 uses

```tsx
export function FilePanelProvider({ children }: { children: ReactNode })
```

Own one tab's right file panel, which shares the width with the chat.

- One `FilePanel` shows at a time, opening another closes the shown one
- Each `PinnedPanel` adds a tab before it, the header then switches between them
- `openFile` shows a file root path, e.g. a file link in a Pi answer. With Neovim a text file opened while one is shown becomes another buffer of its session
- Collapsing hides the panel and keeps its content (Neovim keeps running), opening something expands it

**`FilePanelSlot`** · `src/frontend/features/editor/FilePanel.tsx:174-212` · function · ×1 files · ×1 uses

```tsx
export function FilePanelSlot()
```

The panel itself, placed right after the tab's main surface: the right `SidePanel`.

- Opens at half the width the two share, keeps a dragged width until closed, never wider than the drag limit
- Closed or collapsed it eases shut and stays mounted, so the slot keeps its portal content
- The owner's slot comes first: while a pinned tab shows, only the owner's header stays in it

**`FilePanelToggle`** · `src/frontend/features/editor/FilePanel.tsx:215-219` · function · ×1 files · ×1 uses

```tsx
export function FilePanelToggle()
```

Top bar toggle reopening the collapsed file panel. Expanded, the panel's own corner holds the toggle.

**`FileViewer`** · `src/frontend/features/editor/FileViewer.tsx:86-172` · function · ×1 files · ×1 uses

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

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyDiffViewer
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surface in the start page's bundle.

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

**`LazyLearnModelSelector`** · `src/frontend/features/learn/LazyLearn.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const LazyLearnModelSelector
```

**`LazyLearnPlanButton`** · `src/frontend/features/learn/LazyLearn.ts:21-24` · constant · ×1 files · ×1 uses

```ts
export const LazyLearnPlanButton
```

**`LazyLearnReasoningSelector`** · `src/frontend/features/learn/LazyLearn.ts:16-19` · constant · ×1 files · ×1 uses

```ts
export const LazyLearnReasoningSelector
```

**`LazyLearnSurface`** · `src/frontend/features/learn/LazyLearn.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyLearnSurface
```

Own module, like LazyAnnotatedPdfViewer: only a learn tab shows these, a static import would put them in the start page's bundle.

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

**`LearnProvider`** · `src/frontend/features/learn/LearnProvider.tsx:124-234` · function · ×1 files · ×2 uses

```tsx
export function LearnProvider({ onOpenItem, children }: { onOpenItem: OpenItem; children: ReactNode })
```

Own LearnHarness's single frame, shared by every learn tab.

- Mounted on the first attach and laid over the active learn tab's slot, tabs switch it by message (`bridge.ts`), never by reload
- Host logins only: without a frame URL nothing mounts and no session is read
- Keeps the frame's replayed state for `useLearnFrameState`, hands its events to `useLearnFrameEvent`, drive messages go
  out through `sendToLearnFrame` once `useLearnDrive()` reports a version-matched frame

**`MemoryViewer`** · `src/frontend/features/memory/MemoryViewer.tsx:12-15` · function · ×1 files · ×1 uses

```tsx
export function MemoryViewer()
```

**`MemoryViewerProvider`** · `src/frontend/features/memory/MemoryViewerContext.tsx:19-26` · function · ×1 files · ×2 uses

```tsx
export function MemoryViewerProvider({ children }: { children: ReactNode })
```

Owns whether the central memory window is open.

**`ModelDropdown`** · `src/frontend/features/settings/ModelDropdown.tsx:67-112` · function · ×1 files · ×3 uses

```tsx
export function ModelDropdown({ models, pickModels, loadError, selectedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, placement = "above", chatColumn }: ModelDropdownProps)
```

**`PiInsertion`** · `src/frontend/features/pi/PiComposer.tsx:72-77` · interface · ×1 files · ×1 uses

```tsx
export interface PiInsertion
```

Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from the next.

- `text` with a `label` is staged as a composer chip, without one it is appended to the draft
- `files` are attached like pasted files, images go to Pi as image blocks, videos are mentioned like pasted ones

**`PiSessionPicker`** · `src/frontend/features/pi/PiSessionPicker.tsx:90-189` · function · ×1 files · ×1 uses

```tsx
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first, the front tab's session highlighted; a hovered session previews its transcript.

- Tab / Shift+Tab cycles the project filter: All, then projects (repositories) by last use
- Typing filters by title and directory and searches the transcripts, matches show the text they matched
- A content match lists the session's best hits, picking one opens the session at that hit (`focusPiSearchHit`)
- Picking a session opens it, or switches to the tab already showing it; Delete at the search's end archives the highlighted one, the front tab showing it falls back to the start page, the picker stays open

**`PiSessionsProvider`** · `src/frontend/features/pi/sessionStore.ts:285-300` · function · ×1 files · ×2 uses

```ts
export function PiSessionsProvider({ children }: { children: ReactNode })
```

Mounted once in `AppShell`: follows the run state of every session the page attaches, and unread marks other tabs set.

**`PiTab`** · `src/frontend/features/pi/PiTab.tsx:443-638` · function · ×1 files · ×1 uses

```tsx
export function PiTab({ view, onViewChange, modelProps, slots = NO_SLOTS, launch = null, onLaunched }: {
  view: PiView
  onViewChange: (view: PiView) => void
  modelProps: PiCatalogProps
  slots?: PiTopBarSlots
  launch?: PiLaunch | null
  onLaunched?: () => void
})
```

A Pi tab: the session `view` names in its repo, laid out like a chat, with its controls in the tab's top bar `slots` where a chat has its own.

- A tab without a session shows the chat's empty state (greeting over the lifted composer) and the model and thinking level to start on
  (Pi's default model at `medium`, the models from `/api/models/pi`), its first send creates the session and reports it through
  `onViewChange`. Its draft is kept per repo, a failed start shows with the composer's notices
- The top bar picks the model from the user's catalog (`modelProps`, the chats' dropdown with Manage models) among those Pi offers, the thinking
  level from the model's ladder
- A tab with a session resumes it (spawns its Pi process when none runs), an archived one is restored first.
  One another Pi process holds shows read-only (`HeldSession`) until its "Open here" resumes it
- A turn's branch action forks the session into a new one that opens in this tab
- The repo and live dot sit in the composer's action row, where an empty chat picks its project
- `launch` (a chat's first message) starts the session like a send, then `onLaunched` clears it
- Under an agent window host, the factory work the session declared shows in the file panel's Factory tab (`PiSessionView`).
  A new brainstorm opens for the session's cwd (absolute, the core maps it to its checkout), never the view's repo, which may be a checkout name

**`PiWorkspacePicker`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:64-201` · function · ×1 files · ×1 uses

```tsx
export function PiWorkspacePicker({ folder, onChange, onOpenSession }: {
  folder: string | null
  onChange: (folder: string | null) => void
  onOpenSession: (session: PiSessionInfo, repo: string | null) => void
})
```

Dropdown that picks the directory a chat's first message starts a Pi session in, `None` keeps a plain chat.

- Lists the checkouts under `~/git` (`/api/pi/repos`) and the file mounts, the most recently used first by their coding sessions, searched with a fuzzy finder
- A row shows how long ago its newest coding session ran, hovering it lists its newest sessions beside the list, a click on one opens it
- Picks any listed folder, the caller refuses one Pi cannot start in (a mount outside `~/git`)
- Hidden without host access, Pi needs it

**`ProviderUsagePoll`** · `src/frontend/features/navigation/ProviderUsage.tsx:66-70` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsagePoll()
```

Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it once.

**`RawFileView`** · `src/frontend/features/editor/RawFileView.tsx:6-14` · function · ×1 files · ×1 uses

```tsx
export function RawFileView({ path, kind }: { path: string; kind: "image" | "pdf" })
```

Image and PDF render from the raw file URL, the way the file finder previews them.

**`ReasoningSelector`** · `src/frontend/features/settings/ReasoningSelector.tsx:43-59` · function · ×1 files · ×1 uses

```tsx
export function ReasoningSelector({ levels, reasoningEffort, onReasoningChange, placement = "above" }: ReasoningSelectorProps)
```

**`ServerAddressPrompt`** · `src/frontend/features/settings/ServerAddress.tsx:52-65` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressPrompt()
```

Full-window prompt for the server address, shown by the desktop app before it reaches any backend.

**`SettingsMenu`** · `src/frontend/features/settings/SettingsMenu.tsx:71-283` · function · ×1 files · ×1 uses

```tsx
export function SettingsMenu({
  prompts,
  config,
  onConfigChange,
  onEditPrompts,
  onOpenPackages,
  models,
  researchEnabled,
}: SettingsMenuProps)
```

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
- `openAgentTerminal(view)` replaces it with a view of the repo's agent processes (running: tmux, finished: log picker), `t` then shows that view again

**`Sidebar`** · `src/frontend/features/navigation/Sidebar.tsx:47-181` · function · ×1 files · ×1 uses

```tsx
export function Sidebar(props: SidebarProps)
```

**`SidebarProvider`** · `src/frontend/features/navigation/SidebarContext.tsx:17-29` · function · ×1 files · ×2 uses

```tsx
export function SidebarProvider({ children }: { children: ReactNode })
```

Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab.

**`TabManager`** · `src/frontend/features/navigation/TabManager.tsx:122-338` · function · ×1 files · ×2 uses

```tsx
export function TabManager({ children, chrome, onTabsChange, onActiveTabChange, defaultConfig = DEFAULT_TAB_CONFIG, ref }: TabManagerProps)
```

**`TabManagerHandle`** · `src/frontend/features/navigation/TabManager.tsx:26-37` · interface · ×1 files · ×1 uses

```tsx
export interface TabManagerHandle
```

**`TabPicker`** · `src/frontend/features/navigation/TabPicker.tsx:100-160` · function · ×1 files · ×1 uses

```tsx
export function TabPicker()
```

Picker over every open tab, opened by Space: grouped by project, the highlighted background tab shown live in the preview window. Closing the front tab leaves the start page in its place and keeps the picker open.

**`ThemeToggle`** · `src/frontend/features/settings/ThemeToggle.tsx:9-36` · function · ×1 files · ×5 uses

```tsx
export function ThemeToggle()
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

**`TopBarPill`** · `src/frontend/features/navigation/TopBar.tsx:191-195` · function · ×1 files · ×23 uses

```tsx
export function TopBarPill({ children, ref }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; raised?: boolean })
```

Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a portal slot.

**`TopBarSlot`** · `src/frontend/features/navigation/TopBarSlots.tsx:31-35` · function · ×1 files · ×24 uses

```tsx
export function TopBarSlot({ name, children }: { name: TopBarSlotName; children: (ref: RefCallback<HTMLElement>) => ReactNode })
```

Registers the element `children` puts `ref` on as the `name` slot of the nearest provider.

**`TopBarSlotProvider`** · `src/frontend/features/navigation/TopBarSlots.tsx:20-28` · function · ×1 files · ×4 uses

```tsx
export function TopBarSlotProvider({ children }: { children: ReactNode })
```

A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer ones.

**`TopBarTransparent`** · `src/frontend/features/navigation/TopBar.tsx:198-200` · function · ×1 files · ×13 uses

```tsx
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean })
```

Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot. `fitIgnore` marks one that is invisible until hovered, so `TopBar` does not count its room.

**`canvasLead`** · `src/frontend/features/workbench/fileLead.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function canvasLead(key: string): string
```

The line that names canvas `key` to a new session: its file name. The session sees the canvas through screenshots only.

**`createChatStore`** · `src/frontend/features/chat/chatStore.ts:53-164` · function · ×1 files · ×1 uses

```ts
export function createChatStore(): ChatStore
```

A chat's messages and usage, and the one assistant reply streaming into them at a time.

**`effectiveReasoningEffort`** · `src/frontend/features/settings/ReasoningSelector.tsx:37-41` · function · ×1 files · ×1 uses

```tsx
export function effectiveReasoningEffort(levels: string[] | undefined, storedEffort: string): string
```

Effort actually used for the model, derived so the stored choice survives model switches.

 - Model can't reason -> `none`, stored effort untouched for the next reasoning model
 - Level the model lacks (e.g. `xhigh`) -> `medium`, which every reasoning model offers
 - Levels still loading -> stored effort, the backend drops unsupported params

**`forgetComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:45-48` · function · ×1 files · ×1 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed.

**`liveReferencePaths`** · `src/frontend/features/chat/attachments.ts:130-132` · function · ×1 files · ×1 uses

```ts
export function liveReferencePaths(attachments: Attachment[]): string[]
```

Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its last known text.

**`markPiSessionRead`** · `src/frontend/features/pi/sessionStore.ts:199-203` · function · ×1 files · ×1 uses

```ts
export function markPiSessionRead(sessionId: string): void
```

Clear the unread mark of `sessionId`, e.g. while it is in view.

**`nextTab`** · `src/frontend/features/navigation/tabs.ts:17-19` · function · ×1 files · ×1 uses

```ts
export function nextTab(config?: Partial<TabConfig>): Tab
```

A fresh chat tab with `config` over the default tab config.

**`normalizeMessageAttachments`** · `src/frontend/features/chat/attachments.ts:63-66` · function · ×1 files · ×1 uses

```ts
export function normalizeMessageAttachments(msg: Message, chatId: string | null, slug: string | null): Message
```

**`parsePresentQuery`** · `src/frontend/features/latex/present/presentParams.ts:23-30` · function · ×1 files · ×1 uses

```ts
export function parsePresentQuery(search: string): PresentParams | null
```

The presentation window a `/present` query string describes, null when it is incomplete.

**`piSessionItem`** · `src/frontend/features/pi/usePiSidebar.tsx:60-62` · function · ×1 files · ×1 uses

```tsx
export function piSessionItem(session: Pick<PiSessionInfo, "sessionId">, repo: string, projectSlug: string | null): WorkspaceItem
```

The workspace item opening `session` in a pi tab of checkout `repo`.

**`startPiNotifications`** · `src/frontend/features/pi/notifications.ts:47-91` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the run events of the sessions this page attached; returns the stop.

**`tabLabel`** · `src/frontend/features/navigation/tabs.ts:170-181` · function · ×1 files · ×1 uses

```ts
export function tabLabel(tab: Tab, modeLabel: string | undefined, shownName: ShownName): string
```

Activity description of `tab` for screen readers; a chat and the scratch canvas show their latest mode label.

**`useBranchActions`** · `src/frontend/features/navigation/BranchContext.tsx:115-117` · function · ×1 files · ×1 uses

```tsx
export function useBranchActions()
```

**`useChatConfig`** · `src/frontend/features/chat/useChatConfig.ts:22-26` · function · ×1 files · ×1 uses

```ts
export function useChatConfig()
```

The model and prompt config every tab shares.

**`useChatPersistence`** · `src/frontend/features/chat/useChatPersistence.ts:14-79` · function · ×1 files · ×1 uses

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

Save a tab's chat: explicit save-as, quick save, and chained autosaves once it has a history file.

**`useChatTurns`** · `src/frontend/features/chat/useChatTurns.ts:65-255` · function · ×1 files · ×1 uses

```ts
export function useChatTurns({
  chat,
  chatId,
  projectSlug,
  config,
  reasoningEffort,
  prompts,
  save,
  autosave,
}: {
  chat: ChatStore
  chatId: string
  projectSlug: string | null
  config: TabConfig
  reasoningEffort: string
  prompts: Record<string, string>
  save: (messages: Message[], usage: Usage) => Promise<void>
  autosave: (messages: Message[], usage: Usage) => Promise<void>
})
```

Send and edit chat turns: attachment intake, tool artifacts, autosave, pair delete and edit, and undoable attachment removal.

- `save` writes the history file (a no-op without one) and rejects when it fails; `autosave` swallows that
- `turnError`: why the last delete or edit left its pair in place, null once a later one (or a send) goes through

**`useEnabledTools`** · `src/frontend/features/chat/EnabledToolsContext.tsx:34-41` · function · ×1 files · ×1 uses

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

**`useKernelShutdown`** · `src/frontend/features/notebook/useKernelShutdown.ts:14-18` · function · ×1 files · ×1 uses

```ts
export function useKernelShutdown(): void
```

Shut the kernel of a notebook down when its last tab lets go of it: the tab closed, the file was deleted or the tab opened another file.

- Mounted once for the app, so it also hears the closing of a notebook whose editor was already unmounted (its tab stayed, showing the chat)
- A rename moves the kernel on the backend first, so the old path then has none to shut down
- An editor that goes away with its tab still open (switching tabs, reloading the page) leaves the kernel to the backend's idle cull

**`usePreparedWorkbench`** · `src/frontend/features/workbench/usePreparedWorkbench.ts:38-75` · function · ×1 files · ×1 uses

```ts
export function usePreparedWorkbench(path: string, onMoved: (path: string) => void, sessionKey?: string)
```

Get the workbench item at `path` ready before it mounts: a stored document moves to disk, its new path goes to `onMoved`.

- `ready` is false until the backend answers
- The path `onMoved` hands back counts as prepared, so the item's new path does not prepare again
- A renamed file stays prepared: its item keeps the path it was opened under as `sessionKey`, and `path` is its current path
- Another file of the same session (`sessionKey`, a LaTeX project's buffer switch) stays prepared too, whatever path the session was prepared under
- `error` says why preparing `path` failed, `retry` asks again. Another path clears it

**`useProjectDocuments`** · `src/frontend/features/chat/useProjectDocuments.ts:20-104` · function · ×1 files · ×1 uses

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

**`useReasoningLevels`** · `src/frontend/features/settings/ReasoningSelector.tsx:27-29` · function · ×1 files · ×1 uses

```tsx
export function useReasoningLevels(model: string): string[] | undefined
```

Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading.

**`useSharedResource`** · `src/frontend/features/sharing/useSharedResource.ts:7-10` · function · ×1 files · ×1 uses

```ts
export function useSharedResource(secret: string): SharedResource | null | undefined
```

What a share link opens: undefined while loading, null for an unknown, rotated or revoked link.

**`useSidebar`** · `src/frontend/features/navigation/SidebarContext.tsx:31-33` · function · ×1 files · ×1 uses

```tsx
export function useSidebar()
```

**`useTopBarSlot`** · `src/frontend/features/navigation/TopBarSlots.tsx:38-40` · function · ×1 files · ×4 uses

```tsx
export function useTopBarSlot(name: TopBarSlotName): HTMLElement | null
```

The element registered as the `name` slot, null while none is mounted.

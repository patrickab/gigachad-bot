# `src/frontend/lib/client/index.ts`

The single public entry through which frontend features read and write backend data.
Entry: The frontend's data layer, `@/lib/client`

Features import `@/lib/client` instead of the files behind it, so the data layer stays free of UI code and can be reorganised inside. The app has to install its platform adapter before the first request or stream.

Consumes:
- A platform installed through `configureClient` before the first request

Provides:
- What the layer's API, stream, state, URL and setup modules make public, under one import path

Invariants:
- Files inside the layer import each other by relative path, never through this entry, or import cycles arise
- The layer uses no React, DOM-only globals, Tauri or `lib/platform`

Facts:
- Whole modules are re-exported: an export added to a listed module is public at once, a new module needs a line here, or in `api/index.ts` when it holds backend calls
- `http/request.ts` is deliberately not re-exported whole: only the error class and connection-pool functions come out, through `api/index.ts`

## Directory

- [`src/frontend/lib/client/`](../client.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](api/index.ts.md)
- [`src/frontend/lib/client/api/references.ts`](api/references.ts.md)
- [`src/frontend/lib/client/http/bytes.ts`](http/bytes.ts.md)
- [`src/frontend/lib/client/http/deviceId.ts`](http/deviceId.ts.md)
- [`src/frontend/lib/client/http/sse.ts`](http/sse.ts.md)
- [`src/frontend/lib/client/http/streaming.ts`](http/streaming.ts.md)
- [`src/frontend/lib/client/setup.ts`](setup.ts.md)
- [`src/frontend/lib/client/state/documentChanges.ts`](state/documentChanges.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](state/factoryReads.ts.md)
- [`src/frontend/lib/client/state/factoryViews.ts`](state/factoryViews.ts.md)
- [`src/frontend/lib/client/state/fileEvents.ts`](state/fileEvents.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](state/liveThread.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](state/resource.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md)
- [`src/frontend/lib/client/state/threadChanges.ts`](state/threadChanges.ts.md)
- [`src/frontend/lib/client/state/threadLists.ts`](state/threadLists.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](state/threadTypes.ts.md)
- [`src/frontend/lib/client/state/threadUsage.ts`](state/threadUsage.ts.md)
- [`src/frontend/lib/client/state/threadWorkspace.ts`](state/threadWorkspace.ts.md)
- [`src/frontend/lib/client/state/transcript.ts`](state/transcript.ts.md)
- [`src/frontend/lib/client/streams/canvas.ts`](streams/canvas.ts.md)
- [`src/frontend/lib/client/streams/changes.ts`](streams/changes.ts.md)
- [`src/frontend/lib/client/streams/connection.ts`](streams/connection.ts.md)
- [`src/frontend/lib/client/streams/factoryChanges.ts`](streams/factoryChanges.ts.md)
- [`src/frontend/lib/client/streams/fileWatch.ts`](streams/fileWatch.ts.md)
- [`src/frontend/lib/client/streams/pacedRuns.ts`](streams/pacedRuns.ts.md)
- [`src/frontend/lib/client/streams/pluginLive.ts`](streams/pluginLive.ts.md)
- [`src/frontend/lib/client/streams/threadBrowser.ts`](streams/threadBrowser.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](streams/threadSocket.ts.md)
- [`src/frontend/lib/client/urls.ts`](urls.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/app/_components/useTabRecording.ts`](../../app/_components/useTabRecording.ts.md)
- [`src/frontend/app/page.tsx`](../../app/page.tsx.md)
- [`src/frontend/app/present/page.tsx`](../../app/present/page.tsx.md)
- [`src/frontend/app/share/page.tsx`](../../app/share/page.tsx.md)
- [`src/frontend/components/content/VisualActions.tsx`](../../components/content/VisualActions.tsx.md)
- [`src/frontend/components/content/WholeOutput.tsx`](../../components/content/WholeOutput.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/components/ui/ConnectionStatus.tsx`](../../components/ui/ConnectionStatus.tsx.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/StartupReadContext.tsx`](../../contexts/StartupReadContext.tsx.md)
- [`src/frontend/features/chat/ChatPicker.tsx`](../../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/chat/ChatPreview.tsx`](../../features/chat/ChatPreview.tsx.md)
- [`src/frontend/features/chat/ContextUsage.tsx`](../../features/chat/ContextUsage.tsx.md)
- [`src/frontend/features/chat/attachToComposer.ts`](../../features/chat/attachToComposer.ts.md)
- [`src/frontend/features/chat/attachments.ts`](../../features/chat/attachments.ts.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/chat/useChatConfig.ts`](../../features/chat/useChatConfig.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../../features/chat/useChatPersistence.ts.md)
- [`src/frontend/features/chat/useChatPicker.ts`](../../features/chat/useChatPicker.ts.md)
- [`src/frontend/features/chat/useChatSkills.ts`](../../features/chat/useChatSkills.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/chat/useEnabledTools.ts`](../../features/chat/useEnabledTools.ts.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../../features/chat/useFilePicker.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/conversation/MessageAttachments.tsx`](../../features/conversation/MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/attachments.ts`](../../features/conversation/attachments.ts.md)
- [`src/frontend/features/conversation/composer/DrawingAttach.tsx`](../../features/conversation/composer/DrawingAttach.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/conversation/composer/useDraftAttachments.ts`](../../features/conversation/composer/useDraftAttachments.ts.md)
- [`src/frontend/features/conversation/preview/AttachmentHoverCard.tsx`](../../features/conversation/preview/AttachmentHoverCard.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../../features/conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](../../features/conversation/preview/AttachmentView.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/InsertVisual.tsx`](../../features/editor/InsertVisual.tsx.md)
- [`src/frontend/features/editor/RawFileView.tsx`](../../features/editor/RawFileView.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../../features/editor/architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](../../features/editor/architecture/useArchitectureView.ts.md)
- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](../../features/editor/canvas/CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CompanionCanvas.tsx`](../../features/editor/canvas/CompanionCanvas.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/SharedCanvas.tsx`](../../features/editor/canvas/SharedCanvas.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`](../../features/editor/canvas/attachments/CanvasFrameView.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`](../../features/editor/canvas/attachments/useCanvasAttachments.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts`](../../features/editor/canvas/attachments/useCanvasInsert.ts.md)
- [`src/frontend/features/editor/canvas/exportCanvasPdf.ts`](../../features/editor/canvas/exportCanvasPdf.ts.md)
- [`src/frontend/features/editor/canvas/oldScratch.ts`](../../features/editor/canvas/oldScratch.ts.md)
- [`src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`](../../features/editor/canvas/useCollaborativeCanvas.ts.md)
- [`src/frontend/features/editor/clipboardPaste.ts`](../../features/editor/clipboardPaste.ts.md)
- [`src/frontend/features/editor/diff/useBranchDiff.ts`](../../features/editor/diff/useBranchDiff.ts.md)
- [`src/frontend/features/editor/diff/useDiffNeovim.ts`](../../features/editor/diff/useDiffNeovim.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../../features/editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/editor/neovimSession.ts`](../../features/editor/neovimSession.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/editor/useMarkdownDocument.ts`](../../features/editor/useMarkdownDocument.ts.md)
- [`src/frontend/features/editor/useOcrStream.ts`](../../features/editor/useOcrStream.ts.md)
- [`src/frontend/features/editor/usePreviewEdits.ts`](../../features/editor/usePreviewEdits.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../../features/editor/useWorkbenchEditor.ts.md)
- [`src/frontend/features/factory/AgentPage.tsx`](../../features/factory/AgentPage.tsx.md)
- [`src/frontend/features/factory/AgentPanel.tsx`](../../features/factory/AgentPanel.tsx.md)
- [`src/frontend/features/factory/ChangelogView.tsx`](../../features/factory/ChangelogView.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/PreviewPane.tsx`](../../features/factory/PreviewPane.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](../../features/factory/panel/DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/FactoryRelease.tsx`](../../features/factory/panel/FactoryRelease.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](../../features/factory/panel/WaveAnalytics.tsx.md)
- [`src/frontend/features/factory/panel/mapAgentView.ts`](../../features/factory/panel/mapAgentView.ts.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`](../../features/factory/panel/setup/FactorySetupForm.tsx.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](../../features/factory/panel/useBrainstorm.ts.md)
- [`src/frontend/features/factory/panel/useFastLaneTasks.ts`](../../features/factory/panel/useFastLaneTasks.ts.md)
- [`src/frontend/features/factory/panel/useSessionWaves.ts`](../../features/factory/panel/useSessionWaves.ts.md)
- [`src/frontend/features/factory/requestImages.tsx`](../../features/factory/requestImages.tsx.md)
- [`src/frontend/features/factory/taskReview.ts`](../../features/factory/taskReview.ts.md)
- [`src/frontend/features/factory/useFactoryRepos.ts`](../../features/factory/useFactoryRepos.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../../features/factory/useFactoryTasks.ts.md)
- [`src/frontend/features/factory/useTaskSession.ts`](../../features/factory/useTaskSession.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](../../features/factory/useTaskTimeline.ts.md)
- [`src/frontend/features/latex/AddSlide.tsx`](../../features/latex/AddSlide.tsx.md)
- [`src/frontend/features/latex/DownloadPdfButton.tsx`](../../features/latex/DownloadPdfButton.tsx.md)
- [`src/frontend/features/latex/LatexComments.tsx`](../../features/latex/LatexComments.tsx.md)
- [`src/frontend/features/latex/present/slideEmbeds.ts`](../../features/latex/present/slideEmbeds.ts.md)
- [`src/frontend/features/latex/useLatexTemplates.ts`](../../features/latex/useLatexTemplates.ts.md)
- [`src/frontend/features/latex/useSynctex.ts`](../../features/latex/useSynctex.ts.md)
- [`src/frontend/features/latex/useTexProject.ts`](../../features/latex/useTexProject.ts.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](../../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/features/mobile/MobileClient.tsx`](../../features/mobile/MobileClient.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](../../features/mobile/canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../../features/mobile/canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/canvas/useCanvasDocument.ts`](../../features/mobile/canvas/useCanvasDocument.ts.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../../features/mobile/chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/chat/newChat.ts`](../../features/mobile/chat/newChat.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../../features/mobile/chat/useChatSession.ts.md)
- [`src/frontend/features/mobile/composerFiles.ts`](../../features/mobile/composerFiles.ts.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../../features/mobile/factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](../../features/mobile/factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/factory/retryCancelMenu.tsx`](../../features/mobile/factory/retryCancelMenu.tsx.md)
- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](../../features/mobile/files/ArchitectureFileView.tsx.md)
- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](../../features/mobile/files/DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/mobile/files/PdfFileView.tsx`](../../features/mobile/files/PdfFileView.tsx.md)
- [`src/frontend/features/mobile/files/SourceEditor.tsx`](../../features/mobile/files/SourceEditor.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionActions.tsx`](../../features/mobile/sessions/SessionActions.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../../features/mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/sessions/sessionEntries.ts`](../../features/mobile/sessions/sessionEntries.ts.md)
- [`src/frontend/features/mobile/thread/ImageViewer.tsx`](../../features/mobile/thread/ImageViewer.tsx.md)
- [`src/frontend/features/mobile/thread/ShownView.tsx`](../../features/mobile/thread/ShownView.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../../features/mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../../features/mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadModelPicker.tsx`](../../features/mobile/thread/ThreadModelPicker.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadRequests.tsx`](../../features/mobile/thread/ThreadRequests.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../../features/mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](../../features/mobile/thread/TranscriptList.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../../features/mobile/thread/transcriptParts.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptRows.ts`](../../features/mobile/thread/transcriptRows.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../../features/mobile/ui.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../../features/mobile/workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](../../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/ClaudeAccounts.tsx`](../../features/navigation/ClaudeAccounts.tsx.md)
- [`src/frontend/features/navigation/ClaudeApiKeyDialog.tsx`](../../features/navigation/ClaudeApiKeyDialog.tsx.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](../../features/navigation/FileMountPicker.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/UsageDashboard.tsx`](../../features/navigation/UsageDashboard.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useGitStatus.ts`](../../features/navigation/useGitStatus.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../features/navigation/workspaceTree.ts.md)
- [`src/frontend/features/notebook/NotebookDocument.tsx`](../../features/notebook/NotebookDocument.tsx.md)
- [`src/frontend/features/notebook/serviceManager.ts`](../../features/notebook/serviceManager.ts.md)
- [`src/frontend/features/notebook/useKernelShutdown.ts`](../../features/notebook/useKernelShutdown.ts.md)
- [`src/frontend/features/notebook/useNotebookFile.ts`](../../features/notebook/useNotebookFile.ts.md)
- [`src/frontend/features/notebook/useNotebookKernel.ts`](../../features/notebook/useNotebookKernel.ts.md)
- [`src/frontend/features/pi/AgentPicker.tsx`](../../features/pi/AgentPicker.tsx.md)
- [`src/frontend/features/pi/BrowserPanel.tsx`](../../features/pi/BrowserPanel.tsx.md)
- [`src/frontend/features/pi/FoldedContext.tsx`](../../features/pi/FoldedContext.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../../features/pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/InjectedContext.tsx`](../../features/pi/InjectedContext.tsx.md)
- [`src/frontend/features/pi/LegacySessionTab.tsx`](../../features/pi/LegacySessionTab.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../../features/pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/ThreadAsk.tsx`](../../features/pi/ThreadAsk.tsx.md)
- [`src/frontend/features/pi/ThreadPlot.tsx`](../../features/pi/ThreadPlot.tsx.md)
- [`src/frontend/features/pi/ThreadSubagents.tsx`](../../features/pi/ThreadSubagents.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../../features/pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/WorktreeNote.tsx`](../../features/pi/WorktreeNote.tsx.md)
- [`src/frontend/features/pi/btw.ts`](../../features/pi/btw.ts.md)
- [`src/frontend/features/pi/contextUsage.ts`](../../features/pi/contextUsage.ts.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../../features/pi/factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factoryView.tsx`](../../features/pi/factoryView.tsx.md)
- [`src/frontend/features/pi/findings/FindingActions.tsx`](../../features/pi/findings/FindingActions.tsx.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../../features/pi/findings/FindingPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/pi/findings/findingLevels.ts`](../../features/pi/findings/findingLevels.ts.md)
- [`src/frontend/features/pi/findings/fixMessage.ts`](../../features/pi/findings/fixMessage.ts.md)
- [`src/frontend/features/pi/inboxGroups.ts`](../../features/pi/inboxGroups.ts.md)
- [`src/frontend/features/pi/notifications.ts`](../../features/pi/notifications.ts.md)
- [`src/frontend/features/pi/openFile.tsx`](../../features/pi/openFile.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](../../features/pi/repo-map/RepoDocs.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](../../features/pi/repo-map/RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoNodePage.tsx`](../../features/pi/repo-map/RepoNodePage.tsx.md)
- [`src/frontend/features/pi/repo-map/repoGraphs.ts`](../../features/pi/repo-map/repoGraphs.ts.md)
- [`src/frontend/features/pi/repo-map/repoWiki.ts`](../../features/pi/repo-map/repoWiki.ts.md)
- [`src/frontend/features/pi/searchFocus.ts`](../../features/pi/searchFocus.ts.md)
- [`src/frontend/features/pi/session-page/News.tsx`](../../features/pi/session-page/News.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../../features/pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/snapSessionLog.tsx`](../../features/pi/session-page/snapSessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/useSessionLandings.ts`](../../features/pi/session-page/useSessionLandings.ts.md)
- [`src/frontend/features/pi/session-page/useSessionLog.ts`](../../features/pi/session-page/useSessionLog.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../../features/pi/usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useSkillCommands.ts`](../../features/pi/useSkillCommands.ts.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](../../features/pi/useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadContextBreakdown.ts`](../../features/pi/useThreadContextBreakdown.ts.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../../features/pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../../features/pi/useThreadTurnActions.ts.md)
- [`src/frontend/features/pi/useThreadWork.ts`](../../features/pi/useThreadWork.ts.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../../features/pi/useThreadWorkspace.tsx.md)
- [`src/frontend/features/pi/useWorkspacePreview.ts`](../../features/pi/useWorkspacePreview.ts.md)
- [`src/frontend/features/plugins/PluginTab.tsx`](../../features/plugins/PluginTab.tsx.md)
- [`src/frontend/features/plugins/hostApi.ts`](../../features/plugins/hostApi.ts.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../../features/schedules/TaskForm.tsx.md)
- [`src/frontend/features/settings/MachinesWindow.tsx`](../../features/settings/MachinesWindow.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../../features/settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/settings/NetworkMap.tsx`](../../features/settings/NetworkMap.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](../../features/settings/PromptEditor.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../../features/settings/ReasoningSelector.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/settings/VaultAccessWindow.tsx`](../../features/settings/VaultAccessWindow.tsx.md)
- [`src/frontend/features/settings/useModelSettings.tsx`](../../features/settings/useModelSettings.tsx.md)
- [`src/frontend/features/sharing/ShareButton.tsx`](../../features/sharing/ShareButton.tsx.md)
- [`src/frontend/features/sharing/useSharedResource.ts`](../../features/sharing/useSharedResource.ts.md)
- [`src/frontend/features/sign-in/SignInControl.tsx`](../../features/sign-in/SignInControl.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](../../features/sign-in/SignInDialog.tsx.md)
- [`src/frontend/features/sign-in/loginsResource.ts`](../../features/sign-in/loginsResource.ts.md)
- [`src/frontend/features/sign-in/useSignInFlow.ts`](../../features/sign-in/useSignInFlow.ts.md)
- [`src/frontend/features/store/LibraryDetail.tsx`](../../features/store/LibraryDetail.tsx.md)
- [`src/frontend/features/store/libraryItems.ts`](../../features/store/libraryItems.ts.md)
- [`src/frontend/features/store/libraryTabs.tsx`](../../features/store/libraryTabs.tsx.md)
- [`src/frontend/features/store/piPackages.tsx`](../../features/store/piPackages.tsx.md)
- [`src/frontend/features/threads/PendingMessages.tsx`](../../features/threads/PendingMessages.tsx.md)
- [`src/frontend/features/threads/renderers.ts`](../../features/threads/renderers.ts.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../features/threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../../features/threads/threadLists.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../features/threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadUsage.ts`](../../features/threads/threadUsage.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../features/threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useRejections.ts`](../../features/threads/useRejections.ts.md)
- [`src/frontend/features/threads/useSupervisedWork.ts`](../../features/threads/useSupervisedWork.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../../features/threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadBranches.ts`](../../features/threads/useThreadBranches.ts.md)
- [`src/frontend/features/threads/useThreadCommands.ts`](../../features/threads/useThreadCommands.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../../features/threads/useThreadFollowUps.ts.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../../features/threads/useThreadSecrets.ts.md)
- [`src/frontend/features/threads/useThreadShell.ts`](../../features/threads/useThreadShell.ts.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../../features/workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../../features/workbench/WorkbenchChat.tsx.md)
- [`src/frontend/features/workbench/usePreparedWorkbench.ts`](../../features/workbench/usePreparedWorkbench.ts.md)
- [`src/frontend/features/zettelkasten/MoveMenu.tsx`](../../features/zettelkasten/MoveMenu.tsx.md)
- [`src/frontend/features/zettelkasten/Note.tsx`](../../features/zettelkasten/Note.tsx.md)
- [`src/frontend/features/zettelkasten/NoteEditor.tsx`](../../features/zettelkasten/NoteEditor.tsx.md)
- [`src/frontend/features/zettelkasten/NoteGraph.tsx`](../../features/zettelkasten/NoteGraph.tsx.md)
- [`src/frontend/features/zettelkasten/noteLinks.ts`](../../features/zettelkasten/noteLinks.ts.md)
- [`src/frontend/features/zettelkasten/useZettelkasten.ts`](../../features/zettelkasten/useZettelkasten.ts.md)
- [`src/frontend/hooks/useConnectionState.ts`](../../hooks/useConnectionState.ts.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../../hooks/useDocumentChat.ts.md)
- [`src/frontend/hooks/useFactoryNotices.ts`](../../hooks/useFactoryNotices.ts.md)
- [`src/frontend/hooks/useFactoryRead.ts`](../../hooks/useFactoryRead.ts.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../../hooks/useFollowFiles.ts.md)
- [`src/frontend/hooks/useLatexBuild.ts`](../../hooks/useLatexBuild.ts.md)
- [`src/frontend/hooks/usePreviewModels.ts`](../../hooks/usePreviewModels.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/hooks/useSpeechInput.ts`](../../hooks/useSpeechInput.ts.md)
- [`src/frontend/lib/canvasExport.ts`](../canvasExport.ts.md)
- [`src/frontend/lib/canvasRender.ts`](../canvasRender.ts.md)
- [`src/frontend/lib/chatTurn.ts`](../chatTurn.ts.md)
- [`src/frontend/lib/clientSetup.ts`](../clientSetup.ts.md)
- [`src/frontend/lib/perf/index.ts`](../perf/index.ts.md)
- [`src/frontend/lib/perf/records.ts`](../perf/records.ts.md)
- [`src/frontend/lib/perf/sending.ts`](../perf/sending.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../settings/userSettings.ts.md)
- [`src/frontend/lib/theme/customTheme.ts`](../theme/customTheme.ts.md)
- [`src/frontend/lib/theme/startupTheme.ts`](../theme/startupTheme.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../workbenchLead.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ApiError`](http/request.ts.md#interface-ApiError) | re-export | ×22 | ×30 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/index.ts:9` |
| [`callFactory`](api/factory.ts.md#interface-callFactory) | re-export | ×22 | ×34 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`LiveThreadState`](state/liveThread.ts.md#interface-LiveThreadState) | re-export | ×20 | ×68 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:24` |
| [`liveThread`](state/liveThread.ts.md#interface-liveThread) | re-export | ×17 | ×22 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:24` |
| [`ThreadItem`](../domain/threads.ts.md#interface-ThreadItem) | re-export | ×13 | ×49 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`SessionRow`](state/sessionRows.ts.md#interface-SessionRow) | re-export | ×12 | ×54 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`fileViewerRawUrl`](urls.ts.md#interface-fileViewerRawUrl) | re-export | ×12 | ×15 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`loadFileViewerText`](api/fileroots.ts.md#interface-loadFileViewerText) | re-export | ×11 | ×19 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`FACTORY_VIEWS`](state/factoryViews.ts.md#interface-FACTORY_VIEWS) | re-export | ×7 | ×12 | from src/frontend/lib/client/state/factoryViews.ts | `src/frontend/lib/client/index.ts:22` |
| [`ModelRef`](../domain/threads.ts.md#interface-ModelRef) | re-export | ×7 | ×17 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`TakenBackMessage`](../domain/threads.ts.md#interface-TakenBackMessage) | re-export | ×7 | ×8 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadSummary`](../domain/threads.ts.md#interface-ThreadSummary) | re-export | ×7 | ×12 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`Transcript`](state/threadTypes.ts.md#interface-Transcript) | re-export | ×7 | ×10 | from src/frontend/lib/client/state/threadTypes.ts | `src/frontend/lib/client/index.ts:30` |
| [`projectDocumentsResource`](state/resources.ts.md#interface-projectDocumentsResource) | re-export | ×7 | ×7 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`refresh`](state/resource.ts.md#interface-refresh) | re-export | ×7 | ×7 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`sendToThread`](api/threads.ts.md#interface-sendToThread) | re-export | ×7 | ×9 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`writeRootFile`](api/fileroots.ts.md#interface-writeRootFile) | re-export | ×7 | ×7 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`OutgoingImage`](../domain/threads.ts.md#interface-OutgoingImage) | re-export | ×6 | ×10 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`PiRepository`](api/pi.ts.md#interface-PiRepository) | re-export | ×6 | ×21 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`SessionStatus`](state/sessionRows.ts.md#interface-SessionStatus) | re-export | ×6 | ×17 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`factoryRead`](state/factoryReads.ts.md#interface-factoryRead) | re-export | ×6 | ×6 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`fetchBytes`](http/bytes.ts.md#interface-fetchBytes) | re-export | ×6 | ×6 | from src/frontend/lib/client/http/bytes.ts | `src/frontend/lib/client/index.ts:5` |
| [`onFileMove`](state/fileEvents.ts.md#interface-onFileMove) | re-export | ×6 | ×7 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`projectsResource`](state/resources.ts.md#interface-projectsResource) | re-export | ×6 | ×9 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`ChatListing`](api/chat.ts.md#interface-ChatListing) | re-export | ×5 | ×16 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`ZettelkastenEntry`](api/zettelkasten.ts.md#interface-ZettelkastenEntry) | re-export | ×5 | ×11 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`briefingsResource`](state/threadWorkspace.ts.md#interface-briefingsResource) | re-export | ×5 | ×5 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`canvasEndpoint`](api/canvases.ts.md#interface-canvasEndpoint) | re-export | ×5 | ×5 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`threadWorkspaceResource`](state/threadWorkspace.ts.md#interface-threadWorkspaceResource) | re-export | ×5 | ×10 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`ConnectionState`](streams/connection.ts.md#interface-ConnectionState) | re-export | ×4 | ×6 | from src/frontend/lib/client/streams/connection.ts | `src/frontend/lib/client/index.ts:13` |
| [`Json`](../domain/threads.ts.md#interface-Json) | re-export | ×4 | ×7 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadImage`](../domain/threads.ts.md#interface-ThreadImage) | re-export | ×4 | ×10 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`attachReference`](api/references.ts.md#interface-attachReference) | re-export | ×4 | ×5 | from src/frontend/lib/client/api/references.ts | `src/frontend/lib/client/index.ts:10` |
| [`configureClient`](setup.ts.md#interface-configureClient) | re-export | ×4 | ×4 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`fetchThreadBranches`](api/threads.ts.md#interface-fetchThreadBranches) | re-export | ×4 | ×5 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadChatHistory`](api/chat.ts.md#interface-loadChatHistory) | re-export | ×4 | ×6 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`mediaSource`](api/uploads.ts.md#interface-mediaSource) | re-export | ×4 | ×7 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`modelsResource`](state/resources.ts.md#interface-modelsResource) | re-export | ×4 | ×5 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`notesResource`](state/resources.ts.md#interface-notesResource) | re-export | ×4 | ×5 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`rootTreeKey`](state/resources.ts.md#interface-rootTreeKey) | re-export | ×4 | ×6 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`rootTreeResource`](state/resources.ts.md#interface-rootTreeResource) | re-export | ×4 | ×6 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`syncCursorReady`](streams/changes.ts.md#interface-syncCursorReady) | re-export | ×4 | ×4 | from src/frontend/lib/client/streams/changes.ts | `src/frontend/lib/client/index.ts:12` |
| [`uploadFile`](api/uploads.ts.md#interface-uploadFile) | re-export | ×4 | ×5 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`watchCheckouts`](streams/fileWatch.ts.md#interface-watchCheckouts) | re-export | ×4 | ×4 | from src/frontend/lib/client/streams/fileWatch.ts | `src/frontend/lib/client/index.ts:15` |
| [`FindingRef`](api/findings.ts.md#interface-FindingRef) | re-export | ×3 | ×21 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`FindingsPanel`](api/findings.ts.md#interface-FindingsPanel) | re-export | ×3 | ×11 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`Harness`](../domain/threads.ts.md#interface-Harness) | re-export | ×3 | ×5 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`Login`](api/logins.ts.md#interface-Login) | re-export | ×3 | ×7 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`UserSettingsData`](api/system.ts.md#interface-UserSettingsData) | re-export | ×3 | ×24 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`agentsResource`](state/resources.ts.md#interface-agentsResource) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`archiveSessionRow`](state/sessionRows.ts.md#interface-archiveSessionRow) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`claudeApiKeysResource`](state/resources.ts.md#interface-claudeApiKeysResource) | re-export | ×3 | ×5 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`createDocument`](api/documents.ts.md#interface-createDocument) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`interruptThread`](api/threads.ts.md#interface-interruptThread) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`markThreadRead`](state/sessionRows.ts.md#interface-markThreadRead) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`onFileRemoval`](state/fileEvents.ts.md#interface-onFileRemoval) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`pinSessionRow`](state/sessionRows.ts.md#interface-pinSessionRow) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`prepareWorkbench`](api/workbench.ts.md#interface-prepareWorkbench) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`promptsResource`](state/resources.ts.md#interface-promptsResource) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`resourceFamily`](state/resource.ts.md#interface-resourceFamily) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`rewriteImages`](urls.ts.md#interface-rewriteImages) | re-export | ×3 | ×3 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`saveChat`](api/projects.ts.md#interface-saveChat) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`watchDocumentLists`](state/resources.ts.md#interface-watchDocumentLists) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`writeBinaryDocument`](api/documents.ts.md#interface-writeBinaryDocument) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`ApiCredit`](api/system.ts.md#interface-ApiCredit) | re-export | ×2 | ×5 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`BrowserPage`](streams/threadBrowser.ts.md#interface-BrowserPage) | re-export | ×2 | ×3 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserStatus`](streams/threadBrowser.ts.md#interface-BrowserStatus) | re-export | ×2 | ×4 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`CanvasEndpoint`](api/canvases.ts.md#interface-CanvasEndpoint) | re-export | ×2 | ×5 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`FactoryTopic`](streams/factoryChanges.ts.md#interface-FactoryTopic) | re-export | ×2 | ×3 | from src/frontend/lib/client/streams/factoryChanges.ts | `src/frontend/lib/client/index.ts:14` |
| [`FindingHead`](api/findings.ts.md#interface-FindingHead) | re-export | ×2 | ×17 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`HostChoice`](api/system.ts.md#interface-HostChoice) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`IDLE_SESSION_STATUS`](state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`LoginMethod`](api/logins.ts.md#interface-LoginMethod) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`MachineStatus`](api/system.ts.md#interface-MachineStatus) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`NOTICE_REST_MS`](streams/pacedRuns.ts.md#interface-NOTICE_REST_MS) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/pacedRuns.ts | `src/frontend/lib/client/index.ts:16` |
| [`OpenedWorkbenchChat`](api/workbench.ts.md#interface-OpenedWorkbenchChat) | re-export | ×2 | ×9 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`PacedRuns`](streams/pacedRuns.ts.md#interface-PacedRuns) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/pacedRuns.ts | `src/frontend/lib/client/index.ts:16` |
| [`PageRecord`](api/perf.ts.md#interface-PageRecord) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/perf.ts | `src/frontend/lib/client/index.ts:9` |
| [`PendingMessage`](../domain/threads.ts.md#interface-PendingMessage) | re-export | ×2 | ×5 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`PiFileScope`](api/pi.ts.md#interface-PiFileScope) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`Resource`](state/resource.ts.md#interface-Resource) | re-export | ×2 | ×8 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`SendMode`](../domain/threads.ts.md#interface-SendMode) | re-export | ×2 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`SignInFlow`](api/logins.ts.md#interface-SignInFlow) | re-export | ×2 | ×6 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`StoreItem`](api/library.ts.md#interface-StoreItem) | re-export | ×2 | ×7 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`StoreItemDetail`](api/library.ts.md#interface-StoreItemDetail) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`WorkspaceJob`](state/sessionRows.ts.md#interface-WorkspaceJob) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`addFileRoot`](api/fileroots.ts.md#interface-addFileRoot) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`allDocumentsResource`](state/resources.ts.md#interface-allDocumentsResource) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`announceFileChange`](state/fileEvents.ts.md#interface-announceFileChange) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`apiRoot`](urls.ts.md#interface-apiRoot) | re-export | ×2 | ×2 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`applyArchitectureOperations`](api/architecture.ts.md#interface-applyArchitectureOperations) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`architectureResource`](state/resources.ts.md#interface-architectureResource) | re-export | ×2 | ×7 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`cascadeDelete`](api/chat.ts.md#interface-cascadeDelete) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`claudeAccountsResource`](state/resources.ts.md#interface-claudeAccountsResource) | re-export | ×2 | ×4 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`createThread`](state/threadLists.ts.md#interface-createThread) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/threadLists.ts | `src/frontend/lib/client/index.ts:29` |
| [`currentConnectionPool`](http/request.ts.md#interface-currentConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/index.ts:9` |
| [`currentReadMarks`](state/sessionRows.ts.md#interface-currentReadMarks) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`deleteDocument`](state/documentChanges.ts.md#interface-deleteDocument) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:20` |
| [`deleteSessionRow`](state/sessionRows.ts.md#interface-deleteSessionRow) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`deleteThread`](api/threads.ts.md#interface-deleteThread) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchLegacySessionItems`](api/threads.ts.md#interface-fetchLegacySessionItems) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPiRepositories`](api/pi.ts.md#interface-fetchPiRepositories) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchRootDiffFiles`](api/git.ts.md#interface-fetchRootDiffFiles) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadCommands`](api/threads.ts.md#interface-fetchThreadCommands) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadDefaults`](api/threads.ts.md#interface-fetchThreadDefaults) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fileRootsEnabledResource`](state/resources.ts.md#interface-fileRootsEnabledResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`findSynctexSource`](api/latex.ts.md#interface-findSynctexSource) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`getApiBase`](setup.ts.md#interface-getApiBase) | re-export | ×2 | ×2 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`harnessesResource`](state/threadLists.ts.md#interface-harnessesResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/threadLists.ts | `src/frontend/lib/client/index.ts:29` |
| [`hostKey`](api/system.ts.md#interface-hostKey) | re-export | ×2 | ×5 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`hostsResource`](state/resources.ts.md#interface-hostsResource) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`leaveConnectionPool`](http/request.ts.md#interface-leaveConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/index.ts:9` |
| [`listAllChats`](api/chat.ts.md#interface-listAllChats) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`listRootFiles`](api/fileroots.ts.md#interface-listRootFiles) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadCanvasSnapshot`](api/canvases.ts.md#interface-loadCanvasSnapshot) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadTexProject`](api/latex.ts.md#interface-loadTexProject) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`markWorkbenchChatInformed`](api/workbench.ts.md#interface-markWorkbenchChatInformed) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`markZettelkastenNoteRead`](api/zettelkasten.ts.md#interface-markZettelkastenNoteRead) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`observeFactoryChanges`](streams/factoryChanges.ts.md#interface-observeFactoryChanges) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/factoryChanges.ts | `src/frontend/lib/client/index.ts:14` |
| [`observeThreadSocket`](streams/threadSocket.ts.md#interface-observeThreadSocket) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/threadSocket.ts | `src/frontend/lib/client/index.ts:19` |
| [`onResourcesReset`](state/resource.ts.md#interface-onResourcesReset) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`pacedRuns`](streams/pacedRuns.ts.md#interface-pacedRuns) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/pacedRuns.ts | `src/frontend/lib/client/index.ts:16` |
| [`parseFiles`](api/uploads.ts.md#interface-parseFiles) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`piCatalogResource`](state/resources.ts.md#interface-piCatalogResource) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`postSideQuestion`](api/threads.ts.md#interface-postSideQuestion) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`readThreadWorkspaceDiff`](api/threadWorkspace.ts.md#interface-readThreadWorkspaceDiff) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`refreshProviderUsage`](state/resources.ts.md#interface-refreshProviderUsage) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`refreshRootTree`](state/resources.ts.md#interface-refreshRootTree) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`renameDocument`](state/documentChanges.ts.md#interface-renameDocument) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:20` |
| [`reportWidgetError`](api/threads.ts.md#interface-reportWidgetError) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`retryThreadWorkspace`](api/threadWorkspace.ts.md#interface-retryThreadWorkspace) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`revalidateMounts`](state/resources.ts.md#interface-revalidateMounts) | re-export | ×2 | ×4 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`runThreadCommand`](api/threads.ts.md#interface-runThreadCommand) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`searchChats`](api/chat.ts.md#interface-searchChats) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`searchSessionThreads`](state/sessionRows.ts.md#interface-searchSessionThreads) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`sessionRowsResource`](state/sessionRows.ts.md#interface-sessionRowsResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`sessionStatus`](state/sessionRows.ts.md#interface-sessionStatus) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`subagentThreadsResource`](state/threadWorkspace.ts.md#interface-subagentThreadsResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`subscribeFactoryReads`](state/factoryReads.ts.md#interface-subscribeFactoryReads) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`subscribeToCanvasMutationBatches`](streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/canvas.ts | `src/frontend/lib/client/index.ts:11` |
| [`threadWidgetPageUrl`](urls.ts.md#interface-threadWidgetPageUrl) | re-export | ×2 | ×2 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`unmergedThreadsResource`](state/threadWorkspace.ts.md#interface-unmergedThreadsResource) | re-export | ×2 | ×4 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`uploadFactoryImage`](api/factory.ts.md#interface-uploadFactoryImage) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`writeArchitectureSource`](api/architecture.ts.md#interface-writeArchitectureSource) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`zettelkastenNote`](api/zettelkasten.ts.md#interface-zettelkastenNote) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`BrowserConnection`](streams/threadBrowser.ts.md#interface-BrowserConnection) | re-export | ×1 | ×3 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserFrame`](streams/threadBrowser.ts.md#interface-BrowserFrame) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserInput`](streams/threadBrowser.ts.md#interface-BrowserInput) | re-export | ×1 | ×2 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserPageCopy`](streams/threadBrowser.ts.md#interface-BrowserPageCopy) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`Capability`](../domain/threads.ts.md#interface-Capability) | re-export | ×1 | ×3 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ChatSearchHit`](api/chat.ts.md#interface-ChatSearchHit) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`ChatSearchMatch`](api/chat.ts.md#interface-ChatSearchMatch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`ClientPlatform`](setup.ts.md#interface-ClientPlatform) | re-export | ×1 | ×1 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`ContextBreakdown`](../domain/threads.ts.md#interface-ContextBreakdown) | re-export | ×1 | ×5 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ContextUsage`](../domain/threads.ts.md#interface-ContextUsage) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`Dialog`](state/threadTypes.ts.md#interface-Dialog) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadTypes.ts | `src/frontend/lib/client/index.ts:30` |
| [`Explanation`](api/findings.ts.md#interface-Explanation) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`FactoryReadAction`](state/factoryReads.ts.md#interface-FactoryReadAction) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`FactoryReadAnswers`](state/factoryReads.ts.md#interface-FactoryReadAnswers) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`FactoryViewRead`](state/factoryViews.ts.md#interface-FactoryViewRead) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryViews.ts | `src/frontend/lib/client/index.ts:22` |
| [`FactoryWork`](state/sessionRows.ts.md#interface-FactoryWork) | re-export | ×1 | ×7 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`FileMove`](state/fileEvents.ts.md#interface-FileMove) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`FindingDetails`](api/findings.ts.md#interface-FindingDetails) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`LegacySessionItems`](api/threads.ts.md#interface-LegacySessionItems) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`LiveNotice`](state/liveThread.ts.md#interface-LiveNotice) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:24` |
| [`LiveThread`](state/liveThread.ts.md#interface-LiveThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:24` |
| [`Machine`](api/system.ts.md#interface-Machine) | re-export | ×1 | ×12 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`MouseButton`](streams/threadBrowser.ts.md#interface-MouseButton) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`NestedToolCall`](../domain/threads.ts.md#interface-NestedToolCall) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`NoticeAction`](../domain/threads.ts.md#interface-NoticeAction) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`PanelSection`](api/findings.ts.md#interface-PanelSection) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`PluginEntry`](api/plugins.ts.md#interface-PluginEntry) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/index.ts:9` |
| [`PreparedWorkbench`](api/workbench.ts.md#interface-PreparedWorkbench) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`RemoveTurnOptions`](api/threads.ts.md#interface-RemoveTurnOptions) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`ResourceFamily`](state/resource.ts.md#interface-ResourceFamily) | re-export | ×1 | ×5 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`SESSION_WAVE_PARTS`](state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryViews.ts | `src/frontend/lib/client/index.ts:22` |
| [`SessionNode`](state/sessionRows.ts.md#interface-SessionNode) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`ShareAccess`](api/shareLinks.ts.md#interface-ShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`ShareTarget`](api/shareLinks.ts.md#interface-ShareTarget) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`SharedResource`](api/shareLinks.ts.md#interface-SharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`SignInQuestion`](api/logins.ts.md#interface-SignInQuestion) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`StoreItemIdentity`](api/library.ts.md#interface-StoreItemIdentity) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`StoreItemKind`](api/library.ts.md#interface-StoreItemKind) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`ThreadBrowserSession`](streams/threadBrowser.ts.md#interface-ThreadBrowserSession) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`ThreadCommand`](../domain/threads.ts.md#interface-ThreadCommand) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadContextFold`](../domain/threads.ts.md#interface-ThreadContextFold) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadId`](../domain/threads.ts.md#interface-ThreadId) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadStatus`](../domain/threads.ts.md#interface-ThreadStatus) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadUsage`](../domain/threads.ts.md#interface-ThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`TurnId`](../domain/threads.ts.md#interface-TurnId) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`UnansweredRequestError`](http/sse.ts.md#interface-UnansweredRequestError) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/sse.ts | `src/frontend/lib/client/index.ts:7` |
| [`UsageReset`](api/system.ts.md#interface-UsageReset) | re-export | ×1 | ×4 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`VaultAccessEntry`](api/vaultAccess.ts.md#interface-VaultAccessEntry) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`ZettelkastenNote`](api/zettelkasten.ts.md#interface-ZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`addDocument`](api/documents.ts.md#interface-addDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`addProjectCard`](api/projects.ts.md#interface-addProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`addRootFilesToProject`](api/documents.ts.md#interface-addRootFilesToProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`announceFileClosed`](state/fileEvents.ts.md#interface-announceFileClosed) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`answerSignIn`](api/logins.ts.md#interface-answerSignIn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`answerThreadDialog`](api/threads.ts.md#interface-answerThreadDialog) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`answerThreadSecret`](api/threads.ts.md#interface-answerThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`apiWsUrl`](urls.ts.md#interface-apiWsUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`applyToolCallEvent`](http/streaming.ts.md#interface-applyToolCallEvent) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/streaming.ts | `src/frontend/lib/client/index.ts:8` |
| [`approveThreadPasskey`](api/threads.ts.md#interface-approveThreadPasskey) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`archiveThread`](api/threads.ts.md#interface-archiveThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`backendConfigResource`](state/resources.ts.md#interface-backendConfigResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`browseDirectories`](api/fileroots.ts.md#interface-browseDirectories) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`buildLatex`](api/latex.ts.md#interface-buildLatex) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`cacheHitRateOf`](state/threadUsage.ts.md#interface-cacheHitRateOf) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadUsage.ts | `src/frontend/lib/client/index.ts:31` |
| [`callPluginAction`](api/plugins.ts.md#interface-callPluginAction) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/index.ts:9` |
| [`cancelSignIn`](api/logins.ts.md#interface-cancelSignIn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`chatFileUrl`](urls.ts.md#interface-chatFileUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`chatToolsResource`](state/resources.ts.md#interface-chatToolsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`chooseTexRoot`](api/latex.ts.md#interface-chooseTexRoot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`cloneFileRoot`](api/fileroots.ts.md#interface-cloneFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`connectionState`](streams/connection.ts.md#interface-connectionState) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/connection.ts | `src/frontend/lib/client/index.ts:13` |
| [`createArchitectureSource`](api/architecture.ts.md#interface-createArchitectureSource) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`createBranch`](api/chat.ts.md#interface-createBranch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`createChatStream`](api/chat.ts.md#interface-createChatStream) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`createOCRStream`](api/system.ts.md#interface-createOCRStream) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`createProject`](api/projects.ts.md#interface-createProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`createPrompt`](api/models.ts.md#interface-createPrompt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`createResource`](state/resource.ts.md#interface-createResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`createScheduledTask`](api/schedules.ts.md#interface-createScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`createShare`](api/shareLinks.ts.md#interface-createShare) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`createTexProjectFile`](api/latex.ts.md#interface-createTexProjectFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`createWorkbenchDocument`](api/workbench.ts.md#interface-createWorkbenchDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`createWorktree`](api/git.ts.md#interface-createWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`createZettelkastenFolder`](api/zettelkasten.ts.md#interface-createZettelkastenFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`declineThreadSecret`](api/threads.ts.md#interface-declineThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`decodeChatStreamEvent`](http/streaming.ts.md#interface-decodeChatStreamEvent) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/streaming.ts | `src/frontend/lib/client/index.ts:8` |
| [`deleteArchitectureSources`](api/architecture.ts.md#interface-deleteArchitectureSources) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteAttachment`](api/uploads.ts.md#interface-deleteAttachment) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteProject`](api/projects.ts.md#interface-deleteProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteProjectCard`](api/projects.ts.md#interface-deleteProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`deletePrompt`](api/models.ts.md#interface-deletePrompt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteScheduledTask`](api/schedules.ts.md#interface-deleteScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteWorktreeBranch`](api/git.ts.md#interface-deleteWorktreeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteZettelkastenFolder`](api/zettelkasten.ts.md#interface-deleteZettelkastenFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteZettelkastenNote`](api/zettelkasten.ts.md#interface-deleteZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`deviceHeaders`](http/deviceId.ts.md#interface-deviceHeaders) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/deviceId.ts | `src/frontend/lib/client/index.ts:6` |
| [`dismissFindings`](api/findings.ts.md#interface-dismissFindings) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`editTopics`](api/memory.ts.md#interface-editTopics) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/memory.ts | `src/frontend/lib/client/index.ts:9` |
| [`editZettelkastenNote`](api/zettelkasten.ts.md#interface-editZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`enableScheduledTask`](api/schedules.ts.md#interface-enableScheduledTask) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchChatSkills`](api/chat.ts.md#interface-fetchChatSkills) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchHosts`](api/system.ts.md#interface-fetchHosts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchKernelSpecs`](api/jupyter.ts.md#interface-fetchKernelSpecs) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/jupyter.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchLogins`](api/logins.ts.md#interface-fetchLogins) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchMachineStatuses`](api/system.ts.md#interface-fetchMachineStatuses) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchMachines`](api/system.ts.md#interface-fetchMachines) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchModels`](api/models.ts.md#interface-fetchModels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPiCatalog`](api/models.ts.md#interface-fetchPiCatalog) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPiFiles`](api/pi.ts.md#interface-fetchPiFiles) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPiPackages`](api/pi.ts.md#interface-fetchPiPackages) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPlotFigure`](api/chat.ts.md#interface-fetchPlotFigure) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPromptBlocks`](api/models.ts.md#interface-fetchPromptBlocks) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPromptList`](api/models.ts.md#interface-fetchPromptList) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPromptRaw`](api/models.ts.md#interface-fetchPromptRaw) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPrompts`](api/models.ts.md#interface-fetchPrompts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchRootDiffContent`](api/git.ts.md#interface-fetchRootDiffContent) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchRootFileDiff`](api/git.ts.md#interface-fetchRootFileDiff) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchScheduledTasks`](api/schedules.ts.md#interface-fetchScheduledTasks) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchSessionLog`](api/threads.ts.md#interface-fetchSessionLog) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchSideQuestions`](api/threads.ts.md#interface-fetchSideQuestions) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchSignIn`](api/logins.ts.md#interface-fetchSignIn) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchSkills`](api/threads.ts.md#interface-fetchSkills) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchStoreItem`](api/library.ts.md#interface-fetchStoreItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchStoreItems`](api/library.ts.md#interface-fetchStoreItems) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchTaskRuns`](api/schedules.ts.md#interface-fetchTaskRuns) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThread`](api/threads.ts.md#interface-fetchThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadConfiguration`](api/threads.ts.md#interface-fetchThreadConfiguration) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadContextBreakdown`](api/threads.ts.md#interface-fetchThreadContextBreakdown) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadPlot`](api/threads.ts.md#interface-fetchThreadPlot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadSecrets`](api/threads.ts.md#interface-fetchThreadSecrets) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadUsage`](api/threads.ts.md#interface-fetchThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchToolOutput`](api/threads.ts.md#interface-fetchToolOutput) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchUsageReport`](api/threads.ts.md#interface-fetchUsageReport) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchUserSettings`](api/system.ts.md#interface-fetchUserSettings) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchVaultAccess`](api/vaultAccess.ts.md#interface-fetchVaultAccess) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchWorkbenchChats`](api/workbench.ts.md#interface-fetchWorkbenchChats) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`fileRootPaths`](api/fileroots.ts.md#interface-fileRootPaths) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`fileRootTree`](api/fileroots.ts.md#interface-fileRootTree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`findSlideEnd`](api/latex.ts.md#interface-findSlideEnd) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`findSynctexView`](api/latex.ts.md#interface-findSynctexView) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`forgetProjectDocuments`](state/resources.ts.md#interface-forgetProjectDocuments) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`getFactoryPreview`](api/factory.ts.md#interface-getFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`getFactoryTaskDiff`](api/factory.ts.md#interface-getFactoryTaskDiff) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`heldFactoryAnswers`](state/factoryReads.ts.md#interface-heldFactoryAnswers) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`historiesResource`](state/resources.ts.md#interface-historiesResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`holdsUnmergedWork`](state/threadWorkspace.ts.md#interface-holdsUnmergedWork) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`installConnectorAt`](api/library.ts.md#interface-installConnectorAt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`installStoreItem`](api/library.ts.md#interface-installStoreItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`isBackendReachable`](api/system.ts.md#interface-isBackendReachable) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`isThreadSocketOpen`](streams/threadSocket.ts.md#interface-isThreadSocketOpen) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadSocket.ts | `src/frontend/lib/client/index.ts:19` |
| [`keepLocalFile`](api/uploads.ts.md#interface-keepLocalFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`keepThreadPreview`](api/threadWorkspace.ts.md#interface-keepThreadPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`landThreadWorkspace`](api/threadWorkspace.ts.md#interface-landThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`latexPreviewUrl`](urls.ts.md#interface-latexPreviewUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`listDecided`](api/decisions.ts.md#interface-listDecided) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/decisions.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadBackendConfigAtStart`](state/resources.ts.md#interface-loadBackendConfigAtStart) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`loadLatexTemplates`](api/latex.ts.md#interface-loadLatexTemplates) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadPluginPage`](api/plugins.ts.md#interface-loadPluginPage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadProject`](api/projects.ts.md#interface-loadProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`localFile`](api/uploads.ts.md#interface-localFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`markReportsSeen`](api/threads.ts.md#interface-markReportsSeen) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`mergeBranch`](api/chat.ts.md#interface-mergeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`moveDocument`](state/documentChanges.ts.md#interface-moveDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:20` |
| [`moveDocumentToFolder`](state/documentChanges.ts.md#interface-moveDocumentToFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:20` |
| [`moveHistoryItem`](api/chat.ts.md#interface-moveHistoryItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`moveProjectCard`](api/projects.ts.md#interface-moveProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`moveZettelkastenNote`](api/zettelkasten.ts.md#interface-moveZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`neovimSessionUrl`](urls.ts.md#interface-neovimSessionUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`objectUrlOf`](api/uploads.ts.md#interface-objectUrlOf) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`observeSessionThreads`](state/sessionRows.ts.md#interface-observeSessionThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`onFileChange`](state/fileEvents.ts.md#interface-onFileChange) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`onFileClosed`](state/fileEvents.ts.md#interface-onFileClosed) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`onForeground`](setup.ts.md#interface-onForeground) | re-export | ×1 | ×1 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`onOnline`](setup.ts.md#interface-onOnline) | re-export | ×1 | ×2 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`openDefaultWorktree`](api/git.ts.md#interface-openDefaultWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`openPdfAnnotations`](api/canvases.ts.md#interface-openPdfAnnotations) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`openThreadBrowser`](streams/threadBrowser.ts.md#interface-openThreadBrowser) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`openWorkbenchChat`](api/workbench.ts.md#interface-openWorkbenchChat) | re-export | ×1 | ×4 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`overruleDecided`](api/decisions.ts.md#interface-overruleDecided) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/decisions.ts | `src/frontend/lib/client/index.ts:9` |
| [`pastePiVideo`](api/pi.ts.md#interface-pastePiVideo) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`pickPreviewModel`](api/system.ts.md#interface-pickPreviewModel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`pluginsResource`](state/resources.ts.md#interface-pluginsResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`postTaskQuestion`](api/factory.ts.md#interface-postTaskQuestion) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`previewModelsResource`](state/resources.ts.md#interface-previewModelsResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`promoteToTexProject`](api/latex.ts.md#interface-promoteToTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`providerUsageResource`](state/resources.ts.md#interface-providerUsageResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`putThreadModel`](api/threads.ts.md#interface-putThreadModel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`readArchitecture`](api/architecture.ts.md#interface-readArchitecture) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`readFileRootRendered`](api/fileroots.ts.md#interface-readFileRootRendered) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`readFindingDetails`](api/findings.ts.md#interface-readFindingDetails) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`readFindingsPanel`](api/findings.ts.md#interface-readFindingsPanel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`readOnThreadChanges`](state/threadChanges.ts.md#interface-readOnThreadChanges) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadChanges.ts | `src/frontend/lib/client/index.ts:28` |
| [`readRepoMapGraph`](api/repoMap.ts.md#interface-readRepoMapGraph) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/repoMap.ts | `src/frontend/lib/client/index.ts:9` |
| [`readRepoMapPage`](api/repoMap.ts.md#interface-readRepoMapPage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/repoMap.ts | `src/frontend/lib/client/index.ts:9` |
| [`readRepoMapSearchIndex`](api/repoMap.ts.md#interface-readRepoMapSearchIndex) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/repoMap.ts | `src/frontend/lib/client/index.ts:9` |
| [`readSessionTranscript`](state/sessionRows.ts.md#interface-readSessionTranscript) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`readShareAccess`](api/shareLinks.ts.md#interface-readShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`readSharedResource`](api/shareLinks.ts.md#interface-readSharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`readTopic`](api/memory.ts.md#interface-readTopic) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/memory.ts | `src/frontend/lib/client/index.ts:9` |
| [`reasoningLevelsResource`](state/resources.ts.md#interface-reasoningLevelsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`refreshDocumentLists`](state/resources.ts.md#interface-refreshDocumentLists) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`refreshProjectDocuments`](state/resources.ts.md#interface-refreshProjectDocuments) | re-export | ×1 | ×6 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`refreshShownFactoryReads`](state/factoryReads.ts.md#interface-refreshShownFactoryReads) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`rejectDecision`](api/threads.ts.md#interface-rejectDecision) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`releaseObjectUrl`](api/uploads.ts.md#interface-releaseObjectUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeClaudeAccount`](api/system.ts.md#interface-removeClaudeAccount) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeClaudeApiKey`](api/system.ts.md#interface-removeClaudeApiKey) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeFileRoot`](api/fileroots.ts.md#interface-removeFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeStoreItem`](api/library.ts.md#interface-removeStoreItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeThreadTurn`](api/threads.ts.md#interface-removeThreadTurn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeVaultAccess`](api/vaultAccess.ts.md#interface-removeVaultAccess) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeWorktree`](api/git.ts.md#interface-removeWorktree) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`renameProject`](api/projects.ts.md#interface-renameProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`renameSessionRow`](state/sessionRows.ts.md#interface-renameSessionRow) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`renameThreadWorkspace`](api/threadWorkspace.ts.md#interface-renameThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`renameZettelkastenFolder`](api/zettelkasten.ts.md#interface-renameZettelkastenFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`reopenFindings`](api/findings.ts.md#interface-reopenFindings) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`replaceScheduledTask`](api/schedules.ts.md#interface-replaceScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`resetProviderUsage`](api/system.ts.md#interface-resetProviderUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`retryWhenStale`](state/resource.ts.md#interface-retryWhenStale) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`revalidateCheckout`](state/resources.ts.md#interface-revalidateCheckout) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`revalidateOnActivation`](state/resources.ts.md#interface-revalidateOnActivation) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`reviewThreadWorkspace`](api/threadWorkspace.ts.md#interface-reviewThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`revokeShare`](api/shareLinks.ts.md#interface-revokeShare) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`runScheduledTask`](api/schedules.ts.md#interface-runScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`runThreadShell`](api/threads.ts.md#interface-runThreadShell) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`sandboxAssetUrl`](urls.ts.md#interface-sandboxAssetUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`saveAllowedSecret`](api/vaultAccess.ts.md#interface-saveAllowedSecret) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveClaudeApiKey`](api/system.ts.md#interface-saveClaudeApiKey) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveMachines`](api/system.ts.md#interface-saveMachines) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveModelDefaults`](api/models.ts.md#interface-saveModelDefaults) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveModelProviders`](api/models.ts.md#interface-saveModelProviders) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveModelTabOrder`](api/models.ts.md#interface-saveModelTabOrder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`savePasskeyAccess`](api/vaultAccess.ts.md#interface-savePasskeyAccess) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`savePrompt`](api/models.ts.md#interface-savePrompt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`savePromptOrder`](api/models.ts.md#interface-savePromptOrder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`searchRootFiles`](api/fileroots.ts.md#interface-searchRootFiles) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`selectThreadPreview`](api/threadWorkspace.ts.md#interface-selectThreadPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`sendPageRecords`](api/perf.ts.md#interface-sendPageRecords) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/perf.ts | `src/frontend/lib/client/index.ts:9` |
| [`sessionForest`](state/sessionRows.ts.md#interface-sessionForest) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`setProjectArchived`](api/projects.ts.md#interface-setProjectArchived) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`settleRunningToolCalls`](http/streaming.ts.md#interface-settleRunningToolCalls) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/streaming.ts | `src/frontend/lib/client/index.ts:8` |
| [`shareLinkUrl`](api/shareLinks.ts.md#interface-shareLinkUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`sharedCanvasEndpoint`](api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`sharedContentUrl`](api/shareLinks.ts.md#interface-sharedContentUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`shutdownKernel`](api/jupyter.ts.md#interface-shutdownKernel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/jupyter.ts | `src/frontend/lib/client/index.ts:9` |
| [`signOut`](api/logins.ts.md#interface-signOut) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`startFactoryPreview`](api/factory.ts.md#interface-startFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`startFindingsCleanUp`](api/findings.ts.md#interface-startFindingsCleanUp) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`startKernel`](api/jupyter.ts.md#interface-startKernel) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/jupyter.ts | `src/frontend/lib/client/index.ts:9` |
| [`startRedeploy`](api/system.ts.md#interface-startRedeploy) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`startSignIn`](api/logins.ts.md#interface-startSignIn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`steerThreadMessage`](api/threads.ts.md#interface-steerThreadMessage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`stopFactoryPreview`](api/factory.ts.md#interface-stopFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`stopThreadPreview`](api/threadWorkspace.ts.md#interface-stopThreadPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`storeWorkbenchDiagram`](api/workbench.ts.md#interface-storeWorkbenchDiagram) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`storeWorkbenchImage`](api/workbench.ts.md#interface-storeWorkbenchImage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`storeWorkbenchPlot`](api/workbench.ts.md#interface-storeWorkbenchPlot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`storeZettelkastenPlot`](api/zettelkasten.ts.md#interface-storeZettelkastenPlot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`subagentReportResource`](state/threadWorkspace.ts.md#interface-subagentReportResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`submitCanvasMutations`](api/canvases.ts.md#interface-submitCanvasMutations) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`subscribeConnectionState`](streams/connection.ts.md#interface-subscribeConnectionState) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/connection.ts | `src/frontend/lib/client/index.ts:13` |
| [`subscribeReadMarks`](state/sessionRows.ts.md#interface-subscribeReadMarks) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`subscribeToChanges`](streams/changes.ts.md#interface-subscribeToChanges) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/changes.ts | `src/frontend/lib/client/index.ts:12` |
| [`switchClaudeAccount`](api/system.ts.md#interface-switchClaudeAccount) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`takeBackThreadMessage`](api/threads.ts.md#interface-takeBackThreadMessage) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`templateSetsResource`](state/resources.ts.md#interface-templateSetsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`terminalSessionUrl`](urls.ts.md#interface-terminalSessionUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`threadOfSession`](state/sessionRows.ts.md#interface-threadOfSession) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`threadSubagentsResource`](state/threadWorkspace.ts.md#interface-threadSubagentsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`threadUsageResource`](state/threadUsage.ts.md#interface-threadUsageResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadUsage.ts | `src/frontend/lib/client/index.ts:31` |
| [`topicTree`](api/memory.ts.md#interface-topicTree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/memory.ts | `src/frontend/lib/client/index.ts:9` |
| [`transcribeDictation`](api/system.ts.md#interface-transcribeDictation) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`updateUserSettings`](api/system.ts.md#interface-updateUserSettings) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`watchBriefings`](state/threadChanges.ts.md#interface-watchBriefings) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadChanges.ts | `src/frontend/lib/client/index.ts:28` |
| [`watchFiles`](streams/fileWatch.ts.md#interface-watchFiles) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/fileWatch.ts | `src/frontend/lib/client/index.ts:15` |
| [`watchPlugin`](streams/pluginLive.ts.md#interface-watchPlugin) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/pluginLive.ts | `src/frontend/lib/client/index.ts:17` |
| [`watchSessionRows`](state/sessionRows.ts.md#interface-watchSessionRows) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`watchThreadWorkspace`](state/threadWorkspace.ts.md#interface-watchThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`worktreesKey`](state/resources.ts.md#interface-worktreesKey) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`worktreesResource`](state/resources.ts.md#interface-worktreesResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`writeDocument`](api/documents.ts.md#interface-writeDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`writeReference`](api/references.ts.md#interface-writeReference) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/references.ts | `src/frontend/lib/client/index.ts:10` |
| [`zettelkastenFolders`](api/zettelkasten.ts.md#interface-zettelkastenFolders) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`zettelkastenNotes`](api/zettelkasten.ts.md#interface-zettelkastenNotes) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |

<a id="interface-ApiError"></a>

**`ApiError`** · `src/frontend/lib/client/index.ts:9` · re-export · ×22 files · ×30 uses

Defined in [`src/frontend/lib/client/http/request.ts`](http/request.ts.md#interface-ApiError)

<a id="interface-callFactory"></a>

**`callFactory`** · `src/frontend/lib/client/index.ts:9` · re-export · ×22 files · ×34 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](api/factory.ts.md#interface-callFactory)

<a id="interface-LiveThreadState"></a>

**`LiveThreadState`** · `src/frontend/lib/client/index.ts:24` · re-export · ×20 files · ×68 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](state/liveThread.ts.md#interface-LiveThreadState)

<a id="interface-liveThread"></a>

**`liveThread`** · `src/frontend/lib/client/index.ts:24` · re-export · ×17 files · ×22 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](state/liveThread.ts.md#interface-liveThread)

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/frontend/lib/client/index.ts:30` · re-export · ×13 files · ×49 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-ThreadItem)

<a id="interface-SessionRow"></a>

**`SessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×12 files · ×54 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-SessionRow)

<a id="interface-fileViewerRawUrl"></a>

**`fileViewerRawUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×12 files · ×15 uses

Defined in [`src/frontend/lib/client/urls.ts`](urls.ts.md#interface-fileViewerRawUrl)

<a id="interface-loadFileViewerText"></a>

**`loadFileViewerText`** · `src/frontend/lib/client/index.ts:9` · re-export · ×11 files · ×19 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-loadFileViewerText)

<a id="interface-FACTORY_VIEWS"></a>

**`FACTORY_VIEWS`** · `src/frontend/lib/client/index.ts:22` · re-export · ×7 files · ×12 uses

Defined in [`src/frontend/lib/client/state/factoryViews.ts`](state/factoryViews.ts.md#interface-FACTORY_VIEWS)

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/frontend/lib/client/index.ts:30` · re-export · ×7 files · ×17 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-ModelRef)

<a id="interface-TakenBackMessage"></a>

**`TakenBackMessage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×7 files · ×8 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-TakenBackMessage)

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/frontend/lib/client/index.ts:30` · re-export · ×7 files · ×12 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-ThreadSummary)

<a id="interface-Transcript"></a>

**`Transcript`** · `src/frontend/lib/client/index.ts:30` · re-export · ×7 files · ×10 uses

Defined in [`src/frontend/lib/client/state/threadTypes.ts`](state/threadTypes.ts.md#interface-Transcript)

<a id="interface-projectDocumentsResource"></a>

**`projectDocumentsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×7 files · ×7 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-projectDocumentsResource)

<a id="interface-refresh"></a>

**`refresh`** · `src/frontend/lib/client/index.ts:25` · re-export · ×7 files · ×7 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](state/resource.ts.md#interface-refresh)

<a id="interface-sendToThread"></a>

**`sendToThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×7 files · ×9 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-sendToThread)

<a id="interface-writeRootFile"></a>

**`writeRootFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×7 files · ×7 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-writeRootFile)

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×6 files · ×10 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-OutgoingImage)

<a id="interface-PiRepository"></a>

**`PiRepository`** · `src/frontend/lib/client/index.ts:9` · re-export · ×6 files · ×21 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](api/pi.ts.md#interface-PiRepository)

<a id="interface-SessionStatus"></a>

**`SessionStatus`** · `src/frontend/lib/client/index.ts:27` · re-export · ×6 files · ×17 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-SessionStatus)

<a id="interface-factoryRead"></a>

**`factoryRead`** · `src/frontend/lib/client/index.ts:21` · re-export · ×6 files · ×6 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](state/factoryReads.ts.md#interface-factoryRead)

<a id="interface-fetchBytes"></a>

**`fetchBytes`** · `src/frontend/lib/client/index.ts:5` · re-export · ×6 files · ×6 uses

Defined in [`src/frontend/lib/client/http/bytes.ts`](http/bytes.ts.md#interface-fetchBytes)

<a id="interface-onFileMove"></a>

**`onFileMove`** · `src/frontend/lib/client/index.ts:23` · re-export · ×6 files · ×7 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](state/fileEvents.ts.md#interface-onFileMove)

<a id="interface-projectsResource"></a>

**`projectsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×6 files · ×9 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-projectsResource)

<a id="interface-ChatListing"></a>

**`ChatListing`** · `src/frontend/lib/client/index.ts:9` · re-export · ×5 files · ×16 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-ChatListing)

<a id="interface-ZettelkastenEntry"></a>

**`ZettelkastenEntry`** · `src/frontend/lib/client/index.ts:9` · re-export · ×5 files · ×11 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](api/zettelkasten.ts.md#interface-ZettelkastenEntry)

<a id="interface-briefingsResource"></a>

**`briefingsResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](state/threadWorkspace.ts.md#interface-briefingsResource)

<a id="interface-canvasEndpoint"></a>

**`canvasEndpoint`** · `src/frontend/lib/client/index.ts:9` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](api/canvases.ts.md#interface-canvasEndpoint)

<a id="interface-threadWorkspaceResource"></a>

**`threadWorkspaceResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×5 files · ×10 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](state/threadWorkspace.ts.md#interface-threadWorkspaceResource)

<a id="interface-ConnectionState"></a>

**`ConnectionState`** · `src/frontend/lib/client/index.ts:13` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/streams/connection.ts`](streams/connection.ts.md#interface-ConnectionState)

<a id="interface-Json"></a>

**`Json`** · `src/frontend/lib/client/index.ts:30` · re-export · ×4 files · ×7 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-Json)

<a id="interface-ThreadImage"></a>

**`ThreadImage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×4 files · ×10 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-ThreadImage)

<a id="interface-attachReference"></a>

**`attachReference`** · `src/frontend/lib/client/index.ts:10` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/api/references.ts`](api/references.ts.md#interface-attachReference)

<a id="interface-configureClient"></a>

**`configureClient`** · `src/frontend/lib/client/index.ts:3` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/client/setup.ts`](setup.ts.md#interface-configureClient)

<a id="interface-fetchThreadBranches"></a>

**`fetchThreadBranches`** · `src/frontend/lib/client/index.ts:9` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadBranches)

<a id="interface-loadChatHistory"></a>

**`loadChatHistory`** · `src/frontend/lib/client/index.ts:9` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-loadChatHistory)

<a id="interface-mediaSource"></a>

**`mediaSource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×4 files · ×7 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](api/uploads.ts.md#interface-mediaSource)

<a id="interface-modelsResource"></a>

**`modelsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-modelsResource)

<a id="interface-notesResource"></a>

**`notesResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-notesResource)

<a id="interface-rootTreeKey"></a>

**`rootTreeKey`** · `src/frontend/lib/client/index.ts:26` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-rootTreeKey)

<a id="interface-rootTreeResource"></a>

**`rootTreeResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-rootTreeResource)

<a id="interface-syncCursorReady"></a>

**`syncCursorReady`** · `src/frontend/lib/client/index.ts:12` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/client/streams/changes.ts`](streams/changes.ts.md#interface-syncCursorReady)

<a id="interface-uploadFile"></a>

**`uploadFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](api/uploads.ts.md#interface-uploadFile)

<a id="interface-watchCheckouts"></a>

**`watchCheckouts`** · `src/frontend/lib/client/index.ts:15` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/client/streams/fileWatch.ts`](streams/fileWatch.ts.md#interface-watchCheckouts)

<a id="interface-FindingRef"></a>

**`FindingRef`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×21 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](api/findings.ts.md#interface-FindingRef)

<a id="interface-FindingsPanel"></a>

**`FindingsPanel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×11 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](api/findings.ts.md#interface-FindingsPanel)

<a id="interface-Harness"></a>

**`Harness`** · `src/frontend/lib/client/index.ts:30` · re-export · ×3 files · ×5 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-Harness)

<a id="interface-Login"></a>

**`Login`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×7 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](api/logins.ts.md#interface-Login)

<a id="interface-UserSettingsData"></a>

**`UserSettingsData`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×24 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-UserSettingsData)

<a id="interface-agentsResource"></a>

**`agentsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-agentsResource)

<a id="interface-archiveSessionRow"></a>

**`archiveSessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-archiveSessionRow)

<a id="interface-claudeApiKeysResource"></a>

**`claudeApiKeysResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×3 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-claudeApiKeysResource)

<a id="interface-createDocument"></a>

**`createDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](api/documents.ts.md#interface-createDocument)

<a id="interface-interruptThread"></a>

**`interruptThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-interruptThread)

<a id="interface-markThreadRead"></a>

**`markThreadRead`** · `src/frontend/lib/client/index.ts:27` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-markThreadRead)

<a id="interface-onFileRemoval"></a>

**`onFileRemoval`** · `src/frontend/lib/client/index.ts:23` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](state/fileEvents.ts.md#interface-onFileRemoval)

<a id="interface-pinSessionRow"></a>

**`pinSessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-pinSessionRow)

<a id="interface-prepareWorkbench"></a>

**`prepareWorkbench`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](api/workbench.ts.md#interface-prepareWorkbench)

<a id="interface-promptsResource"></a>

**`promptsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-promptsResource)

<a id="interface-resourceFamily"></a>

**`resourceFamily`** · `src/frontend/lib/client/index.ts:25` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](state/resource.ts.md#interface-resourceFamily)

<a id="interface-rewriteImages"></a>

**`rewriteImages`** · `src/frontend/lib/client/index.ts:4` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/urls.ts`](urls.ts.md#interface-rewriteImages)

<a id="interface-saveChat"></a>

**`saveChat`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](api/projects.ts.md#interface-saveChat)

<a id="interface-watchDocumentLists"></a>

**`watchDocumentLists`** · `src/frontend/lib/client/index.ts:26` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-watchDocumentLists)

<a id="interface-writeBinaryDocument"></a>

**`writeBinaryDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](api/documents.ts.md#interface-writeBinaryDocument)

<a id="interface-ApiCredit"></a>

**`ApiCredit`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-ApiCredit)

<a id="interface-BrowserPage"></a>

**`BrowserPage`** · `src/frontend/lib/client/index.ts:18` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](streams/threadBrowser.ts.md#interface-BrowserPage)

<a id="interface-BrowserStatus"></a>

**`BrowserStatus`** · `src/frontend/lib/client/index.ts:18` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](streams/threadBrowser.ts.md#interface-BrowserStatus)

<a id="interface-CanvasEndpoint"></a>

**`CanvasEndpoint`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](api/canvases.ts.md#interface-CanvasEndpoint)

<a id="interface-FactoryTopic"></a>

**`FactoryTopic`** · `src/frontend/lib/client/index.ts:14` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/factoryChanges.ts`](streams/factoryChanges.ts.md#interface-FactoryTopic)

<a id="interface-FindingHead"></a>

**`FindingHead`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×17 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](api/findings.ts.md#interface-FindingHead)

<a id="interface-HostChoice"></a>

**`HostChoice`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-HostChoice)

<a id="interface-IDLE_SESSION_STATUS"></a>

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS)

<a id="interface-LoginMethod"></a>

**`LoginMethod`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](api/logins.ts.md#interface-LoginMethod)

<a id="interface-MachineStatus"></a>

**`MachineStatus`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-MachineStatus)

<a id="interface-NOTICE_REST_MS"></a>

**`NOTICE_REST_MS`** · `src/frontend/lib/client/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/pacedRuns.ts`](streams/pacedRuns.ts.md#interface-NOTICE_REST_MS)

<a id="interface-OpenedWorkbenchChat"></a>

**`OpenedWorkbenchChat`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×9 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](api/workbench.ts.md#interface-OpenedWorkbenchChat)

<a id="interface-PacedRuns"></a>

**`PacedRuns`** · `src/frontend/lib/client/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/pacedRuns.ts`](streams/pacedRuns.ts.md#interface-PacedRuns)

<a id="interface-PageRecord"></a>

**`PageRecord`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/perf.ts`](api/perf.ts.md#interface-PageRecord)

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-PendingMessage)

<a id="interface-PiFileScope"></a>

**`PiFileScope`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](api/pi.ts.md#interface-PiFileScope)

<a id="interface-Resource"></a>

**`Resource`** · `src/frontend/lib/client/index.ts:25` · re-export · ×2 files · ×8 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](state/resource.ts.md#interface-Resource)

<a id="interface-SendMode"></a>

**`SendMode`** · `src/frontend/lib/client/index.ts:30` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-SendMode)

<a id="interface-SignInFlow"></a>

**`SignInFlow`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×6 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](api/logins.ts.md#interface-SignInFlow)

<a id="interface-StoreItem"></a>

**`StoreItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/client/api/library.ts`](api/library.ts.md#interface-StoreItem)

<a id="interface-StoreItemDetail"></a>

**`StoreItemDetail`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/library.ts`](api/library.ts.md#interface-StoreItemDetail)

<a id="interface-WorkspaceJob"></a>

**`WorkspaceJob`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-WorkspaceJob)

<a id="interface-addFileRoot"></a>

**`addFileRoot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-addFileRoot)

<a id="interface-allDocumentsResource"></a>

**`allDocumentsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-allDocumentsResource)

<a id="interface-announceFileChange"></a>

**`announceFileChange`** · `src/frontend/lib/client/index.ts:23` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](state/fileEvents.ts.md#interface-announceFileChange)

<a id="interface-apiRoot"></a>

**`apiRoot`** · `src/frontend/lib/client/index.ts:4` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/urls.ts`](urls.ts.md#interface-apiRoot)

<a id="interface-applyArchitectureOperations"></a>

**`applyArchitectureOperations`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](api/architecture.ts.md#interface-applyArchitectureOperations)

<a id="interface-architectureResource"></a>

**`architectureResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-architectureResource)

<a id="interface-cascadeDelete"></a>

**`cascadeDelete`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-cascadeDelete)

<a id="interface-claudeAccountsResource"></a>

**`claudeAccountsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-claudeAccountsResource)

<a id="interface-createThread"></a>

**`createThread`** · `src/frontend/lib/client/index.ts:29` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/threadLists.ts`](state/threadLists.ts.md#interface-createThread)

<a id="interface-currentConnectionPool"></a>

**`currentConnectionPool`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/http/request.ts`](http/request.ts.md#interface-currentConnectionPool)

<a id="interface-currentReadMarks"></a>

**`currentReadMarks`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-currentReadMarks)

<a id="interface-deleteDocument"></a>

**`deleteDocument`** · `src/frontend/lib/client/index.ts:20` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](state/documentChanges.ts.md#interface-deleteDocument)

<a id="interface-deleteSessionRow"></a>

**`deleteSessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-deleteSessionRow)

<a id="interface-deleteThread"></a>

**`deleteThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-deleteThread)

<a id="interface-fetchLegacySessionItems"></a>

**`fetchLegacySessionItems`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchLegacySessionItems)

<a id="interface-fetchPiRepositories"></a>

**`fetchPiRepositories`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](api/pi.ts.md#interface-fetchPiRepositories)

<a id="interface-fetchRootDiffFiles"></a>

**`fetchRootDiffFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/git.ts`](api/git.ts.md#interface-fetchRootDiffFiles)

<a id="interface-fetchThreadCommands"></a>

**`fetchThreadCommands`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadCommands)

<a id="interface-fetchThreadDefaults"></a>

**`fetchThreadDefaults`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadDefaults)

<a id="interface-fileRootsEnabledResource"></a>

**`fileRootsEnabledResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-fileRootsEnabledResource)

<a id="interface-findSynctexSource"></a>

**`findSynctexSource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](api/latex.ts.md#interface-findSynctexSource)

<a id="interface-getApiBase"></a>

**`getApiBase`** · `src/frontend/lib/client/index.ts:3` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/setup.ts`](setup.ts.md#interface-getApiBase)

<a id="interface-harnessesResource"></a>

**`harnessesResource`** · `src/frontend/lib/client/index.ts:29` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/threadLists.ts`](state/threadLists.ts.md#interface-harnessesResource)

<a id="interface-hostKey"></a>

**`hostKey`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-hostKey)

<a id="interface-hostsResource"></a>

**`hostsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-hostsResource)

<a id="interface-leaveConnectionPool"></a>

**`leaveConnectionPool`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/http/request.ts`](http/request.ts.md#interface-leaveConnectionPool)

<a id="interface-listAllChats"></a>

**`listAllChats`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-listAllChats)

<a id="interface-listRootFiles"></a>

**`listRootFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-listRootFiles)

<a id="interface-loadCanvasSnapshot"></a>

**`loadCanvasSnapshot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](api/canvases.ts.md#interface-loadCanvasSnapshot)

<a id="interface-loadTexProject"></a>

**`loadTexProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](api/latex.ts.md#interface-loadTexProject)

<a id="interface-markWorkbenchChatInformed"></a>

**`markWorkbenchChatInformed`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](api/workbench.ts.md#interface-markWorkbenchChatInformed)

<a id="interface-markZettelkastenNoteRead"></a>

**`markZettelkastenNoteRead`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](api/zettelkasten.ts.md#interface-markZettelkastenNoteRead)

<a id="interface-observeFactoryChanges"></a>

**`observeFactoryChanges`** · `src/frontend/lib/client/index.ts:14` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/factoryChanges.ts`](streams/factoryChanges.ts.md#interface-observeFactoryChanges)

<a id="interface-observeThreadSocket"></a>

**`observeThreadSocket`** · `src/frontend/lib/client/index.ts:19` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/threadSocket.ts`](streams/threadSocket.ts.md#interface-observeThreadSocket)

<a id="interface-onResourcesReset"></a>

**`onResourcesReset`** · `src/frontend/lib/client/index.ts:25` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](state/resource.ts.md#interface-onResourcesReset)

<a id="interface-pacedRuns"></a>

**`pacedRuns`** · `src/frontend/lib/client/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/pacedRuns.ts`](streams/pacedRuns.ts.md#interface-pacedRuns)

<a id="interface-parseFiles"></a>

**`parseFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](api/uploads.ts.md#interface-parseFiles)

<a id="interface-piCatalogResource"></a>

**`piCatalogResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-piCatalogResource)

<a id="interface-postSideQuestion"></a>

**`postSideQuestion`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-postSideQuestion)

<a id="interface-readThreadWorkspaceDiff"></a>

**`readThreadWorkspaceDiff`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-readThreadWorkspaceDiff)

<a id="interface-refreshProviderUsage"></a>

**`refreshProviderUsage`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-refreshProviderUsage)

<a id="interface-refreshRootTree"></a>

**`refreshRootTree`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-refreshRootTree)

<a id="interface-renameDocument"></a>

**`renameDocument`** · `src/frontend/lib/client/index.ts:20` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](state/documentChanges.ts.md#interface-renameDocument)

<a id="interface-reportWidgetError"></a>

**`reportWidgetError`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-reportWidgetError)

<a id="interface-retryThreadWorkspace"></a>

**`retryThreadWorkspace`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-retryThreadWorkspace)

<a id="interface-revalidateMounts"></a>

**`revalidateMounts`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-revalidateMounts)

<a id="interface-runThreadCommand"></a>

**`runThreadCommand`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-runThreadCommand)

<a id="interface-searchChats"></a>

**`searchChats`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-searchChats)

<a id="interface-searchSessionThreads"></a>

**`searchSessionThreads`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-searchSessionThreads)

<a id="interface-sessionRowsResource"></a>

**`sessionRowsResource`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-sessionRowsResource)

<a id="interface-sessionStatus"></a>

**`sessionStatus`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-sessionStatus)

<a id="interface-subagentThreadsResource"></a>

**`subagentThreadsResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](state/threadWorkspace.ts.md#interface-subagentThreadsResource)

<a id="interface-subscribeFactoryReads"></a>

**`subscribeFactoryReads`** · `src/frontend/lib/client/index.ts:21` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](state/factoryReads.ts.md#interface-subscribeFactoryReads)

<a id="interface-subscribeToCanvasMutationBatches"></a>

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/canvas.ts`](streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches)

<a id="interface-threadWidgetPageUrl"></a>

**`threadWidgetPageUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/urls.ts`](urls.ts.md#interface-threadWidgetPageUrl)

<a id="interface-unmergedThreadsResource"></a>

**`unmergedThreadsResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](state/threadWorkspace.ts.md#interface-unmergedThreadsResource)

<a id="interface-uploadFactoryImage"></a>

**`uploadFactoryImage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](api/factory.ts.md#interface-uploadFactoryImage)

<a id="interface-writeArchitectureSource"></a>

**`writeArchitectureSource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](api/architecture.ts.md#interface-writeArchitectureSource)

<a id="interface-zettelkastenNote"></a>

**`zettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](api/zettelkasten.ts.md#interface-zettelkastenNote)

<a id="interface-BrowserConnection"></a>

**`BrowserConnection`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](streams/threadBrowser.ts.md#interface-BrowserConnection)

<a id="interface-BrowserFrame"></a>

**`BrowserFrame`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](streams/threadBrowser.ts.md#interface-BrowserFrame)

<a id="interface-BrowserInput"></a>

**`BrowserInput`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](streams/threadBrowser.ts.md#interface-BrowserInput)

<a id="interface-BrowserPageCopy"></a>

**`BrowserPageCopy`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](streams/threadBrowser.ts.md#interface-BrowserPageCopy)

<a id="interface-Capability"></a>

**`Capability`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-Capability)

<a id="interface-ChatSearchHit"></a>

**`ChatSearchHit`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-ChatSearchHit)

<a id="interface-ChatSearchMatch"></a>

**`ChatSearchMatch`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-ChatSearchMatch)

<a id="interface-ClientPlatform"></a>

**`ClientPlatform`** · `src/frontend/lib/client/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/setup.ts`](setup.ts.md#interface-ClientPlatform)

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×5 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-ContextBreakdown)

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-ContextUsage)

<a id="interface-Dialog"></a>

**`Dialog`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadTypes.ts`](state/threadTypes.ts.md#interface-Dialog)

<a id="interface-Explanation"></a>

**`Explanation`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](api/findings.ts.md#interface-Explanation)

<a id="interface-FactoryReadAction"></a>

**`FactoryReadAction`** · `src/frontend/lib/client/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](state/factoryReads.ts.md#interface-FactoryReadAction)

<a id="interface-FactoryReadAnswers"></a>

**`FactoryReadAnswers`** · `src/frontend/lib/client/index.ts:21` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](state/factoryReads.ts.md#interface-FactoryReadAnswers)

<a id="interface-FactoryViewRead"></a>

**`FactoryViewRead`** · `src/frontend/lib/client/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryViews.ts`](state/factoryViews.ts.md#interface-FactoryViewRead)

<a id="interface-FactoryWork"></a>

**`FactoryWork`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×7 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-FactoryWork)

<a id="interface-FileMove"></a>

**`FileMove`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](state/fileEvents.ts.md#interface-FileMove)

<a id="interface-FindingDetails"></a>

**`FindingDetails`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](api/findings.ts.md#interface-FindingDetails)

<a id="interface-LegacySessionItems"></a>

**`LegacySessionItems`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-LegacySessionItems)

<a id="interface-LiveNotice"></a>

**`LiveNotice`** · `src/frontend/lib/client/index.ts:24` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](state/liveThread.ts.md#interface-LiveNotice)

<a id="interface-LiveThread"></a>

**`LiveThread`** · `src/frontend/lib/client/index.ts:24` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](state/liveThread.ts.md#interface-LiveThread)

<a id="interface-Machine"></a>

**`Machine`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×12 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-Machine)

<a id="interface-MouseButton"></a>

**`MouseButton`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](streams/threadBrowser.ts.md#interface-MouseButton)

<a id="interface-NestedToolCall"></a>

**`NestedToolCall`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-NestedToolCall)

<a id="interface-NoticeAction"></a>

**`NoticeAction`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-NoticeAction)

<a id="interface-PanelSection"></a>

**`PanelSection`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](api/findings.ts.md#interface-PanelSection)

<a id="interface-PluginEntry"></a>

**`PluginEntry`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](api/plugins.ts.md#interface-PluginEntry)

<a id="interface-PreparedWorkbench"></a>

**`PreparedWorkbench`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](api/workbench.ts.md#interface-PreparedWorkbench)

<a id="interface-RemoveTurnOptions"></a>

**`RemoveTurnOptions`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-RemoveTurnOptions)

<a id="interface-ResourceFamily"></a>

**`ResourceFamily`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](state/resource.ts.md#interface-ResourceFamily)

<a id="interface-SESSION_WAVE_PARTS"></a>

**`SESSION_WAVE_PARTS`** · `src/frontend/lib/client/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryViews.ts`](state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS)

<a id="interface-SessionNode"></a>

**`SessionNode`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-SessionNode)

<a id="interface-ShareAccess"></a>

**`ShareAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](api/shareLinks.ts.md#interface-ShareAccess)

<a id="interface-ShareTarget"></a>

**`ShareTarget`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](api/shareLinks.ts.md#interface-ShareTarget)

<a id="interface-SharedResource"></a>

**`SharedResource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](api/shareLinks.ts.md#interface-SharedResource)

<a id="interface-SignInQuestion"></a>

**`SignInQuestion`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](api/logins.ts.md#interface-SignInQuestion)

<a id="interface-StoreItemIdentity"></a>

**`StoreItemIdentity`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/library.ts`](api/library.ts.md#interface-StoreItemIdentity)

<a id="interface-StoreItemKind"></a>

**`StoreItemKind`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/library.ts`](api/library.ts.md#interface-StoreItemKind)

<a id="interface-ThreadBrowserSession"></a>

**`ThreadBrowserSession`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](streams/threadBrowser.ts.md#interface-ThreadBrowserSession)

<a id="interface-ThreadCommand"></a>

**`ThreadCommand`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-ThreadCommand)

<a id="interface-ThreadContextFold"></a>

**`ThreadContextFold`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-ThreadContextFold)

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-ThreadId)

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-ThreadStatus)

<a id="interface-ThreadUsage"></a>

**`ThreadUsage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-ThreadUsage)

<a id="interface-TurnId"></a>

**`TurnId`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../domain/threads.ts.md#interface-TurnId)

<a id="interface-UnansweredRequestError"></a>

**`UnansweredRequestError`** · `src/frontend/lib/client/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/sse.ts`](http/sse.ts.md#interface-UnansweredRequestError)

<a id="interface-UsageReset"></a>

**`UsageReset`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-UsageReset)

<a id="interface-VaultAccessEntry"></a>

**`VaultAccessEntry`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](api/vaultAccess.ts.md#interface-VaultAccessEntry)

<a id="interface-ZettelkastenNote"></a>

**`ZettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](api/zettelkasten.ts.md#interface-ZettelkastenNote)

<a id="interface-addDocument"></a>

**`addDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](api/documents.ts.md#interface-addDocument)

<a id="interface-addProjectCard"></a>

**`addProjectCard`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](api/projects.ts.md#interface-addProjectCard)

<a id="interface-addRootFilesToProject"></a>

**`addRootFilesToProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](api/documents.ts.md#interface-addRootFilesToProject)

<a id="interface-announceFileClosed"></a>

**`announceFileClosed`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](state/fileEvents.ts.md#interface-announceFileClosed)

<a id="interface-answerSignIn"></a>

**`answerSignIn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](api/logins.ts.md#interface-answerSignIn)

<a id="interface-answerThreadDialog"></a>

**`answerThreadDialog`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-answerThreadDialog)

<a id="interface-answerThreadSecret"></a>

**`answerThreadSecret`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-answerThreadSecret)

<a id="interface-apiWsUrl"></a>

**`apiWsUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](urls.ts.md#interface-apiWsUrl)

<a id="interface-applyToolCallEvent"></a>

**`applyToolCallEvent`** · `src/frontend/lib/client/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/streaming.ts`](http/streaming.ts.md#interface-applyToolCallEvent)

<a id="interface-approveThreadPasskey"></a>

**`approveThreadPasskey`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-approveThreadPasskey)

<a id="interface-archiveThread"></a>

**`archiveThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-archiveThread)

<a id="interface-backendConfigResource"></a>

**`backendConfigResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-backendConfigResource)

<a id="interface-browseDirectories"></a>

**`browseDirectories`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-browseDirectories)

<a id="interface-buildLatex"></a>

**`buildLatex`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](api/latex.ts.md#interface-buildLatex)

<a id="interface-cacheHitRateOf"></a>

**`cacheHitRateOf`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadUsage.ts`](state/threadUsage.ts.md#interface-cacheHitRateOf)

<a id="interface-callPluginAction"></a>

**`callPluginAction`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](api/plugins.ts.md#interface-callPluginAction)

<a id="interface-cancelSignIn"></a>

**`cancelSignIn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](api/logins.ts.md#interface-cancelSignIn)

<a id="interface-chatFileUrl"></a>

**`chatFileUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](urls.ts.md#interface-chatFileUrl)

<a id="interface-chatToolsResource"></a>

**`chatToolsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-chatToolsResource)

<a id="interface-chooseTexRoot"></a>

**`chooseTexRoot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](api/latex.ts.md#interface-chooseTexRoot)

<a id="interface-cloneFileRoot"></a>

**`cloneFileRoot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-cloneFileRoot)

<a id="interface-connectionState"></a>

**`connectionState`** · `src/frontend/lib/client/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/connection.ts`](streams/connection.ts.md#interface-connectionState)

<a id="interface-createArchitectureSource"></a>

**`createArchitectureSource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](api/architecture.ts.md#interface-createArchitectureSource)

<a id="interface-createBranch"></a>

**`createBranch`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-createBranch)

<a id="interface-createChatStream"></a>

**`createChatStream`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-createChatStream)

<a id="interface-createOCRStream"></a>

**`createOCRStream`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-createOCRStream)

<a id="interface-createProject"></a>

**`createProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](api/projects.ts.md#interface-createProject)

<a id="interface-createPrompt"></a>

**`createPrompt`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-createPrompt)

<a id="interface-createResource"></a>

**`createResource`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](state/resource.ts.md#interface-createResource)

<a id="interface-createScheduledTask"></a>

**`createScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](api/schedules.ts.md#interface-createScheduledTask)

<a id="interface-createShare"></a>

**`createShare`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](api/shareLinks.ts.md#interface-createShare)

<a id="interface-createTexProjectFile"></a>

**`createTexProjectFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](api/latex.ts.md#interface-createTexProjectFile)

<a id="interface-createWorkbenchDocument"></a>

**`createWorkbenchDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](api/workbench.ts.md#interface-createWorkbenchDocument)

<a id="interface-createWorktree"></a>

**`createWorktree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](api/git.ts.md#interface-createWorktree)

<a id="interface-createZettelkastenFolder"></a>

**`createZettelkastenFolder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](api/zettelkasten.ts.md#interface-createZettelkastenFolder)

<a id="interface-declineThreadSecret"></a>

**`declineThreadSecret`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-declineThreadSecret)

<a id="interface-decodeChatStreamEvent"></a>

**`decodeChatStreamEvent`** · `src/frontend/lib/client/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/streaming.ts`](http/streaming.ts.md#interface-decodeChatStreamEvent)

<a id="interface-deleteArchitectureSources"></a>

**`deleteArchitectureSources`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](api/architecture.ts.md#interface-deleteArchitectureSources)

<a id="interface-deleteAttachment"></a>

**`deleteAttachment`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](api/uploads.ts.md#interface-deleteAttachment)

<a id="interface-deleteProject"></a>

**`deleteProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](api/projects.ts.md#interface-deleteProject)

<a id="interface-deleteProjectCard"></a>

**`deleteProjectCard`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](api/projects.ts.md#interface-deleteProjectCard)

<a id="interface-deletePrompt"></a>

**`deletePrompt`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-deletePrompt)

<a id="interface-deleteScheduledTask"></a>

**`deleteScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](api/schedules.ts.md#interface-deleteScheduledTask)

<a id="interface-deleteWorktreeBranch"></a>

**`deleteWorktreeBranch`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](api/git.ts.md#interface-deleteWorktreeBranch)

<a id="interface-deleteZettelkastenFolder"></a>

**`deleteZettelkastenFolder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](api/zettelkasten.ts.md#interface-deleteZettelkastenFolder)

<a id="interface-deleteZettelkastenNote"></a>

**`deleteZettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](api/zettelkasten.ts.md#interface-deleteZettelkastenNote)

<a id="interface-deviceHeaders"></a>

**`deviceHeaders`** · `src/frontend/lib/client/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/deviceId.ts`](http/deviceId.ts.md#interface-deviceHeaders)

<a id="interface-dismissFindings"></a>

**`dismissFindings`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](api/findings.ts.md#interface-dismissFindings)

<a id="interface-editTopics"></a>

**`editTopics`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/memory.ts`](api/memory.ts.md#interface-editTopics)

<a id="interface-editZettelkastenNote"></a>

**`editZettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](api/zettelkasten.ts.md#interface-editZettelkastenNote)

<a id="interface-enableScheduledTask"></a>

**`enableScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](api/schedules.ts.md#interface-enableScheduledTask)

<a id="interface-fetchChatSkills"></a>

**`fetchChatSkills`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-fetchChatSkills)

<a id="interface-fetchHosts"></a>

**`fetchHosts`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchHosts)

<a id="interface-fetchKernelSpecs"></a>

**`fetchKernelSpecs`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/jupyter.ts`](api/jupyter.ts.md#interface-fetchKernelSpecs)

<a id="interface-fetchLogins"></a>

**`fetchLogins`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](api/logins.ts.md#interface-fetchLogins)

<a id="interface-fetchMachineStatuses"></a>

**`fetchMachineStatuses`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchMachineStatuses)

<a id="interface-fetchMachines"></a>

**`fetchMachines`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchMachines)

<a id="interface-fetchModels"></a>

**`fetchModels`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchModels)

<a id="interface-fetchPiCatalog"></a>

**`fetchPiCatalog`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchPiCatalog)

<a id="interface-fetchPiFiles"></a>

**`fetchPiFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](api/pi.ts.md#interface-fetchPiFiles)

<a id="interface-fetchPiPackages"></a>

**`fetchPiPackages`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](api/pi.ts.md#interface-fetchPiPackages)

<a id="interface-fetchPlotFigure"></a>

**`fetchPlotFigure`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-fetchPlotFigure)

<a id="interface-fetchPromptBlocks"></a>

**`fetchPromptBlocks`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchPromptBlocks)

<a id="interface-fetchPromptList"></a>

**`fetchPromptList`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchPromptList)

<a id="interface-fetchPromptRaw"></a>

**`fetchPromptRaw`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchPromptRaw)

<a id="interface-fetchPrompts"></a>

**`fetchPrompts`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchPrompts)

<a id="interface-fetchRootDiffContent"></a>

**`fetchRootDiffContent`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](api/git.ts.md#interface-fetchRootDiffContent)

<a id="interface-fetchRootFileDiff"></a>

**`fetchRootFileDiff`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](api/git.ts.md#interface-fetchRootFileDiff)

<a id="interface-fetchScheduledTasks"></a>

**`fetchScheduledTasks`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](api/schedules.ts.md#interface-fetchScheduledTasks)

<a id="interface-fetchSessionLog"></a>

**`fetchSessionLog`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchSessionLog)

<a id="interface-fetchSideQuestions"></a>

**`fetchSideQuestions`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchSideQuestions)

<a id="interface-fetchSignIn"></a>

**`fetchSignIn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](api/logins.ts.md#interface-fetchSignIn)

<a id="interface-fetchSkills"></a>

**`fetchSkills`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchSkills)

<a id="interface-fetchStoreItem"></a>

**`fetchStoreItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](api/library.ts.md#interface-fetchStoreItem)

<a id="interface-fetchStoreItems"></a>

**`fetchStoreItems`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](api/library.ts.md#interface-fetchStoreItems)

<a id="interface-fetchTaskRuns"></a>

**`fetchTaskRuns`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](api/schedules.ts.md#interface-fetchTaskRuns)

<a id="interface-fetchThread"></a>

**`fetchThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThread)

<a id="interface-fetchThreadConfiguration"></a>

**`fetchThreadConfiguration`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadConfiguration)

<a id="interface-fetchThreadContextBreakdown"></a>

**`fetchThreadContextBreakdown`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadContextBreakdown)

<a id="interface-fetchThreadPlot"></a>

**`fetchThreadPlot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadPlot)

<a id="interface-fetchThreadSecrets"></a>

**`fetchThreadSecrets`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadSecrets)

<a id="interface-fetchThreadUsage"></a>

**`fetchThreadUsage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadUsage)

<a id="interface-fetchToolOutput"></a>

**`fetchToolOutput`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchToolOutput)

<a id="interface-fetchUsageReport"></a>

**`fetchUsageReport`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchUsageReport)

<a id="interface-fetchUserSettings"></a>

**`fetchUserSettings`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchUserSettings)

<a id="interface-fetchVaultAccess"></a>

**`fetchVaultAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](api/vaultAccess.ts.md#interface-fetchVaultAccess)

<a id="interface-fetchWorkbenchChats"></a>

**`fetchWorkbenchChats`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](api/workbench.ts.md#interface-fetchWorkbenchChats)

<a id="interface-fileRootPaths"></a>

**`fileRootPaths`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-fileRootPaths)

<a id="interface-fileRootTree"></a>

**`fileRootTree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-fileRootTree)

<a id="interface-findSlideEnd"></a>

**`findSlideEnd`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](api/latex.ts.md#interface-findSlideEnd)

<a id="interface-findSynctexView"></a>

**`findSynctexView`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](api/latex.ts.md#interface-findSynctexView)

<a id="interface-forgetProjectDocuments"></a>

**`forgetProjectDocuments`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-forgetProjectDocuments)

<a id="interface-getFactoryPreview"></a>

**`getFactoryPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](api/factory.ts.md#interface-getFactoryPreview)

<a id="interface-getFactoryTaskDiff"></a>

**`getFactoryTaskDiff`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](api/factory.ts.md#interface-getFactoryTaskDiff)

<a id="interface-heldFactoryAnswers"></a>

**`heldFactoryAnswers`** · `src/frontend/lib/client/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](state/factoryReads.ts.md#interface-heldFactoryAnswers)

<a id="interface-historiesResource"></a>

**`historiesResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-historiesResource)

<a id="interface-holdsUnmergedWork"></a>

**`holdsUnmergedWork`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](state/threadWorkspace.ts.md#interface-holdsUnmergedWork)

<a id="interface-installConnectorAt"></a>

**`installConnectorAt`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](api/library.ts.md#interface-installConnectorAt)

<a id="interface-installStoreItem"></a>

**`installStoreItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](api/library.ts.md#interface-installStoreItem)

<a id="interface-isBackendReachable"></a>

**`isBackendReachable`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-isBackendReachable)

<a id="interface-isThreadSocketOpen"></a>

**`isThreadSocketOpen`** · `src/frontend/lib/client/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadSocket.ts`](streams/threadSocket.ts.md#interface-isThreadSocketOpen)

<a id="interface-keepLocalFile"></a>

**`keepLocalFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](api/uploads.ts.md#interface-keepLocalFile)

<a id="interface-keepThreadPreview"></a>

**`keepThreadPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-keepThreadPreview)

<a id="interface-landThreadWorkspace"></a>

**`landThreadWorkspace`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-landThreadWorkspace)

<a id="interface-latexPreviewUrl"></a>

**`latexPreviewUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](urls.ts.md#interface-latexPreviewUrl)

<a id="interface-listDecided"></a>

**`listDecided`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/decisions.ts`](api/decisions.ts.md#interface-listDecided)

<a id="interface-loadBackendConfigAtStart"></a>

**`loadBackendConfigAtStart`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-loadBackendConfigAtStart)

<a id="interface-loadLatexTemplates"></a>

**`loadLatexTemplates`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](api/latex.ts.md#interface-loadLatexTemplates)

<a id="interface-loadPluginPage"></a>

**`loadPluginPage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](api/plugins.ts.md#interface-loadPluginPage)

<a id="interface-loadProject"></a>

**`loadProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](api/projects.ts.md#interface-loadProject)

<a id="interface-localFile"></a>

**`localFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](api/uploads.ts.md#interface-localFile)

<a id="interface-markReportsSeen"></a>

**`markReportsSeen`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-markReportsSeen)

<a id="interface-mergeBranch"></a>

**`mergeBranch`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-mergeBranch)

<a id="interface-moveDocument"></a>

**`moveDocument`** · `src/frontend/lib/client/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](state/documentChanges.ts.md#interface-moveDocument)

<a id="interface-moveDocumentToFolder"></a>

**`moveDocumentToFolder`** · `src/frontend/lib/client/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](state/documentChanges.ts.md#interface-moveDocumentToFolder)

<a id="interface-moveHistoryItem"></a>

**`moveHistoryItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-moveHistoryItem)

<a id="interface-moveProjectCard"></a>

**`moveProjectCard`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](api/projects.ts.md#interface-moveProjectCard)

<a id="interface-moveZettelkastenNote"></a>

**`moveZettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](api/zettelkasten.ts.md#interface-moveZettelkastenNote)

<a id="interface-neovimSessionUrl"></a>

**`neovimSessionUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](urls.ts.md#interface-neovimSessionUrl)

<a id="interface-objectUrlOf"></a>

**`objectUrlOf`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](api/uploads.ts.md#interface-objectUrlOf)

<a id="interface-observeSessionThreads"></a>

**`observeSessionThreads`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-observeSessionThreads)

<a id="interface-onFileChange"></a>

**`onFileChange`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](state/fileEvents.ts.md#interface-onFileChange)

<a id="interface-onFileClosed"></a>

**`onFileClosed`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](state/fileEvents.ts.md#interface-onFileClosed)

<a id="interface-onForeground"></a>

**`onForeground`** · `src/frontend/lib/client/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/setup.ts`](setup.ts.md#interface-onForeground)

<a id="interface-onOnline"></a>

**`onOnline`** · `src/frontend/lib/client/index.ts:3` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/setup.ts`](setup.ts.md#interface-onOnline)

<a id="interface-openDefaultWorktree"></a>

**`openDefaultWorktree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](api/git.ts.md#interface-openDefaultWorktree)

<a id="interface-openPdfAnnotations"></a>

**`openPdfAnnotations`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](api/canvases.ts.md#interface-openPdfAnnotations)

<a id="interface-openThreadBrowser"></a>

**`openThreadBrowser`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](streams/threadBrowser.ts.md#interface-openThreadBrowser)

<a id="interface-openWorkbenchChat"></a>

**`openWorkbenchChat`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](api/workbench.ts.md#interface-openWorkbenchChat)

<a id="interface-overruleDecided"></a>

**`overruleDecided`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/decisions.ts`](api/decisions.ts.md#interface-overruleDecided)

<a id="interface-pastePiVideo"></a>

**`pastePiVideo`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](api/pi.ts.md#interface-pastePiVideo)

<a id="interface-pickPreviewModel"></a>

**`pickPreviewModel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-pickPreviewModel)

<a id="interface-pluginsResource"></a>

**`pluginsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-pluginsResource)

<a id="interface-postTaskQuestion"></a>

**`postTaskQuestion`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](api/factory.ts.md#interface-postTaskQuestion)

<a id="interface-previewModelsResource"></a>

**`previewModelsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-previewModelsResource)

<a id="interface-promoteToTexProject"></a>

**`promoteToTexProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](api/latex.ts.md#interface-promoteToTexProject)

<a id="interface-providerUsageResource"></a>

**`providerUsageResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-providerUsageResource)

<a id="interface-putThreadModel"></a>

**`putThreadModel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-putThreadModel)

<a id="interface-readArchitecture"></a>

**`readArchitecture`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](api/architecture.ts.md#interface-readArchitecture)

<a id="interface-readFileRootRendered"></a>

**`readFileRootRendered`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-readFileRootRendered)

<a id="interface-readFindingDetails"></a>

**`readFindingDetails`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](api/findings.ts.md#interface-readFindingDetails)

<a id="interface-readFindingsPanel"></a>

**`readFindingsPanel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](api/findings.ts.md#interface-readFindingsPanel)

<a id="interface-readOnThreadChanges"></a>

**`readOnThreadChanges`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadChanges.ts`](state/threadChanges.ts.md#interface-readOnThreadChanges)

<a id="interface-readRepoMapGraph"></a>

**`readRepoMapGraph`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/repoMap.ts`](api/repoMap.ts.md#interface-readRepoMapGraph)

<a id="interface-readRepoMapPage"></a>

**`readRepoMapPage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/repoMap.ts`](api/repoMap.ts.md#interface-readRepoMapPage)

<a id="interface-readRepoMapSearchIndex"></a>

**`readRepoMapSearchIndex`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/repoMap.ts`](api/repoMap.ts.md#interface-readRepoMapSearchIndex)

<a id="interface-readSessionTranscript"></a>

**`readSessionTranscript`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-readSessionTranscript)

<a id="interface-readShareAccess"></a>

**`readShareAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](api/shareLinks.ts.md#interface-readShareAccess)

<a id="interface-readSharedResource"></a>

**`readSharedResource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](api/shareLinks.ts.md#interface-readSharedResource)

<a id="interface-readTopic"></a>

**`readTopic`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/memory.ts`](api/memory.ts.md#interface-readTopic)

<a id="interface-reasoningLevelsResource"></a>

**`reasoningLevelsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-reasoningLevelsResource)

<a id="interface-refreshDocumentLists"></a>

**`refreshDocumentLists`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-refreshDocumentLists)

<a id="interface-refreshProjectDocuments"></a>

**`refreshProjectDocuments`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×6 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-refreshProjectDocuments)

<a id="interface-refreshShownFactoryReads"></a>

**`refreshShownFactoryReads`** · `src/frontend/lib/client/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](state/factoryReads.ts.md#interface-refreshShownFactoryReads)

<a id="interface-rejectDecision"></a>

**`rejectDecision`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-rejectDecision)

<a id="interface-releaseObjectUrl"></a>

**`releaseObjectUrl`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](api/uploads.ts.md#interface-releaseObjectUrl)

<a id="interface-removeClaudeAccount"></a>

**`removeClaudeAccount`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-removeClaudeAccount)

<a id="interface-removeClaudeApiKey"></a>

**`removeClaudeApiKey`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-removeClaudeApiKey)

<a id="interface-removeFileRoot"></a>

**`removeFileRoot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-removeFileRoot)

<a id="interface-removeStoreItem"></a>

**`removeStoreItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](api/library.ts.md#interface-removeStoreItem)

<a id="interface-removeThreadTurn"></a>

**`removeThreadTurn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-removeThreadTurn)

<a id="interface-removeVaultAccess"></a>

**`removeVaultAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](api/vaultAccess.ts.md#interface-removeVaultAccess)

<a id="interface-removeWorktree"></a>

**`removeWorktree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/git.ts`](api/git.ts.md#interface-removeWorktree)

<a id="interface-renameProject"></a>

**`renameProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](api/projects.ts.md#interface-renameProject)

<a id="interface-renameSessionRow"></a>

**`renameSessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-renameSessionRow)

<a id="interface-renameThreadWorkspace"></a>

**`renameThreadWorkspace`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-renameThreadWorkspace)

<a id="interface-renameZettelkastenFolder"></a>

**`renameZettelkastenFolder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](api/zettelkasten.ts.md#interface-renameZettelkastenFolder)

<a id="interface-reopenFindings"></a>

**`reopenFindings`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](api/findings.ts.md#interface-reopenFindings)

<a id="interface-replaceScheduledTask"></a>

**`replaceScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](api/schedules.ts.md#interface-replaceScheduledTask)

<a id="interface-resetProviderUsage"></a>

**`resetProviderUsage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-resetProviderUsage)

<a id="interface-retryWhenStale"></a>

**`retryWhenStale`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](state/resource.ts.md#interface-retryWhenStale)

<a id="interface-revalidateCheckout"></a>

**`revalidateCheckout`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-revalidateCheckout)

<a id="interface-revalidateOnActivation"></a>

**`revalidateOnActivation`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-revalidateOnActivation)

<a id="interface-reviewThreadWorkspace"></a>

**`reviewThreadWorkspace`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-reviewThreadWorkspace)

<a id="interface-revokeShare"></a>

**`revokeShare`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](api/shareLinks.ts.md#interface-revokeShare)

<a id="interface-runScheduledTask"></a>

**`runScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](api/schedules.ts.md#interface-runScheduledTask)

<a id="interface-runThreadShell"></a>

**`runThreadShell`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-runThreadShell)

<a id="interface-sandboxAssetUrl"></a>

**`sandboxAssetUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](urls.ts.md#interface-sandboxAssetUrl)

<a id="interface-saveAllowedSecret"></a>

**`saveAllowedSecret`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](api/vaultAccess.ts.md#interface-saveAllowedSecret)

<a id="interface-saveClaudeApiKey"></a>

**`saveClaudeApiKey`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-saveClaudeApiKey)

<a id="interface-saveMachines"></a>

**`saveMachines`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-saveMachines)

<a id="interface-saveModelDefaults"></a>

**`saveModelDefaults`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-saveModelDefaults)

<a id="interface-saveModelProviders"></a>

**`saveModelProviders`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-saveModelProviders)

<a id="interface-saveModelTabOrder"></a>

**`saveModelTabOrder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-saveModelTabOrder)

<a id="interface-savePasskeyAccess"></a>

**`savePasskeyAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](api/vaultAccess.ts.md#interface-savePasskeyAccess)

<a id="interface-savePrompt"></a>

**`savePrompt`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-savePrompt)

<a id="interface-savePromptOrder"></a>

**`savePromptOrder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-savePromptOrder)

<a id="interface-searchRootFiles"></a>

**`searchRootFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-searchRootFiles)

<a id="interface-selectThreadPreview"></a>

**`selectThreadPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-selectThreadPreview)

<a id="interface-sendPageRecords"></a>

**`sendPageRecords`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/perf.ts`](api/perf.ts.md#interface-sendPageRecords)

<a id="interface-sessionForest"></a>

**`sessionForest`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-sessionForest)

<a id="interface-setProjectArchived"></a>

**`setProjectArchived`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](api/projects.ts.md#interface-setProjectArchived)

<a id="interface-settleRunningToolCalls"></a>

**`settleRunningToolCalls`** · `src/frontend/lib/client/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/streaming.ts`](http/streaming.ts.md#interface-settleRunningToolCalls)

<a id="interface-shareLinkUrl"></a>

**`shareLinkUrl`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](api/shareLinks.ts.md#interface-shareLinkUrl)

<a id="interface-sharedCanvasEndpoint"></a>

**`sharedCanvasEndpoint`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](api/shareLinks.ts.md#interface-sharedCanvasEndpoint)

<a id="interface-sharedContentUrl"></a>

**`sharedContentUrl`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](api/shareLinks.ts.md#interface-sharedContentUrl)

<a id="interface-shutdownKernel"></a>

**`shutdownKernel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/jupyter.ts`](api/jupyter.ts.md#interface-shutdownKernel)

<a id="interface-signOut"></a>

**`signOut`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](api/logins.ts.md#interface-signOut)

<a id="interface-startFactoryPreview"></a>

**`startFactoryPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](api/factory.ts.md#interface-startFactoryPreview)

<a id="interface-startFindingsCleanUp"></a>

**`startFindingsCleanUp`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](api/findings.ts.md#interface-startFindingsCleanUp)

<a id="interface-startKernel"></a>

**`startKernel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/jupyter.ts`](api/jupyter.ts.md#interface-startKernel)

<a id="interface-startRedeploy"></a>

**`startRedeploy`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-startRedeploy)

<a id="interface-startSignIn"></a>

**`startSignIn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](api/logins.ts.md#interface-startSignIn)

<a id="interface-steerThreadMessage"></a>

**`steerThreadMessage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-steerThreadMessage)

<a id="interface-stopFactoryPreview"></a>

**`stopFactoryPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](api/factory.ts.md#interface-stopFactoryPreview)

<a id="interface-stopThreadPreview"></a>

**`stopThreadPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-stopThreadPreview)

<a id="interface-storeWorkbenchDiagram"></a>

**`storeWorkbenchDiagram`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](api/workbench.ts.md#interface-storeWorkbenchDiagram)

<a id="interface-storeWorkbenchImage"></a>

**`storeWorkbenchImage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](api/workbench.ts.md#interface-storeWorkbenchImage)

<a id="interface-storeWorkbenchPlot"></a>

**`storeWorkbenchPlot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](api/workbench.ts.md#interface-storeWorkbenchPlot)

<a id="interface-storeZettelkastenPlot"></a>

**`storeZettelkastenPlot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](api/zettelkasten.ts.md#interface-storeZettelkastenPlot)

<a id="interface-subagentReportResource"></a>

**`subagentReportResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](state/threadWorkspace.ts.md#interface-subagentReportResource)

<a id="interface-submitCanvasMutations"></a>

**`submitCanvasMutations`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](api/canvases.ts.md#interface-submitCanvasMutations)

<a id="interface-subscribeConnectionState"></a>

**`subscribeConnectionState`** · `src/frontend/lib/client/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/connection.ts`](streams/connection.ts.md#interface-subscribeConnectionState)

<a id="interface-subscribeReadMarks"></a>

**`subscribeReadMarks`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-subscribeReadMarks)

<a id="interface-subscribeToChanges"></a>

**`subscribeToChanges`** · `src/frontend/lib/client/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/changes.ts`](streams/changes.ts.md#interface-subscribeToChanges)

<a id="interface-switchClaudeAccount"></a>

**`switchClaudeAccount`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-switchClaudeAccount)

<a id="interface-takeBackThreadMessage"></a>

**`takeBackThreadMessage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-takeBackThreadMessage)

<a id="interface-templateSetsResource"></a>

**`templateSetsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-templateSetsResource)

<a id="interface-terminalSessionUrl"></a>

**`terminalSessionUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](urls.ts.md#interface-terminalSessionUrl)

<a id="interface-threadOfSession"></a>

**`threadOfSession`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-threadOfSession)

<a id="interface-threadSubagentsResource"></a>

**`threadSubagentsResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](state/threadWorkspace.ts.md#interface-threadSubagentsResource)

<a id="interface-threadUsageResource"></a>

**`threadUsageResource`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadUsage.ts`](state/threadUsage.ts.md#interface-threadUsageResource)

<a id="interface-topicTree"></a>

**`topicTree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/memory.ts`](api/memory.ts.md#interface-topicTree)

<a id="interface-transcribeDictation"></a>

**`transcribeDictation`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-transcribeDictation)

<a id="interface-updateUserSettings"></a>

**`updateUserSettings`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-updateUserSettings)

<a id="interface-watchBriefings"></a>

**`watchBriefings`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadChanges.ts`](state/threadChanges.ts.md#interface-watchBriefings)

<a id="interface-watchFiles"></a>

**`watchFiles`** · `src/frontend/lib/client/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/fileWatch.ts`](streams/fileWatch.ts.md#interface-watchFiles)

<a id="interface-watchPlugin"></a>

**`watchPlugin`** · `src/frontend/lib/client/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/pluginLive.ts`](streams/pluginLive.ts.md#interface-watchPlugin)

<a id="interface-watchSessionRows"></a>

**`watchSessionRows`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md#interface-watchSessionRows)

<a id="interface-watchThreadWorkspace"></a>

**`watchThreadWorkspace`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](state/threadWorkspace.ts.md#interface-watchThreadWorkspace)

<a id="interface-worktreesKey"></a>

**`worktreesKey`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-worktreesKey)

<a id="interface-worktreesResource"></a>

**`worktreesResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](state/resources.ts.md#interface-worktreesResource)

<a id="interface-writeDocument"></a>

**`writeDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](api/documents.ts.md#interface-writeDocument)

<a id="interface-writeReference"></a>

**`writeReference`** · `src/frontend/lib/client/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/references.ts`](api/references.ts.md#interface-writeReference)

<a id="interface-zettelkastenFolders"></a>

**`zettelkastenFolders`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](api/zettelkasten.ts.md#interface-zettelkastenFolders)

<a id="interface-zettelkastenNotes"></a>

**`zettelkastenNotes`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](api/zettelkasten.ts.md#interface-zettelkastenNotes)

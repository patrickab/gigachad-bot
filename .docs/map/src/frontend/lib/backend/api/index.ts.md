# `src/frontend/lib/backend/api/index.ts`

Public entry of the backend HTTP API: an `export` in a domain file is public, internal helpers live in `http.ts`.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/architecture.ts`](architecture.ts.md)
- [`src/frontend/lib/backend/api/canvases.ts`](canvases.ts.md)
- [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md)
- [`src/frontend/lib/backend/api/decisions.ts`](decisions.ts.md)
- [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md)
- [`src/frontend/lib/backend/api/factory.ts`](factory.ts.md)
- [`src/frontend/lib/backend/api/fileroots.ts`](fileroots.ts.md)
- [`src/frontend/lib/backend/api/git.ts`](git.ts.md)
- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/api/jupyter.ts`](jupyter.ts.md)
- [`src/frontend/lib/backend/api/latex.ts`](latex.ts.md)
- [`src/frontend/lib/backend/api/learn.ts`](learn.ts.md)
- [`src/frontend/lib/backend/api/memory.ts`](memory.ts.md)
- [`src/frontend/lib/backend/api/models.ts`](models.ts.md)
- [`src/frontend/lib/backend/api/pi.ts`](pi.ts.md)
- [`src/frontend/lib/backend/api/projects.ts`](projects.ts.md)
- [`src/frontend/lib/backend/api/shareLinks.ts`](shareLinks.ts.md)
- [`src/frontend/lib/backend/api/system.ts`](system.ts.md)
- [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md)
- [`src/frontend/lib/backend/api/uploads.ts`](uploads.ts.md)
- [`src/frontend/lib/backend/api/workbench.ts`](workbench.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../../app/_components/useTabChat.ts.md)
- [`src/frontend/app/share/page.tsx`](../../../app/share/page.tsx.md)
- [`src/frontend/components/content/AssistantChat.tsx`](../../../components/content/AssistantChat.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/StartupReadContext.tsx`](../../../contexts/StartupReadContext.tsx.md)
- [`src/frontend/features/chat/ChatPicker.tsx`](../../../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/chat/ChatPreview.tsx`](../../../features/chat/ChatPreview.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](../../../features/chat/attachments.ts.md)
- [`src/frontend/features/chat/chatStore.ts`](../../../features/chat/chatStore.ts.md)
- [`src/frontend/features/chat/composer/DrawingCanvas.tsx`](../../../features/chat/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/chat/composer/useDraftAttachments.ts`](../../../features/chat/composer/useDraftAttachments.ts.md)
- [`src/frontend/features/chat/useChatConfig.ts`](../../../features/chat/useChatConfig.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../../../features/chat/useChatPersistence.ts.md)
- [`src/frontend/features/chat/useChatPicker.ts`](../../../features/chat/useChatPicker.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../../../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../../../features/chat/useFilePicker.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../../../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../../../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../../../features/editor/architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](../../../features/editor/architecture/useArchitectureView.ts.md)
- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](../../../features/editor/canvas/CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../../../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasWorkspace.tsx`](../../../features/editor/canvas/CanvasWorkspace.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../../../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/SharedCanvas.tsx`](../../../features/editor/canvas/SharedCanvas.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../../../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../../../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts`](../../../features/editor/canvas/attachments/useCanvasInsert.ts.md)
- [`src/frontend/features/editor/canvas/exportCanvasPdf.ts`](../../../features/editor/canvas/exportCanvasPdf.ts.md)
- [`src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`](../../../features/editor/canvas/useCollaborativeCanvas.ts.md)
- [`src/frontend/features/editor/clipboardPaste.ts`](../../../features/editor/clipboardPaste.ts.md)
- [`src/frontend/features/editor/diff/useDiffNeovim.ts`](../../../features/editor/diff/useDiffNeovim.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../../../features/editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/editor/useOcrStream.ts`](../../../features/editor/useOcrStream.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../../../features/editor/useWorkbenchEditor.ts.md)
- [`src/frontend/features/factory/AgentPanel.tsx`](../../../features/factory/AgentPanel.tsx.md)
- [`src/frontend/features/factory/AgentWindow.tsx`](../../../features/factory/AgentWindow.tsx.md)
- [`src/frontend/features/factory/ConfigDraft.tsx`](../../../features/factory/ConfigDraft.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../../../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/PreviewPane.tsx`](../../../features/factory/PreviewPane.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/factory/WaveTree.tsx`](../../../features/factory/WaveTree.tsx.md)
- [`src/frontend/features/factory/requestImages.tsx`](../../../features/factory/requestImages.tsx.md)
- [`src/frontend/features/factory/taskReview.ts`](../../../features/factory/taskReview.ts.md)
- [`src/frontend/features/factory/useFactoryRepos.ts`](../../../features/factory/useFactoryRepos.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../../../features/factory/useFactoryTasks.ts.md)
- [`src/frontend/features/factory/useTaskDiff.ts`](../../../features/factory/useTaskDiff.ts.md)
- [`src/frontend/features/factory/useTaskSession.ts`](../../../features/factory/useTaskSession.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](../../../features/factory/useTaskTimeline.ts.md)
- [`src/frontend/features/latex/useLatexBuild.ts`](../../../features/latex/useLatexBuild.ts.md)
- [`src/frontend/features/latex/useLatexTemplates.ts`](../../../features/latex/useLatexTemplates.ts.md)
- [`src/frontend/features/latex/useSynctex.ts`](../../../features/latex/useSynctex.ts.md)
- [`src/frontend/features/latex/useTexProject.ts`](../../../features/latex/useTexProject.ts.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](../../../features/learn/LearnSidebar.tsx.md)
- [`src/frontend/features/learn/useLearnSessions.ts`](../../../features/learn/useLearnSessions.ts.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](../../../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](../../../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](../../../features/navigation/FileMountPicker.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../../../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useGitStatus.ts`](../../../features/navigation/useGitStatus.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../../../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/notebook/useKernelShutdown.ts`](../../../features/notebook/useKernelShutdown.ts.md)
- [`src/frontend/features/notebook/useNotebookFile.ts`](../../../features/notebook/useNotebookFile.ts.md)
- [`src/frontend/features/notebook/useNotebookKernel.ts`](../../../features/notebook/useNotebookKernel.ts.md)
- [`src/frontend/features/pi/DecideInbox.tsx`](../../../features/pi/DecideInbox.tsx.md)
- [`src/frontend/features/pi/DecidedForYou.tsx`](../../../features/pi/DecidedForYou.tsx.md)
- [`src/frontend/features/pi/FactoryRelease.tsx`](../../../features/pi/FactoryRelease.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](../../../features/pi/FactorySidebar.tsx.md)
- [`src/frontend/features/pi/LegacySessionTab.tsx`](../../../features/pi/LegacySessionTab.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../../../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../../../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../../../features/pi/RepoWiki.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/WaveAnalytics.tsx`](../../../features/pi/WaveAnalytics.tsx.md)
- [`src/frontend/features/pi/factoryView.tsx`](../../../features/pi/factoryView.tsx.md)
- [`src/frontend/features/pi/mapAgentView.ts`](../../../features/pi/mapAgentView.ts.md)
- [`src/frontend/features/pi/repoWiki.ts`](../../../features/pi/repoWiki.ts.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](../../../features/pi/useBrainstorm.ts.md)
- [`src/frontend/features/pi/useFastLaneTasks.ts`](../../../features/pi/useFastLaneTasks.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../../../features/pi/usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](../../../features/pi/useSessionWaves.ts.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](../../../features/pi/useThreadFactory.tsx.md)
- [`src/frontend/features/pi/useThreadRoster.tsx`](../../../features/pi/useThreadRoster.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../../../features/pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../../../features/pi/useThreadTurnActions.ts.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../../../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/settings/PiPackageGallery.tsx`](../../../features/settings/PiPackageGallery.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](../../../features/settings/PromptEditor.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/settings/useModelSettings.tsx`](../../../features/settings/useModelSettings.tsx.md)
- [`src/frontend/features/sharing/ShareButton.tsx`](../../../features/sharing/ShareButton.tsx.md)
- [`src/frontend/features/sharing/useSharedResource.ts`](../../../features/sharing/useSharedResource.ts.md)
- [`src/frontend/features/threads/liveThread.ts`](../../../features/threads/liveThread.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../../../features/threads/threadLists.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../../features/threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadUsage.ts`](../../../features/threads/threadUsage.ts.md)
- [`src/frontend/features/threads/transcript.ts`](../../../features/threads/transcript.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../../../features/threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../../../features/threads/useThreadFollowUps.ts.md)
- [`src/frontend/features/threads/useThreadReviewTarget.ts`](../../../features/threads/useThreadReviewTarget.ts.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../../../features/threads/useThreadSecrets.ts.md)
- [`src/frontend/features/threads/useThreadShell.ts`](../../../features/threads/useThreadShell.ts.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../../../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../../../features/workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/useDocumentChat.ts`](../../../features/workbench/useDocumentChat.ts.md)
- [`src/frontend/features/workbench/usePreparedWorkbench.ts`](../../../features/workbench/usePreparedWorkbench.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/hooks/useSpeechInput.ts`](../../../hooks/useSpeechInput.ts.md)
- [`src/frontend/lib/backend/references.ts`](../references.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../resources.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callFactory`](factory.ts.md#interface-callFactory) | re-export | ×18 | ×33 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`ApiError`](http.ts.md#interface-ApiError) | re-export | ×14 | ×14 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`loadFileViewerText`](fileroots.ts.md#interface-loadFileViewerText) | re-export | ×8 | ×13 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`writeRootFile`](fileroots.ts.md#interface-writeRootFile) | re-export | ×6 | ×6 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`sendToThread`](threads.ts.md#interface-sendToThread) | re-export | ×5 | ×5 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`writeDocument`](documents.ts.md#interface-writeDocument) | re-export | ×5 | ×6 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`PiRepository`](pi.ts.md#interface-PiRepository) | re-export | ×4 | ×13 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`ChatListing`](chat.ts.md#interface-ChatListing) | re-export | ×3 | ×10 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`archiveThread`](threads.ts.md#interface-archiveThread) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`canvasEndpoint`](canvases.ts.md#interface-canvasEndpoint) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`fetchLegacySessionItems`](threads.ts.md#interface-fetchLegacySessionItems) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadItems`](threads.ts.md#interface-fetchThreadItems) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`uploadFile`](uploads.ts.md#interface-uploadFile) | re-export | ×3 | ×4 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`writeArchitectureSource`](architecture.ts.md#interface-writeArchitectureSource) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`writeBinaryDocument`](documents.ts.md#interface-writeBinaryDocument) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`CanvasEndpoint`](canvases.ts.md#interface-CanvasEndpoint) | re-export | ×2 | ×5 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`PiFileScope`](pi.ts.md#interface-PiFileScope) | re-export | ×2 | ×4 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`ThreadListFilter`](threads.ts.md#interface-ThreadListFilter) | re-export | ×2 | ×7 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`addFileRoot`](fileroots.ts.md#interface-addFileRoot) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`applyArchitectureOperations`](architecture.ts.md#interface-applyArchitectureOperations) | re-export | ×2 | ×3 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`createChatStream`](chat.ts.md#interface-createChatStream) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`currentConnectionPool`](http.ts.md#interface-currentConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`deleteThread`](threads.ts.md#interface-deleteThread) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchModels`](models.ts.md#interface-fetchModels) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPiCatalog`](models.ts.md#interface-fetchPiCatalog) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPrompts`](models.ts.md#interface-fetchPrompts) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchRootDiffFiles`](git.ts.md#interface-fetchRootDiffFiles) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fetchThreadHistory`](threads.ts.md#interface-fetchThreadHistory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreads`](threads.ts.md#interface-fetchThreads) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fileRootTree`](fileroots.ts.md#interface-fileRootTree) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`interruptThread`](threads.ts.md#interface-interruptThread) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`leaveConnectionPool`](http.ts.md#interface-leaveConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`loadChatHistory`](chat.ts.md#interface-loadChatHistory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`pinThread`](threads.ts.md#interface-pinThread) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`prepareWorkbench`](workbench.ts.md#interface-prepareWorkbench) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`readMemory`](memory.ts.md#interface-readMemory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`removeDocument`](documents.ts.md#interface-removeDocument) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`ChatSearchHit`](chat.ts.md#interface-ChatSearchHit) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`ChatSearchMatch`](chat.ts.md#interface-ChatSearchMatch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`LearnDeleteMode`](learn.ts.md#interface-LearnDeleteMode) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`LegacySessionItems`](threads.ts.md#interface-LegacySessionItems) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`NewThread`](threads.ts.md#interface-NewThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`OpenedWorkbenchChat`](workbench.ts.md#interface-OpenedWorkbenchChat) | re-export | ×1 | ×4 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`PreparedWorkbench`](workbench.ts.md#interface-PreparedWorkbench) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`RenamedDocument`](documents.ts.md#interface-RenamedDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`ShareAccess`](shareLinks.ts.md#interface-ShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`ShareTarget`](shareLinks.ts.md#interface-ShareTarget) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`SharedResource`](shareLinks.ts.md#interface-SharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`addDocument`](documents.ts.md#interface-addDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`addProjectCard`](projects.ts.md#interface-addProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`addRootFilesToProject`](documents.ts.md#interface-addRootFilesToProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`answerAsk`](decisions.ts.md#interface-answerAsk) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`answerThreadDialog`](threads.ts.md#interface-answerThreadDialog) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`answerThreadSecret`](threads.ts.md#interface-answerThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`applyMemoryOps`](memory.ts.md#interface-applyMemoryOps) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`assignLearnSession`](learn.ts.md#interface-assignLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`attachRootFile`](fileroots.ts.md#interface-attachRootFile) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`browseDirectories`](fileroots.ts.md#interface-browseDirectories) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`buildLatex`](latex.ts.md#interface-buildLatex) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`cascadeDelete`](chat.ts.md#interface-cascadeDelete) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`chooseTexRoot`](latex.ts.md#interface-chooseTexRoot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`cloneFileRoot`](fileroots.ts.md#interface-cloneFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`createArchitectureSource`](architecture.ts.md#interface-createArchitectureSource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`createBranch`](chat.ts.md#interface-createBranch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`createOCRStream`](system.ts.md#interface-createOCRStream) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`createProject`](projects.ts.md#interface-createProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`createShare`](shareLinks.ts.md#interface-createShare) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`createTexProjectFile`](latex.ts.md#interface-createTexProjectFile) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`createWorkbenchDocument`](workbench.ts.md#interface-createWorkbenchDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`createWorktree`](git.ts.md#interface-createWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`declineThreadSecret`](threads.ts.md#interface-declineThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`deleteArchitectureSources`](architecture.ts.md#interface-deleteArchitectureSources) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`deleteAttachment`](uploads.ts.md#interface-deleteAttachment) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`deleteLearnSession`](learn.ts.md#interface-deleteLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`deleteProject`](projects.ts.md#interface-deleteProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`deleteProjectCard`](projects.ts.md#interface-deleteProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`deletePrompt`](models.ts.md#interface-deletePrompt) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`deleteWorktreeBranch`](git.ts.md#interface-deleteWorktreeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`exportLearnSession`](learn.ts.md#interface-exportLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`fetchBackendConfig`](system.ts.md#interface-fetchBackendConfig) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`fetchBranchMeta`](chat.ts.md#interface-fetchBranchMeta) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`fetchHarnessUsage`](threads.ts.md#interface-fetchHarnessUsage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchHarnesses`](threads.ts.md#interface-fetchHarnesses) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchImportableSessions`](threads.ts.md#interface-fetchImportableSessions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchKernelSpecs`](jupyter.ts.md#interface-fetchKernelSpecs) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:22` |
| [`fetchLearnSessions`](learn.ts.md#interface-fetchLearnSessions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`fetchPiFiles`](pi.ts.md#interface-fetchPiFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiPackages`](pi.ts.md#interface-fetchPiPackages) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiRepositories`](pi.ts.md#interface-fetchPiRepositories) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPromptBlocks`](models.ts.md#interface-fetchPromptBlocks) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPromptList`](models.ts.md#interface-fetchPromptList) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPromptRaw`](models.ts.md#interface-fetchPromptRaw) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchProviderUsage`](system.ts.md#interface-fetchProviderUsage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`fetchReasoningLevels`](models.ts.md#interface-fetchReasoningLevels) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchRootDiffContent`](git.ts.md#interface-fetchRootDiffContent) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fetchRootFileDiff`](git.ts.md#interface-fetchRootFileDiff) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fetchSideQuestions`](threads.ts.md#interface-fetchSideQuestions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThread`](threads.ts.md#interface-fetchThread) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadCheckpoints`](threads.ts.md#interface-fetchThreadCheckpoints) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadCommands`](threads.ts.md#interface-fetchThreadCommands) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadSecrets`](threads.ts.md#interface-fetchThreadSecrets) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadUiParts`](threads.ts.md#interface-fetchThreadUiParts) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadUsage`](threads.ts.md#interface-fetchThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchWorkbenchChats`](workbench.ts.md#interface-fetchWorkbenchChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`fetchWorktrees`](git.ts.md#interface-fetchWorktrees) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fileRootsEnabled`](fileroots.ts.md#interface-fileRootsEnabled) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`findSlideEnd`](latex.ts.md#interface-findSlideEnd) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`findSynctexSource`](latex.ts.md#interface-findSynctexSource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`findSynctexView`](latex.ts.md#interface-findSynctexView) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`forkThread`](threads.ts.md#interface-forkThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`getFactoryActions`](factory.ts.md#interface-getFactoryActions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`getFactoryPreview`](factory.ts.md#interface-getFactoryPreview) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`getFactoryTaskDiff`](factory.ts.md#interface-getFactoryTaskDiff) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`importSession`](threads.ts.md#interface-importSession) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`injectThreadContext`](threads.ts.md#interface-injectThreadContext) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`listAllChats`](chat.ts.md#interface-listAllChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`listAllDocuments`](documents.ts.md#interface-listAllDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`listChatHistories`](chat.ts.md#interface-listChatHistories) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`listDecided`](decisions.ts.md#interface-listDecided) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`listMemories`](memory.ts.md#interface-listMemories) | re-export | ×1 | ×3 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`listNotes`](documents.ts.md#interface-listNotes) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`listOpenAsks`](decisions.ts.md#interface-listOpenAsks) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`listProjectDocuments`](documents.ts.md#interface-listProjectDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`listProjects`](projects.ts.md#interface-listProjects) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`listRootFiles`](fileroots.ts.md#interface-listRootFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`loadCanvasSnapshot`](canvases.ts.md#interface-loadCanvasSnapshot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`loadLatexTemplates`](latex.ts.md#interface-loadLatexTemplates) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`loadProject`](projects.ts.md#interface-loadProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`loadTemplateSets`](latex.ts.md#interface-loadTemplateSets) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`loadTexProject`](latex.ts.md#interface-loadTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`markWorkbenchChatInformed`](workbench.ts.md#interface-markWorkbenchChatInformed) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`mergeBranch`](chat.ts.md#interface-mergeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`moveDocument`](documents.ts.md#interface-moveDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`moveDocumentToFolder`](documents.ts.md#interface-moveDocumentToFolder) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`moveHistoryItem`](chat.ts.md#interface-moveHistoryItem) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`moveProjectCard`](projects.ts.md#interface-moveProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`openDefaultWorktree`](git.ts.md#interface-openDefaultWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`openPdfAnnotations`](canvases.ts.md#interface-openPdfAnnotations) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`openWorkbenchChat`](workbench.ts.md#interface-openWorkbenchChat) | re-export | ×1 | ×4 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`overruleDecided`](decisions.ts.md#interface-overruleDecided) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`parseFiles`](uploads.ts.md#interface-parseFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`pastePiVideo`](pi.ts.md#interface-pastePiVideo) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`postSideQuestion`](threads.ts.md#interface-postSideQuestion) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`postThread`](threads.ts.md#interface-postThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`promoteToTexProject`](latex.ts.md#interface-promoteToTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`putThreadModel`](threads.ts.md#interface-putThreadModel) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`readArchitecture`](architecture.ts.md#interface-readArchitecture) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`readFileRootRendered`](fileroots.ts.md#interface-readFileRootRendered) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`readShareAccess`](shareLinks.ts.md#interface-readShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`readSharedResource`](shareLinks.ts.md#interface-readSharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`removeFileRoot`](fileroots.ts.md#interface-removeFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`removeWorktree`](git.ts.md#interface-removeWorktree) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`renameDocument`](documents.ts.md#interface-renameDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`renameLearnSession`](learn.ts.md#interface-renameLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`renameProject`](projects.ts.md#interface-renameProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`revokeShare`](shareLinks.ts.md#interface-revokeShare) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`rewindThread`](threads.ts.md#interface-rewindThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`runThreadCommand`](threads.ts.md#interface-runThreadCommand) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`runThreadShell`](threads.ts.md#interface-runThreadShell) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`saveAnimatedBackground`](system.ts.md#interface-saveAnimatedBackground) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`saveChat`](projects.ts.md#interface-saveChat) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`saveModelDefaults`](models.ts.md#interface-saveModelDefaults) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`saveModelProviders`](models.ts.md#interface-saveModelProviders) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`saveModelTabOrder`](models.ts.md#interface-saveModelTabOrder) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`savePrompt`](models.ts.md#interface-savePrompt) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`savePromptOrder`](models.ts.md#interface-savePromptOrder) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`searchChats`](chat.ts.md#interface-searchChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`searchThreads`](threads.ts.md#interface-searchThreads) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`setProjectArchived`](projects.ts.md#interface-setProjectArchived) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`shareLinkUrl`](shareLinks.ts.md#interface-shareLinkUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`sharedCanvasEndpoint`](shareLinks.ts.md#interface-sharedCanvasEndpoint) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`sharedContentUrl`](shareLinks.ts.md#interface-sharedContentUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`shutdownKernel`](jupyter.ts.md#interface-shutdownKernel) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:22` |
| [`startFactoryPreview`](factory.ts.md#interface-startFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`startKernel`](jupyter.ts.md#interface-startKernel) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:22` |
| [`startRedeploy`](system.ts.md#interface-startRedeploy) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`stopFactoryPreview`](factory.ts.md#interface-stopFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`storeDrawing`](documents.ts.md#interface-storeDrawing) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`storeWorkbenchImage`](workbench.ts.md#interface-storeWorkbenchImage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`submitCanvasMutations`](canvases.ts.md#interface-submitCanvasMutations) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`threadImageUrl`](threads.ts.md#interface-threadImageUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`transcribeDictation`](system.ts.md#interface-transcribeDictation) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`uploadFactoryImage`](factory.ts.md#interface-uploadFactoryImage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |

<a id="interface-callFactory"></a>

**`callFactory`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×18 files · ×33 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](factory.ts.md#interface-callFactory)

<a id="interface-ApiError"></a>

**`ApiError`** · `src/frontend/lib/backend/api/index.ts:2` · re-export · ×14 files · ×14 uses

Defined in [`src/frontend/lib/backend/api/http.ts`](http.ts.md#interface-ApiError)

<a id="interface-loadFileViewerText"></a>

**`loadFileViewerText`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×8 files · ×13 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](fileroots.ts.md#interface-loadFileViewerText)

<a id="interface-writeRootFile"></a>

**`writeRootFile`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×6 files · ×6 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](fileroots.ts.md#interface-writeRootFile)

<a id="interface-sendToThread"></a>

**`sendToThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-sendToThread)

<a id="interface-writeDocument"></a>

**`writeDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×5 files · ×6 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md#interface-writeDocument)

<a id="interface-PiRepository"></a>

**`PiRepository`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×4 files · ×13 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](pi.ts.md#interface-PiRepository)

<a id="interface-ChatListing"></a>

**`ChatListing`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×3 files · ×10 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md#interface-ChatListing)

<a id="interface-archiveThread"></a>

**`archiveThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-archiveThread)

<a id="interface-canvasEndpoint"></a>

**`canvasEndpoint`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](canvases.ts.md#interface-canvasEndpoint)

<a id="interface-fetchLegacySessionItems"></a>

**`fetchLegacySessionItems`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchLegacySessionItems)

<a id="interface-fetchThreadItems"></a>

**`fetchThreadItems`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchThreadItems)

<a id="interface-uploadFile"></a>

**`uploadFile`** · `src/frontend/lib/backend/api/index.ts:6` · re-export · ×3 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/uploads.ts`](uploads.ts.md#interface-uploadFile)

<a id="interface-writeArchitectureSource"></a>

**`writeArchitectureSource`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](architecture.ts.md#interface-writeArchitectureSource)

<a id="interface-writeBinaryDocument"></a>

**`writeBinaryDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md#interface-writeBinaryDocument)

<a id="interface-CanvasEndpoint"></a>

**`CanvasEndpoint`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](canvases.ts.md#interface-CanvasEndpoint)

<a id="interface-PiFileScope"></a>

**`PiFileScope`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](pi.ts.md#interface-PiFileScope)

<a id="interface-ThreadListFilter"></a>

**`ThreadListFilter`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-ThreadListFilter)

<a id="interface-addFileRoot"></a>

**`addFileRoot`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](fileroots.ts.md#interface-addFileRoot)

<a id="interface-applyArchitectureOperations"></a>

**`applyArchitectureOperations`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](architecture.ts.md#interface-applyArchitectureOperations)

<a id="interface-createChatStream"></a>

**`createChatStream`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md#interface-createChatStream)

<a id="interface-currentConnectionPool"></a>

**`currentConnectionPool`** · `src/frontend/lib/backend/api/index.ts:2` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/http.ts`](http.ts.md#interface-currentConnectionPool)

<a id="interface-deleteThread"></a>

**`deleteThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-deleteThread)

<a id="interface-fetchModels"></a>

**`fetchModels`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](models.ts.md#interface-fetchModels)

<a id="interface-fetchPiCatalog"></a>

**`fetchPiCatalog`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](models.ts.md#interface-fetchPiCatalog)

<a id="interface-fetchPrompts"></a>

**`fetchPrompts`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](models.ts.md#interface-fetchPrompts)

<a id="interface-fetchRootDiffFiles"></a>

**`fetchRootDiffFiles`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](git.ts.md#interface-fetchRootDiffFiles)

<a id="interface-fetchThreadHistory"></a>

**`fetchThreadHistory`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchThreadHistory)

<a id="interface-fetchThreads"></a>

**`fetchThreads`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchThreads)

<a id="interface-fileRootTree"></a>

**`fileRootTree`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](fileroots.ts.md#interface-fileRootTree)

<a id="interface-interruptThread"></a>

**`interruptThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-interruptThread)

<a id="interface-leaveConnectionPool"></a>

**`leaveConnectionPool`** · `src/frontend/lib/backend/api/index.ts:2` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/http.ts`](http.ts.md#interface-leaveConnectionPool)

<a id="interface-loadChatHistory"></a>

**`loadChatHistory`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md#interface-loadChatHistory)

<a id="interface-pinThread"></a>

**`pinThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-pinThread)

<a id="interface-prepareWorkbench"></a>

**`prepareWorkbench`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](workbench.ts.md#interface-prepareWorkbench)

<a id="interface-readMemory"></a>

**`readMemory`** · `src/frontend/lib/backend/api/index.ts:14` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/memory.ts`](memory.ts.md#interface-readMemory)

<a id="interface-removeDocument"></a>

**`removeDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md#interface-removeDocument)

<a id="interface-ChatSearchHit"></a>

**`ChatSearchHit`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md#interface-ChatSearchHit)

<a id="interface-ChatSearchMatch"></a>

**`ChatSearchMatch`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md#interface-ChatSearchMatch)

<a id="interface-LearnDeleteMode"></a>

**`LearnDeleteMode`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](learn.ts.md#interface-LearnDeleteMode)

<a id="interface-LegacySessionItems"></a>

**`LegacySessionItems`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-LegacySessionItems)

<a id="interface-NewThread"></a>

**`NewThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-NewThread)

<a id="interface-OpenedWorkbenchChat"></a>

**`OpenedWorkbenchChat`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](workbench.ts.md#interface-OpenedWorkbenchChat)

<a id="interface-PreparedWorkbench"></a>

**`PreparedWorkbench`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](workbench.ts.md#interface-PreparedWorkbench)

<a id="interface-RenamedDocument"></a>

**`RenamedDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md#interface-RenamedDocument)

<a id="interface-ShareAccess"></a>

**`ShareAccess`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](shareLinks.ts.md#interface-ShareAccess)

<a id="interface-ShareTarget"></a>

**`ShareTarget`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](shareLinks.ts.md#interface-ShareTarget)

<a id="interface-SharedResource"></a>

**`SharedResource`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](shareLinks.ts.md#interface-SharedResource)

<a id="interface-addDocument"></a>

**`addDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md#interface-addDocument)

<a id="interface-addProjectCard"></a>

**`addProjectCard`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](projects.ts.md#interface-addProjectCard)

<a id="interface-addRootFilesToProject"></a>

**`addRootFilesToProject`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md#interface-addRootFilesToProject)

<a id="interface-answerAsk"></a>

**`answerAsk`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](decisions.ts.md#interface-answerAsk)

<a id="interface-answerThreadDialog"></a>

**`answerThreadDialog`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-answerThreadDialog)

<a id="interface-answerThreadSecret"></a>

**`answerThreadSecret`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-answerThreadSecret)

<a id="interface-applyMemoryOps"></a>

**`applyMemoryOps`** · `src/frontend/lib/backend/api/index.ts:14` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/memory.ts`](memory.ts.md#interface-applyMemoryOps)

<a id="interface-assignLearnSession"></a>

**`assignLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](learn.ts.md#interface-assignLearnSession)

<a id="interface-attachRootFile"></a>

**`attachRootFile`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](fileroots.ts.md#interface-attachRootFile)

<a id="interface-browseDirectories"></a>

**`browseDirectories`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](fileroots.ts.md#interface-browseDirectories)

<a id="interface-buildLatex"></a>

**`buildLatex`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](latex.ts.md#interface-buildLatex)

<a id="interface-cascadeDelete"></a>

**`cascadeDelete`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md#interface-cascadeDelete)

<a id="interface-chooseTexRoot"></a>

**`chooseTexRoot`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](latex.ts.md#interface-chooseTexRoot)

<a id="interface-cloneFileRoot"></a>

**`cloneFileRoot`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](fileroots.ts.md#interface-cloneFileRoot)

<a id="interface-createArchitectureSource"></a>

**`createArchitectureSource`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](architecture.ts.md#interface-createArchitectureSource)

<a id="interface-createBranch"></a>

**`createBranch`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md#interface-createBranch)

<a id="interface-createOCRStream"></a>

**`createOCRStream`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](system.ts.md#interface-createOCRStream)

<a id="interface-createProject"></a>

**`createProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](projects.ts.md#interface-createProject)

<a id="interface-createShare"></a>

**`createShare`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](shareLinks.ts.md#interface-createShare)

<a id="interface-createTexProjectFile"></a>

**`createTexProjectFile`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](latex.ts.md#interface-createTexProjectFile)

<a id="interface-createWorkbenchDocument"></a>

**`createWorkbenchDocument`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](workbench.ts.md#interface-createWorkbenchDocument)

<a id="interface-createWorktree"></a>

**`createWorktree`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](git.ts.md#interface-createWorktree)

<a id="interface-declineThreadSecret"></a>

**`declineThreadSecret`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-declineThreadSecret)

<a id="interface-deleteArchitectureSources"></a>

**`deleteArchitectureSources`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](architecture.ts.md#interface-deleteArchitectureSources)

<a id="interface-deleteAttachment"></a>

**`deleteAttachment`** · `src/frontend/lib/backend/api/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/uploads.ts`](uploads.ts.md#interface-deleteAttachment)

<a id="interface-deleteLearnSession"></a>

**`deleteLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](learn.ts.md#interface-deleteLearnSession)

<a id="interface-deleteProject"></a>

**`deleteProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](projects.ts.md#interface-deleteProject)

<a id="interface-deleteProjectCard"></a>

**`deleteProjectCard`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](projects.ts.md#interface-deleteProjectCard)

<a id="interface-deletePrompt"></a>

**`deletePrompt`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](models.ts.md#interface-deletePrompt)

<a id="interface-deleteWorktreeBranch"></a>

**`deleteWorktreeBranch`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](git.ts.md#interface-deleteWorktreeBranch)

<a id="interface-exportLearnSession"></a>

**`exportLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](learn.ts.md#interface-exportLearnSession)

<a id="interface-fetchBackendConfig"></a>

**`fetchBackendConfig`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](system.ts.md#interface-fetchBackendConfig)

<a id="interface-fetchBranchMeta"></a>

**`fetchBranchMeta`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md#interface-fetchBranchMeta)

<a id="interface-fetchHarnessUsage"></a>

**`fetchHarnessUsage`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchHarnessUsage)

<a id="interface-fetchHarnesses"></a>

**`fetchHarnesses`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchHarnesses)

<a id="interface-fetchImportableSessions"></a>

**`fetchImportableSessions`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchImportableSessions)

<a id="interface-fetchKernelSpecs"></a>

**`fetchKernelSpecs`** · `src/frontend/lib/backend/api/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/jupyter.ts`](jupyter.ts.md#interface-fetchKernelSpecs)

<a id="interface-fetchLearnSessions"></a>

**`fetchLearnSessions`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](learn.ts.md#interface-fetchLearnSessions)

<a id="interface-fetchPiFiles"></a>

**`fetchPiFiles`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](pi.ts.md#interface-fetchPiFiles)

<a id="interface-fetchPiPackages"></a>

**`fetchPiPackages`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](pi.ts.md#interface-fetchPiPackages)

<a id="interface-fetchPiRepositories"></a>

**`fetchPiRepositories`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](pi.ts.md#interface-fetchPiRepositories)

<a id="interface-fetchPromptBlocks"></a>

**`fetchPromptBlocks`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](models.ts.md#interface-fetchPromptBlocks)

<a id="interface-fetchPromptList"></a>

**`fetchPromptList`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](models.ts.md#interface-fetchPromptList)

<a id="interface-fetchPromptRaw"></a>

**`fetchPromptRaw`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](models.ts.md#interface-fetchPromptRaw)

<a id="interface-fetchProviderUsage"></a>

**`fetchProviderUsage`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](system.ts.md#interface-fetchProviderUsage)

<a id="interface-fetchReasoningLevels"></a>

**`fetchReasoningLevels`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](models.ts.md#interface-fetchReasoningLevels)

<a id="interface-fetchRootDiffContent"></a>

**`fetchRootDiffContent`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](git.ts.md#interface-fetchRootDiffContent)

<a id="interface-fetchRootFileDiff"></a>

**`fetchRootFileDiff`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](git.ts.md#interface-fetchRootFileDiff)

<a id="interface-fetchSideQuestions"></a>

**`fetchSideQuestions`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchSideQuestions)

<a id="interface-fetchThread"></a>

**`fetchThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchThread)

<a id="interface-fetchThreadCheckpoints"></a>

**`fetchThreadCheckpoints`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchThreadCheckpoints)

<a id="interface-fetchThreadCommands"></a>

**`fetchThreadCommands`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchThreadCommands)

<a id="interface-fetchThreadSecrets"></a>

**`fetchThreadSecrets`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchThreadSecrets)

<a id="interface-fetchThreadUiParts"></a>

**`fetchThreadUiParts`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchThreadUiParts)

<a id="interface-fetchThreadUsage"></a>

**`fetchThreadUsage`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-fetchThreadUsage)

<a id="interface-fetchWorkbenchChats"></a>

**`fetchWorkbenchChats`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](workbench.ts.md#interface-fetchWorkbenchChats)

<a id="interface-fetchWorktrees"></a>

**`fetchWorktrees`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](git.ts.md#interface-fetchWorktrees)

<a id="interface-fileRootsEnabled"></a>

**`fileRootsEnabled`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](fileroots.ts.md#interface-fileRootsEnabled)

<a id="interface-findSlideEnd"></a>

**`findSlideEnd`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](latex.ts.md#interface-findSlideEnd)

<a id="interface-findSynctexSource"></a>

**`findSynctexSource`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](latex.ts.md#interface-findSynctexSource)

<a id="interface-findSynctexView"></a>

**`findSynctexView`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](latex.ts.md#interface-findSynctexView)

<a id="interface-forkThread"></a>

**`forkThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-forkThread)

<a id="interface-getFactoryActions"></a>

**`getFactoryActions`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](factory.ts.md#interface-getFactoryActions)

<a id="interface-getFactoryPreview"></a>

**`getFactoryPreview`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](factory.ts.md#interface-getFactoryPreview)

<a id="interface-getFactoryTaskDiff"></a>

**`getFactoryTaskDiff`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](factory.ts.md#interface-getFactoryTaskDiff)

<a id="interface-importSession"></a>

**`importSession`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-importSession)

<a id="interface-injectThreadContext"></a>

**`injectThreadContext`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-injectThreadContext)

<a id="interface-listAllChats"></a>

**`listAllChats`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md#interface-listAllChats)

<a id="interface-listAllDocuments"></a>

**`listAllDocuments`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md#interface-listAllDocuments)

<a id="interface-listChatHistories"></a>

**`listChatHistories`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md#interface-listChatHistories)

<a id="interface-listDecided"></a>

**`listDecided`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](decisions.ts.md#interface-listDecided)

<a id="interface-listMemories"></a>

**`listMemories`** · `src/frontend/lib/backend/api/index.ts:14` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/memory.ts`](memory.ts.md#interface-listMemories)

<a id="interface-listNotes"></a>

**`listNotes`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md#interface-listNotes)

<a id="interface-listOpenAsks"></a>

**`listOpenAsks`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](decisions.ts.md#interface-listOpenAsks)

<a id="interface-listProjectDocuments"></a>

**`listProjectDocuments`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md#interface-listProjectDocuments)

<a id="interface-listProjects"></a>

**`listProjects`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](projects.ts.md#interface-listProjects)

<a id="interface-listRootFiles"></a>

**`listRootFiles`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](fileroots.ts.md#interface-listRootFiles)

<a id="interface-loadCanvasSnapshot"></a>

**`loadCanvasSnapshot`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](canvases.ts.md#interface-loadCanvasSnapshot)

<a id="interface-loadLatexTemplates"></a>

**`loadLatexTemplates`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](latex.ts.md#interface-loadLatexTemplates)

<a id="interface-loadProject"></a>

**`loadProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](projects.ts.md#interface-loadProject)

<a id="interface-loadTemplateSets"></a>

**`loadTemplateSets`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](latex.ts.md#interface-loadTemplateSets)

<a id="interface-loadTexProject"></a>

**`loadTexProject`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](latex.ts.md#interface-loadTexProject)

<a id="interface-markWorkbenchChatInformed"></a>

**`markWorkbenchChatInformed`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](workbench.ts.md#interface-markWorkbenchChatInformed)

<a id="interface-mergeBranch"></a>

**`mergeBranch`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md#interface-mergeBranch)

<a id="interface-moveDocument"></a>

**`moveDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md#interface-moveDocument)

<a id="interface-moveDocumentToFolder"></a>

**`moveDocumentToFolder`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md#interface-moveDocumentToFolder)

<a id="interface-moveHistoryItem"></a>

**`moveHistoryItem`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md#interface-moveHistoryItem)

<a id="interface-moveProjectCard"></a>

**`moveProjectCard`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](projects.ts.md#interface-moveProjectCard)

<a id="interface-openDefaultWorktree"></a>

**`openDefaultWorktree`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](git.ts.md#interface-openDefaultWorktree)

<a id="interface-openPdfAnnotations"></a>

**`openPdfAnnotations`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](canvases.ts.md#interface-openPdfAnnotations)

<a id="interface-openWorkbenchChat"></a>

**`openWorkbenchChat`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](workbench.ts.md#interface-openWorkbenchChat)

<a id="interface-overruleDecided"></a>

**`overruleDecided`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](decisions.ts.md#interface-overruleDecided)

<a id="interface-parseFiles"></a>

**`parseFiles`** · `src/frontend/lib/backend/api/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/uploads.ts`](uploads.ts.md#interface-parseFiles)

<a id="interface-pastePiVideo"></a>

**`pastePiVideo`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](pi.ts.md#interface-pastePiVideo)

<a id="interface-postSideQuestion"></a>

**`postSideQuestion`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-postSideQuestion)

<a id="interface-postThread"></a>

**`postThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-postThread)

<a id="interface-promoteToTexProject"></a>

**`promoteToTexProject`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](latex.ts.md#interface-promoteToTexProject)

<a id="interface-putThreadModel"></a>

**`putThreadModel`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-putThreadModel)

<a id="interface-readArchitecture"></a>

**`readArchitecture`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](architecture.ts.md#interface-readArchitecture)

<a id="interface-readFileRootRendered"></a>

**`readFileRootRendered`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](fileroots.ts.md#interface-readFileRootRendered)

<a id="interface-readShareAccess"></a>

**`readShareAccess`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](shareLinks.ts.md#interface-readShareAccess)

<a id="interface-readSharedResource"></a>

**`readSharedResource`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](shareLinks.ts.md#interface-readSharedResource)

<a id="interface-removeFileRoot"></a>

**`removeFileRoot`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](fileroots.ts.md#interface-removeFileRoot)

<a id="interface-removeWorktree"></a>

**`removeWorktree`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](git.ts.md#interface-removeWorktree)

<a id="interface-renameDocument"></a>

**`renameDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md#interface-renameDocument)

<a id="interface-renameLearnSession"></a>

**`renameLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](learn.ts.md#interface-renameLearnSession)

<a id="interface-renameProject"></a>

**`renameProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](projects.ts.md#interface-renameProject)

<a id="interface-revokeShare"></a>

**`revokeShare`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](shareLinks.ts.md#interface-revokeShare)

<a id="interface-rewindThread"></a>

**`rewindThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-rewindThread)

<a id="interface-runThreadCommand"></a>

**`runThreadCommand`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-runThreadCommand)

<a id="interface-runThreadShell"></a>

**`runThreadShell`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-runThreadShell)

<a id="interface-saveAnimatedBackground"></a>

**`saveAnimatedBackground`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](system.ts.md#interface-saveAnimatedBackground)

<a id="interface-saveChat"></a>

**`saveChat`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](projects.ts.md#interface-saveChat)

<a id="interface-saveModelDefaults"></a>

**`saveModelDefaults`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](models.ts.md#interface-saveModelDefaults)

<a id="interface-saveModelProviders"></a>

**`saveModelProviders`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](models.ts.md#interface-saveModelProviders)

<a id="interface-saveModelTabOrder"></a>

**`saveModelTabOrder`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](models.ts.md#interface-saveModelTabOrder)

<a id="interface-savePrompt"></a>

**`savePrompt`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](models.ts.md#interface-savePrompt)

<a id="interface-savePromptOrder"></a>

**`savePromptOrder`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](models.ts.md#interface-savePromptOrder)

<a id="interface-searchChats"></a>

**`searchChats`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md#interface-searchChats)

<a id="interface-searchThreads"></a>

**`searchThreads`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-searchThreads)

<a id="interface-setProjectArchived"></a>

**`setProjectArchived`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](projects.ts.md#interface-setProjectArchived)

<a id="interface-shareLinkUrl"></a>

**`shareLinkUrl`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](shareLinks.ts.md#interface-shareLinkUrl)

<a id="interface-sharedCanvasEndpoint"></a>

**`sharedCanvasEndpoint`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](shareLinks.ts.md#interface-sharedCanvasEndpoint)

<a id="interface-sharedContentUrl"></a>

**`sharedContentUrl`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](shareLinks.ts.md#interface-sharedContentUrl)

<a id="interface-shutdownKernel"></a>

**`shutdownKernel`** · `src/frontend/lib/backend/api/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/jupyter.ts`](jupyter.ts.md#interface-shutdownKernel)

<a id="interface-startFactoryPreview"></a>

**`startFactoryPreview`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](factory.ts.md#interface-startFactoryPreview)

<a id="interface-startKernel"></a>

**`startKernel`** · `src/frontend/lib/backend/api/index.ts:22` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/jupyter.ts`](jupyter.ts.md#interface-startKernel)

<a id="interface-startRedeploy"></a>

**`startRedeploy`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](system.ts.md#interface-startRedeploy)

<a id="interface-stopFactoryPreview"></a>

**`stopFactoryPreview`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](factory.ts.md#interface-stopFactoryPreview)

<a id="interface-storeDrawing"></a>

**`storeDrawing`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md#interface-storeDrawing)

<a id="interface-storeWorkbenchImage"></a>

**`storeWorkbenchImage`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](workbench.ts.md#interface-storeWorkbenchImage)

<a id="interface-submitCanvasMutations"></a>

**`submitCanvasMutations`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](canvases.ts.md#interface-submitCanvasMutations)

<a id="interface-threadImageUrl"></a>

**`threadImageUrl`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md#interface-threadImageUrl)

<a id="interface-transcribeDictation"></a>

**`transcribeDictation`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](system.ts.md#interface-transcribeDictation)

<a id="interface-uploadFactoryImage"></a>

**`uploadFactoryImage`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](factory.ts.md#interface-uploadFactoryImage)

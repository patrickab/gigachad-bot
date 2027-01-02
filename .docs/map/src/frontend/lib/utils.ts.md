# `src/frontend/lib/utils.ts`

Small helpers used across the interface: class names, keys and focus, error texts, short readouts and base64 data.

Consumes:
- clsx and tailwind-merge, for combining class names

Provides:
- Class names merged so that later Tailwind classes win over conflicting earlier ones
- The test for keys typed into an element that takes every key while focused, such as a terminal
- Moving the focus a step, round the ends, among the matching elements inside the element that handles a key press
- Whether the system asks for reduced motion
- Error texts: one helper describes any thrown value, the other replaces an empty or non-error message with a fallback
- Counts shortened to at most three significant digits, up to billions
- The warning tone of a context readout
- A blob as a data URL, and base64 images that carry no name as files

Invariants:
- The data layer under lib/client must not import this file; the linter enforces that boundary

Facts:
- The fallback helper drops thrown values that are not errors, so their content is lost to the user
- An element owns every key when it or an ancestor carries the `data-owns-keys` attribute
- Moving the focus does nothing, and leaves the key press alone, when the focus is on none of the matching elements
- The warning tone follows absolute tokens, not the share of the model's window

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../app/_components/AppChrome.tsx.md)
- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/FloatViewButton.tsx`](../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../app/_components/useTabChat.ts.md)
- [`src/frontend/components/content/MissingFile.tsx`](../components/content/MissingFile.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../components/content/PlotElement.tsx.md)
- [`src/frontend/components/content/VisualActions.tsx`](../components/content/VisualActions.tsx.md)
- [`src/frontend/components/content/markdown/anchors.ts`](../components/content/markdown/anchors.ts.md)
- [`src/frontend/components/content/passages/CommentTray.tsx`](../components/content/passages/CommentTray.tsx.md)
- [`src/frontend/components/content/passages/useSendComments.ts`](../components/content/passages/useSendComments.ts.md)
- [`src/frontend/components/content/pdf/PdfZoomControls.tsx`](../components/content/pdf/PdfZoomControls.tsx.md)
- [`src/frontend/components/diagram/DiagramCard.tsx`](../components/diagram/DiagramCard.tsx.md)
- [`src/frontend/components/diagram/DiagramDetails.tsx`](../components/diagram/DiagramDetails.tsx.md)
- [`src/frontend/components/diagram/DiagramLine.tsx`](../components/diagram/DiagramLine.tsx.md)
- [`src/frontend/components/diagram/DiagramSurface.tsx`](../components/diagram/DiagramSurface.tsx.md)
- [`src/frontend/components/diagram/PictureFrame.tsx`](../components/diagram/PictureFrame.tsx.md)
- [`src/frontend/components/diagram/PictureHost.tsx`](../components/diagram/PictureHost.tsx.md)
- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/components/ui/ActionMenu.tsx`](../components/ui/ActionMenu.tsx.md)
- [`src/frontend/components/ui/BoardColumn.tsx`](../components/ui/BoardColumn.tsx.md)
- [`src/frontend/components/ui/CenterCard.tsx`](../components/ui/CenterCard.tsx.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/Composer.tsx`](../components/ui/Composer.tsx.md)
- [`src/frontend/components/ui/ComposerMicButton.tsx`](../components/ui/ComposerMicButton.tsx.md)
- [`src/frontend/components/ui/ConnectionStatus.tsx`](../components/ui/ConnectionStatus.tsx.md)
- [`src/frontend/components/ui/ContainerCard.tsx`](../components/ui/ContainerCard.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/EditorPage.tsx`](../components/ui/EditorPage.tsx.md)
- [`src/frontend/components/ui/ElevatedContainer.tsx`](../components/ui/ElevatedContainer.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/FindBar.tsx`](../components/ui/FindBar.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/InlineText.tsx`](../components/ui/InlineText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/ListRow.tsx`](../components/ui/ListRow.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../components/ui/MenuPopover.tsx.md)
- [`src/frontend/components/ui/ModalBackdrop.tsx`](../components/ui/ModalBackdrop.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../components/ui/PillPopover.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/PopoverSelector.tsx`](../components/ui/PopoverSelector.tsx.md)
- [`src/frontend/components/ui/SaveAsModal.tsx`](../components/ui/SaveAsModal.tsx.md)
- [`src/frontend/components/ui/SessionCard.tsx`](../components/ui/SessionCard.tsx.md)
- [`src/frontend/components/ui/SessionDot.tsx`](../components/ui/SessionDot.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/SidebarTakeover.tsx`](../components/ui/SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/Skeleton.tsx`](../components/ui/Skeleton.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../components/ui/StyledSelect.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../components/ui/Switch.tsx.md)
- [`src/frontend/components/ui/ToolbarButtons.tsx`](../components/ui/ToolbarButtons.tsx.md)
- [`src/frontend/components/ui/TreeGuides.tsx`](../components/ui/TreeGuides.tsx.md)
- [`src/frontend/components/ui/UnfoldingTools.tsx`](../components/ui/UnfoldingTools.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/snap-view/ModeKeys.tsx`](../components/ui/snap-view/ModeKeys.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](../components/ui/snap-view/SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/Stage.tsx`](../components/ui/snap-view/Stage.tsx.md)
- [`src/frontend/contexts/StartupReadContext.tsx`](../contexts/StartupReadContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../features/ambient/AmbientBackdrop.tsx.md)
- [`src/frontend/features/chat/ChatPicker.tsx`](../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/chat/ChatPreview.tsx`](../features/chat/ChatPreview.tsx.md)
- [`src/frontend/features/chat/ContextUsage.tsx`](../features/chat/ContextUsage.tsx.md)
- [`src/frontend/features/chat/ToolsMenu.tsx`](../features/chat/ToolsMenu.tsx.md)
- [`src/frontend/features/chat/attachToComposer.ts`](../features/chat/attachToComposer.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../features/chat/useChatPersistence.ts.md)
- [`src/frontend/features/chat/useChatPicker.ts`](../features/chat/useChatPicker.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../features/chat/useFilePicker.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/ConversationTurnCard.tsx`](../features/conversation/ConversationTurnCard.tsx.md)
- [`src/frontend/features/conversation/MessageAttachments.tsx`](../features/conversation/MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/TurnRail.tsx`](../features/conversation/TurnRail.tsx.md)
- [`src/frontend/features/conversation/composer/AttachmentChip.tsx`](../features/conversation/composer/AttachmentChip.tsx.md)
- [`src/frontend/features/conversation/composer/CompletionMenu.tsx`](../features/conversation/composer/CompletionMenu.tsx.md)
- [`src/frontend/features/conversation/composer/ComposerControls.tsx`](../features/conversation/composer/ComposerControls.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingAttach.tsx`](../features/conversation/composer/DrawingAttach.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/conversation/composer/useDraftAttachments.ts`](../features/conversation/composer/useDraftAttachments.ts.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../features/conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/conversation/preview/NeovimAttachment.tsx`](../features/conversation/preview/NeovimAttachment.tsx.md)
- [`src/frontend/features/conversation/tools/DiffView.tsx`](../features/conversation/tools/DiffView.tsx.md)
- [`src/frontend/features/conversation/tools/MemoryTool.tsx`](../features/conversation/tools/MemoryTool.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../features/conversation/tools/ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/format.ts`](../features/conversation/tools/format.ts.md)
- [`src/frontend/features/conversation/tools/patch.ts`](../features/conversation/tools/patch.ts.md)
- [`src/frontend/features/editor/AssistedConsoleEditor.tsx`](../features/editor/AssistedConsoleEditor.tsx.md)
- [`src/frontend/features/editor/ConsoleEditor.tsx`](../features/editor/ConsoleEditor.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/InsertVisual.tsx`](../features/editor/InsertVisual.tsx.md)
- [`src/frontend/features/editor/MarkdownEditor.tsx`](../features/editor/MarkdownEditor.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../features/editor/NeovimEditor.tsx.md)
- [`src/frontend/features/editor/OCRPanel.tsx`](../features/editor/OCRPanel.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](../features/editor/architecture/ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](../features/editor/architecture/ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureMenu.tsx`](../features/editor/architecture/ArchitectureMenu.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](../features/editor/architecture/ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](../features/editor/architecture/useArchitectureView.ts.md)
- [`src/frontend/features/editor/architecture/useCardText.ts`](../features/editor/architecture/useCardText.ts.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](../features/editor/architecture/useNodeClipboard.ts.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasResizeHandle.tsx`](../features/editor/canvas/CanvasResizeHandle.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](../features/editor/canvas/CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../features/editor/canvas/attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/editor/canvas/canvasFailures.tsx`](../features/editor/canvas/canvasFailures.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramControls.tsx`](../features/editor/canvas/diagram/DiagramControls.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/useDiagram.ts`](../features/editor/canvas/diagram/useDiagram.ts.md)
- [`src/frontend/features/editor/canvas/ink/InkTools.tsx`](../features/editor/canvas/ink/InkTools.tsx.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](../features/editor/canvas/selection/useCanvasSelection.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasTextNotes.ts`](../features/editor/canvas/useCanvasTextNotes.ts.md)
- [`src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`](../features/editor/canvas/useCollaborativeCanvas.ts.md)
- [`src/frontend/features/editor/clipboardPaste.ts`](../features/editor/clipboardPaste.ts.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](../features/editor/diff/FileSection.tsx.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](../features/editor/diff/ReviewAnnotations.tsx.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](../features/editor/diff/diffTree.tsx.md)
- [`src/frontend/features/editor/diff/useBranchDiff.ts`](../features/editor/diff/useBranchDiff.ts.md)
- [`src/frontend/features/editor/diff/useDiffNeovim.ts`](../features/editor/diff/useDiffNeovim.ts.md)
- [`src/frontend/features/editor/diff/useDiffScroll.ts`](../features/editor/diff/useDiffScroll.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](../features/editor/diff/useReviewSession.ts.md)
- [`src/frontend/features/editor/neovimSession.ts`](../features/editor/neovimSession.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/editor/useMarkdownDocument.ts`](../features/editor/useMarkdownDocument.ts.md)
- [`src/frontend/features/editor/useOcrStream.ts`](../features/editor/useOcrStream.ts.md)
- [`src/frontend/features/editor/usePreviewEdits.ts`](../features/editor/usePreviewEdits.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../features/editor/useWorkbenchEditor.ts.md)
- [`src/frontend/features/factory/AgentPage.tsx`](../features/factory/AgentPage.tsx.md)
- [`src/frontend/features/factory/ChangelogView.tsx`](../features/factory/ChangelogView.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/factory/PreviewPane.tsx`](../features/factory/PreviewPane.tsx.md)
- [`src/frontend/features/factory/ReviewStep.tsx`](../features/factory/ReviewStep.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](../features/factory/TaskTimeline.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../features/factory/TaskView.tsx.md)
- [`src/frontend/features/factory/WaveOutcome.tsx`](../features/factory/WaveOutcome.tsx.md)
- [`src/frontend/features/factory/panel/AgentLine.tsx`](../features/factory/panel/AgentLine.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../features/factory/panel/BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](../features/factory/panel/BrainstormRecords.tsx.md)
- [`src/frontend/features/factory/panel/DecideInbox.tsx`](../features/factory/panel/DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](../features/factory/panel/DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](../features/factory/panel/FactoryDocs.tsx.md)
- [`src/frontend/features/factory/panel/FactoryRelease.tsx`](../features/factory/panel/FactoryRelease.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/FactoryTree.tsx`](../features/factory/panel/FactoryTree.tsx.md)
- [`src/frontend/features/factory/panel/InsightBlockers.tsx`](../features/factory/panel/InsightBlockers.tsx.md)
- [`src/frontend/features/factory/panel/InsightCharts.tsx`](../features/factory/panel/InsightCharts.tsx.md)
- [`src/frontend/features/factory/panel/InsightSwimlanes.tsx`](../features/factory/panel/InsightSwimlanes.tsx.md)
- [`src/frontend/features/factory/panel/NodeDetails.tsx`](../features/factory/panel/NodeDetails.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../features/factory/panel/PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/UnloadedPlan.tsx`](../features/factory/panel/UnloadedPlan.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](../features/factory/panel/WaveAnalytics.tsx.md)
- [`src/frontend/features/factory/panel/cardRuns.ts`](../features/factory/panel/cardRuns.ts.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphCard.tsx`](../features/factory/panel/planGraph/PlanGraphCard.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](../features/factory/panel/planGraph/PlanGraphSurface.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](../features/factory/panel/planGraph/StateDot.tsx.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`](../features/factory/panel/setup/FactorySetupForm.tsx.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../features/factory/useFactoryTasks.ts.md)
- [`src/frontend/features/factory/useTaskSession.ts`](../features/factory/useTaskSession.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](../features/factory/useTaskTimeline.ts.md)
- [`src/frontend/features/latex/present/PresentationWindow.tsx`](../features/latex/present/PresentationWindow.tsx.md)
- [`src/frontend/features/latex/present/PresenterView.tsx`](../features/latex/present/PresenterView.tsx.md)
- [`src/frontend/features/latex/present/SlideView.tsx`](../features/latex/present/SlideView.tsx.md)
- [`src/frontend/features/latex/useLatexTemplates.ts`](../features/latex/useLatexTemplates.ts.md)
- [`src/frontend/features/latex/useSynctex.ts`](../features/latex/useSynctex.ts.md)
- [`src/frontend/features/latex/useTexProject.ts`](../features/latex/useTexProject.ts.md)
- [`src/frontend/features/memory/EditableText.tsx`](../features/memory/EditableText.tsx.md)
- [`src/frontend/features/memory/MemoryLibrary.tsx`](../features/memory/MemoryLibrary.tsx.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](../features/mobile/MobileComposer.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/features/mobile/canvas/useCanvasDocument.ts`](../features/mobile/canvas/useCanvasDocument.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../features/mobile/chat/useChatSession.ts.md)
- [`src/frontend/features/mobile/composerFiles.ts`](../features/mobile/composerFiles.ts.md)
- [`src/frontend/features/mobile/drafts.ts`](../features/mobile/drafts.ts.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryRows.tsx`](../features/mobile/factory/FactoryRows.tsx.md)
- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](../features/mobile/files/ArchitectureFileView.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/mobile/files/SourceEditor.tsx`](../features/mobile/files/SourceEditor.tsx.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../features/mobile/review/DiffView.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../features/mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../features/mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../features/mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadRequests.tsx`](../features/mobile/thread/ThreadRequests.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../features/mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](../features/mobile/thread/TranscriptList.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../features/mobile/thread/transcriptParts.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptRows.ts`](../features/mobile/thread/transcriptRows.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../features/mobile/ui.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentChatSheet.tsx`](../features/mobile/workbench/DocumentChatSheet.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../features/mobile/workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchTabs.tsx`](../features/mobile/workbench/WorkbenchTabs.tsx.md)
- [`src/frontend/features/navigation/ChatBranchPreview.tsx`](../features/navigation/ChatBranchPreview.tsx.md)
- [`src/frontend/features/navigation/ClaudeAccounts.tsx`](../features/navigation/ClaudeAccounts.tsx.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](../features/navigation/FileMountPicker.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/navigation/UsageDashboard.tsx`](../features/navigation/UsageDashboard.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/useWorkspaceSwitch.ts`](../features/navigation/useWorkspaceSwitch.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/notebook/notebookSync.ts`](../features/notebook/notebookSync.ts.md)
- [`src/frontend/features/notebook/useNotebookKernel.ts`](../features/notebook/useNotebookKernel.ts.md)
- [`src/frontend/features/pi/AgentPicker.tsx`](../features/pi/AgentPicker.tsx.md)
- [`src/frontend/features/pi/BrainstormDiffNotice.tsx`](../features/pi/BrainstormDiffNotice.tsx.md)
- [`src/frontend/features/pi/ContextRow.tsx`](../features/pi/ContextRow.tsx.md)
- [`src/frontend/features/pi/ContextUsagePopover.tsx`](../features/pi/ContextUsagePopover.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](../features/pi/FactoryTool.tsx.md)
- [`src/frontend/features/pi/LegacySessionTab.tsx`](../features/pi/LegacySessionTab.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](../features/pi/PrunedContext.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../features/pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](../features/pi/SubagentMessages.tsx.md)
- [`src/frontend/features/pi/ThreadAsk.tsx`](../features/pi/ThreadAsk.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../features/pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/factory/FactoryAnalyticsPage.tsx`](../features/pi/factory/FactoryAnalyticsPage.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../features/pi/factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/FactoryPage.tsx`](../features/pi/factory/FactoryPage.tsx.md)
- [`src/frontend/features/pi/factoryCard.ts`](../features/pi/factoryCard.ts.md)
- [`src/frontend/features/pi/factoryView.tsx`](../features/pi/factoryView.tsx.md)
- [`src/frontend/features/pi/findings/FindingActions.tsx`](../features/pi/findings/FindingActions.tsx.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../features/pi/findings/FindingPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/pi/openFile.tsx`](../features/pi/openFile.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](../features/pi/repo-map/RepoDocs.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](../features/pi/repo-map/RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoNodePage.tsx`](../features/pi/repo-map/RepoNodePage.tsx.md)
- [`src/frontend/features/pi/repo-map/repoGraphs.ts`](../features/pi/repo-map/repoGraphs.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../features/pi/usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../features/pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../features/pi/useThreadTurnActions.ts.md)
- [`src/frontend/features/plugins/HtmlPage.tsx`](../features/plugins/HtmlPage.tsx.md)
- [`src/frontend/features/plugins/PluginTab.tsx`](../features/plugins/PluginTab.tsx.md)
- [`src/frontend/features/plugins/hostApi.ts`](../features/plugins/hostApi.ts.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/settings/MachinesWindow.tsx`](../features/settings/MachinesWindow.tsx.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../features/settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../features/settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/settings/NetworkMap.tsx`](../features/settings/NetworkMap.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](../features/settings/PromptEditor.tsx.md)
- [`src/frontend/features/settings/ServerAddress.tsx`](../features/settings/ServerAddress.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/settings/ThemeSection.tsx`](../features/settings/ThemeSection.tsx.md)
- [`src/frontend/features/settings/ThemeToggle.tsx`](../features/settings/ThemeToggle.tsx.md)
- [`src/frontend/features/settings/VaultAccessWindow.tsx`](../features/settings/VaultAccessWindow.tsx.md)
- [`src/frontend/features/settings/useModelSettings.tsx`](../features/settings/useModelSettings.tsx.md)
- [`src/frontend/features/sharing/ShareButton.tsx`](../features/sharing/ShareButton.tsx.md)
- [`src/frontend/features/sign-in/SignInControl.tsx`](../features/sign-in/SignInControl.tsx.md)
- [`src/frontend/features/sign-in/useSignInFlow.ts`](../features/sign-in/useSignInFlow.ts.md)
- [`src/frontend/features/store/StoreDetail.tsx`](../features/store/StoreDetail.tsx.md)
- [`src/frontend/features/store/StoreTabView.tsx`](../features/store/StoreTabView.tsx.md)
- [`src/frontend/features/store/StoreWindow.tsx`](../features/store/StoreWindow.tsx.md)
- [`src/frontend/features/store/libraryItems.ts`](../features/store/libraryItems.ts.md)
- [`src/frontend/features/store/piPackages.tsx`](../features/store/piPackages.tsx.md)
- [`src/frontend/features/store/useCatalogue.ts`](../features/store/useCatalogue.ts.md)
- [`src/frontend/features/threads/FactoryNoticeRows.tsx`](../features/threads/FactoryNoticeRows.tsx.md)
- [`src/frontend/features/threads/PendingMessages.tsx`](../features/threads/PendingMessages.tsx.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](../features/threads/SecretRequestCard.tsx.md)
- [`src/frontend/features/threads/ThreadAgents.tsx`](../features/threads/ThreadAgents.tsx.md)
- [`src/frontend/features/threads/WorkspaceProgress.tsx`](../features/threads/WorkspaceProgress.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](../features/threads/WorkspaceSteps.tsx.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../features/threads/useThreadFollowUps.ts.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/DocumentFrame.tsx`](../features/workbench/DocumentFrame.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../features/workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](../features/workbench/InsertIntoDocument.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../features/workbench/MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../features/workbench/NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../features/workbench/Workbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchNotes.tsx`](../features/workbench/WorkbenchNotes.tsx.md)
- [`src/frontend/features/workbench/usePreparedWorkbench.ts`](../features/workbench/usePreparedWorkbench.ts.md)
- [`src/frontend/features/zettelkasten/Note.tsx`](../features/zettelkasten/Note.tsx.md)
- [`src/frontend/features/zettelkasten/NoteEditor.tsx`](../features/zettelkasten/NoteEditor.tsx.md)
- [`src/frontend/features/zettelkasten/NoteGraph.tsx`](../features/zettelkasten/NoteGraph.tsx.md)
- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](../features/zettelkasten/Zettelkasten.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useCameraGestures.ts`](../hooks/useCameraGestures.ts.md)
- [`src/frontend/hooks/useDebouncedSearch.ts`](../hooks/useDebouncedSearch.ts.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../hooks/useDocumentChat.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useFactoryRead.ts`](../hooks/useFactoryRead.ts.md)
- [`src/frontend/hooks/useLatexBuild.ts`](../hooks/useLatexBuild.ts.md)
- [`src/frontend/hooks/usePlainKeys.ts`](../hooks/usePlainKeys.ts.md)
- [`src/frontend/hooks/useRefreshed.ts`](../hooks/useRefreshed.ts.md)
- [`src/frontend/hooks/useResource.ts`](../hooks/useResource.ts.md)
- [`src/frontend/hooks/useUndoRedoKeys.ts`](../hooks/useUndoRedoKeys.ts.md)
- [`src/frontend/lib/chatTurn.ts`](chatTurn.ts.md)
- [`src/frontend/lib/domain/factory.ts`](domain/factory.ts.md)
- [`src/frontend/lib/domain/fileContent.ts`](domain/fileContent.ts.md)
- [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md)
- [`src/frontend/lib/domain/types.ts`](domain/types.ts.md)
- [`src/frontend/lib/themeTransition.ts`](themeTransition.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cn`](#interface-cn) | function | ×175 | ×453 |  | `src/frontend/lib/utils.ts:7-9` |
| [`errorMessage`](#interface-errorMessage) | function | ×77 | ×101 | `fallback` unless `cause` is an `Error` with a non-empty message. | `src/frontend/lib/utils.ts:36-38` |
| [`describeError`](#interface-describeError) | function | ×50 | ×70 |  | `src/frontend/lib/utils.ts:31-33` |
| [`isModKey`](#interface-isModKey) | function | ×18 | ×18 | Whether Ctrl or Cmd is held. | `src/frontend/lib/utils.ts:52-54` |
| [`isRecord`](#interface-isRecord) | function | ×16 | ×56 | Whether `value` is an object, not null or an array; the value type `V` is not checked. | `src/frontend/lib/utils.ts:85-87` |
| [`isEditableTarget`](#interface-isEditableTarget) | function | ×12 | ×12 |  | `src/frontend/lib/utils.ts:40-44` |
| [`isKeyOwnedByTarget`](#interface-isKeyOwnedByTarget) | function | ×10 | ×11 | True for key events typed into an element that takes every key while focused (`data-owns-keys`): Neovim, a shell, the… | `src/frontend/lib/utils.ts:18-20` |
| [`prefersReducedMotion`](#interface-prefersReducedMotion) | function | ×10 | ×12 | Whether the system asks for reduced motion, read anew on each call. | `src/frontend/lib/utils.ts:47-49` |
| [`formatCount`](#interface-formatCount) | function | ×9 | ×30 | `950`, `11.5k`, `388k`, `1.05M`, `1.23B`: three significant digits at most. | `src/frontend/lib/utils.ts:70-76` |
| [`isAltOnly`](#interface-isAltOnly) | function | ×6 | ×7 |  | `src/frontend/lib/utils.ts:56-58` |
| [`blobToDataUrl`](#interface-blobToDataUrl) | function | ×5 | ×5 |  | `src/frontend/lib/utils.ts:98-105` |
| [`compactElapsed`](#interface-compactElapsed) | function | ×5 | ×6 | `now`, `5m`, `3h`, `2d`. | `src/frontend/lib/utils.ts:61-67` |
| [`toggled`](#interface-toggled) | function | ×4 | ×5 |  | `src/frontend/lib/utils.ts:78-82` |
| [`comparePropsBy`](#interface-comparePropsBy) | function | ×2 | ×2 | A `memo` comparison whose type demands one for every prop, so a new prop cannot be left out. | `src/frontend/lib/utils.ts:92-96` |
| [`contextTone`](#interface-contextTone) | function | ×2 | ×2 | Classes of a context readout, by tokens whatever the window: bold past 200k, yellow past 400k. | `src/frontend/lib/utils.ts:12-15` |
| [`filesOfBase64Images`](#interface-filesOfBase64Images) | function | ×2 | ×2 | Files of base64 images that carry no name, named `image-&lt;position>.&lt;subtype>`. | `src/frontend/lib/utils.ts:108-113` |
| [`moveFocus`](#interface-moveFocus) | function | ×2 | ×2 | Moves the focus `step` places on among the `selector` elements of the handling element, round the ends. | `src/frontend/lib/utils.ts:23-29` |

<a id="interface-cn"></a>

**`cn`** · `src/frontend/lib/utils.ts:7-9` · function · ×175 files · ×453 uses

```ts
export function cn(...inputs: ClassValue[])
```

<a id="interface-errorMessage"></a>

**`errorMessage`** · `src/frontend/lib/utils.ts:36-38` · function · ×77 files · ×101 uses

```ts
export function errorMessage(cause: unknown, fallback: string): string
```

`fallback` unless `cause` is an `Error` with a non-empty message.

<a id="interface-describeError"></a>

**`describeError`** · `src/frontend/lib/utils.ts:31-33` · function · ×50 files · ×70 uses

```ts
export function describeError(error: unknown): string
```

<a id="interface-isModKey"></a>

**`isModKey`** · `src/frontend/lib/utils.ts:52-54` · function · ×18 files · ×18 uses

```ts
export function isModKey(event: { ctrlKey: boolean; metaKey: boolean }): boolean
```

Whether Ctrl or Cmd is held.

<a id="interface-isRecord"></a>

**`isRecord`** · `src/frontend/lib/utils.ts:85-87` · function · ×16 files · ×56 uses

```ts
export function isRecord<V = unknown>(value: unknown): value is Record<string, V>
```

Whether `value` is an object, not null or an array; the value type `V` is not checked.

<a id="interface-isEditableTarget"></a>

**`isEditableTarget`** · `src/frontend/lib/utils.ts:40-44` · function · ×12 files · ×12 uses

```ts
export function isEditableTarget(target: EventTarget | null, { includeSelect = false }: { includeSelect?: boolean } = {}): boolean
```

<a id="interface-isKeyOwnedByTarget"></a>

**`isKeyOwnedByTarget`** · `src/frontend/lib/utils.ts:18-20` · function · ×10 files · ×11 uses

```ts
export function isKeyOwnedByTarget(event: Event): boolean
```

True for key events typed into an element that takes every key while focused (`data-owns-keys`): Neovim, a shell, the agent's browser.

<a id="interface-prefersReducedMotion"></a>

**`prefersReducedMotion`** · `src/frontend/lib/utils.ts:47-49` · function · ×10 files · ×12 uses

```ts
export function prefersReducedMotion(): boolean
```

Whether the system asks for reduced motion, read anew on each call.

<a id="interface-formatCount"></a>

**`formatCount`** · `src/frontend/lib/utils.ts:70-76` · function · ×9 files · ×30 uses

```ts
export function formatCount(value: number): string
```

`950`, `11.5k`, `388k`, `1.05M`, `1.23B`: three significant digits at most.

<a id="interface-isAltOnly"></a>

**`isAltOnly`** · `src/frontend/lib/utils.ts:56-58` · function · ×6 files · ×7 uses

```ts
export function isAltOnly(event: { altKey: boolean; ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }): boolean
```

<a id="interface-blobToDataUrl"></a>

**`blobToDataUrl`** · `src/frontend/lib/utils.ts:98-105` · function · ×5 files · ×5 uses

```ts
export function blobToDataUrl(blob: Blob): Promise<string>
```

<a id="interface-compactElapsed"></a>

**`compactElapsed`** · `src/frontend/lib/utils.ts:61-67` · function · ×5 files · ×6 uses

```ts
export function compactElapsed(thenMs: number, nowMs: number): string
```

`now`, `5m`, `3h`, `2d`.

<a id="interface-toggled"></a>

**`toggled`** · `src/frontend/lib/utils.ts:78-82` · function · ×4 files · ×5 uses

```ts
export function toggled<T>(set: ReadonlySet<T>, value: T): Set<T>
```

<a id="interface-comparePropsBy"></a>

**`comparePropsBy`** · `src/frontend/lib/utils.ts:92-96` · function · ×2 files · ×2 uses

```ts
export function comparePropsBy<Props extends object>(comparisons: PropComparisons<Props>): (previous: Props, next: Props) => boolean
```

A `memo` comparison whose type demands one for every prop, so a new prop cannot be left out.

<a id="interface-contextTone"></a>

**`contextTone`** · `src/frontend/lib/utils.ts:12-15` · function · ×2 files · ×2 uses

```ts
export function contextTone(tokens: number | null): string
```

Classes of a context readout, by tokens whatever the window: bold past 200k, yellow past 400k.

<a id="interface-filesOfBase64Images"></a>

**`filesOfBase64Images`** · `src/frontend/lib/utils.ts:108-113` · function · ×2 files · ×2 uses

```ts
export function filesOfBase64Images(images: readonly { data: string; mimeType: string }[]): File[]
```

Files of base64 images that carry no name, named `image-<position>.<subtype>`.

<a id="interface-moveFocus"></a>

**`moveFocus`** · `src/frontend/lib/utils.ts:23-29` · function · ×2 files · ×2 uses

```ts
export function moveFocus(event: ReactKeyboardEvent<HTMLElement>, selector: string, step: 1 | -1)
```

Moves the focus `step` places on among the `selector` elements of the handling element, round the ends.

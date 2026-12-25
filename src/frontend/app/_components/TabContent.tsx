// One tab's content: its chat, or the workspace item it shows (canvas, document, Pi thread, workbench, factory) beside it.
// - An empty chat's composer offers the Pi workspace picker: a picked folder opens the new-thread launcher there with the chat's
//   draft, a picked session opens its thread (`threadItem`)
// - A file picked in an empty chat opens over the surface and stays mounted while open, its keys gated by the editor on the tab in front
// - A coding session takes images only: a folder picked with any other file attached is refused with a notice, the draft stays
// - Works with useTabChat (the chat's state), WorkspaceSurface (the item's surface) and TabContext
"use client"

import { memo, useCallback, useEffect, useMemo, useRef, useState, type RefCallback } from "react"
import { anchorSceneFallback } from "deepfocus-ambient"
import { BARRIER_TOP } from "@/components/ui/TopBarFit"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { SaveAsModal } from "@/components/ui/SaveAsModal"
import { ChatContainer, type ChatContainerProps, type ChatReveal } from "@/features/chat/ChatContainer"
import type { ChatStore } from "@/features/chat/chatStore"
import { moveComposerDraft, piDraftKey, tabDraftKey } from "@/features/chat/composer/useComposerDraft"
import { useContentAreaRef } from "@/components/ui/ContentArea"
import { FileViewer } from "@/features/editor/FileViewer"
import { DocumentPicker } from "@/features/editor/DocumentPicker"
import { LazyDocumentEditor } from "@/features/editor/LazyDocumentEditor"
import { FilePanelProvider, FilePanelSlot } from "@/features/editor/FilePanel"
import { TopBarSlotProvider } from "@/features/navigation/TopBarSlots"
import { RawFileView } from "@/features/editor/RawFileView"
import { newPiItem, shownItem, threadItem, useMarkTabActivity, useTab, useTabShown, type WorkspaceItem } from "@/contexts/TabContext"
import type { Attachment } from "@/lib/domain/types"
import { newThreadSessionKey, UPLOAD_RUNNING, useLaunchHarness, type CarriedDraft } from "@/features/pi/PiTab"
import { HostPicker } from "@/features/pi/HostPicker"
import { imagesAmong } from "@/features/pi/PiComposer"
import { useHostAccess } from "@/contexts/SettingsContext"
import { PiWorkspacePicker } from "@/features/pi/PiWorkspacePicker"
import { useCanvasView } from "@/features/editor/canvas/useCanvasView"
import { useStore } from "@/hooks/useStore"
import type { ThreadSummary } from "@/lib/client"
import { useUserSetting } from "@/lib/settings/userSettings"
import { useTabChat } from "./useTabChat"
import { WorkspaceSurface, type ModelProps } from "./WorkspaceSurface"
// The tool renderers a feature's rows need from another feature, loaded where both are known: a chat memory call
// renders as Pi's memory row (`features/pi/MemoryTool.tsx`), without the chat importing Pi.
import "@/features/pi/MemoryTool"

interface TabContentProps {
  /** Open a chat in the tab `tabId`: the asking one may no longer be in front by then. */
  onOpenChat: (historyFile: string, tabId: string) => void
  onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void
  reveal: ChatReveal
}

/**
 * One tab's workspace: the chat (or canvas) with its top bar, file panel and keyboard shortcuts.
 * Memoized on this hook-free wrapper (see `AppSidebar`), so a tab switch or a history refresh re-renders only the tabs whose context changed.
 */
export const TabContent = memo(function TabContent(props: TabContentProps) {
  return <FilePanelProvider><ErrorBoundary><TopBarSlotProvider><TabWorkspace {...props} /></TopBarSlotProvider></ErrorBoundary></FilePanelProvider>
})

/**
 * The tab's chat on its store: the only subscriber of the messages, so a token frame renders nothing above it.
 *
 * While a reply streams into a tab that is not shown, it keeps the messages it had: a hidden tab stays mounted and would render every frame.
 */
export function TabChat({ chat, ...props }: { chat: ChatStore } & Omit<ChatContainerProps, "messages" | "isStreaming" | "onCancel">) {
  const isStreaming = useStore(chat, (state) => state.isStreaming)
  const isPaused = !useTabShown() && isStreaming
  const heldMessages = useMemo(() => isPaused ? chat.get().messages : null, [chat, isPaused])
  const messages = useStore(chat, (state) => heldMessages ?? state.messages)
  return <ChatContainer {...props} messages={messages} isStreaming={isStreaming} onCancel={chat.cancel} />
}

/** The tab's chat surfaces and the top bar whose slots they render their controls into. */
function TabWorkspace({ onOpenChat, onOpenItem, reveal }: TabContentProps) {
  const { tab, isActive, setModeLabel, setWorkspaceItem, dropItem } = useTab()
  const markActivity = useMarkTabActivity()
  const { projectSlug, config } = tab
  const registerContentArea = useContentAreaRef()
  const [mainArea, setMainArea] = useState<HTMLElement | null>(null)
  const contentAreaRef = useCallback<RefCallback<HTMLElement>>((main) => {
    if (!main) return
    setMainArea(main)
    const unregister = registerContentArea?.(main)
    return () => {
      setMainArea(null)
      unregister?.()
    }
  }, [registerContentArea])
  // Without a composer anchor the scene sits at the middle of the area between the sidebars, not of the window
  useEffect(() => {
    if (!isActive || !mainArea) return
    return anchorSceneFallback(() => {
      const box = mainArea.getBoundingClientRect()
      if (box.height === 0 || box.width === 0) return null
      return { horizonY: box.top + box.height * 0.6, lightX: box.left + box.width / 2, lightY: box.top + box.height * 0.52 }
    })
  }, [isActive, mainArea])
  const [chatColumn, setChatColumn] = useState<HTMLDivElement | null>(null)
  const canvas = useCanvasView()
  const openBranch = useCallback((historyFile: string) => onOpenChat(historyFile, tab.id), [onOpenChat, tab.id])
  const {
    chat, hasMessages, isStreaming, chatConfig, chatId, branchMessageIdx, historyLoading, loadFailure, extracting, chatInputRef, reasoningLevels, reasoningEffort,
    filePicker, docs, turns, attachmentActions, attachMenuItems, onEditPair, onBranch, saveAs,
  } = useTabChat({ onOpenChat: openBranch, onOpenItem })
  const { models } = chatConfig
  const { standaloneFile } = filePicker
  const modelProps: ModelProps = { models, loadError: chatConfig.modelLoadError, onProvidersChange: chatConfig.saveModelProviders, onTabOrderChange: chatConfig.saveModelTabOrder, onDefaultsChange: chatConfig.saveModelDefaults, placement: "below" }

  const chatDraftKey = tabDraftKey(tab.id, projectSlug, tab.historyFile)
  const [lastModel] = useUserSetting("last_model")
  const isEmptyChat = !hasMessages && !historyLoading && !isStreaming
  // The harness a session starts on, Pi by default; a harness other than Pi needs a folder, the plain chat runs on the gateway
  const launchHarness = useLaunchHarness()
  const hostAccess = useHostAccess()
  const [folderNotice, setFolderNotice] = useState<string | null>(null)
  const [carried, setCarried] = useState<CarriedDraft | null>(null)
  const dropCarried = useCallback(() => setCarried(null), [])
  /** Images on their way back from the launcher, attached once the chat's composer is mounted again. */
  const returningImages = useRef<Attachment[]>([])
  const shown = shownItem(tab)
  const isChatShown = shown === null
  useEffect(() => {
    if (isChatShown) returningImages.current.splice(0).forEach((image) => chatInputRef.current?.addAttachment(image))
  }, [isChatShown, chatInputRef])

  /** Open the launcher in `picked`, or the chat for null, with the draft of the composer it was picked in. */
  const openFolder = (picked: string | null, draft: CarriedDraft) => {
    const folder = picked === null ? null : picked.replace(/\/+$/, "") || "/"
    const fromKey = shown?.pi ? piDraftKey(newThreadSessionKey(shown.pi.repo)) : chatDraftKey
    moveComposerDraft(fromKey, folder === null ? chatDraftKey : piDraftKey(newThreadSessionKey(folder)))
    if (folder === null) {
      returningImages.current = imagesAmong(draft.attachments)
      dropItem()
      return
    }
    setCarried(draft)
    setWorkspaceItem(newPiItem(folder, projectSlug))
  }
  const pickFolder = (picked: string | null) => {
    setFolderNotice(null)
    if (picked === null) return
    if (chatInputRef.current?.isUploading()) return setFolderNotice(UPLOAD_RUNNING)
    const attachments = chatInputRef.current?.attachments() ?? []
    const unfit = attachments.filter((attachment) => !imagesAmong([attachment]).length)
    if (unfit.length > 0) return setFolderNotice(`A coding session takes images only: remove ${unfit.map(({ name }) => name).join(", ")} first`)
    // The last used model is the launcher's own default, below a project's: only another one counts as picked in this chat
    const model = config.selectedModel === lastModel ? null : config.selectedModel
    openFolder(picked, { attachments, model, thinking: reasoningEffort })
  }
  const onOpenThread = (thread: ThreadSummary) => onOpenItem(threadItem(thread, projectSlug))
  const handleSend = (text: string, attachments: Attachment[]): boolean => {
    if (isEmptyChat && launchHarness.modelRef) {
      setFolderNotice("Pick a folder to start the session in")
      return false
    }
    setFolderNotice(null)
    markActivity()
    // A model turn that ended counts as activity too
    void turns.handleSend(text, attachments).then(markActivity)
    return true
  }

  const chatBody = (
    <TabChat
      chat={chat}
      chatId={chatId}
      historyFile={tab.historyFile ?? null}
      draftKey={chatDraftKey}
      onChatColumnChange={setChatColumn}
      historyLoading={historyLoading}
      loadFailure={loadFailure}
      onEditPair={onEditPair}
      extracting={extracting}
      onSend={handleSend}
      onBranch={onBranch}
      reveal={reveal}
      branchMessageIdx={branchMessageIdx}
      chatInputRef={chatInputRef}
      slug={projectSlug}
      attachmentActions={attachmentActions}
      attachMenuItems={attachMenuItems}
      composerLeading={isEmptyChat ? <span className="flex min-w-0 items-center">
        <HostPicker repo={null} draftKey={chatDraftKey} />
        <PiWorkspacePicker folder={null} onChange={pickFolder} onOpenThread={onOpenThread} />
      </span> : undefined}
      composerNotice={(isEmptyChat ? folderNotice : null) || turns.turnError || docs.attachError || undefined}
    />
  )

  return (
    // Unclipped: a surface running under the sidebar reaches left of the tab stack, the app's chrome clips
    <div className="relative flex h-full">
      {/* No paper of its own: the ocean backdrop, or a shared frame laid under this tab, shows through */}
      <main ref={contentAreaRef} className="flex-1 min-w-0 flex flex-col relative">
        <WorkspaceSurface
          canvas={canvas}
          modelProps={modelProps}
          reasoningLevels={reasoningLevels}
          reasoningEffort={reasoningEffort}
          chat={chat}
          chatColumn={chatColumn}
          chatBody={chatBody}
          launcher={{ carried, onCarriedTaken: dropCarried, onFolder: openFolder, onOpenThread }}
          launchHarness={isEmptyChat && hostAccess ? launchHarness : null}
        />
        {standaloneFile && (
          // File-picker overlays sit below the bar, over whatever surface is open.
          // Mounted in a hidden tab too: unmounting the editor would drop its unsaved text.
          <div className={`absolute inset-x-0 ${BARRIER_TOP} bottom-0`}>
            {/* Its own scope: a canvas opened here keeps its toolbar inline, the top bar belongs to the surface underneath. */}
            {standaloneFile.kind === "edit" && (
              <TopBarSlotProvider>
                <LazyDocumentEditor
                  path={standaloneFile.path}
                  slug=""
                  onClose={() => filePicker.setStandaloneFile(null)}
                  onModeLabel={setModeLabel}
                  onNavigate={filePicker.openFile}
                  model={config.selectedModel}
                />
              </TopBarSlotProvider>
            )}
            {standaloneFile.kind === "pdf" && (
              <div className="absolute inset-0 z-50 flex flex-col bg-paper">
                <div className="flex h-9 shrink-0 items-center border-b border-divider/50 px-4">
                  <span className="truncate text-xs font-medium text-ink">{standaloneFile.path.split("/").pop()}</span>
                </div>
                <RawFileView path={standaloneFile.path} kind="pdf" />
              </div>
            )}
          </div>
        )}
      </main>
      <FilePanelSlot />
      <SaveAsModal {...saveAs} />
      {isActive && filePicker.filePickerOpen && filePicker.rootFiles.enabled && (
        <FileViewer
          files={(filePicker.rootFiles.files ?? []).map((f) => f.path)}
          onSelect={filePicker.handleFileSelect}
          onClose={() => filePicker.setFilePickerOpen(false)}
          emptyLabel={filePicker.rootFiles.files ? "No files" : "Loading…"}
        />
      )}
      {isActive && docs.documentOpen && (
        <DocumentPicker
          projectSlug={projectSlug}
          projectDocuments={docs.projectDocuments}
          allDocuments={docs.allDocuments}
          onAttach={docs.handleDocumentSelect}
          onAddToProject={docs.handleAddDocToProject}
          onClose={() => docs.setDocumentOpen(false)}
        />
      )}
    </div>
  )
}

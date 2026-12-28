// One tab's content: its chat, or the workspace item it shows (canvas, document, Pi thread, workbench, factory) beside it.
// - An empty chat's composer offers the Pi workspace picker: a picked folder opens the new-thread launcher there with the chat's
//   draft, a picked session opens its thread (`threadItem`). Without a folder a message starts a plain chat, which has no agent
//   and no branch, so neither has a picker here
// - A coding session takes images only: a folder picked with any other file attached is refused with a notice, the draft stays
// - Works with useTabChat (the chat's state), useTabRecording (performance records), WorkspaceSurface (the item's surface) and TabContext
"use client"

import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react"
import { anchorSceneFallback } from "deepfocus-ambient"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { SaveAsModal } from "@/components/ui/SaveAsModal"
import { ChatContainer, type ChatContainerProps, type ChatReveal } from "@/features/chat/ChatContainer"
import type { ChatStore } from "@/features/chat/chatStore"
import { joinNotices, NO_MODEL } from "@/features/chat/useChatTurns"
import { moveComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { piDraftKey } from "@/features/pi/composerInput"
import { FileViewer } from "@/features/editor/FileViewer"
import { DocumentPicker } from "@/features/editor/DocumentPicker"
import { DockedViews } from "@/features/editor/DockedViews"
import { FilePanelProvider, FilePanelSlot } from "@/features/editor/FilePanel"
import { TopBarSlotProvider } from "@/components/ui/top-bar/TopBarSlots"
import { fileItem, newPiItem, shownItem, threadItem, useMarkTabActivity, useTab, useTabShown, type WorkspaceItem } from "@/contexts/TabContext"
import type { Attachment } from "@/lib/domain/types"
import { newThreadSessionKey, UPLOAD_RUNNING, useLaunchHarness, type CarriedDraft } from "@/features/pi/PiTab"
import { HostPicker } from "@/features/pi/HostPicker"
import { imagesAmong } from "@/features/pi/PiComposer"
import { useHostAccess } from "@/contexts/SettingsContext"
import { PiWorkspacePicker } from "@/features/pi/PiWorkspacePicker"
import { useStore } from "@/hooks/useStore"
import type { ThreadSummary } from "@/lib/client"
import { useUserSetting } from "@/lib/settings/userSettings"
import { useTabChat } from "./useTabChat"
import { useTabRecording } from "./useTabRecording"
import { WorkspaceSurface, type ModelProps } from "./WorkspaceSurface"
// The tool renderers a feature's rows need from another feature, loaded where both are known: a chat memory call
// renders as Pi's memory row (`features/pi/MemoryTool.tsx`), without the chat importing Pi.
import "@/features/pi/MemoryTool"

/** What the composer of the new chat in tab `tabId` tells from the start, until a message is sent or a folder picked. */
export interface NewChatNotice {
  tabId: string
  text: string
}

interface TabContentProps {
  /** Open a chat in the tab `tabId`: the asking one may no longer be in front by then. */
  onOpenChat: (historyFile: string, tabId: string) => void
  onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void
  /** Open the file at an absolute path as a document of the chat in front. */
  onOpenInWorkbench?: (path: string) => void
  reveal: ChatReveal
  newChatNotice?: NewChatNotice | null
}

/**
 * One tab's workspace: the chat (or canvas) with its top bar, file panel and keyboard shortcuts.
 * Memoized on this wrapper that reads no context (see `AppSidebar`), so a tab switch or a history refresh re-renders only the tabs whose context changed.
 */
export const TabContent = memo(function TabContent(props: TabContentProps) {
  return <FilePanelProvider onOpenInWorkbench={props.onOpenInWorkbench}><ErrorBoundary><TopBarSlotProvider><TabWorkspace {...props} /></TopBarSlotProvider></ErrorBoundary><DockedViews /></FilePanelProvider>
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
function TabWorkspace({ onOpenChat, onOpenItem, reveal, newChatNotice }: TabContentProps) {
  const { tab, isActive, setWorkspaceItem, dropItem } = useTab()
  const markActivity = useMarkTabActivity()
  const { projectSlug, config } = tab
  const [mainArea, setMainArea] = useState<HTMLElement | null>(null)
  // Without a composer anchor the scene sits at the middle of the area between the sidebars, not of the window
  useEffect(() => {
    if (!isActive || !mainArea) return
    return anchorSceneFallback(() => {
      const box = mainArea.getBoundingClientRect()
      if (box.height === 0 || box.width === 0) return null
      return { horizonY: box.top + box.height * 0.6, lightX: box.left + box.width / 2, lightY: box.top + box.height * 0.52 }
    })
  }, [isActive, mainArea])
  const openBranch = useCallback((historyFile: string) => onOpenChat(historyFile, tab.id), [onOpenChat, tab.id])
  const { chatProps, isEmptyChat, chatConfig, reasoningLevels, reasoningEffort, filePicker, docs, turns, saveAs } = useTabChat({ onOpenChat: openBranch, onOpenItem })
  const { chat, chatInputRef, draftKey: chatDraftKey } = chatProps
  useTabRecording(mainArea, { isEmptyChat, isChatLoading: chatProps.historyLoading && chatProps.loadFailure === null })
  const { models } = chatConfig
  const modelProps: ModelProps = { models, loadError: chatConfig.modelLoadError, onProvidersChange: chatConfig.saveModelProviders, onTabOrderChange: chatConfig.saveModelTabOrder, onDefaultsChange: chatConfig.saveModelDefaults, placement: "below" }

  const [lastModel] = useUserSetting("last_model")
  // The harness a session starts on, Pi by default; a harness other than Pi needs a folder, the plain chat runs on the gateway
  const launchHarness = useLaunchHarness()
  const hostAccess = useHostAccess()
  const [folderNotice, setFolderNotice] = useState(newChatNotice?.tabId === tab.id ? newChatNotice.text : null)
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
    // A video of the launcher is a local file the chat cannot send
    if (folder === null) moveComposerDraft(fromKey, chatDraftKey, imagesAmong)
    else moveComposerDraft(fromKey, piDraftKey(newThreadSessionKey(folder)))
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
    const model = config.selectedModel === lastModel ? null : config.selectedModel || null
    openFolder(picked, { attachments, model, thinking: reasoningEffort })
  }
  const onOpenThread = (thread: ThreadSummary) => onOpenItem(threadItem(thread, projectSlug))
  const handleSend = (text: string, attachments: Attachment[]): false | Promise<void> => {
    if (isEmptyChat && launchHarness.modelRef) {
      setFolderNotice("Pick a folder to start the session in")
      return false
    }
    setFolderNotice(null)
    docs.setAttachError("")
    // Refused before the composer lets go of the draft
    if (!config.selectedModel) {
      turns.setTurnError(NO_MODEL)
      return false
    }
    markActivity()
    // A model turn that ended counts as activity too
    return turns.handleSend(text, attachments).then(markActivity)
  }

  const chatBody = (
    <TabChat
      {...chatProps}
      onSend={handleSend}
      reveal={reveal}
      composerLeading={isEmptyChat ? <span className="flex min-w-0 items-center">
        <PiWorkspacePicker folder={null} onChange={pickFolder} onOpenThread={onOpenThread} />
        <HostPicker repo={null} draftKey={chatDraftKey} />
      </span> : undefined}
      composerNotice={joinNotices(isEmptyChat ? folderNotice : null, chatProps.composerNotice ?? null)}
    />
  )

  return (
    // Unclipped: a surface running under the sidebar reaches left of the tab stack, the app's chrome clips
    <div className="relative flex h-full">
      {/* No paper of its own: the ocean backdrop, or a shared frame laid under this tab, shows through */}
      <main ref={setMainArea} className="flex-1 min-w-0 flex flex-col relative">
        <WorkspaceSurface
          modelProps={modelProps}
          reasoningLevels={reasoningLevels}
          reasoningEffort={reasoningEffort}
          chat={chat}
          chatBody={chatBody}
          launcher={{ carried, onCarriedTaken: dropCarried, onFolder: openFolder, onOpenThread }}
          launchHarness={isEmptyChat && hostAccess ? launchHarness : null}
        />
      </main>
      <FilePanelSlot />
      <SaveAsModal {...saveAs} />
      {isActive && filePicker.filePickerOpen && filePicker.rootFiles.enabled && (
        <FileViewer
          files={(filePicker.rootFiles.files ?? []).map((f) => f.path)}
          onSelect={filePicker.handleFileSelect}
          onClose={() => filePicker.setFilePickerOpen(false)}
          emptyLabel={filePicker.rootFiles.files ? "No files" : "Loading…"}
          rowState={filePicker.rootFiles.files === null ? "loading" : "complete"}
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

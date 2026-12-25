// One tab's content: its chat, or the workspace item it shows (canvas, document, Pi thread, workbench, factory) beside it.
// - An empty chat's composer offers the Pi workspace picker: a picked folder makes the first message start a thread there, a
//   picked session opens its thread (`threadItem`)
// - That first message carries images only: one with any other file is refused with a notice, and the composer keeps the draft
// - Works with useTabChat (the chat's state), WorkspaceSurface (the item's surface) and TabContext
"use client"

import { memo, useCallback, useEffect, useMemo, useState, type RefCallback } from "react"
import { anchorSceneFallback } from "deepfocus-ambient"
import { BARRIER_TOP } from "@/components/ui/TopBarFit"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { SaveAsModal } from "@/components/ui/SaveAsModal"
import { ChatContainer, type ChatContainerProps, type ChatReveal } from "@/features/chat/ChatContainer"
import type { ChatStore } from "@/features/chat/chatStore"
import { newChatDraftKey } from "@/features/chat/composer/useComposerDraft"
import { useContentAreaRef } from "@/components/ui/ContentArea"
import { FileViewer } from "@/features/editor/FileViewer"
import { DocumentPicker } from "@/features/editor/DocumentPicker"
import { LazyDocumentEditor } from "@/features/editor/LazyDocumentEditor"
import { FilePanelProvider, FilePanelSlot } from "@/features/editor/FilePanel"
import { TopBarSlotProvider } from "@/features/navigation/TopBarSlots"
import { RawFileView } from "@/features/editor/RawFileView"
import { newPiItem, threadItem, useMarkTabActivity, useTab, useTabShown, type WorkspaceItem } from "@/contexts/TabContext"
import type { Attachment } from "@/lib/domain/types"
import { useLaunchHarness, type PiLaunch } from "@/features/pi/PiTab"
import { useHostAccess } from "@/contexts/SettingsContext"
import { useSkillCommands } from "@/features/pi/useSkillCommands"
import { imagesAmong } from "@/features/pi/PiComposer"
import { PiWorkspacePicker } from "@/features/pi/PiWorkspacePicker"
import { useCanvasView } from "@/features/editor/canvas/useCanvasView"
import { useStore } from "@/hooks/useStore"
import { useTabChat } from "./useTabChat"
import { WorkspaceSurface, type ModelProps } from "./WorkspaceSurface"
// The tool renderers a feature's rows need from another feature, loaded where both are known: a chat memory call
// renders as Pi's memory row (`features/pi/MemoryTool.tsx`), without the chat importing Pi.
import "@/features/pi/MemoryTool"

const NO_FILES: readonly string[] = []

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
  const { tab, isActive, setModeLabel } = useTab()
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

  // A folder picked in an empty chat makes its first message start a Pi session there, the Pi tab sends it once the session is ready.
  // The picker shows only in an empty chat, so a folder left over from one never redirects another chat's message
  const [folder, setFolder] = useState<string | null>(null)
  const pickFolder = (picked: string | null) => setFolder(picked === null ? null : picked.replace(/\/+$/, "") || "/")
  const [launch, setLaunch] = useState<PiLaunch | null>(null)
  const isEmptyChat = !hasMessages && !historyLoading && !isStreaming
  // The harness the session starts on, Pi by default; a harness other than Pi needs a folder, the plain chat runs on the gateway
  const launchHarness = useLaunchHarness()
  const hostAccess = useHostAccess()
  // The first message goes to an agent, not to the chat's model: `/` offers what the agent will understand
  const startsSession = isEmptyChat && folder !== null
  const sessionCommands = useSkillCommands(null, NO_FILES, startsSession)
  /** Why the first message was refused; it goes with the next folder pick or sent message. */
  const [launchNotice, setLaunchNotice] = useState<string | null>(null)
  const handleSend = (text: string, attachments: Attachment[]): boolean => {
    if (isEmptyChat && folder === null && launchHarness.modelRef) {
      setLaunchNotice("Pick a folder to start the session in")
      return false
    }
    if (startsSession) {
      const images = imagesAmong(attachments)
      const refused = attachments.filter((attachment) => !images.includes(attachment))
      if (refused.length > 0) {
        setLaunchNotice(`An agent session takes images only, not ${refused.map(({ name }) => name).join(", ")}`)
        return false
      }
    }
    setLaunchNotice(null)
    markActivity()
    if (folder === null || !isEmptyChat) {
      // A model turn that ended counts as activity too
      void turns.handleSend(text, attachments).then(markActivity)
      return true
    }
    // The Pi tab starts the session on the harness and model picked here, else on the chat's model (when Pi offers it) and thinking level
    setLaunch({ text, attachments, model: config.selectedModel || null, thinking: reasoningEffort, modelRef: launchHarness.modelRef })
    pickFolder(null)
    onOpenItem(newPiItem(folder, projectSlug))
    return true
  }

  const chatBody = (
    <TabChat
      chat={chat}
      chatId={chatId}
      historyFile={tab.historyFile ?? null}
      draftKey={tab.historyFile ? `chat:${projectSlug ?? ""}:${tab.historyFile}` : newChatDraftKey(tab.id)}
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
      composerLeading={isEmptyChat ? <PiWorkspacePicker folder={folder} onChange={(picked) => { setLaunchNotice(null); pickFolder(picked) }} onOpenThread={(thread) => onOpenItem(threadItem(thread, projectSlug))} /> : undefined}
      composerCommands={startsSession ? sessionCommands : undefined}
      composerNotice={(startsSession || (isEmptyChat && launchHarness.modelRef) ? launchNotice : null) || turns.turnError || docs.attachError || undefined}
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
          launch={launch}
          onLaunched={() => setLaunch(null)}
          launchHarness={isEmptyChat && hostAccess ? launchHarness : null}
        />
        {isActive && standaloneFile && (
          // File-picker overlays sit below the bar, over whatever surface is open.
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

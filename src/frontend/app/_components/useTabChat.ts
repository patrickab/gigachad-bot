// One tab's chat: history, turns, attachments and shortcuts, run in every mode so the chat survives mode switches.
// - Backend reads and writes go through `@/lib/client`; the chat itself lives in a `ChatStore` (`features/chat/chatStore.ts`)
// - Until a saved chat's history has arrived nothing is sent or saved: it would replace a history nobody read
// - `chatProps` is what `TabContent` hands the chat; sending, the composer's lead and the reveal are the tab's own
// - The backend branches the history file, and the branch replaces the chat in the tab: unsaved messages are written first
import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { FolderOpen, Library } from "lucide-react"
import { ArchitectureIcon } from "@/components/ui/ArchitectureIcon"
import type { AttachMenuItem, ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import { effectiveReasoningEffort, useReasoningLevels } from "@/features/settings/ReasoningSelector"
import { useBranchActions } from "@/features/navigation/BranchContext"
import { shownItem, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { createChatStore } from "@/features/chat/chatStore"
import { useChatConfig } from "@/features/chat/useChatConfig"
import { useChatPersistence } from "@/features/chat/useChatPersistence"
import { chatUnsaved, joinNotices, useChatTurns } from "@/features/chat/useChatTurns"
import { useSeedEnabledTools } from "@/features/chat/useEnabledTools"
import { useFilePicker } from "@/features/chat/useFilePicker"
import { useProjectDocuments } from "@/features/chat/useProjectDocuments"
import { useSeedModel } from "@/features/chat/useSeedModel"
import { tabDraftKey } from "@/features/conversation/composer/useComposerDraft"
import { loadChatHistory } from "@/lib/client"
import { normalizeMessageAttachments } from "@/features/chat/attachments"
import { liveReferencePaths } from "@/features/conversation/attachments"
import { parseHistoryFile } from "@/lib/domain/historyFile"
import { pairMessages } from "@/lib/domain/pairs"
import { describeError, isTerminalKeyEvent } from "@/lib/utils"
import { useBusyCount } from "@/hooks/useBusyCount"
import { useStore } from "@/hooks/useStore"
import { useEventListener } from "@/hooks/useEventListener"

/** The branch state while no history file is loaded. */
const NOTHING_LOADED: { historyFile: string | undefined; messageIdx: number | null } = { historyFile: undefined, messageIdx: null }

/** Run one tab's chat (history, turns, attachments, shortcuts); called in every mode so the chat survives mode switches. */
export function useTabChat({ onOpenChat, onOpenItem }: { onOpenChat: (historyFile: string) => void; onOpenItem: (item: WorkspaceItem) => void }) {
  const { tab, isActive, updateConfig, setHistoryFile, setTitle } = useTab()
  const { projectSlug, config } = tab
  const chatShown = shownItem(tab) === null
  const [chat] = useState(createChatStore)
  useSeedEnabledTools()
  const hasMessages = useStore(chat, (state) => state.messages.length > 0)
  const isStreaming = useStore(chat, (state) => state.isStreaming)
  const chatConfig = useChatConfig()
  const { prompts } = chatConfig
  const { refreshAll, createBranch } = useBranchActions()
  const reasoningLevels = useReasoningLevels(config.selectedModel)
  const reasoningEffort = effectiveReasoningEffort(reasoningLevels, config.reasoningEffort)

  const [chatId, setChatId] = useState(() => tab.chatId)
  const [loadedBranch, setLoadedBranch] = useState(NOTHING_LOADED)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [loadAttempt, setLoadAttempt] = useState(0)
  // Index where this chat branched off its parent, null for a main chat or while its history loads.
  const historyLoaded = loadedBranch.historyFile === tab.historyFile
  const branchMessageIdx = historyLoaded ? loadedBranch.messageIdx : null
  // A saved chat whose history has not arrived yet, so its empty messages do not mean an empty chat. A failed load stays here.
  const historyLoading = !!tab.historyFile && !historyLoaded
  const { busy: extracting, track } = useBusyCount()
  const chatInputRef = useRef<ChatInputHandle>(null)
  const [naming, setNaming] = useState(false)

  const docs = useProjectDocuments({ isActive, chatShown, projectSlug, chatId, chatInputRef, track })
  const filePicker = useFilePicker({ hasMessages, chatInputRef, track, tell: docs.setAttachError, onOpenItem })
  const filesEnabled = filePicker.rootFiles.enabled
  const persistence = useChatPersistence({ tab, projectSlug, chat, chatId, refreshAll, setHistoryFile, setTitle })
  const turns = useChatTurns({
    chat,
    chatId,
    projectSlug,
    config,
    reasoningEffort,
    prompts,
    historyLoading,
    track,
    save: persistence.handleSave,
  })
  const { setBase, handleSaveUnsaved } = persistence
  const { syncReferences, setTurnError } = turns

  useSeedModel(chatConfig.models)

  useEffect(() => chat.cancel, [chat])

  // The chat whose messages this hook holds: a new history file of that chat is the same chat saved as or moved, not reloaded
  const heldChat = useRef(tab.historyFile ? null : tab.chatId)
  useEffect(() => {
    if (!tab.historyFile) return
    const historyFile = tab.historyFile
    const tabChatId = tab.chatId
    if (heldChat.current === tabChatId) return setLoadedBranch((loaded) => ({ ...loaded, historyFile }))
    let stale = false
    // The messages go, so a return to the chat they belonged to has to load it again
    heldChat.current = null
    chat.reset()
    setLoadedBranch(NOTHING_LOADED)
    // Project chats load by their own slug, so switching projects never reloads open tabs.
    const { slug } = parseHistoryFile(historyFile)
    loadChatHistory(historyFile).then((data) => {
      if (stale) return
      heldChat.current = tabChatId
      const loaded = data.messages.map((m) => normalizeMessageAttachments(m, data.chat_id, slug))
      const { messages, usage } = chat.get()
      chat.reset(loaded.length > 0 ? loaded : messages, data.usage ?? usage)
      setBase({ messages: data.messages, revision: data.revision })
      if (loaded.length > 0) void syncReferences(liveReferencePaths(loaded.flatMap((m) => m.attachments ?? [])))
      if (data.chat_id) setChatId(data.chat_id)
      if (data.title) setTitle(data.title)
      setLoadedBranch({ historyFile, messageIdx: data.branch_message_idx ?? null })
    }).catch((reason) => {
      if (!stale) setLoadError(`The chat could not be loaded: ${describeError(reason)}`)
    })
    return () => {
      stale = true
      setLoadError(null)
    }
  }, [tab.historyFile, tab.chatId, loadAttempt, chat, setBase, setTitle, syncReferences])

  // Capture phase so the shortcuts win over handlers inside focused editors.
  useEventListener("window", "keydown", (e) => {
    if (isTerminalKeyEvent(e)) return
    if (e.altKey && e.key === "s") {
      e.preventDefault()
      if (historyLoading) return
      if (persistence.isTitled) persistence.handleQuickSave().then(() => setTurnError(null), (reason) => setTurnError(chatUnsaved(reason)))
      else setNaming(true)
    }
    if (e.altKey && e.key.toLowerCase() === "o") {
      e.preventDefault()
      if (filesEnabled) filePicker.openFilePicker()
    }
  }, { active: isActive && chatShown, capture: true })

  // One object per chat: its members read the latest messages from the store, so the settled pairs they reach skip streamed frames
  const attachmentActions = useMemo(() => ({
    onToggleActive: turns.handleToggleAttachmentActive,
    onRemove: turns.handleRemoveAttachment,
    onContentChange: turns.handleAttachmentContentChange,
    onPreviewOpen: (path: string) => syncReferences([path]),
  }), [turns.handleToggleAttachmentActive, turns.handleRemoveAttachment, turns.handleAttachmentContentChange, syncReferences])

  const { handleAttachArchitecture } = docs
  const attachMenuItems = useMemo<AttachMenuItem[]>(() => [
    ...(filesEnabled ? [{ label: "Mounted file", icon: FolderOpen, onClick: filePicker.openFilePicker }] : []),
    ...(projectSlug ? [{ label: "Project document", icon: Library, onClick: docs.openDocuments }] : []),
    ...(handleAttachArchitecture ? [{ label: "Architecture", icon: ArchitectureIcon, onClick: () => void handleAttachArchitecture() }] : []),
  ], [filesEnabled, filePicker.openFilePicker, projectSlug, docs.openDocuments, handleAttachArchitecture])

  const handleBranch = useCallback(async (qaIndex: number) => {
    if (!tab.historyFile) return
    setTurnError(null)
    const question = pairMessages(chat.get().messages)[qaIndex]?.user
    try {
      await handleSaveUnsaved()
      // The save may have put another device's turns before the chosen one
      const savedIndex = pairMessages(chat.get().messages).findIndex((pair) => pair.user === question)
      const { childFile } = await createBranch(tab.historyFile, savedIndex < 0 ? qaIndex : savedIndex)
      onOpenChat(childFile)
    } catch (reason) {
      setTurnError(`The chat could not be branched: ${describeError(reason)}`)
    }
  }, [tab.historyFile, chat, handleSaveUnsaved, createBranch, onOpenChat, setTurnError])

  // A send that failed after the cut, or was refused without a model, keeps the edited text: it goes into the composer, ahead of any draft there.
  // Attachments that could not be read go there too, as their question left the chat. A cut that failed leaves the pair, and `turns.turnError` says why
  const { handleEditPair } = turns
  const onEditPair = useCallback((index: number, text: string) => {
    const attachments = chat.get().messages[index]?.attachments ?? []
    void handleEditPair(index, text).then((outcome) => {
      if (outcome === "sent" || outcome === "kept") return
      if (outcome === "unread") attachments.forEach((attachment) => chatInputRef.current?.addAttachment(attachment))
      chatInputRef.current?.updateText((draft) => (draft ? `${text}\n\n${draft}` : text))
    })
  }, [chat, handleEditPair])

  /** Save the chat under `name`; a failure is told beside the composer, behind the dialog, so that closes either way. */
  const saveAsNamed = async (name: string) => {
    // Cleared first: a reply that ends meanwhile may report its own failed save
    setTurnError(null)
    await persistence.handleSaveSubmit(name).catch((reason) => setTurnError(describeError(reason)))
    setNaming(false)
  }

  return {
    /** The chat's props but those the tab decides: `onSend`, `reveal`, `composerLeading` and its own notices. */
    chatProps: {
      chat,
      chatId,
      historyFile: tab.historyFile ?? null,
      draftKey: tabDraftKey(tab.id, projectSlug, tab.historyFile),
      historyLoading,
      loadFailure: loadError === null ? null : { message: loadError, onRetry: () => setLoadAttempt((attempt) => attempt + 1) },
      onEditPair,
      extracting,
      onBranch: tab.historyFile ? handleBranch : undefined,
      branchMessageIdx,
      chatInputRef,
      slug: projectSlug,
      attachmentActions,
      attachMenuItems,
      composerNotice: joinNotices(turns.turnError, docs.attachError),
    },
    isEmptyChat: !hasMessages && !historyLoading && !isStreaming,
    chatConfig, reasoningLevels, reasoningEffort, filePicker, docs, turns,
    // The Save As dialog: the name saves the messages of that moment, adopted by this tab
    saveAs: { open: naming, onClose: () => setNaming(false), onSave: (name: string) => void saveAsNamed(name) },
  }
}

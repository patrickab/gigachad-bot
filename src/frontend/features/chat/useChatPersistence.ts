// Saving a tab's chat: save-as, quick save and autosaves once it has a history file, keeping turns another device stored,
// and taking such turns into the tab without a save.
// Every failed save rejects, and a failed save-as leaves the tab on its own file.
"use client"

import { useCallback, useEffect, useRef } from "react"
import type { Tab } from "@/contexts/TabContext"
import type { ChatStore } from "@/features/chat/chatStore"
import { normalizeMessageAttachments } from "@/features/chat/attachments"
import { moveComposerDraft, tabDraftKey } from "@/features/conversation/composer/useComposerDraft"
import { ChatContinuedElsewhere, isSameConversation, isTheirCopyKept, isUnchanged, saveOverBase, startsWithConversation, type ChatBase } from "@/lib/chatTurn"
import { ApiError, loadChatHistory, saveChat } from "@/lib/client"
import { buildHistoryFile, parseHistoryFile } from "@/lib/domain/historyFile"
import type { Message, Usage } from "@/lib/domain/types"
import { describeError } from "@/lib/utils"

interface ChatFile { historyFile: string; title: string | null }

/** Put other devices' turns into messages made without them; null for messages that changed what those turns follow. */
type TurnsMerge = (messages: Message[]) => Message[] | null

/** What a chat's file held when this tab last read or saved it. */
interface SavedState { base: ChatBase }

/** A requested save whose turn in the chain has not come, and the merges made since the request, oldest first. */
interface WaitingSave { tabChatId: string; laterMerges: TurnsMerge[] }

const savedUsage = (usage: Usage) => usage.total_tokens > 0 ? usage : undefined

/** Puts the turns added to `base`, the tab's messages, behind `foreign`, what another device made of them. */
function mergeBehind(foreign: Message[], base: Message[]): TurnsMerge {
  const firstReplaced = base.findIndex((message, index) => !startsWithConversation(foreign.slice(index), [message]))
  const shared = firstReplaced < 0 ? base : base.slice(0, firstReplaced)
  const foreignAdded = foreign.slice(shared.length)
  return (messages) => {
    if (!startsWithConversation(messages, base)) return null
    const added = messages.slice(base.length)
    // The tab's own copies of the turns both hold stay, as views and undo find messages by identity, unless only the other
    // device changed them: its answer may have been stored before it was complete
    const kept = shared.map((message, index) => {
      const isChangedElsewhere = isTheirCopyKept(foreign[index], message, messages[index]) && !isUnchanged(foreign[index], message)
      return isChangedElsewhere ? foreign[index] : messages[index]
    })
    // Turns of a save that landed although its answer was lost
    const isOwnTurnStored = startsWithConversation(added, foreignAdded)
    return [...kept, ...(isOwnTurnStored ? [] : foreignAdded), ...added]
  }
}

// The backend answers 409 when the file holds another chat
function saveAsFailure(name: string, reason: unknown): string {
  const isNameTaken = reason instanceof ApiError && reason.status === 409
  if (isNameTaken) return `The chat was not saved: another chat is already named “${name}”.`
  return `The chat could not be saved as “${name}”: ${describeError(reason)}`
}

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
}) {
  const lastSave = useRef(Promise.resolve())
  // By the tab's chat id: a running turn keeps the save functions it was sent with, and must find its own chat's file.
  // Looked up when the save is written, so a chat named while its reply streams gets the whole reply
  const chatFiles = useRef(new Map<string, ChatFile>())
  const savedStates = useRef(new Map<string, SavedState>())
  const waitingSaves = useRef(new Set<WaitingSave>())
  const shownChatId = useRef<string | null>(null)
  const { id: tabId, chatId: tabChatId, historyFile: tabHistoryFile, title: tabTitle } = tab

  useEffect(() => {
    if (tabHistoryFile) chatFiles.current.set(tabChatId, { historyFile: tabHistoryFile, title: tabTitle })
  }, [tabChatId, tabHistoryFile, tabTitle])

  useEffect(() => {
    shownChatId.current = tabChatId
    return () => { shownChatId.current = null }
  }, [tabChatId])

  const isTitled = !!tabHistoryFile

  /** Take `base` as what the chat's file holds, read or saved just now. */
  const setBase = useCallback((base: ChatBase) => {
    savedStates.current.set(tabChatId, { base })
  }, [tabChatId])

  /** Take over `stored`, which another device made of `known`, messages of this tab. */
  const takeOver = useCallback((stored: Message[], known: Message[], slug: string | null) => {
    const merge = mergeBehind(stored.map((m) => normalizeMessageAttachments(m, chatId, slug)), known)
    for (const save of waitingSaves.current) {
      if (save.tabChatId === tabChatId) save.laterMerges.push(merge)
    }
    if (shownChatId.current === tabChatId) chat.update((current) => merge(current) ?? current)
  }, [chatId, tabChatId, chat])

  const saveHistory = useCallback(async ({ historyFile, title }: ChatFile, state: SavedState, messagesToSave: Message[], usageToSave: Usage) => {
    const { slug, filename } = parseHistoryFile(historyFile)
    const target = { historyFile, projectSlug, chatId, title: title ?? filename.replace(".json", ""), usage: savedUsage(usageToSave) }
    const { base } = state
    const saved = await saveOverBase(target, base, messagesToSave)
    state.base = saved
    if (!isSameConversation(saved.messages, messagesToSave)) {
      const addedCount = messagesToSave.length - base.messages.length
      const foreign = saved.messages.slice(0, saved.messages.length - addedCount)
      takeOver(foreign, messagesToSave.slice(0, base.messages.length), slug)
    }
    // The file is written: a failed refresh of the lists must not read as a failed save
    await refreshAll().catch(() => {})
  }, [projectSlug, chatId, takeOver, refreshAll])

  // Saves are chained, so an older write never lands after a newer one
  const enqueue = useCallback((write: () => Promise<void>) => {
    const queued = lastSave.current.catch(() => {}).then(write)
    lastSave.current = queued
    return queued
  }, [])

  /** Read the chat's file once earlier saves are done and show what another device wrote; a no-op for an unnamed chat. */
  const catchUp = useCallback(() => enqueue(async () => {
    const file = chatFiles.current.get(tabChatId)
    const state = savedStates.current.get(tabChatId)
    if (!file || !state) return
    const stored = await loadChatHistory(file.historyFile)
    const isContinuedElsewhere = !isSameConversation(stored.messages, state.base.messages)
    if (isContinuedElsewhere) takeOver(stored.messages, state.base.messages, parseHistoryFile(file.historyFile).slug)
    state.base = { messages: stored.messages, revision: stored.revision }
  }), [enqueue, tabChatId, takeOver])

  /**
   * Save to the chat's file once earlier saves are done; a no-op for an unnamed chat.
   *
   * - Call it as soon as `messages` are taken from the chat: only turns merged in after the call are added to them
   * - `onlyUnsaved` writes nothing when the file holds the same turns and attachments as far as this tab knows
   */
  const enqueueSave = useCallback((messages: Message[], usage: Usage, { onlyUnsaved = false }: { onlyUnsaved?: boolean } = {}) => {
    const waitingSave: WaitingSave = { tabChatId, laterMerges: [] }
    waitingSaves.current.add(waitingSave)
    return enqueue(async () => {
      waitingSaves.current.delete(waitingSave)
      const file = chatFiles.current.get(tabChatId)
      if (!file) return
      const state = savedStates.current.get(tabChatId)
      if (!state) throw new Error("its saved history has not been read")
      const merged = waitingSave.laterMerges.reduce<Message[] | null>((current, merge) => current && merge(current), messages)
      if (!merged) throw new ChatContinuedElsewhere()
      if (onlyUnsaved && isSameConversation(merged, state.base.messages)) return
      await saveHistory(file, state, merged, usage)
    })
  }, [enqueue, tabChatId, saveHistory])

  const handleSave = useCallback((messagesToSave: Message[], usageToSave: Usage) =>
    enqueueSave(messagesToSave, usageToSave), [enqueueSave])

  const handleQuickSave = useCallback(() => {
    const { messages, usage } = chat.get()
    return handleSave(messages, usage)
  }, [handleSave, chat])

  /** Save the turns and attachment changes only this tab holds, such as an answer whose save failed. */
  const handleSaveUnsaved = useCallback(() => {
    const { messages, usage } = chat.get()
    return enqueueSave(messages, usage, { onlyUnsaved: true })
  }, [enqueueSave, chat])

  const handleSaveSubmit = useCallback(async (name: string) => {
    const historyFile = buildHistoryFile(name + ".json", projectSlug)
    const { messages, usage } = chat.get()
    await enqueue(async () => {
      try {
        const revision = await saveChat(historyFile, projectSlug, messages, { chatId, title: name, usage: savedUsage(usage) })
        setBase({ messages, revision })
      } catch (reason) {
        throw new Error(saveAsFailure(name, reason), { cause: reason })
      }
      // Set before the tab renders with it: the next save in the chain may be the reply that ended meanwhile
      chatFiles.current.set(tabChatId, { historyFile, title: name })
    })
    const isChatStillShown = shownChatId.current === tabChatId
    if (isChatStillShown) {
      // The composer keeps its text and comments by the chat's file
      moveComposerDraft(tabDraftKey(tabId, projectSlug, tabHistoryFile), tabDraftKey(tabId, projectSlug, historyFile))
      setTitle(name)
      setHistoryFile(historyFile)
    }
    await refreshAll().catch(() => {})
  }, [chat, chatId, tabId, tabChatId, tabHistoryFile, projectSlug, enqueue, setBase, setHistoryFile, setTitle, refreshAll])

  return {
    isTitled,
    setBase,
    catchUp,
    handleQuickSave,
    handleSave,
    handleSaveUnsaved,
    handleSaveSubmit,
  }
}

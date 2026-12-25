// Saving a tab's chat: explicit save-as, quick save and autosaves once it has a history file.
// - All saves are chained, so an older write never lands after a newer one
// - A save looks up its chat's file when it is written: a chat named while its reply streams gets the whole reply
// - A saved chat is written over the base this tab last read or saved (`saveOverBase`). Turns another device stored are put into
//   the shown chat and into the saves that wait behind, which were made without them
// - Every failed save rejects, the caller tells the reader; a failed save-as leaves the tab on its own file
"use client"

import { useCallback, useEffect, useRef } from "react"
import type { Tab } from "@/contexts/TabContext"
import type { ChatStore } from "@/features/chat/chatStore"
<<<<<<< 285736f2989705b7927a4bd810142ed595dd784f
import { normalizeMessageAttachments } from "@/features/chat/attachments"
import { ChatContinuedElsewhere, isSameConversation, saveOverBase, startsWithConversation, type ChatBase } from "@/lib/chatTurn"
import { ApiError, saveChat } from "@/lib/client"
=======
import { moveComposerDraft, tabDraftKey } from "@/features/chat/composer/useComposerDraft"
import { ApiError, loadChatHistory, saveChat } from "@/lib/client"
>>>>>>> e105ebc517e684c05128dac625ab84777c757816
import { buildHistoryFile, parseHistoryFile } from "@/lib/domain/historyFile"
import type { Message, Usage } from "@/lib/domain/types"
import { describeError } from "@/lib/utils"

/** Where a chat is saved and the title it has there. */
interface ChatFile { historyFile: string; title: string | null }

/** Put other devices' turns into messages made without them; null for messages that changed what those turns follow. */
type TurnsMerge = (messages: Message[]) => Message[] | null

/** What a chat's file held when this tab last read or saved it, and the merges its saves led to, oldest first. */
interface SavedState { base: ChatBase; merges: TurnsMerge[] }

/** A chat's usage as saved: none before its first reply. */
const savedUsage = (usage: Usage) => usage.total_tokens > 0 ? usage : undefined

/** The merge of a save that stored turns added to `base` behind `foreign`, the messages another device had stored. */
function mergeBehind(foreign: Message[], base: Message[]): TurnsMerge {
  // The tab's own copies of the turns both hold stay: views and undo find messages by identity
  const keptCount = startsWithConversation(foreign, base) ? base.length : 0
  return (messages) => startsWithConversation(messages, base)
    ? [...messages.slice(0, keptCount), ...foreign.slice(keptCount), ...messages.slice(base.length)]
    : null
}

/** Why saving under `name` failed. The backend answers 409 when the file holds another chat. */
function saveAsFailure(name: string, reason: unknown): string {
  const isNameTaken = reason instanceof ApiError && reason.status === 409
  if (isNameTaken) return `The chat was not saved: another chat is already named “${name}”.`
  return `The chat could not be saved as “${name}”: ${describeError(reason)}`
}

/** Save a tab's chat: explicit save-as, quick save, and autosaves once it has a history file. */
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
  // By the tab's chat id: a running turn keeps the save functions it was sent with, and must find its own chat's file
  const chatFiles = useRef(new Map<string, ChatFile>())
  const savedStates = useRef(new Map<string, SavedState>())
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
    savedStates.current.set(tabChatId, { base, merges: [] })
  }, [tabChatId])

  // Saved histories retain their own project scope.
  const saveHistory = useCallback(async ({ historyFile, title }: ChatFile, state: SavedState, messagesToSave: Message[], usageToSave: Usage) => {
    const { slug, filename } = parseHistoryFile(historyFile)
    const target = { historyFile, projectSlug, chatId, title: title ?? filename.replace(".json", ""), usage: savedUsage(usageToSave) }
    const { base } = state
    const saved = await saveOverBase(target, base, messagesToSave)
    state.base = saved
    if (!isSameConversation(saved.messages, messagesToSave)) {
      const addedCount = messagesToSave.length - base.messages.length
      const foreign = saved.messages.slice(0, saved.messages.length - addedCount).map((m) => normalizeMessageAttachments(m, chatId, slug))
      const merge = mergeBehind(foreign, base.messages)
      state.merges.push(merge)
      if (shownChatId.current === tabChatId) chat.update((current) => merge(current) ?? current)
    }
    // The file is written: a failed refresh of the lists must not read as a failed save
    await refreshAll().catch(() => {})
  }, [projectSlug, chatId, tabChatId, chat, refreshAll])

  /** Run `write` after every earlier save, whether that succeeded or not. */
  const enqueue = useCallback((write: () => Promise<void>) => {
    const queued = lastSave.current.catch(() => {}).then(write)
    lastSave.current = queued
    return queued
  }, [])

  /**
   * Save the shown chat's messages to the file the chat has once earlier saves and `ready` are done; a no-op for an unnamed chat.
   *
   * - Call it as soon as the messages are taken from the chat: only merges after the call are applied to them
   * - `onlyUnsaved` writes nothing when the file holds the same turns as far as this tab knows
   */
  const enqueueSave = useCallback((messages: Message[], usage: Usage, { ready, onlyUnsaved = false }: { ready?: Promise<unknown>; onlyUnsaved?: boolean } = {}) => {
    const knownMergeCount = savedStates.current.get(tabChatId)?.merges.length ?? 0
    return enqueue(async () => {
      await ready
      const file = chatFiles.current.get(tabChatId)
      if (!file) return
      const state = savedStates.current.get(tabChatId)
      if (!state) throw new Error("its saved history has not been read")
      const laterMerges = state.merges.slice(knownMergeCount)
      const merged = laterMerges.reduce<Message[] | null>((current, merge) => current && merge(current), messages)
      if (!merged) throw new ChatContinuedElsewhere()
      if (onlyUnsaved && isSameConversation(merged, state.base.messages)) return
      await saveHistory(file, state, merged, usage)
    })
  }, [enqueue, tabChatId, saveHistory])

  const handleSave = useCallback((messagesToSave: Message[], usageToSave: Usage, ready?: Promise<unknown>) =>
    enqueueSave(messagesToSave, usageToSave, { ready }), [enqueueSave])

  const handleQuickSave = useCallback(() => {
    const { messages, usage } = chat.get()
    return handleSave(messages, usage)
  }, [handleSave, chat])

  /** Save the turns only this tab holds, such as an answer whose save failed. */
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
      // Known before the tab renders with it: the next save in the chain may be the reply that ended meanwhile
      chatFiles.current.set(tabChatId, { historyFile, title: name })
    })
    const isChatStillShown = shownChatId.current === tabChatId
    if (isChatStillShown) {
      // The tab keeps its messages under the new file (see useTabChat), so it takes the title the file holds
      // The composer keeps its text and comments by the chat's file
      moveComposerDraft(tabDraftKey(tabId, projectSlug, tabHistoryFile), tabDraftKey(tabId, projectSlug, historyFile))
      setTitle(name)
      setHistoryFile(historyFile)
    }
    await refreshAll().catch(() => {})
<<<<<<< 285736f2989705b7927a4bd810142ed595dd784f
  }, [chat, chatId, tabChatId, projectSlug, enqueue, setBase, setHistoryFile, setTitle, refreshAll])
=======
  }, [chat, chatId, tabId, tabChatId, tabHistoryFile, projectSlug, enqueue, setHistoryFile, setTitle, refreshAll])
>>>>>>> e105ebc517e684c05128dac625ab84777c757816

  return {
    isTitled,
    setBase,
    handleQuickSave,
    handleSave,
    handleSaveUnsaved,
    handleSaveSubmit,
  }
}

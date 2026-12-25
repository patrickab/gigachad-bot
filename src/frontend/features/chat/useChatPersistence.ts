// Saving a tab's chat: explicit save-as, quick save and autosaves once it has a history file.
// - All saves are chained, so an older write never lands after a newer one
// - A save looks up its chat's file when it is written: a chat named while its reply streams gets the whole reply
// - A stopped or failed answer is saved only over a file that lacks it: another device may have continued the chat
// - Every failed save rejects, the caller tells the reader; a failed save-as leaves the tab on its own file
"use client"

import { useCallback, useEffect, useRef } from "react"
import type { Tab } from "@/contexts/TabContext"
import type { ChatStore } from "@/features/chat/chatStore"
import { moveComposerDraft, tabDraftKey } from "@/features/chat/composer/useComposerDraft"
import { ApiError, loadChatHistory, saveChat } from "@/lib/client"
import { buildHistoryFile, parseHistoryFile } from "@/lib/domain/historyFile"
import type { Message, Usage } from "@/lib/domain/types"
import { describeError } from "@/lib/utils"

/** Where a chat is saved and the title it has there. */
interface ChatFile { historyFile: string; title: string | null }

/** A chat's usage as saved: none before its first reply. */
const savedUsage = (usage: Usage) => usage.total_tokens > 0 ? usage : undefined

/** Whether another device continued the chat: `stored` is longer than `held`, or as long with another last question. */
function isContinuedElsewhere(stored: Message[], held: Message[]): boolean {
  if (stored.length !== held.length) return stored.length > held.length
  return stored.at(-2)?.content !== held.at(-2)?.content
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

  // Saved histories retain their own project scope.
  const saveHistory = useCallback(async (file: ChatFile, messagesToSave: Message[], usageToSave: Usage) => {
    const title = file.title ?? parseHistoryFile(file.historyFile).filename.replace(".json", "")
    await saveChat(file.historyFile, projectSlug, messagesToSave, { chatId, title, usage: savedUsage(usageToSave) })
    // The file is written: a failed refresh of the lists must not read as a failed save
    await refreshAll().catch(() => {})
  }, [projectSlug, chatId, refreshAll])

  /** Run `write` after every earlier save, whether that succeeded or not. */
  const enqueue = useCallback((write: () => Promise<void>) => {
    const queued = lastSave.current.catch(() => {}).then(write)
    lastSave.current = queued
    return queued
  }, [])

  /** Run `write` with the file the chat has once earlier saves are done, a save-as among them; a no-op for an unnamed chat. */
  const enqueueToFile = useCallback((write: (file: ChatFile) => Promise<void>) => enqueue(async () => {
    const file = chatFiles.current.get(tabChatId)
    if (file) await write(file)
  }), [enqueue, tabChatId])

  const handleSave = useCallback((messagesToSave: Message[], usageToSave: Usage) =>
    enqueueToFile((file) => saveHistory(file, messagesToSave, usageToSave)), [enqueueToFile, saveHistory])

  const handleQuickSave = useCallback(() => {
    const { messages, usage } = chat.get()
    return handleSave(messages, usage)
  }, [handleSave, chat])

  const handleSaveUnfinished = useCallback((messagesToSave: Message[], usageToSave: Usage) =>
    enqueueToFile(async (file) => {
      const stored = await loadChatHistory(file.historyFile)
      if (isContinuedElsewhere(stored.messages, messagesToSave)) throw new Error("it was continued on another device")
      await saveHistory(file, messagesToSave, usageToSave)
    }), [enqueueToFile, saveHistory])

  const handleSaveSubmit = useCallback(async (name: string) => {
    const historyFile = buildHistoryFile(name + ".json", projectSlug)
    const { messages, usage } = chat.get()
    await enqueue(async () => {
      try {
        await saveChat(historyFile, projectSlug, messages, { chatId, title: name, usage: savedUsage(usage) })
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
  }, [chat, chatId, tabId, tabChatId, tabHistoryFile, projectSlug, enqueue, setHistoryFile, setTitle, refreshAll])

  return {
    isTitled,
    handleQuickSave,
    handleSave,
    handleSaveUnfinished,
    handleSaveSubmit,
  }
}

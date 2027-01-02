// A tab's chat turns: send and edit question-answer pairs, and toggle, edit or remove their attachments. Each is saved.
"use client"

import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import type { TabConfig } from "@/contexts/SettingsContext"
import { useChatRequestSettings } from "@/features/chat/useChatRequestSettings"
import { useEnabledTools } from "@/features/chat/useEnabledTools"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { messagesBefore, type AppendedPair, type ChatStore, type ChatSnapshot } from "@/features/chat/chatStore"
import { parseFiles, attachReference, modelsResource } from "@/lib/client"
import { servedModel } from "@/lib/models"
import {
  applyReferenceReads,
  buildAttachedSend,
  deleteOwnUpload,
  findAttachment,
  readLiveReferences,
  withAttachment,
  withAttachments,
} from "@/features/chat/attachments"
import { attachmentText, readReferences, saveAttachmentEdit, withReferenceRead } from "@/features/conversation/attachments"
import type { Attachment, ChatRequest, Message, Usage } from "@/lib/domain/types"
import { ChatContinuedElsewhere } from "@/lib/chatTurn"
import { cancelInteraction } from "@/lib/perf"
import { rememberLastModel } from "@/lib/settings/userSettings"
import { describeError } from "@/lib/utils"

type BaseChatRequest = Omit<ChatRequest, "chat_id" | "user_msg" | "img_paths" | "project_slug">

/** The same list when no message is at `index` or `change` gives null. */
function withMessageAt(messages: Message[], index: number, change: (message: Message) => Message | null): Message[] {
  const next = messages[index] && change(messages[index])
  return next ? messages.map((m, i) => i === index ? next : m) : messages
}

function baseRequest(config: TabConfig, reasoningEffort: string, prompts: Record<string, string>, enabledTools: ChatRequest["tools"], requestSettings: ReturnType<typeof useChatRequestSettings>): BaseChatRequest {
  return {
    model: config.selectedModel,
    system_prompt: config.selectedPrompt ? (prompts[config.selectedPrompt] ?? "") : "",
    reasoning_effort: reasoningEffort === "none" ? null : reasoningEffort,
    tools: enabledTools,
    draws_diagrams: true,
    ...requestSettings,
  }
}

export const NO_MODEL = "Pick a model first."

export const EDIT_UNSAVED = "The chat could not be saved, so the turn was not edited."

const CHAT_UNSAVED = "The chat could not be saved: "

export const chatUnsaved = (reason: unknown) => `${CHAT_UNSAVED}${describeError(reason)}`

const attachmentsUnread = (reason: unknown) => `Not sent, the attachments could not be read: ${describeError(reason)}`

/** All standing notices as one text, so that an older one never hides a newer; undefined without any. */
export function joinNotices(...notices: (string | null)[]): string | undefined {
  return notices.filter(Boolean).join(" · ") || undefined
}

/** Whether the chat ends with the question `text` and an answer without a failure, as a stopped one has none. */
function endsWithUnfailedTurn(messages: Message[], text: string): boolean {
  const [question, answer] = messages.slice(-2)
  return question?.content === text && !!answer && !answer.failure
}

/** A question already in the chat, ready to send. */
interface PreparedTurn { request: ChatRequest; pair: AppendedPair }

/**
 * Send and edit chat turns; a question is saved when it is sent, its answer once it ends, also a stopped or failed one.
 *
 * - `track` counts a send as busy while its attachments are read and extracted
 * - `save` writes the chat's file, a no-op without one, and rejects when it fails
 * - `turnError` says why the last send, edit or autosave did not go through, until a later one does
 */
export function useChatTurns({
  chat,
  chatId,
  projectSlug,
  config,
  reasoningEffort,
  prompts,
  historyLoading,
  track,
  save,
}: {
  chat: ChatStore
  chatId: string
  projectSlug: string | null
  config: TabConfig
  reasoningEffort: string
  prompts: Record<string, string>
  /** The chat's saved history has not arrived, also after a failed load: nothing is sent, the reply would be saved over it. */
  historyLoading: boolean
  track: <T>(work: () => Promise<T>) => Promise<T>
  save: (messages: Message[], usage: Usage) => Promise<void>
}) {
  const [turnError, setTurnError] = useState<string | null>(null)
  const { schedule: scheduleDelete } = useUndoDelete()
  const { enabledTools } = useEnabledTools()
  const requestSettings = useChatRequestSettings()
  const baseParams = useMemo(
    () => baseRequest(config, reasoningEffort, prompts, enabledTools, requestSettings),
    [config, reasoningEffort, prompts, enabledTools, requestSettings],
  )

  // Undo restores run up to six seconds later, they must not land in a different chat loaded into this tab meanwhile.
  const chatIdRef = useRef(chatId)
  useEffect(() => { chatIdRef.current = chatId }, [chatId])
  // Read again after a send's awaits: the tab may have begun to load another chat meanwhile
  const historyLoadingRef = useRef(historyLoading)
  useEffect(() => { historyLoadingRef.current = historyLoading }, [historyLoading])

  /** Resolves to whether the chat was saved; `turnError` says why not. */
  const autosave = useCallback(async ({ messages, usage }: ChatSnapshot): Promise<boolean> => {
    try {
      await save(messages, usage)
      // Saves write the whole chat, so this one made up for an earlier failed one
      setTurnError((current) => current?.startsWith(CHAT_UNSAVED) ? null : current)
      return true
    } catch (reason) {
      setTurnError(chatUnsaved(reason))
      return false
    }
  }, [save])

  /** Change the chat and save it when that changed something. Resolves to false when the save failed. */
  const changeAndSave = useCallback(async (change: (current: Message[]) => Message[]): Promise<boolean> => {
    const before = chat.get().messages
    const messages = chat.update(change)
    return messages === before || autosave({ messages, usage: chat.get().usage })
  }, [chat, autosave])

  /** Re-read the live references of the chat and of `draft`; returns both up to date. */
  const refreshForSend = useCallback(async (draft: Attachment[] = []) => {
    const reads = await readLiveReferences(chat.get().messages, draft)
    return {
      history: chat.update((current) => applyReferenceReads(current, reads)),
      draft: draft.map((a) => withReferenceRead(a, reads)),
    }
  }, [chat])

  const syncReferences = useCallback(async (paths: string[]) => {
    const reads = await readReferences(paths, attachReference)
    chat.update((current) => applyReferenceReads(current, reads))
  }, [chat])

  /** Append the question as a new pair. Null when the tab left the chat; rejects, the pair gone again, when an attachment cannot be parsed. */
  const prepareTurn = useCallback(async (text: string, attachments: Attachment[]): Promise<PreparedTurn | null> => {
    const { history, draft } = await refreshForSend(attachments.map((a) => ({ ...a, active: true })))
    const isChatStillShown = chatIdRef.current === chatId && !historyLoadingRef.current
    if (!isChatStillShown) return null

    const hasAttachments = draft.length > 0
    const user: Message = { role: "user", content: text, ...(hasAttachments && { attachments: draft }) }
    const pair = chat.appendPair(user)

    const built = await buildAttachedSend({
      text,
      attachments: draft,
      priorMessages: history,
      chatId,
      slug: projectSlug,
      baseParams,
    }, parseFiles).catch((reason) => {
      if (pair.remove()) setTurnError(attachmentsUnread(reason))
      throw reason
    })

    if (hasAttachments) chat.update((current) => current.map((m) => m === user ? withAttachments(m, built.enriched) : m))
    return { request: built.request, pair }
  }, [refreshForSend, chat, baseParams, chatId, projectSlug])

  /** Resolves to whether the answer completed. Rejects when the attachments cannot be read: nothing was sent and `turnError` says why. */
  const handleSend = useCallback(async (text: string, attachments: Attachment[]): Promise<boolean> => {
    if (historyLoadingRef.current) return false
    setTurnError(null)
    if (servedModel(modelsResource.get(), baseParams.model)) rememberLastModel(baseParams.model)
    const turn = await track(() => prepareTurn(text, attachments)).catch((reason) => {
      cancelInteraction("send")
      throw reason
    })
    if (!turn) {
      cancelInteraction("send")
      return false
    }
    // The saves are not awaited: the reply starts at once, and the next message can be sent meanwhile
    return turn.pair.send(turn.request, autosave)
  }, [track, prepareTurn, autosave, baseParams.model])

  const handleToggleAttachmentActive = useCallback((messageIndex: number, attachmentName: string) => {
    void changeAndSave((current) => withMessageAt(current, messageIndex, (msg) => withAttachment(msg, attachmentName, (a) => ({ ...a, active: !a.active }))))
  }, [changeAndSave])

  const handleRemoveAttachment = useCallback((messageIndex: number, attachmentName: string) => {
    const original = chat.get().messages[messageIndex]
    const att = findAttachment(original, attachmentName)
    const stripped = att ? withAttachment(original, attachmentName, () => null) : null
    if (!att || !stripped) return
    const scheduledChat = chatId
    const position = original.attachments?.indexOf(att) ?? 0
    // Removed from the chat at once; the upload goes after the undo window
    const removalSaved = changeAndSave((current) => current.map((m) => m === original ? stripped : m))
    // When the stripped message was replaced meanwhile, only the attachment goes back, into the message at `messageIndex`
    const restore = () => void changeAndSave((current) => {
      if (current.includes(stripped)) return current.map((m) => m === stripped ? original : m)
      const msg = chatIdRef.current === scheduledChat ? current[messageIndex] : undefined
      if (!msg?.attachments || findAttachment(msg, attachmentName)) return current
      const attachments = [...msg.attachments.slice(0, position), att, ...msg.attachments.slice(position)]
      return current.map((m, i) => i === messageIndex ? withAttachments(msg, attachments) : m)
    })
    scheduleDelete(
      `attachment:${chatId}:${messageIndex}:${attachmentName}`,
      attachmentName,
      async () => {
        // The stored chat still names the upload
        if (!await removalSaved) throw new Error(`${attachmentName} was not removed: the chat could not be saved`)
        await deleteOwnUpload(att, chatId, projectSlug)
      },
      restore,
    )
  }, [chat, changeAndSave, chatId, projectSlug, scheduleDelete])

  /** Remove the pair of the question at `index` and every later one, saving first. Resolves to the question, null when nothing changed. */
  const removeSaved = useCallback(async (index: number): Promise<Message | null> => {
    const { messages, usage } = chat.get()
    const user = messages[index]
    const next = user?.role === "user" ? messagesBefore(messages, user) : null
    if (!next) return null
    try {
      await save(next, usage)
    } catch (reason) {
      setTurnError(reason instanceof ChatContinuedElsewhere ? reason.message : EDIT_UNSAVED)
      return null
    }
    setTurnError(null)
    const after = messagesBefore(chat.get().messages, user)
    return after && chat.update(() => after) && user
  }, [chat, save])

  /**
   * Replace the pair whose question is at `index`, and every later pair, by `text` sent with the question's attachments.
   *
   * - `"sent"`: the new answer completed or was stopped, the question stays in the chat
   * - `"unsent"`: the text belongs back in the composer
   * - `"unread"`: the text and the question's attachments belong back there
   * - `"kept"`: nothing changed, `turnError` says why
   */
  const handleEditPair = useCallback(async (index: number, text: string): Promise<"sent" | "unsent" | "unread" | "kept"> => {
    if (!baseParams.model) {
      setTurnError(NO_MODEL)
      return "unsent"
    }
    const user = await removeSaved(index)
    if (!user) return "kept"
    try {
      const isCompleted = await handleSend(text, user.attachments ?? [])
      return isCompleted || endsWithUnfailedTurn(chat.get().messages, text) ? "sent" : "unsent"
    } catch {
      return "unread"
    }
  }, [chat, removeSaved, handleSend, baseParams.model])

  /** A failed save to the attachment's source leaves the chat unchanged and rejects. */
  const handleAttachmentContentChange = useCallback(async (messageIndex: number, attachmentName: string, newContent: string, base?: string) => {
    const attachment = findAttachment(chat.get().messages[messageIndex], attachmentName)
    if (!attachment) return
    const saved = await saveAttachmentEdit(attachment, newContent, base)
    void changeAndSave((current) => withMessageAt(current, messageIndex, (msg) => withAttachment(msg, attachmentName, () => saved)))
    return attachmentText(saved)
  }, [chat, changeAndSave])

  return {
    handleSend,
    handleToggleAttachmentActive,
    handleRemoveAttachment,
    handleEditPair,
    handleAttachmentContentChange,
    syncReferences,
    turnError,
    setTurnError,
  }
}

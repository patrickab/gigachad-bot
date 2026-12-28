// A tab's chat turns: send and edit pairs, building the request fields from the tab's config.
// - Nothing is sent while the chat's saved history is missing: the reply would be saved over it
// - An edit whose save fails keeps the pair and tells the reader
// - A question whose attachments cannot be read leaves the chat again, unsaved: the caller puts it back into the composer
// - Every answer that ends, completed, stopped or failed, is saved with its question; a failed save is told in `turnError`
"use client"

import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import type { TabConfig } from "@/contexts/SettingsContext"
import { useEnabledTools } from "@/features/chat/useEnabledTools"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { messagesBefore, type ChatStore, type ChatStreamCompletion } from "@/features/chat/chatStore"
import { parseFiles, attachReference, modelsResource } from "@/lib/client"
import { servedModel } from "@/lib/models"
import {
  applyReferenceReads,
  buildAttachedSend,
  collectActiveImagePaths,
  deleteOwnUpload,
  findAttachment,
  withAttachment,
  withAttachments,
} from "@/features/chat/attachments"
import { attachmentText, liveReferencePaths, readReferences, saveAttachmentEdit, withReferenceRead } from "@/features/conversation/attachments"
import type { Attachment, ChatRequest, Message, Usage } from "@/lib/domain/types"
import { ChatContinuedElsewhere } from "@/lib/chatTurn"
import { cancelInteraction } from "@/lib/perf"
import { rememberLastModel } from "@/lib/settings/userSettings"
import { describeError } from "@/lib/utils"

type BaseChatRequest = Omit<ChatRequest, "chat_id" | "user_msg" | "img_paths" | "project_slug">

/** `messages` with the one at `index` replaced by `change(message)`; the same list when it is missing or `change` gives null. */
function withMessageAt(messages: Message[], index: number, change: (message: Message) => Message | null): Message[] {
  const next = messages[index] && change(messages[index])
  return next ? messages.map((m, i) => i === index ? next : m) : messages
}

/** Build the request fields a tab's config decides. UI-only "none" reasoning maps to null. */
function baseRequest(config: TabConfig, reasoningEffort: string, prompts: Record<string, string>, enabledTools: ChatRequest["tools"]): BaseChatRequest {
  return {
    model: config.selectedModel,
    system_prompt: config.selectedPrompt ? (prompts[config.selectedPrompt] ?? "") : "",
    reasoning_effort: reasoningEffort === "none" ? null : reasoningEffort,
    downscale_images: config.downscaleImages,
    tools: enabledTools,
    draws_diagrams: true,
    tool_options: {
      search_system_instructions: config.searchSystemInstructions ?? "",
      search_domain: config.searchDomain ?? "",
    },
  }
}

/** What the reader is told when a chat without a model is asked to send. */
export const NO_MODEL = "Pick a model first."

/** What the reader is told when an edit's cut could not be saved: the pair stays. */
export const EDIT_UNSAVED = "The chat could not be saved, so the turn was not edited."

/** What the reader is told when saving the chat to its file failed. */
export const chatUnsaved = (reason: unknown) => `The chat could not be saved: ${describeError(reason)}`

/** What the reader is told when a question was not sent because its attachments could not be read. */
const attachmentsUnread = (reason: unknown) => `Not sent, the attachments could not be read: ${describeError(reason)}`

/** The composer's one notice from those that stand, so that an older one never hides a newer; undefined without any. */
export function joinNotices(...notices: (string | null)[]): string | undefined {
  return notices.filter(Boolean).join(" · ") || undefined
}

/** `messages` without the pair that ends in `answer`. */
function withoutPair(messages: Message[], answer: Message): Message[] {
  const answerIndex = messages.indexOf(answer)
  return messages.filter((_, index) => index !== answerIndex && index !== answerIndex - 1)
}

/** A question already in the chat, ready to send: its request and the empty answer the reply streams into. */
interface PreparedTurn { request: ChatRequest; answer: Message }

/**
 * Send and edit chat turns: attachment intake, autosave, pair edit, and undoable attachment removal.
 *
 * - `track` counts a send as busy while its attachments are read and extracted
 * - `save` writes the file the chat has by then (a no-op without one); it rejects when it fails
 * - `turnError`: why the last edit left its pair in place, the last question was not sent or the last autosave failed, null once a later edit or a send
 *   goes through. The tab reports a failed branch or save there too (`setTurnError`)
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
  /** The chat's saved history has not arrived, also after a failed load. */
  historyLoading: boolean
  track: <T>(work: () => Promise<T>) => Promise<T>
  save: (messages: Message[], usage: Usage) => Promise<void>
}) {
  const [turnError, setTurnError] = useState<string | null>(null)
  const { schedule: scheduleDelete } = useUndoDelete()
  const { enabledTools } = useEnabledTools()
  const baseParams = useMemo(
    () => baseRequest(config, reasoningEffort, prompts, enabledTools),
    [config, reasoningEffort, prompts, enabledTools],
  )

  // Undo restores run up to six seconds later, they must not land in a different chat loaded into this tab meanwhile.
  const chatIdRef = useRef(chatId)
  useEffect(() => { chatIdRef.current = chatId }, [chatId])
  // Read again after a send's awaits: the tab may have begun to load another chat meanwhile
  const historyLoadingRef = useRef(historyLoading)
  useEffect(() => { historyLoadingRef.current = historyLoading }, [historyLoading])

  /** Save the chat after a turn and tell a failure. */
  const autosave = useCallback(async ({ messages, usage }: ChatStreamCompletion) => {
    try {
      await save(messages, usage)
    } catch (reason) {
      setTurnError(chatUnsaved(reason))
    }
  }, [save])

  /** Save the chat after a stopped or failed answer: the draft is cleared already, the question would be lost. */
  const storeUnfinished = useCallback((partial: ChatStreamCompletion) => void autosave(partial), [autosave])

  /** Queue the finished turn's save. The turn does not wait for it: the next message can be sent meanwhile. */
  const finishTurn = useCallback((completion: ChatStreamCompletion | null) => {
    if (completion) void autosave(completion)
  }, [autosave])

  /**
   * Re-read the chat's live references and those of `draft`, patched into the latest chat for the next `send`.
   *
   * - Each source is read once, the patch applies to whatever the chat holds once the reads finish
   */
  const refreshForSend = useCallback(async (draft: Attachment[] = []) => {
    const reads = await readReferences(liveReferencePaths([...chat.get().messages.flatMap((m) => m.attachments ?? []), ...draft]), attachReference)
    return {
      history: chat.update((current) => applyReferenceReads(current, reads)),
      draft: draft.map((a) => withReferenceRead(a, reads)),
    }
  }, [chat])

  /** Re-read `paths` and patch them into whatever the chat holds once the reads finish. */
  const syncReferences = useCallback(async (paths: string[]) => {
    const reads = await readReferences(paths, attachReference)
    chat.update((current) => applyReferenceReads(current, reads))
  }, [chat])

  /** Append `text` with `attachments` as a new pair and build its request. Null when the tab left the chat; rejects, with the pair gone again, when an attachment could not be parsed. */
  const prepareTurn = useCallback(async (text: string, attachments: Attachment[]): Promise<PreparedTurn | null> => {
    const { history, draft } = await refreshForSend(attachments.map((a) => ({ ...a, active: true })))
    const isChatStillShown = chatIdRef.current === chatId && !historyLoadingRef.current
    if (!isChatStillShown) return null

    const answer: Message = { role: "assistant", content: "" }
    if (draft.length === 0) {
      chat.update((current) => [...current, { role: "user", content: text }, answer])
      const request: ChatRequest = {
        ...baseParams,
        chat_id: chatId,
        user_msg: text,
        img_paths: collectActiveImagePaths(history),
        project_slug: projectSlug,
      }
      return { request, answer }
    }

    const user: Message = { role: "user", content: text, attachments: draft }
    chat.update((current) => [...current, user, answer])

    const built = await buildAttachedSend({
      text,
      attachments: draft,
      priorMessages: history,
      chatId,
      slug: projectSlug,
      baseParams,
    }, parseFiles).catch((reason) => {
      const isPairShown = chat.get().messages.includes(answer)
      if (isPairShown) {
        chat.update((current) => withoutPair(current, answer))
        setTurnError(attachmentsUnread(reason))
      }
      throw reason
    })

    chat.update((current) => current.map((m) => m === user ? withAttachments(m, built.enriched) : m))
    return { request: built.request, answer }
  }, [refreshForSend, chat, baseParams, chatId, projectSlug])

  /**
   * Send `text` with `attachments` as a new pair. Resolves to whether the answer completed; false without a trace while the history is missing.
   * Rejects when the attachments cannot be read: nothing was sent and `turnError` says why.
   */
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
    const completion = await chat.send(turn.request, turn.answer, storeUnfinished)
    await finishTurn(completion)
    return completion !== null
  }, [track, prepareTurn, finishTurn, storeUnfinished, chat, baseParams.model])

  const handleToggleAttachmentActive = useCallback((messageIndex: number, attachmentName: string) => {
    chat.update((current) => withMessageAt(current, messageIndex, (msg) => withAttachment(msg, attachmentName, (a) => ({ ...a, active: !a.active }))))
  }, [chat])

  const handleRemoveAttachment = useCallback((messageIndex: number, attachmentName: string) => {
    const original = chat.get().messages[messageIndex]
    const att = findAttachment(original, attachmentName)
    const stripped = att ? withAttachment(original, attachmentName, () => null) : null
    if (!att || !stripped) return
    const scheduledChat = chatId
    const position = original.attachments?.indexOf(att) ?? 0
    // Removed from the chat (and from what the model sees) at once; the upload goes after the undo window.
    if (!chat.update((current) => current.map((m) => m === original ? stripped : m)).includes(stripped)) return
    /** Put `original` back; when the stripped message was replaced meanwhile, re-insert the attachment into the message at `messageIndex` unless it holds one with that name. */
    const restore = () => chat.update((current) => {
      if (current.includes(stripped)) return current.map((m) => m === stripped ? original : m)
      const msg = chatIdRef.current === scheduledChat ? current[messageIndex] : undefined
      if (!msg?.attachments || findAttachment(msg, attachmentName)) return current
      const attachments = [...msg.attachments.slice(0, position), att, ...msg.attachments.slice(position)]
      return current.map((m, i) => i === messageIndex ? withAttachments(msg, attachments) : m)
    })
    scheduleDelete(
      `attachment:${chatId}:${messageIndex}:${attachmentName}`,
      attachmentName,
      () => deleteOwnUpload(att, chatId, projectSlug),
      restore,
    )
  }, [chat, chatId, projectSlug, scheduleDelete])

  /**
   * Remove the pair of the question at `index` and every later one: the history file is written without them first, then
   * they leave the chat. Resolves to the question, or null when nothing changed (no such question,
   * or the save failed: then `turnError` says so).
   */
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
   * Resolves to `"sent"` when the new answer completed, `"unsent"` when the text was not sent and belongs back in the
   * composer (the pairs went but the send failed, or no model is picked), `"unread"` when its attachments could not be read and
   * belong back there too, `"kept"` when nothing changed (see `turnError`).
   */
  const handleEditPair = useCallback(async (index: number, text: string): Promise<"sent" | "unsent" | "unread" | "kept"> => {
    if (!baseParams.model) {
      setTurnError(NO_MODEL)
      return "unsent"
    }
    const user = await removeSaved(index)
    if (!user) return "kept"
    try {
      return (await handleSend(text, user.attachments ?? [])) ? "sent" : "unsent"
    } catch {
      return "unread"
    }
  }, [removeSaved, handleSend, baseParams.model])

  /** Save an edit of the attachment's text (see `saveAttachmentEdit`) and rebuild what the model reads. A failed save leaves the chat unchanged and rejects. */
  const handleAttachmentContentChange = useCallback(async (messageIndex: number, attachmentName: string, newContent: string, base?: string) => {
    const attachment = findAttachment(chat.get().messages[messageIndex], attachmentName)
    if (!attachment) return
    const saved = await saveAttachmentEdit(attachment, newContent, base)
    chat.update((current) => withMessageAt(current, messageIndex, (msg) => withAttachment(msg, attachmentName, () => saved)))
    return attachmentText(saved)
  }, [chat])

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

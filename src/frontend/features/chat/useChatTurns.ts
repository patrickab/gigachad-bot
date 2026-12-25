// A tab's chat turns: send and edit pairs, building the request fields from the tab's config.
// - Nothing is sent while the chat's saved history is missing: the reply would be saved over it
// - An edit whose save fails keeps the pair and tells the reader
// - Every answer that ends, completed, stopped or failed, is saved with its question; a failed save is told in `turnError`
"use client"

import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import type { TabConfig } from "@/contexts/SettingsContext"
import { useEnabledTools } from "@/features/chat/EnabledToolsContext"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { messagesBefore, type ChatStore, type ChatStreamCompletion } from "@/features/chat/chatStore"
import { deleteAttachment, parseFiles, writeDocument, attachReference } from "@/lib/client"
import {
  applyReferenceReads,
  buildAttachedSend,
  collectActiveImagePaths,
  findAttachment,
  liveReferencePaths,
  readReferences,
  saveAttachmentEdit,
  toolArtifactDocument,
  withAttachment,
  withAttachments,
  withReferenceRead,
} from "@/features/chat/attachments"
import type { Attachment, ChatRequest, Message, Usage } from "@/lib/domain/types"
import { ChatContinuedElsewhere } from "@/lib/chatTurn"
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
    tool_options: {
      search_system_instructions: config.searchSystemInstructions ?? "",
      search_domain: config.searchDomain ?? "",
      research_fast_model: config.researchFastModel ?? "",
      research_smart_model: config.researchSmartModel ?? "",
      research_strategic_model: config.researchStrategicModel ?? "",
      research_depth: config.researchDepth,
      research_breadth: config.researchBreadth,
      research_reasoning: config.researchReasoning === "none" ? null : config.researchReasoning,
      research_report_type: config.researchReportType,
    },
  }
}

/** What the reader is told when an edit's cut could not be saved: the pair stays. */
export const EDIT_UNSAVED = "The chat could not be saved, so the turn was not edited."

/** What the reader is told when saving the chat to its file failed. */
export const chatUnsaved = (reason: unknown) => `The chat could not be saved: ${describeError(reason)}`

/** A question already in the chat, ready to send: its request and the empty answer the reply streams into. */
interface PreparedTurn { request: ChatRequest; answer: Message }

/**
 * Send and edit chat turns: attachment intake, tool artifacts, autosave, pair edit, and undoable attachment removal.
 *
 * - `track` counts a send as busy while its attachments are read and extracted
 * - `save` writes the file the chat has by then (a no-op without one), once `ready` is settled; it rejects when it fails
 * - `turnError`: why the last edit left its pair in place or the last autosave failed, null once a later edit or a send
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
  save: (messages: Message[], usage: Usage, ready?: Promise<unknown>) => Promise<void>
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
  const autosave = useCallback(async ({ messages, usage }: ChatStreamCompletion, ready?: Promise<unknown>) => {
    try {
      await save(messages, usage, ready)
    } catch (reason) {
      setTurnError(chatUnsaved(reason))
    }
  }, [save])

  /** Save the chat after a stopped or failed answer: the draft is cleared already, the question would be lost. */
  const storeUnfinished = useCallback((partial: ChatStreamCompletion) => void autosave(partial), [autosave])

  /** Persist the turn's tool artifacts as documents, then autosave the chat: queued at once, so an edit or a turn after it is saved after it. */
  const finishTurn = useCallback(async (completion: ChatStreamCompletion | null) => {
    if (!completion) return
    const artifacts = (completion.messages.at(-1)?.tool_calls ?? []).flatMap((call) => {
      const artifact = toolArtifactDocument(call)
      return artifact ? [artifact] : []
    })
    const scope = projectSlug ?? ""
    const artifactsWritten = Promise.allSettled(artifacts.map((artifact) => writeDocument(scope, artifact.name, artifact.content)))
    void autosave(completion, artifactsWritten)
    await artifactsWritten
  }, [projectSlug, autosave])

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

  /** Append `text` with `attachments` as a new pair and build its request. Null when the tab left the chat or an attachment could not be parsed. */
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
    }, parseFiles).catch(() => null)
    if (!built) {
      const failure: Message = { ...answer, content: "Failed to parse attached documents. You can try again or re-upload the file." }
      const messages = chat.update((current) => current.map((m) => m === answer ? failure : m))
      if (messages.includes(failure)) storeUnfinished({ messages, usage: chat.get().usage })
      return null
    }

    chat.update((current) => current.map((m) => m === user ? withAttachments(m, built.enriched) : m))
    return { request: built.request, answer }
  }, [refreshForSend, storeUnfinished, chat, baseParams, chatId, projectSlug])

  /** Send `text` with `attachments` as a new pair. Resolves to whether the answer completed; false without a trace while the history is missing. */
  const handleSend = useCallback(async (text: string, attachments: Attachment[]): Promise<boolean> => {
    if (historyLoadingRef.current) return false
    setTurnError(null)
    rememberLastModel(baseParams.model)
    const turn = await track(() => prepareTurn(text, attachments))
    if (!turn) return false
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
      async () => {
        // File root refs have no upload copy and the source file must never be deleted.
        if (!att.vaultPath) await deleteAttachment(chatId, attachmentName, projectSlug)
      },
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
   * Resolves to `"sent"` when the new answer completed, `"unsent"` when the pairs went but the send failed, `"kept"` when
   * nothing changed (see `turnError`).
   */
  const handleEditPair = useCallback(async (index: number, text: string): Promise<"sent" | "unsent" | "kept"> => {
    const user = await removeSaved(index)
    if (!user) return "kept"
    return (await handleSend(text, user.attachments ?? []).catch(() => false)) ? "sent" : "unsent"
  }, [removeSaved, handleSend])

  /** Save an edit of the attachment's text (see `saveAttachmentEdit`) and rebuild what the model reads. A failed save leaves the chat unchanged and rejects. */
  const handleAttachmentContentChange = useCallback(async (messageIndex: number, attachmentName: string, newContent: string) => {
    const attachment = findAttachment(chat.get().messages[messageIndex], attachmentName)
    if (!attachment) return
    const saved = await saveAttachmentEdit(attachment, newContent)
    chat.update((current) => withMessageAt(current, messageIndex, (msg) => withAttachment(msg, attachmentName, () => saved)))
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

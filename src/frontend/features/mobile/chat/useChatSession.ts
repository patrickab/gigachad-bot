// One saved chat on the phone: reads its history, sends one message at a time and saves each when it is sent and once its
// reply ended, also when the reply was stopped or failed. Turns another device adds are kept and shown, those added during a
// reply after it. Mount it once per history file.
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { chatToolsResource, loadChatHistory, parseFiles, syncCursorReady, uploadFile } from "@/lib/client"
import { applyReferenceReads, buildAttachedSend, deactivateSentImages, readLiveReferences, withAttachments } from "@/features/chat/attachments"
import { chatTools, startingTools } from "@/features/chat/tools"
import { useChatChanges } from "@/features/chat/useChatChanges"
import { useChatRequestSettings } from "@/features/chat/useChatRequestSettings"
import { oneByOne, scaledPhoto } from "../composerFiles"
import { buildHistory, saveOverBase, startsWithConversation, streamChatReply, type ChatBase } from "@/lib/chatTurn"
import { parseHistoryFile } from "@/lib/domain/historyFile"
import type { Message, Usage } from "@/lib/domain/types"
import { useUserSetting, type UserSettings } from "@/lib/settings/userSettings"
import { describeError } from "@/lib/utils"

interface SavedChat {
  chatId: string
  title: string
  projectSlug: string | null
  usage: Usage | null
}

interface ChatTurn {
  question: Message
  answer: Message
  /** Where the base holds the question and the answer as far as it was saved, null while it holds neither. */
  baseIndex: number | null
}

export interface ChatSession {
  historyFile: string
  /** Null until the history is read. */
  chat: SavedChat | null
  messages: Message[]
  isStreaming: boolean
  /** Why the history could not be read, or the last save failed. */
  error: string | null
  /** Rejects without sending while the chat is unread or a message is under way. */
  send: (text: string, model: string, files?: readonly File[]) => Promise<void>
  /** Stops the streaming reply, keeping what arrived. */
  interrupt: () => void
}

// No usage before the first reply, as the desktop saves it
function savedUsage(usage: Usage | null): Usage | undefined {
  return usage && usage.total_tokens > 0 ? usage : undefined
}

// The newest turn of each chat until it is saved: a chat read earlier would lack it
const pendingTurns = new Map<string, Promise<void>>()

async function readChat(historyFile: string): Promise<{ chat: SavedChat; base: ChatBase }> {
  await Promise.all([pendingTurns.get(historyFile), syncCursorReady()])
  const history = await loadChatHistory(historyFile)
  const { slug, filename } = parseHistoryFile(historyFile)
  const chat = {
    chatId: history.chat_id ?? crypto.randomUUID(),
    title: history.title ?? filename.replace(".json", ""),
    projectSlug: slug,
    usage: history.usage,
  }
  return { chat, base: { messages: history.messages, revision: history.revision } }
}

/** The tools a chat starts with on the desktop; a failed read settles on the known tools, as there. */
async function readStartingTools(saved: UserSettings["enabled_tools"]): Promise<string[]> {
  const offered = chatToolsResource.get() ?? await chatToolsResource.load().catch(() => undefined)
  return startingTools(chatTools(offered), saved)
}

/** `answeredImages` are marked as not to be sent again. */
function withTurns(base: ChatBase, turns: ChatTurn[], answeredImages: string[]): Message[] {
  const messages = [...base.messages]
  for (const { question, answer, baseIndex } of turns) messages.splice(baseIndex ?? messages.length, 2, question, answer)
  return deactivateSentImages(messages, answeredImages)
}

/** Where `stored` holds `turn` at or after `earliestIndex`, maybe with a shorter answer; null when it does not. */
function indexOfTurn(stored: Message[], { question, answer }: ChatTurn, earliestIndex: number): number | null {
  const index = stored.findIndex((_, start) => {
    const pair = stored.slice(start, start + 2)
    return start >= earliestIndex && pair.length === 2 && startsWithConversation([question, answer], pair)
  })
  return index < 0 ? null : index
}

/** Point `turns`, unsaved over `base`, at their places in `stored`. One the base lacks may be there: a save can land although its answer is lost. */
function locateTurns(turns: ChatTurn[], stored: Message[], base: ChatBase) {
  let earliestIndex = base.messages.length
  for (const turn of turns) {
    turn.baseIndex = indexOfTurn(stored, turn, turn.baseIndex ?? earliestIndex)
    if (turn.baseIndex !== null) earliestIndex = turn.baseIndex + 2
  }
}

export function useChatSession(historyFile: string): ChatSession {
  const [savedTools] = useUserSetting("enabled_tools")
  const requestSettings = useChatRequestSettings()
  const [chat, setChat] = useState<SavedChat | null>(null)
  const [messages, setMessages] = useState<Message[]>([])
  const [isStreaming, setIsStreaming] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const baseRef = useRef<ChatBase | null>(null)
  // Turns whose whole exchange `baseRef` does not hold yet, oldest first; a streaming one is the last
  const unsavedTurnsRef = useRef<ChatTurn[]>([])
  // Images of completed replies are not sent again, as on the desktop
  const answeredImagesRef = useRef<string[]>([])
  const lastSaveRef = useRef<Promise<void>>(Promise.resolve())
  const abortRef = useRef<(() => void) | null>(null)
  const isSendingRef = useRef(false)

  useEffect(() => {
    let isCurrent = true
    readChat(historyFile).then(
      (read) => {
        if (!isCurrent) return
        baseRef.current = read.base
        setMessages(read.base.messages)
        setChat(read.chat)
      },
      (reason: unknown) => { if (isCurrent) setError(describeError(reason)) },
    )
    return () => { isCurrent = false }
  }, [historyFile])

  const isLeftRef = useRef(false)
  useEffect(() => {
    isLeftRef.current = false
    return () => {
      isLeftRef.current = true
      abortRef.current?.()
    }
  }, [])

  const conversation = useCallback(
    () => baseRef.current ? withTurns(baseRef.current, unsavedTurnsRef.current, answeredImagesRef.current) : [], [],
  )

  const catchUp = useCallback(async () => {
    let base = baseRef.current
    let stored = await loadChatHistory(historyFile)
    // A save that answered while this read ran may hold more than the read does: read again
    while (baseRef.current !== base) {
      base = baseRef.current
      stored = await loadChatHistory(historyFile)
    }
    if (!base) return
    locateTurns(unsavedTurnsRef.current, stored.messages, base)
    baseRef.current = { messages: stored.messages, revision: stored.revision }
  }, [historyFile])

  // After the saves under way: one that answers later would bring back the older base
  const showOtherDevicesTurns = () => {
    const caughtUp = lastSaveRef.current.then(catchUp).then(() => setMessages(conversation()))
    lastSaveRef.current = caughtUp.catch(() => {})
    return caughtUp
  }
  useChatChanges({ historyFile, isBusy: isStreaming || !chat, catchUp: showOtherDevicesTurns })

  const send = useCallback(async (text: string, model: string, files: readonly File[] = []) => {
    if (!chat) throw new Error("The chat is not loaded yet")
    if (isSendingRef.current) throw new Error("Wait for the reply to finish")
    const { chatId, projectSlug } = chat

    const prepare = async () => {
      const attachments = await oneByOne(files, async (file) => ({ ...await uploadFile(chatId, await scaledPhoto(file), projectSlug), active: true }))
      await catchUp()
      const stored = conversation()
      const [reads, tools] = await Promise.all([readLiveReferences(stored), readStartingTools(savedTools)])
      const prior = applyReferenceReads(stored, reads)
      const baseParams = { model, messages: buildHistory(prior), tools, draws_diagrams: true, ...requestSettings }
      const built = await buildAttachedSend({ text, attachments, priorMessages: prior, chatId, slug: projectSlug, baseParams }, parseFiles)
      if (isLeftRef.current) throw new Error("Not sent: you left the chat before it went out")
      return built
    }
    isSendingRef.current = true
    const { enriched, request } = await prepare().catch((reason: unknown) => {
      isSendingRef.current = false
      throw reason
    })
    const typed: Message = { role: "user", content: text }
    const question = enriched.length > 0 ? withAttachments(typed, enriched) : typed
    const answer: Message = { role: "assistant", content: "" }
    const turn: ChatTurn = { question, answer, baseIndex: null }
    unsavedTurnsRef.current = [...unsavedTurnsRef.current, turn]
    const showConversation = () => setMessages(conversation())
    const showAnswer = () => {
      turn.answer = { ...answer }
      showConversation()
    }
    let usage = chat.usage

    const saveUpToThisTurn = async ({ isReplyEnded }: { isReplyEnded: boolean }) => {
      const base = baseRef.current
      if (!base) return
      const savedTurns = unsavedTurnsRef.current.slice(0, unsavedTurnsRef.current.indexOf(turn) + 1)
      const target = { historyFile, projectSlug: chat.projectSlug, chatId: chat.chatId, title: chat.title, usage: savedUsage(usage) }
      try {
        const saved = await saveOverBase(target, base, withTurns(base, savedTurns, answeredImagesRef.current))
        baseRef.current = saved
        turn.baseIndex ??= saved.messages.length - 2
        // A turn sent while this save ran stays behind the saved ones, and this one until its whole answer is saved
        const doneTurns = isReplyEnded ? savedTurns : savedTurns.slice(0, -1)
        unsavedTurnsRef.current = unsavedTurnsRef.current.filter((unsaved) => !doneTurns.includes(unsaved))
        showConversation()
        setError(null)
      } catch (reason) {
        setError(`The chat could not be saved: ${describeError(reason)}`)
      }
    }

    showAnswer()
    setIsStreaming(true)
    setError(null)
    // Not awaited: the reply starts at once
    lastSaveRef.current = lastSaveRef.current.then(() => saveUpToThisTurn({ isReplyEnded: false }))

    const pendingTurn = streamChatReply(request, answer, {
      onAnswer: showAnswer,
      onUsage: (streamedUsage) => { usage = streamedUsage },
      onAbortable: (abort) => { abortRef.current = abort },
    }).then(async (isCompleted) => {
      abortRef.current = null
      isSendingRef.current = false
      if (isCompleted) answeredImagesRef.current = [...answeredImagesRef.current, ...request.img_paths ?? []]
      showConversation()
      setIsStreaming(false)
      setChat((current) => current && { ...current, usage })
      lastSaveRef.current = lastSaveRef.current.then(() => saveUpToThisTurn({ isReplyEnded: true }))
      await lastSaveRef.current
    }).finally(() => { if (pendingTurns.get(historyFile) === pendingTurn) pendingTurns.delete(historyFile) })
    pendingTurns.set(historyFile, pendingTurn)
  }, [chat, historyFile, savedTools, requestSettings, conversation, catchUp])

  const interrupt = useCallback(() => abortRef.current?.(), [])

  return { historyFile, chat, messages, isStreaming, error, send, interrupt }
}

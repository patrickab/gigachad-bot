// One saved chat on the phone: its history read, a turn sent at a time with its reply streamed in, saved after it.
// - The reply streams through `lib/chatTurn.ts`, the desktop chat's own send loop, with the prior messages as it builds them
// - Every reply that ends, completed, interrupted or failed, is saved with its question, so the desktop reads the same history
// - Chats have no steer or follow-up: one reply streams at a time; leaving the screen aborts it and still saves what arrived.
//   A chat opened again waits for that save; one left while its files upload sends nothing and gets its message back
// - Saves go through `saveOverBase`, one after another: turns another device added meanwhile are kept, and shown once a save answers
// - A message is answered on the turns the chat holds when it is sent: they are read again, and it is not sent when they cannot be
// - A turn whose save failed stays on screen and goes out with the next save
// - Loads one history file: a caller showing another file mounts it anew (`key={historyFile}`)
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { loadChatHistory, parseFiles, uploadFile } from "@/lib/client"
import { buildAttachedSend, deactivateSentImages, withAttachments } from "@/features/chat/attachments"
import { oneByOne, scaledPhoto } from "../composerFiles"
import { buildHistory, saveOverBase, startsWithConversation, streamChatReply, type ChatBase } from "@/lib/chatTurn"
import { parseHistoryFile } from "@/lib/domain/historyFile"
import type { Message, Usage } from "@/lib/domain/types"
import { describeError } from "@/lib/utils"

/** What a save needs beside the messages, as read from the history file. */
interface SavedChat {
  chatId: string
  title: string
  projectSlug: string | null
  usage: Usage | null
}

/** A question with its reply as far as it streamed. */
interface ChatTurn {
  question: Message
  answer: Message
}

export interface ChatSession {
  historyFile: string
  /** Null until the history is read. */
  chat: SavedChat | null
  messages: Message[]
  isStreaming: boolean
  /** Why the history could not be read, or the last save failed. */
  error: string | null
  /** Rejects without sending when the chat is not read yet or already streaming. */
  send: (text: string, model: string, files?: readonly File[]) => Promise<void>
  /** Aborts the streaming reply, keeping what arrived. */
  interrupt: () => void
}

/** A chat's usage as saved: none before its first reply, as the desktop saves it. */
function savedUsage(usage: Usage | null): Usage | undefined {
  return usage && usage.total_tokens > 0 ? usage : undefined
}

/** The newest turn of each chat until its save ended: a chat read before would be shown without it. */
const pendingTurns = new Map<string, Promise<void>>()

async function readChat(historyFile: string): Promise<{ chat: SavedChat; base: ChatBase }> {
  await pendingTurns.get(historyFile)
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

/** The messages of `base` followed by those of `turns`, with `answeredImages` marked as not to be sent again. */
function withTurns(base: ChatBase, turns: ChatTurn[], answeredImages: string[]): Message[] {
  const messages = [...base.messages, ...turns.flatMap(({ question, answer }) => [question, answer])]
  return deactivateSentImages(messages, answeredImages)
}

/** Whether `stored` holds `turn` behind what `base` held: a save landed although its answer was lost. */
function isStoredSince(stored: Message[], base: ChatBase, { question, answer }: ChatTurn): boolean {
  const added = stored.slice(base.messages.length)
  return added.some((_, index) => startsWithConversation(added.slice(index), [question, answer]))
}

export function useChatSession(historyFile: string): ChatSession {
  const [chat, setChat] = useState<SavedChat | null>(null)
  const [messages, setMessages] = useState<Message[]>([])
  const [isStreaming, setIsStreaming] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const baseRef = useRef<ChatBase | null>(null)
  /** Turns `baseRef` does not hold yet, oldest first; a streaming one is the last. */
  const unsavedTurnsRef = useRef<ChatTurn[]>([])
  /** Images a completed reply answered to: not sent again with every later turn, as on the desktop. */
  const answeredImagesRef = useRef<string[]>([])
  const lastSaveRef = useRef<Promise<void>>(Promise.resolve())
  const abortRef = useRef<(() => void) | null>(null)
  /** Its files are still on their way to the backend. */
  const isPreparingRef = useRef(false)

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

  /** Takes over what the chat holds now, turns added elsewhere included. */
  const catchUp = useCallback(async () => {
    let base = baseRef.current
    let stored = await loadChatHistory(historyFile)
    // A save that answered while this read ran may hold more than the read does: read again
    while (baseRef.current !== base) {
      base = baseRef.current
      stored = await loadChatHistory(historyFile)
    }
    if (!base) return
    unsavedTurnsRef.current = unsavedTurnsRef.current.filter((turn) => !isStoredSince(stored.messages, base, turn))
    baseRef.current = { messages: stored.messages, revision: stored.revision }
  }, [historyFile])

  const send = useCallback(async (text: string, model: string, files: readonly File[] = []) => {
    if (!chat) throw new Error("The chat is not loaded yet")
    if (abortRef.current || isPreparingRef.current) throw new Error("Wait for the reply to finish")
    const { chatId, projectSlug } = chat

    const prepare = async () => {
      const attachments = await oneByOne(files, async (file) => ({ ...await uploadFile(chatId, await scaledPhoto(file), projectSlug), active: true }))
      await catchUp()
      const prior = conversation()
      return buildAttachedSend(
        { text, attachments, priorMessages: prior, chatId, slug: projectSlug, baseParams: { model, messages: buildHistory(prior), draws_diagrams: true } }, parseFiles,
      )
    }
    isPreparingRef.current = true
    const { enriched, request } = await prepare().finally(() => { isPreparingRef.current = false })
    if (isLeftRef.current) throw new Error("Not sent: you left the chat before it went out")
    const typed: Message = { role: "user", content: text }
    const question = enriched.length > 0 ? withAttachments(typed, enriched) : typed
    const answer: Message = { role: "assistant", content: "" }
    const turn: ChatTurn = { question, answer }
    unsavedTurnsRef.current = [...unsavedTurnsRef.current, turn]
    const showConversation = () => setMessages(conversation())
    const showAnswer = () => {
      turn.answer = { ...answer }
      showConversation()
    }
    let usage = chat.usage

    const saveUpToThisTurn = async () => {
      const base = baseRef.current
      if (!base) return
      const savedTurns = unsavedTurnsRef.current.slice(0, unsavedTurnsRef.current.indexOf(turn) + 1)
      const target = { historyFile, projectSlug: chat.projectSlug, chatId: chat.chatId, title: chat.title, usage: savedUsage(usage) }
      try {
        baseRef.current = await saveOverBase(target, base, withTurns(base, savedTurns, answeredImagesRef.current))
        // A turn sent while this save ran stays behind the saved ones
        unsavedTurnsRef.current = unsavedTurnsRef.current.filter((unsaved) => !savedTurns.includes(unsaved))
        showConversation()
        setError(null)
      } catch (reason) {
        setError(`The chat could not be saved: ${describeError(reason)}`)
      }
    }

    showAnswer()
    setIsStreaming(true)
    setError(null)

    // `streamChatReply` hands over the stream's abort before it first waits, so a second send right after is refused
    const pendingTurn = streamChatReply(request, answer, {
      onAnswer: showAnswer,
      onUsage: (streamedUsage) => { usage = streamedUsage },
      onAbortable: (abort) => { abortRef.current = abort },
    }).then(async (isCompleted) => {
      abortRef.current = null
      if (isCompleted) answeredImagesRef.current = [...answeredImagesRef.current, ...request.img_paths ?? []]
      showConversation()
      setIsStreaming(false)
      setChat((current) => current && { ...current, usage })
      lastSaveRef.current = lastSaveRef.current.then(saveUpToThisTurn)
      await lastSaveRef.current
    }).finally(() => { if (pendingTurns.get(historyFile) === pendingTurn) pendingTurns.delete(historyFile) })
    pendingTurns.set(historyFile, pendingTurn)
  }, [chat, historyFile, conversation, catchUp])

  const interrupt = useCallback(() => abortRef.current?.(), [])

  return { historyFile, chat, messages, isStreaming, error, send, interrupt }
}

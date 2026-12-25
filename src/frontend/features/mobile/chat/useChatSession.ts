// One saved chat on the phone: its history read once, a turn sent at a time with its reply streamed in, saved after it.
// - The reply streams through `lib/chatTurn.ts`, the desktop chat's own send loop, with the prior messages as it builds them
// - Every reply that ends, completed, interrupted or failed, is saved with its question, so the desktop reads the same history
// - Chats have no steer or follow-up: one reply streams at a time; leaving the screen aborts it and still saves what arrived.
//   A chat opened again waits for that save; one left while its files upload sends nothing and gets its message back
// - Reads its history file once: a caller showing another file mounts it anew (`key={historyFile}`)
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { loadChatHistory, parseFiles, saveChat, uploadFile } from "@/lib/client"
import { buildAttachedSend, deactivateSentImages, withAttachments } from "@/features/chat/attachments"
import { oneByOne, scaledPhoto } from "../composerFiles"
import { buildHistory, streamChatReply } from "@/lib/chatTurn"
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

/** The turn of each chat that is not saved yet: reading the history before would lose it with the next save. */
const unsavedTurns = new Map<string, Promise<void>>()

async function readChat(historyFile: string): Promise<{ chat: SavedChat; messages: Message[] }> {
  await unsavedTurns.get(historyFile)
  const history = await loadChatHistory(historyFile)
  const { slug, filename } = parseHistoryFile(historyFile)
  const chat = {
    chatId: history.chat_id ?? crypto.randomUUID(),
    title: history.title ?? filename.replace(".json", ""),
    projectSlug: slug,
    usage: history.usage,
  }
  return { chat, messages: history.messages }
}

export function useChatSession(historyFile: string): ChatSession {
  const [chat, setChat] = useState<SavedChat | null>(null)
  const [messages, setMessages] = useState<Message[]>([])
  const [isStreaming, setIsStreaming] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const messagesRef = useRef(messages)
  const abortRef = useRef<(() => void) | null>(null)
  /** Its files are still on their way to the backend. */
  const isPreparingRef = useRef(false)

  useEffect(() => {
    let isCurrent = true
    readChat(historyFile).then(
      (read) => {
        if (!isCurrent) return
        messagesRef.current = read.messages
        setMessages(read.messages)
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

  const send = useCallback(async (text: string, model: string, files: readonly File[] = []) => {
    if (!chat) throw new Error("The chat is not loaded yet")
    if (abortRef.current || isPreparingRef.current) throw new Error("Wait for the reply to finish")
    const { chatId, projectSlug } = chat
    const prior = messagesRef.current
    isPreparingRef.current = true
    const { enriched, request } = await oneByOne(files, async (file) => ({ ...await uploadFile(chatId, await scaledPhoto(file), projectSlug), active: true })).then((attachments) => buildAttachedSend(
      { text, attachments, priorMessages: prior, chatId, slug: projectSlug, baseParams: { model, messages: buildHistory(prior) } }, parseFiles,
    )).finally(() => { isPreparingRef.current = false })
    if (isLeftRef.current) throw new Error("Not sent: you left the chat while its files were uploading")
    const typed: Message = { role: "user", content: text }
    const question = enriched.length > 0 ? withAttachments(typed, enriched) : typed
    const answer: Message = { role: "assistant", content: "" }
    const showAnswer = () => {
      messagesRef.current = [...prior, question, { ...answer }]
      setMessages(messagesRef.current)
    }
    let usage = chat.usage
    showAnswer()
    setIsStreaming(true)
    setError(null)

    // `streamChatReply` hands over the stream's abort before it first waits, so a second send right after is refused
    const turn = streamChatReply(request, answer, {
      onAnswer: showAnswer,
      onUsage: (streamedUsage) => { usage = streamedUsage },
      onAbortable: (abort) => { abortRef.current = abort },
    }).then(async (isCompleted) => {
      abortRef.current = null
      // Images the model answered to are not sent again with every later turn, as on the desktop
      const asked = isCompleted ? deactivateSentImages([...prior, question], request.img_paths ?? []) : [...prior, question]
      const finished = [...asked, { ...answer }]
      messagesRef.current = finished
      setMessages(finished)
      setIsStreaming(false)
      setChat((current) => current && { ...current, usage })
      await saveChat(historyFile, chat.projectSlug, finished, { chatId: chat.chatId, title: chat.title, usage: savedUsage(usage) })
    }).catch((reason: unknown) => setError(`The chat could not be saved: ${describeError(reason)}`))
      .finally(() => { if (unsavedTurns.get(historyFile) === turn) unsavedTurns.delete(historyFile) })
    unsavedTurns.set(historyFile, turn)
  }, [chat, historyFile])

  const interrupt = useCallback(() => abortRef.current?.(), [])

  return { historyFile, chat, messages, isStreaming, error, send, interrupt }
}

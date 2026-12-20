// One saved chat on the phone: its history read once, a turn sent at a time with its reply streamed in, saved after it.
// - The reply streams through `lib/chatTurn.ts`, the desktop chat's own send loop, with the prior messages as it builds them
// - Every reply that ends, completed, interrupted or failed, is saved with its question, so the desktop reads the same history
// - Chats have no steer or follow-up: one reply streams at a time; leaving the screen aborts it and still saves what arrived
// - Reads its history file once: a caller showing another file mounts it anew (`key={historyFile}`)
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { loadChatHistory, saveChat } from "@/lib/client"
import { buildHistory, streamChatReply } from "@/lib/chatTurn"
import { parseHistoryFile } from "@/lib/domain/historyFile"
import type { Message, Usage } from "@/lib/domain/types"

/** What a save needs beside the messages, as read from the history file. */
interface SavedChat {
  chatId: string
  title: string
  projectSlug: string | null
  usage: Usage | null
}

export interface ChatSession {
  /** Null until the history is read. */
  chat: SavedChat | null
  messages: Message[]
  isStreaming: boolean
  /** Why the history could not be read, or the last save failed. */
  error: string | null
  /** Rejects without sending when the chat is not read yet or already streaming. */
  send: (text: string, model: string) => Promise<void>
  /** Aborts the streaming reply, keeping what arrived. */
  interrupt: () => void
}

function messageOf(reason: unknown): string {
  return reason instanceof Error ? reason.message : String(reason)
}

/** A chat's usage as saved: none before its first reply, as the desktop saves it. */
function savedUsage(usage: Usage | null): Usage | undefined {
  return usage && usage.total_tokens > 0 ? usage : undefined
}

async function readChat(historyFile: string): Promise<{ chat: SavedChat; messages: Message[] }> {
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

  useEffect(() => {
    let isCurrent = true
    readChat(historyFile).then(
      (read) => {
        if (!isCurrent) return
        messagesRef.current = read.messages
        setMessages(read.messages)
        setChat(read.chat)
      },
      (reason: unknown) => { if (isCurrent) setError(messageOf(reason)) },
    )
    return () => { isCurrent = false }
  }, [historyFile])

  useEffect(() => () => abortRef.current?.(), [])

  const send = useCallback(async (text: string, model: string) => {
    if (!chat) throw new Error("The chat is not loaded yet")
    if (abortRef.current) throw new Error("Wait for the reply to finish")
    const prior = messagesRef.current
    const question: Message = { role: "user", content: text }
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
    const request = { model, chat_id: chat.chatId, user_msg: text, img_paths: [], project_slug: chat.projectSlug, messages: buildHistory(prior) }
    void streamChatReply(request, answer, {
      onAnswer: showAnswer,
      onUsage: (streamedUsage) => { usage = streamedUsage },
      onAbortable: (abort) => { abortRef.current = abort },
    }).then(async () => {
      abortRef.current = null
      setIsStreaming(false)
      setChat((current) => current && { ...current, usage })
      const finished = [...prior, question, { ...answer }]
      await saveChat(historyFile, chat.projectSlug, finished, { chatId: chat.chatId, title: chat.title, usage: savedUsage(usage) })
    }).catch((reason: unknown) => setError(`The chat could not be saved: ${messageOf(reason)}`))
  }, [chat, historyFile])

  const interrupt = useCallback(() => abortRef.current?.(), [])

  return { chat, messages, isStreaming, error, send, interrupt }
}

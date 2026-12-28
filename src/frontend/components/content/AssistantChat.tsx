// A small assistant chat that lives only on the page, and a single streamed reply to one question.
// One reply streams at a time and stops when its owner unmounts; a model's reasoning is never shown.
"use client"

import { useCallback, useEffect, useRef, useState, type ReactNode } from "react"
import { ArrowUp, Square } from "lucide-react"
import { buildHistory, createFlush, streamChatReply, type ChatHistoryEntry } from "@/lib/chatTurn"
import type { ChatRequest, Message } from "@/lib/domain/types"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Composer } from "@/components/ui/Composer"
import { answerText, appendAnswerLine } from "@/lib/answerSegments"
import { errorMessage } from "@/lib/utils"

export interface AssistantMessage {
  role: "user" | "assistant"
  content: string
  /** The reply's stream failed: `content` is what arrived, then the error. */
  isFailed?: boolean
}

function replyRequest(model: string, userMsg: string, systemPrompt: string, messages: ChatHistoryEntry[]): ChatRequest {
  return { model, chat_id: crypto.randomUUID(), user_msg: userMsg, system_prompt: systemPrompt, messages, img_paths: [] }
}

function replyErrorMessage(error: unknown) {
  return errorMessage(error, "The model call failed")
}

function withErrorLine(reply: string, error: unknown) {
  return appendAnswerLine(reply, `**Error:** ${replyErrorMessage(error)}`)
}

/** One reply streaming at a time, aborted when the owner unmounts. */
function useReplyStream() {
  const [isStreaming, setIsStreaming] = useState(false)
  const abortRef = useRef<(() => void) | null>(null)

  useEffect(() => () => abortRef.current?.(), [])

  /** Streams the reply to `request` into `reply`, calling `show` paced and once at the end. Stopping it is no error. */
  const stream = useCallback(async (request: ChatRequest, reply: Message, show: () => void, onError: (error: unknown) => void) => {
    setIsStreaming(true)
    const { schedule, final: flush } = createFlush(show)
    await streamChatReply(request, reply, {
      onAnswer: schedule,
      onUsage: () => {},
      onAbortable: (abort) => { abortRef.current = abort },
      onFailure: onError,
      onCutOff: () => onError(new Error("The connection ended before the reply was complete")),
    })
    flush()
    setIsStreaming(false)
    abortRef.current = null
  }, [])

  const abort = useCallback(() => abortRef.current?.(), [])
  const stop = useCallback(() => { abortRef.current?.(); setIsStreaming(false) }, [])

  return { isStreaming, stream, abort, stop }
}

export interface AssistantChatState {
  messages: AssistantMessage[]
  isStreaming: boolean
  send: (text: string) => void
  stop: () => void
}

/** A chat whose whole history and `systemPrompt` go with every turn; nothing is stored. */
export function useAssistantChat(model: string, systemPrompt: string): AssistantChatState {
  const [messages, setMessages] = useState<AssistantMessage[]>([])
  const { isStreaming, stream, stop } = useReplyStream()

  const send = useCallback(async (text: string) => {
    const trimmed = text.trim()
    if (!trimmed || isStreaming) return

    const userMsg: AssistantMessage = { role: "user", content: trimmed }
    const assistantMsg: AssistantMessage = { role: "assistant", content: "" }
    setMessages(prev => [...prev, userMsg, assistantMsg])

    const history = buildHistory(messages)
    await stream(replyRequest(model, trimmed, systemPrompt, history), assistantMsg, () => {
      setMessages(prev => {
        const copy = [...prev]
        copy[copy.length - 1] = { ...assistantMsg }
        return copy
      })
    }, (error) => {
      assistantMsg.content = withErrorLine(assistantMsg.content, error)
      assistantMsg.isFailed = true
    })
  }, [isStreaming, messages, model, systemPrompt, stream])

  return { messages, isStreaming, send, stop }
}

/** One streamed reply to a single question; when it fails, `text` keeps what arrived. */
export function useOneShotStream(model: string) {
  const [text, setText] = useState("")
  const [error, setError] = useState<string | null>(null)
  const { isStreaming, stream, abort, stop } = useReplyStream()

  const ask = useCallback(async (question: string, systemPrompt: string) => {
    const trimmed = question.trim()
    if (!trimmed || isStreaming) return
    setText("")
    setError(null)
    const reply: Message = { role: "assistant", content: "" }
    await stream(replyRequest(model, trimmed, systemPrompt, []), reply, () => setText(reply.content), (error) => {
      setError(replyErrorMessage(error))
    })
  }, [isStreaming, model, stream])

  return { text: answerText(text, isStreaming), error, isStreaming, ask, abort, stop }
}

export function SendStopButton({ isStreaming, onStop, onSend, disabled, sendLabel = "Send to assistant", className, iconClassName }: {
  isStreaming: boolean
  onStop: () => void
  onSend: () => void
  disabled: boolean
  sendLabel?: string
  className: string
  iconClassName: string
}) {
  return isStreaming ? (
    <button aria-label="Stop assistant" onClick={onStop} className={className}>
      <Square className={iconClassName} />
    </button>
  ) : (
    <button aria-label={sendLabel} onClick={onSend} disabled={disabled} className={`${className} disabled:opacity-30`}>
      <ArrowUp className={iconClassName} />
    </button>
  )
}

/** Message list and composer. `renderActions` adds controls under finished replies, not under failed ones; `surfaceClassName` is the background of the user's messages. */
export function AssistantChat({ chat, inputLabel, placeholder, disabled = false, surfaceClassName = "bg-surface", renderActions }: {
  chat: AssistantChatState
  inputLabel: string
  placeholder?: string
  disabled?: boolean
  surfaceClassName?: string
  renderActions?: (content: string) => ReactNode
}) {
  const { messages, isStreaming, send, stop } = chat
  const [input, setInput] = useState("")
  const scrollRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" })
  }, [messages])

  const handleSend = () => {
    if (!input.trim() || isStreaming || disabled) return
    send(input)
    setInput("")
  }

  return (
    <>
      <div ref={scrollRef} className="flex-1 overflow-y-auto min-h-0 p-3 space-y-3">
        {messages.map((msg, i) => {
          const isArriving = isStreaming && i === messages.length - 1
          const reply = msg.role === "assistant" ? answerText(msg.content, isArriving) : ""
          return (
            <div key={i}>
              {msg.role === "user" ? (
                <div className={`rounded-md px-3 py-2 text-xs text-ink-muted ${surfaceClassName}`}>{msg.content}</div>
              ) : (
                <div className="space-y-1.5 pt-1">
                  <div className="text-[11px] leading-relaxed overflow-hidden">
                    <LaTeXMarkdown content={reply || "…"} streaming={isArriving} />
                  </div>
                  {renderActions && reply && !isArriving && !msg.isFailed && renderActions(reply)}
                </div>
              )}
            </div>
          )
        })}
      </div>
      <div className="shrink-0 p-3 pt-0">
        <Composer
          value={input}
          onValueChange={setInput}
          onSubmit={handleSend}
          onStop={stop}
          label={inputLabel}
          placeholder={placeholder}
          disabled={disabled}
          isStreaming={isStreaming}
        />
      </div>
    </>
  )
}

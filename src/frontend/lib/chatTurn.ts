// A chat turn without its display: the prior messages the model reads, the reply streamed into its message, and the save
// that keeps turns another device stored meanwhile.
import {
  ApiError, applyToolCallEvent, createChatStream, currentConnectionPool, decodeChatStreamEvent, leaveConnectionPool,
  loadChatHistory, saveChat, settleRunningToolCalls, UnansweredRequestError,
} from "@/lib/client"
import { answerText, appendAnswerLine } from "@/lib/answerSegments"
import { toolPayload } from "@/lib/toolCalls"
import type { ChatRequest, Message, ToolCallRecord, Usage } from "@/lib/domain/types"
import { errorMessage } from "@/lib/utils"

const MAX_STREAM_ATTEMPTS = 3
const MAX_SAVE_ATTEMPTS = 5
const FLUSH_MS = 60

export type ChatHistoryEntry = { role: string; content: string }

/** The source of the picture a tool call drew, null when it drew none or left no source. */
function pictureSource(call: ToolCallRecord): { family: string; source: string } | null {
  const payload = toolPayload(call)
  const { family } = payload
  if (family === "mindmap" && payload.content) return { family, source: payload.content }
  if (family === "diagram" && payload.mermaid) return { family, source: `\`\`\`mermaid\n${payload.mermaid}\n\`\`\`` }
  if (family === "plot" && payload.script) return { family, source: `\`\`\`python\n${payload.script}\n\`\`\`` }
  return null
}

/** The source of the latest mind map, diagram and plot, by the call that drew it. */
function latestPictureSources(messages: Message[]): Map<ToolCallRecord, string> {
  const latestByFamily = new Map<string, [ToolCallRecord, string]>()
  for (const call of messages.flatMap((message) => message.tool_calls ?? [])) {
    const picture = pictureSource(call)
    if (picture) latestByFamily.set(picture.family, [call, picture.source])
  }
  return new Map(latestByFamily.values())
}

/**
 * The prior messages as the model reads them: user turns with their hidden attachment text, answers without their
 * reasoning but with the source of the latest mind map, diagram and plot. An answer of nothing but reasoning is left out.
 */
export function buildHistory(messages: Message[]): ChatHistoryEntry[] {
  const pictureSources = latestPictureSources(messages)
  return messages
    .filter((message) => message.role === "user" || message.role === "assistant")
    .map((message) => {
      let content = message.role === "assistant" ? answerText(message.content) : message.content
      if (message.role === "user" && message.hiddenContent) content = message.hiddenContent + "\n\n" + content
      const drawnSources = (message.tool_calls ?? []).map((call) => pictureSources.get(call))
      content = [content, ...drawnSources].filter(Boolean).join("\n\n")
      return { role: message.role, content }
    })
    .filter((entry) => entry.role === "user" || entry.content !== "")
}

/** Takes the reply's text as it streams and hands it over at its own pace. */
export interface ReplyTextSink {
  push: (text: string) => void
  /** Hand over everything held now. */
  flush: () => void
  /** Resolves once everything held is handed over. */
  finish: () => Promise<void>
}

export interface ChatReplyHandlers {
  /** The answer object itself changed: publish a copy. */
  onAnswer: () => void
  onUsage: (usage: Usage) => void
  /** The open stream's abort, once per connection attempt. */
  onAbortable: (abort: () => void) => void
  /** Wraps the step that appends text to the answer; absent: text is appended as it arrives. */
  createTextSink?: (append: (text: string) => void) => ReplyTextSink
  /** Takes over an error event or transport failure; absent: `Error: <message>` becomes the answer's last text. */
  onFailure?: (cause: unknown) => void
  /** The stream ended without `done` or an error. */
  onCutOff?: () => void
}

/** Paces `onFlush`: `schedule` asks for a call soon, `final` runs a pending one at once. */
export function createFlush(onFlush: () => void) {
  let last = 0
  let timer: ReturnType<typeof setTimeout> | null = null
  const schedule = () => {
    if (timer) return
    const delay = Math.max(0, FLUSH_MS - (performance.now() - last))
    if (delay <= 0) { last = performance.now(); onFlush(); return }
    timer = setTimeout(() => { timer = null; last = performance.now(); onFlush() }, delay)
  }
  const final = () => {
    if (!timer) return
    clearTimeout(timer)
    timer = null
    onFlush()
  }
  return { schedule, final }
}

function immediateTextSink(append: (text: string) => void): ReplyTextSink {
  return { push: append, flush: () => {}, finish: async () => {} }
}

function isAbort(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError"
}

/**
 * Stream the reply to `request` into `answer`. Resolves to whether the backend completed it, also after a failure, which
 * goes to `handlers`. An abort keeps what streamed. No tool call is left running.
 */
export async function streamChatReply(request: ChatRequest, answer: Message, handlers: ChatReplyHandlers): Promise<boolean> {
  const appendText = (text: string) => {
    answer.content += text
    handlers.onAnswer()
  }
  const failReply = (cause: unknown) => {
    textSink.flush()
    if (handlers.onFailure) handlers.onFailure(cause)
    else answer.content = appendAnswerLine(answer.content, `Error: ${errorMessage(cause, "Stream failed")}`)
    handlers.onAnswer()
  }
  const textSink = (handlers.createTextSink ?? immediateTextSink)(appendText)
  let unresolvedReason = "Stream ended before the tool returned"
  let completed = false
  let isEndReported = false

  try {
    for (let attempt = 1; ; attempt++) {
      let received = false
      const pool = currentConnectionPool()
      try {
        const stream = createChatStream(request)
        handlers.onAbortable(stream.abort)
        for await (const event of stream) {
          received = true
          const decoded = decodeChatStreamEvent(event)
          if (!decoded) continue
          if (decoded.kind === "usage") {
            handlers.onUsage(decoded.usage)
            continue
          }
          if (decoded.kind === "done") {
            completed = true
            isEndReported = true
            await textSink.finish()
            break
          }
          if (decoded.kind === "token") {
            textSink.push(decoded.text)
            continue
          }
          if (decoded.kind === "error") {
            isEndReported = true
            unresolvedReason = decoded.message
            failReply(new Error(decoded.message))
            break
          }
          applyToolCallEvent(answer, decoded)
          handlers.onAnswer()
        }
        if (!isEndReported) handlers.onCutOff?.()
        break
      } catch (error) {
        // The transport has repeated an unanswered request already
        const isConnectionLost = error instanceof TypeError && !(error instanceof UnansweredRequestError)
        const isRetryable = isConnectionLost && !received && attempt < MAX_STREAM_ATTEMPTS
        if (!isRetryable) throw error
        leaveConnectionPool(pool)
      }
    }
  } catch (error) {
    unresolvedReason = isAbort(error) ? "Cancelled" : errorMessage(error, "Stream failed")
    if (!isAbort(error)) failReply(error)
  } finally {
    textSink.flush()
    settleRunningToolCalls(answer, unresolvedReason)
    handlers.onAnswer()
  }
  return completed
}

/** The chat as this client last read or saved it. */
export interface ChatBase { messages: Message[]; revision: string }

export interface ChatTarget { historyFile: string; projectSlug: string | null; chatId: string; title: string; usage?: Usage }

/** The stored chat was continued elsewhere and `messages` changes what was there: nothing was written. */
export class ChatContinuedElsewhere extends Error {
  constructor() {
    super("The chat was continued on another device, so this change was not saved")
    this.name = "ChatContinuedElsewhere"
  }
}

/** Compares role and content only. */
export function startsWithConversation(messages: Message[], start: Message[]): boolean {
  return start.every(({ role, content }, index) => messages[index]?.role === role && messages[index].content === content)
}

/** Compares role and content only. */
export function isSameConversation(left: Message[], right: Message[]): boolean {
  return left.length === right.length && startsWithConversation(left, right)
}

/** `messages`, made from `base`, as they are written over `stored`. Throws `ChatContinuedElsewhere` when they cannot be. */
function rebaseMessages(stored: Message[], base: Message[], messages: Message[]): Message[] {
  if (isSameConversation(stored, base)) return messages
  // An earlier save landed although every answer to it was lost: its turns are stored already, only the later ones are new
  const isPartlySaved = startsWithConversation(stored, base) && startsWithConversation(messages, stored)
  if (isPartlySaved) return messages
  const isContinuationOfBase = messages.length > base.length && startsWithConversation(messages, base)
  if (!isContinuationOfBase) throw new ChatContinuedElsewhere()
  return [...stored, ...messages.slice(base.length)]
}

/**
 * Save `messages`, which this client made from `base`. Resolves to what the file holds now, the next save's base.
 *
 * - Turns an earlier save of this client stored, its answer lost, are not added again
 * - Continued elsewhere: added messages go behind the stored ones, any other change rejects with `ChatContinuedElsewhere`
 * - Rejects with the read's `ApiError` when the file is gone, and with the last 412 when the chat keeps changing
 */
export async function saveOverBase(target: ChatTarget, base: ChatBase, messages: Message[]): Promise<ChatBase> {
  const { historyFile, projectSlug, chatId, title, usage } = target
  let next: ChatBase = { messages, revision: base.revision }
  for (let attempt = 1; ; attempt++) {
    try {
      const revision = await saveChat(historyFile, projectSlug, next.messages, { chatId, title, usage, expectedRevision: next.revision })
      return { messages: next.messages, revision }
    } catch (error) {
      const isStale = error instanceof ApiError && error.status === 412
      if (!isStale || attempt === MAX_SAVE_ATTEMPTS) throw error
    }
    const stored = await loadChatHistory(historyFile)
    // The transport repeats a save whose answer was lost: the refused write may be the one that is stored already
    const isAlreadySaved = isSameConversation(stored.messages, messages) || isSameConversation(stored.messages, next.messages)
    if (isAlreadySaved) return { messages: stored.messages, revision: stored.revision }
    next = { messages: rebaseMessages(stored.messages, base.messages, messages), revision: stored.revision }
  }
}

// The UI-free half of a chat turn, shared by the desktop chat (`features/chat/chatStore.ts`) and the phone's chat session
// (`features/mobile/chat`): the prior messages the model reads, one assistant reply streamed and folded into its message, and
// the save that keeps turns another device stored meanwhile.
// - The reply is mutated in place; callers publish copies on `onAnswer`
// - A stream that dies before its first event is sent again over a fresh connection pool, at most twice
// - Every exit settles the tool calls still running, so a saved chat never reloads a spinner
// - Only `saveOverBase` decides whether a chat was continued elsewhere
import {
  ApiError, applyChatStreamEvent, createChatStream, currentConnectionPool, decodeChatStreamEvent, leaveConnectionPool,
  loadChatHistory, saveChat, settleRunningToolCalls,
} from "@/lib/client"
import { answerText, appendAnswerLine } from "@/lib/answerSegments"
import { toolPayload } from "@/lib/toolCalls"
import type { ChatRequest, Message, ToolCallRecord, Usage } from "@/lib/domain/types"
import { errorMessage } from "@/lib/utils"

const MAX_STREAM_ATTEMPTS = 3
const MAX_SAVE_ATTEMPTS = 5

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

/** The source of the conversation's latest mind map, diagram and plot, by the call that drew it. */
function latestPictureSources(messages: Message[]): Map<ToolCallRecord, string> {
  const latestByFamily = new Map<string, [ToolCallRecord, string]>()
  for (const call of messages.flatMap((message) => message.tool_calls ?? [])) {
    const picture = pictureSource(call)
    if (picture) latestByFamily.set(picture.family, [call, picture.source])
  }
  return new Map(latestByFamily.values())
}

/**
 * The prior messages as the model reads them: hidden attachment text before user turns, answers without their reasoning,
 * the source of the latest mind map, diagram and plot after the turn that drew it. An answer of nothing but reasoning is
 * left out.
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

/** Takes the reply's text as it streams; the desktop paces it, by default it lands at once. */
export interface ReplyTextSink {
  push: (text: string) => void
  /** Hand over everything held now. */
  flush: () => void
  /** Resolves once everything held is handed over. */
  finish: () => Promise<void>
}

export interface ChatReplyHandlers {
  /** The answer changed in place. */
  onAnswer: () => void
  onUsage: (usage: Usage) => void
  /** The open stream's abort, once per connection attempt. */
  onAbortable: (abort: () => void) => void
  /** Wraps the step that appends text to the answer; absent: text is appended as it arrives. */
  createTextSink?: (append: (text: string) => void) => ReplyTextSink
}

function immediateTextSink(append: (text: string) => void): ReplyTextSink {
  return { push: append, flush: () => {}, finish: async () => {} }
}

function isAbort(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError"
}

/**
 * Stream the reply to `request` into `answer`. Resolves to whether the backend completed it (`done`).
 *
 * - An abort keeps what streamed; an error event or a transport failure is appended to the answer as its last text,
 *   also when the model was still reasoning
 */
export async function streamChatReply(request: ChatRequest, answer: Message, handlers: ChatReplyHandlers): Promise<boolean> {
  const appendText = (text: string) => {
    answer.content += text
    handlers.onAnswer()
  }
  const appendError = (message: string) => {
    textSink.flush()
    answer.content = appendAnswerLine(answer.content, `Error: ${message}`)
    handlers.onAnswer()
  }
  const textSink = (handlers.createTextSink ?? immediateTextSink)(appendText)
  let unresolvedReason = "Stream ended before the tool returned"
  let completed = false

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
            await textSink.finish()
            break
          }
          if (decoded.kind === "token") {
            textSink.push(decoded.text)
            continue
          }
          // An error event is the turn's last content: append it, then stop reading.
          if (decoded.kind === "error") {
            unresolvedReason = decoded.message
            appendError(decoded.message)
            break
          }
          applyChatStreamEvent(answer, decoded)
          handlers.onAnswer()
        }
        break
      } catch (error) {
        const isRetryable = !received && attempt < MAX_STREAM_ATTEMPTS && error instanceof TypeError
        if (!isRetryable) throw error
        leaveConnectionPool(pool)
      }
    }
  } catch (error) {
    // A transport failure also says so in the reply, or it would show an empty bubble.
    unresolvedReason = isAbort(error) ? "Cancelled" : errorMessage(error, "Stream failed")
    if (!isAbort(error)) appendError(unresolvedReason)
  } finally {
    textSink.flush()
    settleRunningToolCalls(answer, unresolvedReason)
    handlers.onAnswer()
  }
  return completed
}

/** The chat as this client last read or saved it. */
export interface ChatBase { messages: Message[]; revision: string }

/** Where and as what a chat is saved. */
export interface ChatTarget { historyFile: string; projectSlug: string | null; chatId: string; title: string; usage?: Usage }

/** The stored chat was continued elsewhere and `messages` changes what was there: nothing was written. */
export class ChatContinuedElsewhere extends Error {
  constructor() {
    super("The chat was continued on another device, so this change was not saved")
    this.name = "ChatContinuedElsewhere"
  }
}

/** Whether `messages` begins with the turns of `start`, by role and content. */
export function startsWithConversation(messages: Message[], start: Message[]): boolean {
  return start.every(({ role, content }, index) => messages[index]?.role === role && messages[index].content === content)
}

/** Whether both hold the same turns, by role and content. */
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

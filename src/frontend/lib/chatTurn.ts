// The UI-free half of a chat turn, shared by the desktop chat (`features/chat/chatStore.ts`) and the phone's chat session
// (`features/mobile/chat`): the prior messages the model reads, and one assistant reply streamed and folded into its message.
// - The reply is mutated in place; callers publish copies on `onAnswer`
// - A stream that dies before its first event is sent again over a fresh connection pool, at most twice
// - Every exit settles the tool calls still running, so a saved chat never reloads a spinner
import {
  applyChatStreamEvent, createChatStream, currentConnectionPool, decodeChatStreamEvent, leaveConnectionPool,
  settleRunningToolCalls,
} from "@/lib/client"
import { answerText } from "@/lib/answerSegments"
import { toolPayload } from "@/lib/toolCalls"
import type { ChatRequest, Message, ToolCallRecord, Usage } from "@/lib/domain/types"
import { errorMessage } from "@/lib/utils"

const MAX_STREAM_ATTEMPTS = 3

export type ChatHistoryEntry = { role: string; content: string }

/** The mind map the answer's first `mindmap` tool call returned, which the model reads back as part of the answer. */
function mindmapOutput(toolCalls: ToolCallRecord[] | undefined): string | null {
  for (const call of toolCalls ?? []) {
    const payload = toolPayload(call)
    if (payload.family === "mindmap") return payload.content
  }
  return null
}

/**
 * The prior messages as the model reads them: hidden attachment text before user turns, answers without their reasoning,
 * mind map output after assistant turns. An answer of nothing but reasoning is left out.
 */
export function buildHistory(messages: Message[]): ChatHistoryEntry[] {
  return messages
    .filter((message) => message.role === "user" || message.role === "assistant")
    .map((message) => {
      let content = message.role === "assistant" ? answerText(message.content) : message.content
      if (message.role === "user" && message.hiddenContent) content = message.hiddenContent + "\n\n" + content
      const mindmap = mindmapOutput(message.tool_calls)
      if (mindmap) content = [content, mindmap].filter(Boolean).join("\n\n")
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
 * - An abort keeps what streamed; an error event or a transport failure is appended to the answer as its last text
 */
export async function streamChatReply(request: ChatRequest, answer: Message, handlers: ChatReplyHandlers): Promise<boolean> {
  const appendText = (text: string) => {
    answer.content += text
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
          if (decoded.kind === "error") textSink.flush()
          applyChatStreamEvent(answer, decoded)
          handlers.onAnswer()
          // An error event is the turn's last content: append it, then stop reading.
          if (decoded.kind === "error") {
            unresolvedReason = decoded.message
            break
          }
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
    if (!isAbort(error)) {
      textSink.flush()
      applyChatStreamEvent(answer, { kind: "error", message: unresolvedReason })
    }
  } finally {
    textSink.flush()
    settleRunningToolCalls(answer, unresolvedReason)
    handlers.onAnswer()
  }
  return completed
}

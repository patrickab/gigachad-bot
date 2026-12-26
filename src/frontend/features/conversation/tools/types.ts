/** A tool call and its run as a tool row reads them: Pi's protocol shapes (`features/pi/types.ts` re-exports them), which the chat adapts its calls to. */
import type { NestedToolCall, ShortenedOutput } from "@/lib/domain/threads"

export interface TextContent { type: "text"; text: string }
export interface ImageContent { type: "image"; data: string; mimeType: string }
/** A tool-result image stored under the sha256 of its bytes. */
export interface MediaImage { type: "image"; mimeType: string; hash: string }
/** An image block of a tool result: a stored one, or inline base64 when genai-host could not store it. */
export type ToolImage = ImageContent | MediaImage

/** `nestedCalls`: the calls the tool made while it ran (a codemode script's), as the thread transcript carries them. */
export interface ToolCall { type: "toolCall"; id: string; name: string; arguments: Record<string, unknown>; nestedCalls?: readonly NestedToolCall[] }

/** Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events. */
export interface ToolRun {
  /** Latest partial result while running, the final result once ended. */
  result?: { content: (TextContent | ToolImage)[]; details?: unknown; shortened?: ShortenedOutput }
  isError: boolean
  running: boolean
  durationMs?: number
  /** ISO time the call began, while it runs: its time counts up from there. */
  startedAt?: string
}

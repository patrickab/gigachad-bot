// The engine-neutral thread model every agent view renders (contract thread-view): features import thread types from here,
// never harness-bridge's wire types directly. `transcript.ts` builds these from the wire items of `lib/domain/threads.ts`.
import type { ContextUsage, Json, SecretRequest, ThreadStatus } from "@/lib/domain/threads"

export type {
  Capability, ContextUsage, Cursor, Harness, Json, Model, ModelRef, OutgoingImage, SendMode, ThinkingLevel, ThreadCommand,
  ThreadId, ThreadSearchResult, ThreadStatus, ThreadSummary,
} from "@/lib/domain/threads"

/** An image a transcript item shows, `url` under `/api/threads`. */
export interface ThreadImage {
  url: string
  mimeType: string
}

export interface ToolResult {
  content: string
  isError: boolean
  images: ThreadImage[]
}

interface ItemBase {
  itemId: string
  checkpointId?: string
}

export type ThreadItem = ItemBase & (
  /** `contextLabels`: the labels of the context references stripped from `text`. */
  | { kind: "user"; text: string; images: ThreadImage[]; contextLabels: string[] }
  | { kind: "assistant"; text: string }
  | { kind: "reasoning"; text: string }
  /** `result` is absent until the tool's result arrives. */
  | { kind: "toolCall"; callId: string; toolName: string; args: Json; result?: ToolResult }
  /** `status` is null until a summary of the child thread is known. */
  | { kind: "subagent"; childThreadId?: string; label: string; status: ThreadStatus | null }
  | { kind: "notice"; level: "info" | "warning" | "error"; text: string }
  /** A harness-specific item passed through, e.g. Pi's `custom/<customType>` extension messages. */
  | { kind: "harness"; harness: string; type: string; payload: Json }
)

/** An open request for the user's answer; the engine sends secret requests so far. */
export type Dialog = { type: "secret"; request: SecretRequest }

export interface Transcript {
  /** Finished items, oldest first. */
  items: ThreadItem[]
  /** The assistant or reasoning item the running turn still writes, not in `items` yet. */
  streaming: ThreadItem | null
  status: ThreadStatus
  dialog: Dialog | null
}

/** The transcript plus the call bookkeeping that merges tool calls with their results. */
export interface ThreadState {
  transcript: Transcript
  contextUsage: ContextUsage | null
  /** Per `callId` the raw call and result seen so far: either may arrive or change first. */
  toolCalls: ReadonlyMap<string, ToolCallPair>
}

export interface ToolCallPair {
  call?: { id: string; name: string; input: Json }
  result?: { output: string; isError: boolean; images: ThreadImage[] }
}

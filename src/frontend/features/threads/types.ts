// The engine-neutral thread model every agent view renders (contract thread-view): features import thread types from here,
// never harness-bridge's wire types directly. `transcript.ts` builds these from the wire items of `lib/domain/threads.ts`.
import type { ContextUsage, Json, SecretRequest, ThreadImage, ThreadItem, ThreadStatus } from "@/lib/domain/threads"

export type {
  Capability, ContextUsage, Cursor, Harness, ImportedFrom, Json, Model, ModelRef, OutgoingImage, SendMode, ThinkingLevel, ThreadCommand,
  ThreadId, ThreadImage, ThreadItem, ThreadSearchResult, ThreadStatus, ThreadSummary, ToolResult,
} from "@/lib/domain/threads"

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

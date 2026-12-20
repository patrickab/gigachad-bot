// The engine-neutral thread model every agent view renders (contract thread-view): features import thread types from here,
// never harness-bridge's wire types directly. `transcript.ts` builds these from the wire items of `lib/domain/threads.ts`.
import type { Checkpoint, ContextUsage, DialogRequest, Json, SecretRequest, ThreadImage, ThreadItem, ThreadStatus, TurnId, UiPart } from "@/lib/domain/threads"

export type {
  Capability, Checkpoint, CheckpointId, ContextUsage, Cursor, Harness, HarnessUsage, ImportedFrom, Json, Model, ModelRef, OutgoingImage,
  SendMode, ThinkingLevel, ThreadCommand, ThreadId, ThreadImage, ThreadItem, ThreadSearchResult, ThreadStatus, ThreadSummary,
  ThreadUsage, ToolResult, UiPart, UsageMeter,
} from "@/lib/domain/threads"

/** An open request for the user's answer: a secret request or an extension dialog (select, confirm, input). */
export type Dialog = { type: "secret"; request: SecretRequest } | { type: "extension"; request: DialogRequest }

export interface Transcript {
  /** Finished items, oldest first, the thread's UI-only parts placed among them. */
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
  /** The thread's checkpoints, oldest first; they set the items' `checkpointId`. */
  checkpoints: Checkpoint[]
  /** Per `itemId` the engine turn the item belongs to. */
  itemTurns: ReadonlyMap<string, TurnId>
  /** Per `itemId` the ISO time of the engine item (a merged tool item: the call's); places time-ordered UI-only parts. */
  itemTimes: ReadonlyMap<string, string>
  /** The thread's UI-only parts, oldest first; `transcript.items` holds them as `uiPart` items. */
  uiParts: UiPart[]
}

export interface ToolCallPair {
  call?: { id: string; name: string; input: Json; turn: TurnId; at: string }
  result?: { output: string; isError: boolean; images: ThreadImage[] }
}

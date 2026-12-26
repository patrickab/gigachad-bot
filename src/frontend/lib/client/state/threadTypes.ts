// The engine-neutral thread model every agent view renders (contract thread-view): features import thread types from here,
// never harness-bridge's wire types directly. `transcript.ts` builds these from the wire items of `lib/domain/threads.ts`.
import type {
  Checkpoint, ContextUsage, DialogRequest, Json, PendingMessage, ThreadImage, ThreadActivity, ThreadItem, ThreadStatus, ToolStatusLine,
  TurnId, UiPart,
} from "@/lib/domain/threads"

export type {
  Capability, Checkpoint, CheckpointId, ContextBreakdown, ContextUsage, Cursor, Harness, ImportedFrom, Json, Model, ModelRef,
  NestedToolCall, NoticeAction, NoticeLevel, OutgoingImage, PendingMessage, SendMode, SkillSummary, TakenBackMessage, ThinkingLevel, ThreadActivity, ThreadCommand, ThreadContextFold, ThreadId, ThreadImage, ThreadItem,
  ThreadSearchResult, ThreadStatus, ThreadSummary, ThreadUsage, ToolResult, ToolStatusLine, TurnId, UiPart, UsageMeter,
} from "@/lib/domain/threads"

/** An open request for the user's answer: an extension dialog (select, confirm, input). */
export type Dialog = { type: "extension"; request: DialogRequest }

export interface Transcript {
  /** Finished items, oldest first, the thread's UI-only parts placed among them. */
  items: ThreadItem[]
  /** The assistant or reasoning item the running turn still writes, not in `items` yet. */
  streaming: ThreadItem | null
  status: ThreadStatus
  dialog: Dialog | null
}

/** What the loaded transcript leaves out at its start. */
export interface EarlierItems {
  /** The item id that reads the next older page. */
  before: string
  /** The tools used in the items left out. */
  toolNames: string[]
}

/** The transcript plus the call bookkeeping that merges tool calls with their results. */
export interface ThreadState {
  transcript: Transcript
  /** The older items not loaded yet, null once the transcript is whole. */
  earlier: EarlierItems | null
  contextUsage: ContextUsage | null
  /** Per `callId` (the agent's own calls and nested ones) the raw call, result and nested calls seen so far: any may arrive or change first. */
  toolCalls: ReadonlyMap<string, ToolCallPair>
  /** The thread's checkpoints, oldest first; they set the items' `checkpointId`. */
  checkpoints: Checkpoint[]
  /** Per `itemId` the engine turn the item belongs to. */
  itemTurns: ReadonlyMap<string, TurnId>
  /** Per `itemId` the ISO time of the engine item (a merged tool item: the call's); places time-ordered UI-only parts. */
  itemTimes: ReadonlyMap<string, string>
  /** The thread's UI-only parts, oldest first; `transcript.items` holds them as `uiPart` items, a `processExit` part inside its process's `contextInjected` item. */
  uiParts: UiPart[]
  /** Status line key -> text, from engine `status` items and tool-server lines; a cleared line is absent. */
  statusLines: Record<string, string>
  /** Per key the latest engine `status` item, `text` null once cleared; `statusLines` is derived from it and `toolStatusLines`. */
  engineStatusLines: ReadonlyMap<string, TimedStatusText>
  /** The tool-server status lines of the last `/tool-status` read. */
  toolStatusLines: ToolStatusLine[]
  /** Messages waiting for delivery, oldest first. */
  pending: PendingMessage[]
  /** What the running turn does right now, null when nothing or unknown. */
  activity: ThreadActivity | null
}

export interface TimedStatusText {
  text: string | null
  at: string
}

export interface ToolCallPair {
  /** `parentCallId`: set on a nested call, the call whose tool made it. */
  call?: { id: string; name: string; input: Json; turn: TurnId; at: string; parentCallId?: string }
  /** The output so far while the call runs. */
  liveOutput?: string
  /** When the running call began, from the live `activity`. */
  startedAt?: string
  result?: { output: string; outputChars?: number; isError: boolean; images: ThreadImage[]; diff?: string; card?: Json; durationMs?: number }
  /** The `callId`s of the calls this call's tool made, in the order their calls arrived (the engine sends them in start order). */
  nestedCallIds?: string[]
}

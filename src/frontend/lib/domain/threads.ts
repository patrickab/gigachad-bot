// Wire shapes of the agent-thread routes (`/api/threads`, contract threads-http-api).
// - Engine data is a hand-kept copy of harness-bridge's `src/contract.ts` (`/home/noob/git/harness-bridge/src/contract.ts`):
//   the frontend does not depend on that package, so a change there is copied here by hand
// - Copy differences, all forced by JSON: branded ids are plain strings, `Harness.capabilities` is an array, not a Set
// - `ThreadSummary`, `ModelRef` and the socket frames are gigachad's own shapes (contracts engine-client, threads-http-api)
// - `ThreadItem` is thread-view's engine-neutral item (re-exported by `features/threads/types.ts`); it lives here because
//   the legacy session route answers it directly (contract legacy-session-transcript)

export type HarnessId = string
export type ModelId = string
export type ThreadId = string
export type TurnId = string
export type CheckpointId = string
export type ImageId = string
/** Opaque resume point of an event stream: subscribing with it replays every event after it. */
export type Cursor = string

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json }

export type Capability =
  | "steer"
  | "queue"
  | "search"
  | "archive"
  | "pin"
  | "importSessions"
  | "checkpoints"
  | "fork"
  | "contextInjection"
  | "contextUsage"
  | "usage"
  | "browser"
  | "secrets"
  | "diffs"
  | "images"
  | "subagents"
  | "structuredOutput"

export type ThinkingLevel = "off" | "minimal" | "low" | "medium" | "high" | "xhigh"

export interface Model {
  id: ModelId
  label: string
  contextWindow: number | null
  thinkingLevels: ThinkingLevel[]
}

/** An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI. */
export interface Harness {
  id: HarnessId
  label: string
  capabilities: Capability[]
  models: Model[]
  /** gigachad's addition: false when the harness cannot start threads now, `unavailableReason` says why. */
  available?: boolean
  unavailableReason?: string | null
}

/** harness-bridge's session as it arrives in `session.updated` events; lists and headers use `ThreadSummary`. */
export interface SessionSummary {
  id: ThreadId
  harness: HarnessId
  model: ModelId
  workspace: string
  title: string
  createdAt: string
  updatedAt: string
  status: "idle" | "running" | "failed"
  archived: boolean
  pinned: boolean
  /** Set for a subagent or a fork. */
  parent?: ThreadId
}

export interface TurnUsage {
  inputTokens: number
  outputTokens: number
  cacheReadTokens: number
  cacheWriteTokens: number
  costUsd: number | null
}

export type TurnResult =
  | { status: "completed"; output?: Json; usage: TurnUsage | null }
  | { status: "interrupted" }
  | { status: "failed"; reason: "error" | "output_invalid" | "output_missing"; message: string }

export interface ImageRef {
  id: ImageId
  mimeType: string
}

export type TranscriptItem = { id: string; turn: TurnId; at: string } & (
  | { type: "user"; content: ({ type: "text"; text: string } | { type: "image"; image: ImageRef })[] }
  | { type: "assistant"; text: string }
  | { type: "reasoning"; text: string }
  | { type: "tool_call"; callId: string; name: string; input: Json }
  | { type: "tool_result"; callId: string; output: string; isError: boolean; images?: ImageRef[] }
  | { type: "subagent"; session: ThreadId; title: string }
  | { type: "native"; harness: HarnessId; kind: string; data: Json }
)

export interface ContextUsage {
  usedTokens: number
  windowTokens: number | null
}

/** The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. */
export interface Checkpoint {
  id: CheckpointId
  turn: TurnId
  at: string
}

/** The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null when the harness reports none. */
export interface ThreadUsage {
  inputTokens: number
  outputTokens: number
  cacheReadTokens: number
  cacheWriteTokens: number
  costUsd: number | null
}

/** One quota meter of a harness; `resetsAt` is an ISO time. */
export interface UsageMeter {
  label: string
  usedFraction: number
  resetsAt: string | null
}

export interface HarnessUsage {
  harness: string
  meters: UsageMeter[]
}

export interface SecretRequest {
  requestId: string
  session: ThreadId
  name: string
  description: string
}

/** `kind` input covers Pi's editor dialog too (`multiline`). */
export type DialogRequest = {
  requestId: string
  session: ThreadId
  title: string
  message: string | null
  timeoutMs: number | null
} & (
  | { kind: "select"; options: string[] }
  | { kind: "confirm" }
  | { kind: "input"; placeholder: string | null; prefill: string | null; multiline: boolean }
)

export type EngineEvent = { cursor: Cursor; session: ThreadId; at: string } & (
  | { type: "session.updated"; summary: SessionSummary }
  | { type: "item.added" | "item.updated"; item: TranscriptItem }
  | { type: "turn.started"; turn: TurnId }
  | { type: "turn.ended"; turn: TurnId; result: TurnResult }
  | { type: "context.usage"; usage: ContextUsage }
  | { type: "secret.requested"; request: SecretRequest }
  | { type: "dialog.requested"; request: DialogRequest }
  | { type: "dialog.ended"; requestId: string; outcome: "answered" | "cancelled" | "timed_out" }
)

/** The model a thread runs: harness, model id and thinking level. */
export interface ModelRef {
  harness: HarnessId
  model: ModelId
  thinking: string | null
}

/** `waiting`: a dialog or secret request is open. */
export type ThreadStatus = "idle" | "running" | "failed" | "waiting"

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
  /** The checkpoint of the item's turn: rewinding to it keeps the item. Absent while the turn has none. */
  checkpointId?: string
}

/** The engine-neutral transcript item every agent view renders (contract thread-view). */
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
  /** Output a tool published for people only (`UiPart`), shown after its tool call, else at its time. */
  | { kind: "uiPart"; tool: string; toolCallId: string | null; at: string; content: Json }
)

/** Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread"). */
export interface UiPart {
  callId: string
  tool: string
  /** The harness tool call it belongs to, null for output published after its call returned. */
  toolCallId: string | null
  /** ISO time. */
  at: string
  content: Json
}

export interface ThreadSummary {
  threadId: ThreadId
  title: string | null
  cwd: string
  harness: HarnessId
  model: ModelRef
  /** The role file the thread runs as, null for a plain coding thread. */
  role: string | null
  createdAt: string
  updatedAt: string
  status: ThreadStatus
  archived: boolean
  pinned: boolean
  parentThreadId: ThreadId | null
  /** Set for a thread made from an old Pi or OMP session (contract imported-threads); its old history comes from `/history`. */
  imported: ImportedFrom | null
}

export interface ImportedFrom {
  source: "pi" | "omp"
  /** The original session file, absolute. */
  path: string
  /** False for a read-only thread: the engine refused the session, so no engine action works on it. */
  continuable: boolean
}

/** An interactive Pi or OMP session file not imported yet (contract pi-tab-threads); `importSession` makes it a thread. */
export interface ImportableSession {
  sessionId: string
  source: "pi" | "omp"
  cwd: string
  /** Empty when the file names none. */
  title: string
  /** ISO time of the file's last change. */
  updatedAt: string
  archived: boolean
}

export interface ThreadSearchResult {
  threadId: ThreadId
  hits: { itemId: string; ordinal: number; snippet: string }[]
}

/** A harness command (Pi `/compact`, extension commands). */
export interface ThreadCommand {
  name: string
  description: string
  source: string
}

/** `prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end. */
export type SendMode = "prompt" | "steer" | "followUp"

/** An image the user attaches to a message, its bytes base64-encoded. */
export interface OutgoingImage {
  mimeType: string
  data: string
}

export type ThreadClientFrame =
  | { type: "subscribe"; threadId: ThreadId; cursor?: Cursor }
  | { type: "unsubscribe"; threadId: ThreadId }

export type ThreadServerFrame =
  | { type: "event"; threadId: ThreadId; event: EngineEvent }
  /** The cursor expired: read `items` again and subscribe without a cursor. */
  | { type: "resync"; threadId: ThreadId }
  /** A subscribe was refused: 404 not owned or unknown, 503 engine down. */
  | { type: "error"; threadId: ThreadId; status: number; message: string }
  /** Summaries of these threads changed: lists read `GET /api/threads` again. */
  | { type: "threads_changed"; threadIds: ThreadId[] }
  /** The thread's open secret requests changed: read `GET /{id}/secrets` again. */
  | { type: "secrets_changed"; threadId: ThreadId }
  /** The thread's UI-only parts changed: read `GET /{id}/ui-parts` again. */
  | { type: "ui_parts_changed"; threadId: ThreadId }

/** A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the engine's). */
export interface OpenSecretRequest {
  requestId: string
  name: string
  purpose: string
  /** ISO time. */
  createdAt: string
}

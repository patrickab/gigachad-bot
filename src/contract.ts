// The engine contract: every type a consumer or adapter of harness-bridge compiles against, plus EngineError.
// Provides: the `Engine` interface and its data types, written as plan t3-engine's engine-contract states them.
// Invariants: types and EngineError only; nothing engine-specific (no t3 type) ever appears here.
// Ids are branded strings: a consumer gets them from the engine, or makes one from a string only by a cast.

declare const brand: unique symbol;
type Brand<Name extends string> = string & { readonly [brand]: Name };

export type HarnessId = Brand<"HarnessId">;
export type ModelId = Brand<"ModelId">;
export type SessionId = Brand<"SessionId">;
export type TurnId = Brand<"TurnId">;
export type CheckpointId = Brand<"CheckpointId">;
export type ImageId = Brand<"ImageId">;
export type Cursor = Brand<"Cursor">;

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
export type JsonSchema = { [key: string]: Json };
export type Page<T> = { items: T[]; nextCursor: Cursor | null };

export type ErrorCode =
  | "unsupported"
  | "not_found"
  | "invalid_input"
  | "unauthorized"
  | "unavailable"
  | "conflict"
  | "cursor_expired";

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
  | "structuredOutput";

/** A top-level field of an agent definition that a harness cannot apply. */
export type UnappliedDefinitionField = {
  /** A top-level key of `AgentDefinition`, e.g. `tools` or `extras`. */
  field: string;
  harness: HarnessId;
};

/**
 * The only error an engine operation rejects with. An `unsupported` one carries either `capability` (an operation
 * the engine or harness lacks) or `field` and `harness` (a definition field that harness cannot apply).
 */
export class EngineError extends Error {
  override readonly name = "EngineError";
  readonly field?: string;
  readonly harness?: HarnessId;

  constructor(
    readonly code: ErrorCode,
    message: string,
    readonly capability?: Capability,
    unappliedField?: UnappliedDefinitionField,
  ) {
    super(message);
    this.field = unappliedField?.field;
    this.harness = unappliedField?.harness;
  }
}

export type ThinkingLevel = "off" | "minimal" | "low" | "medium" | "high" | "xhigh";

export type Model = { id: ModelId; label: string; contextWindow: number | null; thinkingLevels: ThinkingLevel[] };
export type Harness = { id: HarnessId; label: string; capabilities: ReadonlySet<Capability>; models: Model[] };
export type UsageMeter = { label: string; usedFraction: number; resetsAt: string | null };

export type BuiltinTool = "read" | "write" | "edit" | "bash" | "grep" | "find" | "ls" | "web_fetch" | "web_search";
export type McpServer = { name: string } & (
  | { command: string; args: string[]; env?: Record<string, string> }
  | { url: string; headers?: Record<string, string> }
);
export type AgentDefinition = {
  systemPrompt: string;
  tools: BuiltinTool[];
  mcpServers: McpServer[];
  /** `path`: absolute directory holding SKILL.md */
  skills: { name: string; path: string }[];
  /** Absolute paths, loaded as context. */
  contextFiles: { path: string }[];
  /** Passed through to the harness unread by the bridge. */
  extras?: Json;
};

export type SessionSummary = {
  id: SessionId;
  harness: HarnessId;
  model: ModelId;
  /** The path given at creation, verbatim. */
  workspace: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  status: "idle" | "running" | "failed";
  archived: boolean;
  pinned: boolean;
  /** Set for a subagent or a fork. */
  parent?: SessionId;
};
export type SearchMatch = { session: SessionId; snippet: string; item?: string };

export type UserContent = { type: "text"; text: string } | { type: "image"; mimeType: string; data: Uint8Array };
export type ContextBlock = { label: string; text: string };

export type TurnUsage = {
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
  costUsd: number | null;
};
export type TurnResult =
  | { status: "completed"; output?: Json; usage: TurnUsage | null }
  | { status: "interrupted" }
  | { status: "failed"; reason: "error" | "output_invalid" | "output_missing"; message: string };

export type ImageRef = { id: ImageId; mimeType: string };
export type TranscriptItem = { id: string; turn: TurnId; at: string } & (
  | { type: "user"; content: ({ type: "text"; text: string } | { type: "image"; image: ImageRef })[] }
  | { type: "assistant"; text: string }
  | { type: "reasoning"; text: string }
  | { type: "tool_call"; callId: string; name: string; input: Json }
  | { type: "tool_result"; callId: string; output: string; isError: boolean; images?: ImageRef[] }
  | { type: "subagent"; session: SessionId; title: string }
  | { type: "native"; harness: HarnessId; kind: string; data: Json }
);

export type ContextUsage = { usedTokens: number; windowTokens: number | null };
export type Checkpoint = { id: CheckpointId; turn: TurnId; at: string };
export type FileDiff = {
  path: string;
  oldPath?: string;
  status: "added" | "modified" | "deleted" | "renamed";
  /** Unified diff. */
  patch: string;
};
export type SecretRequest = { requestId: string; session: SessionId; name: string; description: string };

export type EngineEvent = { cursor: Cursor; session: SessionId; at: string } & (
  | { type: "session.updated"; summary: SessionSummary }
  | { type: "item.added" | "item.updated"; item: TranscriptItem }
  | { type: "turn.started"; turn: TurnId }
  | { type: "turn.ended"; turn: TurnId; result: TurnResult }
  | { type: "context.usage"; usage: ContextUsage }
  | { type: "secret.requested"; request: SecretRequest }
);

export interface Engine {
  readonly capabilities: ReadonlySet<Capability>;
  harnesses(): Promise<Harness[]>;
  usage(harness: HarnessId): Promise<UsageMeter[]>;
  createSession(input: {
    agent: AgentDefinition;
    harness: HarnessId;
    model: ModelId;
    thinking?: ThinkingLevel;
    workspace: string;
    title?: string;
  }): Promise<SessionSummary>;
  getSession(id: SessionId): Promise<SessionSummary>;
  list(opts?: {
    workspace?: string;
    archived?: boolean;
    pinned?: boolean;
    cursor?: Cursor;
    limit?: number;
  }): Promise<Page<SessionSummary>>;
  search(query: string, opts?: { workspace?: string; limit?: number }): Promise<SearchMatch[]>;
  archive(id: SessionId, archived: boolean): Promise<void>;
  pin(id: SessionId, pinned: boolean): Promise<void>;
  /**
   * Continues the native session file at `path` as an idle session on `harness`, on a copy of the engine's own.
   * Idempotent per resolved `path`: while its first session exists, a repeat answers it and leaves out `agent`.
   */
  importNative(input: { harness: HarnessId; path: string; agent?: AgentDefinition }): Promise<SessionSummary>;
  send(
    id: SessionId,
    input: {
      message: UserContent[];
      delivery?: "send" | "steer" | "queue";
      context?: ContextBlock[];
      outputSchema?: JsonSchema;
    },
  ): Promise<TurnId>;
  interrupt(id: SessionId): Promise<void>;
  awaitTurn(turn: TurnId): Promise<TurnResult>;
  events(scope: { session: SessionId } | { all: true }, from?: Cursor): AsyncIterable<EngineEvent>;
  transcript(id: SessionId, opts?: { cursor?: Cursor; limit?: number }): Promise<Page<TranscriptItem>>;
  image(id: ImageId): Promise<Uint8Array>;
  contextUsage(id: SessionId): Promise<ContextUsage>;
  checkpoints(id: SessionId): Promise<Checkpoint[]>;
  rewind(id: SessionId, checkpoint: CheckpointId): Promise<void>;
  fork(id: SessionId, checkpoint?: CheckpointId): Promise<SessionSummary>;
  diff(id: SessionId, range?: { from?: CheckpointId; to?: CheckpointId }): Promise<FileDiff[]>;
  browser(id: SessionId): Promise<{ streamUrl: string }>;
  answerSecret(requestId: string, answer: { value: string } | { declined: true }): Promise<void>;
  close(): Promise<void>;
}

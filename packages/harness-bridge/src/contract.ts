// The engine contract: every type a consumer or adapter of harness-bridge compiles against, plus EngineError.
// Provides: the `Engine` interface and its data types.
// Also provides `PiExtras` (the `extras` a Pi harness reads) and the one home of the rules for its agent dir paths,
// shared by the role loader and the adapters: `agentDirEntryIssue` (linked `agentDirEntries`), `agentDirFileIssue`
// (copied `agentDirFiles` keys, role `agentDirCopies`) and `overlappingAgentDirEntry` (a copy must not touch a link).
// Invariants: types, EngineError and those pure validators only; nothing engine-specific appears here.
// Ids are branded strings: a consumer gets them from the engine, or makes one from a string only by a cast.

import type { ConnectorSignIn } from "./connectors/connector";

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
/**
 * Where a page of a listing starts: at the first entry, after a returned `cursor`, or after the first `skip` entries
 * (none are left when the listing holds no more). `nextCursor` goes on from the page's end in each case. `cursor` and
 * `skip` together, or a `skip` that is no whole number of 0 or more, reject `invalid_input`.
 */
export type PageOptions = { cursor?: Cursor; skip?: number; limit?: number };

export type ErrorCode =
  | "unsupported"
  | "not_found"
  | "invalid_input"
  | "unauthorized"
  | "unavailable"
  /** The running service is an older version lacking the operation; it is replaced once it runs no turn, so repeat the call. */
  | "outdated"
  | "conflict"
  | "cursor_expired";

export type Capability =
  | "steer"
  | "queue"
  | "search"
  | "archive"
  | "pin"
  /** Sessions can be hidden: `visibility` of `createSession`, `fork` and `list`, and `setVisibility`. */
  | "visibility"
  | "rename"
  | "checkpoints"
  /** `rewind` and `removeTurn` restore the workspace files too (`restoreFiles`); without it they rewind the conversation only. */
  | "fileRestore"
  | "fork"
  | "contextUsage"
  | "images"
  | "structuredOutput"
  | "btw"
  | "handoff"
  | "modelSwitch"
  | "commands"
  | "dialogs"
  | "delete"
  /** The harness emits `status` and `notice` items itself. */
  | "statusItems"
  /** The harness folds ranges of its conversation into summaries, each reported as a `context_folded` item. */
  | "contextFold"
  /** The harness prunes tool outputs from its context, each reported as a `context_pruned` item. */
  | "contextPrune"
  /** Every gated tool call of a hooked session reaches `RunHooks.beforeTool` before it runs. */
  | "toolHooks"
  /** `injectContext` works on the harness's sessions. */
  | "injectContext"
  /** `injectContext` with `react: false` adds context to an idle session without starting a turn. */
  | "idleContext"
  /** The session's event stream carries the live events: `activity` and `tool.output`. */
  | "liveProgress"
  /** `modelRequests` and the `model.request` events. */
  | "modelRequests"
  /** `resourceUsage`. */
  | "resourceUsage"
  /** `RunHooks.afterStep`. */
  | "stepHooks"
  /** `AgentDefinition.toolLimit`. */
  | "toolLimit";

/** A top-level field of an agent definition that a harness cannot apply. */
export type UnappliedDefinitionField = {
  /** A top-level key of `AgentDefinition`, e.g. `tools` or `extras`. */
  field: string;
  harness: HarnessId;
};

/** The `extras` value a Pi harness (`pi-bare`) reads. */
export type PiExtras = {
  /** Absolute paths of Pi extensions, in load order. */
  extensions: string[];
  /** An extension command sent as `/<idleCommand>` to an idle session. */
  idleCommand?: string;
  /**
   * Entries of the user's Pi agent dir (`~/.pi/agent`) linked into the thread's agent dir, for large or live
   * directories that must be shared; relative, no `..`, never `settings.json`.
   */
  agentDirEntries?: string[];
  /**
   * Files written as regular files into the thread's own agent dir at every open; key: path relative to the agent dir,
   * value: the file's full UTF-8 content. Snapshots taken at session start by the caller: a thread's writes to them
   * never reach the user's Pi agent dir. Keys follow `agentDirFileIssue` and must not overlap `agentDirEntries`.
   */
  agentDirFiles?: { [relativePath: string]: string };
  /** Keys copied from the user's Pi `settings.json` into the thread's own settings. */
  settingsKeys?: string[];
  /** Turns Pi's built-in codemode tool on for the session. Default: off. */
  codemode?: boolean;
  /**
   * systemd user slice (`a-b.slice`) the session's Pi process runs in, with all it starts. Where the engine starts no
   * scope for a process, it is ignored. Default: the slice of the engine's service.
   */
  slice?: string;
};

/** Top-level agent dir files a thread's harness owns itself: never copied in from the caller. */
const RESERVED_AGENT_DIR_FILES = ["auth.json", "models.json", "models-store.json", "mcp.json", "settings.json"];

/** The segments of an agent dir path, with empty and `.` segments dropped. */
function agentDirSegments(path: string): string[] {
  return path.split("/").filter((segment) => segment !== "" && segment !== ".");
}

/** Why `path` is no path inside the agent dir, or `null` when it is one. */
function agentDirPathIssue(path: string): string | null {
  if (path.startsWith("/") || path.startsWith("~")) return "must be relative to the agent dir";
  const segments = agentDirSegments(path);
  if (segments.length === 0) return "must name an entry inside the agent dir";
  if (segments.includes("..")) return 'must not contain ".."';
  return null;
}

/** The top-level name `path` refers to, or `null` when it lies in a subdirectory. */
function topLevelName(path: string): string | null {
  const segments = agentDirSegments(path);
  return segments.length === 1 ? segments[0] : null;
}

/** Why `entry` is no valid `PiExtras.agentDirEntries` entry, or `null` when it is valid. */
export function agentDirEntryIssue(entry: string): string | null {
  const pathIssue = agentDirPathIssue(entry);
  if (pathIssue !== null) return pathIssue;
  if (topLevelName(entry) === "settings.json") return "must not be settings.json";
  return null;
}

/** Why `path` is no valid `PiExtras.agentDirFiles` key (and no valid `agentDirCopies` entry), or `null` when it is valid. */
export function agentDirFileIssue(path: string): string | null {
  const pathIssue = agentDirPathIssue(path);
  if (pathIssue !== null) return pathIssue;
  const name = topLevelName(path);
  if (name !== null && RESERVED_AGENT_DIR_FILES.includes(name)) return `must not be ${name}`;
  return null;
}

/** The first of `entries` (an `agentDirEntries` list) that `path` equals, lies under or contains, or `null` when none does. */
export function overlappingAgentDirEntry(path: string, entries: string[]): string | null {
  const pathSegments = agentDirSegments(path);
  const isSegmentPrefix = (prefix: string[], segments: string[]): boolean =>
    prefix.length <= segments.length && prefix.every((segment, index) => segment === segments[index]);
  const overlaps = (entry: string): boolean => {
    const entrySegments = agentDirSegments(entry);
    return isSegmentPrefix(entrySegments, pathSegments) || isSegmentPrefix(pathSegments, entrySegments);
  };
  return entries.find(overlaps) ?? null;
}

/**
 * Why an operation refused with `conflict`, where the operation names one. `open_elsewhere`: the session has a writer
 * outside the engine.
 */
export type ConflictReason = "running" | "diverged" | "open_elsewhere";

/**
 * The only error an engine operation rejects with. An `unsupported` one carries either `capability` (an operation
 * the engine or harness lacks) or `field` and `harness` (a definition field that harness cannot apply). A `conflict`
 * one may carry `conflict`, where the operation names a reason.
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
    readonly conflict?: ConflictReason,
  ) {
    super(message);
    this.field = unappliedField?.field;
    this.harness = unappliedField?.harness;
  }
}

export type ThinkingLevel = "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";

export type Model = { id: ModelId; label: string; contextWindow: number | null; thinkingLevels: ThinkingLevel[] };
export type Harness = { id: HarnessId; label: string; capabilities: ReadonlySet<Capability>; models: Model[] };

/** `browser`: a browser the engine itself gives the session's agent, not a tool of the harness. */
export type BuiltinTool =
  | "read"
  | "write"
  | "edit"
  | "bash"
  | "grep"
  | "find"
  | "ls"
  | "web_fetch"
  | "web_search"
  | "browser";
export type McpServer = {
  name: string;
  /** Only these of the server's tools reach the agent, by their own MCP names; absent: all. */
  tools?: string[];
  /** One sentence of what the server offers; the model reads it to decide whether to look for its tools. */
  description?: string;
  /** Its tools are found when needed instead of being declared from the start. */
  isOnDemand?: boolean;
  /** The harness adds the login it keeps for this name and connection. Never a secret. */
  signIn?: Exclude<ConnectorSignIn, { type: "none" }>;
} & (
  | { command: string; args: string[]; env?: Record<string, string> }
  | { url: string; headers?: Record<string, string> }
);
export type AgentDefinition = {
  systemPrompt: string;
  tools: BuiltinTool[];
  mcpServers: McpServer[];
  /** `path`: absolute directory holding SKILL.md */
  skills: { name: string; path: string }[];
  /**
   * Absolute paths, loaded as context. Every adapter puts one block per file, in order, after the system prompt
   * (blank line between blocks), the path XML-escaped (`&` `"` `<`) and the content verbatim:
   * `<project_instructions path="<path>">\n<content>\n</project_instructions>`.
   * A file that cannot be read fails the session start.
   */
  contextFiles: { path: string }[];
  /** Harness-specific extras: a Pi harness (`pi-bare`) reads `PiExtras`; other harnesses take none. */
  extras?: Json;
  /**
   * Which of the tools the session would have (built in, of MCP servers, of the extras) its agent gets. Names as
   * `tool_call` items carry them. Absent: all of them. A name no tool has is ignored.
   * - A tool outside the limit is not declared to the model and cannot be called, from a script of another tool either
   * - `setAgent` and `fork` carry it like every other field of the definition
   * - Capability `toolLimit`. An engine service too old to know the field rejects `outdated`
   */
  toolLimit?: { only: string[] } | { except: string[] };
};

/**
 * Whether a consumer shows the session among the user's own: `hidden` is for one a program runs for itself, e.g. a
 * subagent. It says neither why nor for whom, and guards nothing: every operation works on a hidden session by its id.
 */
export type SessionVisibility = "listed" | "hidden";

export type SessionSummary = {
  id: SessionId;
  harness: HarnessId;
  model: ModelId;
  /** The level the next turn runs with; `null` when the harness has no thinking levels. */
  thinking: ThinkingLevel | null;
  /** The path given at creation or by the last `moveSession`, verbatim. */
  workspace: string;
  /** Whether the session's processes see `workspace` read-only (`moveSession` with `readOnly`). */
  isReadOnly: boolean;
  /** Non-empty once the session has run a turn. */
  title: string;
  /** `createdAt` / `updatedAt`: ISO 8601 in UTC, as `Date.prototype.toISOString` writes it. */
  createdAt: string;
  updatedAt: string;
  status: "idle" | "running" | "failed";
  archived: boolean;
  pinned: boolean;
  /**
   * `listed` unless the session was created, forked or set `hidden`. A summary of an older service, also one in an event
   * it stored, lacks it and means `listed`: compare with `hidden`.
   */
  visibility: SessionVisibility;
  /** Set for a subagent or a fork. */
  parent?: SessionId;
  /**
   * The harness's own id of the session, as its CLI and its tools name it (Pi: the session id, never the file path;
   * Claude: the session id). It may differ from `id`. Absent until the harness has started the session; a
   * `session.updated` announces it, and its change when the harness moves the session to a new id (a rewind may).
   */
  harnessSessionId?: string;
};
export type SearchMatch = { session: SessionId; snippet: string; item?: string };

export type UserContent = { type: "text"; text: string } | { type: "image"; mimeType: string; data: Uint8Array };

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

/** `text` is the whole answer, `output` its JSON value when a schema was given. `usage` is in no turn's or session's usage. */
export type BtwResult =
  | { status: "completed"; text: string; output?: Json; usage: TurnUsage }
  | {
      status: "failed";
      /** `tool_call`: the model called a tool instead of answering; it never ran. */
      reason: "error" | "tool_call" | "output_invalid" | "output_missing";
      message: string;
      usage: TurnUsage | null;
    };

/** `output` is valid against the asked schema. `usage` is in no turn's or session's usage. */
export type HandoffResult = { status: "completed"; output: Json; usage: TurnUsage } | Extract<BtwResult, { status: "failed" }>;

/** Who set a status line or raised a notice. */
export type ItemOrigin = { kind: "harness" } | { kind: "toolServer"; server: string };

/** `text: null`: the line with this `key` (per origin) is cleared. */
export type StatusLine = { origin: ItemOrigin; key: string; text: string | null };

export type NoticeAction = { label: string } & (
  /** Run with `Engine.runCommand`. */
  | { kind: "command"; name: string; args?: string }
  | { kind: "url"; url: string }
);
export type Notice = { origin: ItemOrigin; level: "info" | "warning" | "error"; text: string; action?: NoticeAction };

/**
 * A message sent with delivery `steer` or `queue` that the harness has not read yet. `queue` = follow-up.
 * Until the agent takes it, it can be taken back (`takeBackPending`) and a follow-up made a steer (`steerPending`).
 */
export type PendingMessage = { id: string; delivery: "steer" | "queue"; text: string; at: string };

/** What a running session does right now; `since` is when it began. */
export type SessionActivity = { since: string } & (
  /** The model was asked and has not answered yet. */
  | { kind: "waiting" }
  | { kind: "thinking" }
  | { kind: "writing" }
  /** The model writes the input of a call of tool `name`. */
  | { kind: "calling"; name: string }
  /** The calls running, oldest first; same `callId` as their `tool_call` items. `startedAt`: when each began, by `callId`. */
  | { kind: "tools"; callIds: string[]; startedAt: Record<string, string> }
  /** The provider failed; the harness asks it again at `retryAt`. */
  | { kind: "retrying"; attempt: number; maxAttempts: number; retryAt: string; error: string }
  | { kind: "compacting" }
);

/** Who injected a context: a background process the consumer runs, a tool of a tool server, or the consumer itself. */
export type InjectionSource =
  | { kind: "process"; name: string }
  | { kind: "toolServer"; server: string }
  | { kind: "consumer"; name: string };

/** How the user should read the injection's summary. */
export type InjectionOutcome = "info" | "success" | "warning" | "error";

/** A text for the session's agent that did not come from the user, with a one-line summary for the user. */
export type InjectedContext = {
  /** What the agent gets, verbatim. Non-empty. */
  text: string;
  /** One line for the user: non-empty, no line break. */
  summary: string;
  outcome: InjectionOutcome;
  source: InjectionSource;
  /** Whether the agent has to react: on an idle session `true` starts a turn, `false` never does. */
  react: boolean;
  /**
   * The consumer's own id of this injection, unique in the session: makes giving it repeatable (see
   * `Engine.injectContext`). Non-empty.
   */
  key?: string;
};

/** `turn`: the one the first `sendOnce` with the key started. `isRepeat`: this call added and started nothing. */
export type SendOnceResult = { turn: TurnId; isRepeat: boolean };

/** Where an injection went. */
export type InjectResult =
  /** Added between the steps of the running turn `turn`. */
  | { into: "running"; turn: TurnId }
  /** The session was idle and `react` was true: `turn` started with it. */
  | { into: "started"; turn: TurnId }
  /** The session was idle and `react` was false: added to its conversation, no turn (capability `idleContext`). */
  | { into: "idle" }
  /** The session's conversation already held an injection with this `key`; nothing was added. */
  | { into: "held" };

export type TokenCount = { tokens: number; estimated: boolean };
/** One named row inside a part (a tool, a skill). */
export type NamedTokenCount = { name: string } & TokenCount;
/**
 * Detail fields (`tools` rows, `skills`, `conversationParts`, `compactionReserveTokens`) are optional and present
 * wherever the engine has the data, for every harness alike. Rows of a part sum to at most that part's `tokens`.
 */
export type ContextBreakdown = {
  /** `ContextUsage.usedTokens` at the time of the call. */
  usedTokens: number;
  windowTokens: number | null;
  /** Includes the skills' tokens (`skills` is its detail, not a further part). */
  systemPrompt: TokenCount;
  /** In `AgentDefinition.contextFiles` order. */
  contextFiles: ({ path: string } & TokenCount)[];
  /**
   * `tools`: one row per built-in tool, largest first; detail of this part's `tokens`. Rows the engine estimates are
   * named by the definition's `BuiltinTool` ids; rows the harness reports carry the harness's own names.
   */
  builtinTools: TokenCount & { tools?: NamedTokenCount[] };
  /**
   * One per server of the definition, its tools grouped under it. `tools`: one row per tool of the server (`name` as
   * the server lists it, without any harness prefix), largest first; detail of the entry's `tokens`.
   */
  mcpServers: ({ name: string; tools?: NamedTokenCount[] } & TokenCount)[];
  /** `usedTokens` minus all other parts, floored at 0. */
  conversation: TokenCount;
  /** One row per skill, largest first; their tokens are inside `systemPrompt.tokens`. */
  skills?: NamedTokenCount[];
  /** What the conversation consists of. Counted on its own: the rows need not sum to `conversation.tokens`. */
  conversationParts?: {
    user: TokenCount;
    assistant: TokenCount;
    thinking: TokenCount;
    toolCalls: TokenCount;
    toolResults: TokenCount;
    /** Conversation content the harness reports outside the five (summaries, custom messages); absent when it reports none. */
    other?: TokenCount;
  };
  /** Tokens of the window the harness keeps free before it compacts on its own; absent when unknown or auto-compaction is off. */
  compactionReserveTokens?: number;
};

/** One fold: `from` / `to` are transcript item ids, an inclusive range. */
export type ContextFold = {
  from: string;
  to: string;
  summary: string;
  freedTokens: number | null;
  /** True when `freedTokens` is converted from another unit (characters), not counted by the harness. */
  freedTokensEstimated?: boolean;
  title?: string;
  /** Decisions and user constraints the fold keeps verbatim, oldest first. */
  ledger?: string[];
  /**
   * The earlier folds this fold covers (an epoch), oldest first, each with its own detail; absent when it covers none.
   * Each is also its own earlier `context_folded` item.
   */
  children?: ContextFold[];
};

export type ImageRef = { id: ImageId; mimeType: string };
export type TranscriptItem = { id: string; turn: TurnId; at: string } & (
  | { type: "user"; content: ({ type: "text"; text: string } | { type: "image"; image: ImageRef })[] }
  | { type: "assistant"; text: string }
  | { type: "reasoning"; text: string }
  /**
   * `parentCallId`: set on a call that a tool made while it ran (e.g. a call of a script the agent wrote): the `callId` of
   * the `tool_call` whose tool made it; absent on every call the agent made itself. A nested call's items lie after its
   * parent's `tool_call` and before its parent's `tool_result`, carry the same `parentCallId`, and may keep less than the
   * agent's own: `input` is `null` when its arguments are not kept. A nested call without a `tool_result` did not finish.
   * While the agent still writes the call, `input` holds what reads of it so far: fields may be missing or cut off.
   */
  | { type: "tool_call"; callId: string; name: string; input: Json; parentCallId?: string }
  /**
   * A nested call's `output` is empty when its result is not kept. `diff`: the unified patch of the file change the call
   * made, for people only, never part of what the agent read; absent when the harness reports none. `durationMs`: how long
   * the tool ran, without the model's time; absent when it did not run, the harness kept none, and on a nested call.
   * `card`: what the tool offers people to show in place of `output`, opaque JSON whose shape is between the tool and
   * the consumer; never part of what the agent read; absent when the tool gave none, and on a nested call.
   */
  | {
      type: "tool_result";
      callId: string;
      output: string;
      isError: boolean;
      diff?: string;
      card?: Json;
      durationMs?: number;
      images?: ImageRef[];
      parentCallId?: string;
    }
  | { type: "subagent"; session: SessionId; title: string }
  | { type: "native"; harness: HarnessId; kind: string; data: Json }
  | ({ type: "status" } & StatusLine)
  | ({ type: "notice" } & Notice)
  | ({ type: "context_folded" } & ContextFold)
  /** One per accepted `injectContext` call, the input's fields verbatim; never a `user` item. */
  | ({ type: "context_injected" } & InjectedContext)
  /**
   * `callIds`: the `tool_call` callIds whose outputs left the context; `freedTokensEstimated` as in `ContextFold`.
   */
  | {
      type: "context_pruned";
      callIds: string[];
      summary: string;
      freedTokens: number | null;
      freedTokensEstimated?: boolean;
    }
);

export type ContextUsage = { usedTokens: number; windowTokens: number | null };
export type Checkpoint = { id: CheckpointId; turn: TurnId; at: string };

export type HarnessCommand = {
  /** Without the leading slash. */
  name: string;
  description: string | null;
  /**
   * `builtin`: built into the harness; `extension`: added by a plugin or extension; `skill`: from a skill;
   * `prompt`: from a prompt template.
   */
  source: "builtin" | "extension" | "skill" | "prompt";
};

export type DialogRequest = {
  requestId: string;
  session: SessionId;
  title: string;
  message: string | null;
  timeoutMs: number | null;
} & (
  | { kind: "select"; options: string[] }
  | { kind: "confirm" }
  /** `multiline`: the answer may span lines. */
  | { kind: "input"; placeholder: string | null; prefill: string | null; multiline: boolean }
);
/** `value`: one of a select's options, or an input's text; `confirmed`: a confirm's answer. */
export type DialogAnswer = { value: string } | { confirmed: boolean } | { cancelled: true };

/**
 * An item the harness streams (an assistant text) arrives as `item.added`, then as `item.updated` of the same id while
 * it grows; every item event carries the whole item.
 */
export type EngineEvent = { cursor: Cursor; session: SessionId; at: string } & (
  | { type: "session.updated"; summary: SessionSummary }
  | { type: "session.deleted" }
  | { type: "item.added" | "item.updated"; item: TranscriptItem }
  | { type: "turn.started"; turn: TurnId }
  | { type: "turn.ended"; turn: TurnId; result: TurnResult }
  | { type: "context.usage"; usage: ContextUsage }
  | { type: "dialog.requested"; request: DialogRequest }
  | { type: "dialog.ended"; requestId: string; outcome: "answered" | "cancelled" | "timed_out" }
  /** The whole list after every change, oldest first; `[]` when drained. */
  | { type: "pending.updated"; pending: PendingMessage[] }
  /** Capability `modelRequests`. Session scope only, stored and replayed like an item event. */
  | { type: "model.request"; request: ModelRequest }
  | LiveEvent
);

/**
 * What a session shows only while it happens (capability `liveProgress`). Each kind (a `tool.output` per call) is one
 * value that every event replaces whole; `null` says there is none any more.
 * - Never stored: no replay holds an older value. A subscription starts with the values standing at that moment, right
 *   after what its cursor replays, so a client that (re)connects knows them without a read
 * - Its cursor is that of the last stored event, so resuming from it misses nothing
 * - Every value is `null` once the turn ended
 */
export type LiveEvent =
  | { type: "activity"; activity: SessionActivity | null }
  /** The output so far of a call still running, cut to its end. The call's `tool_result` holds the whole one. */
  | { type: "tool.output"; callId: string; output: string | null };

/** A tool call of a gated session, put to `RunHooks.beforeTool` before it runs. */
export type ToolCallRequest = {
  session: SessionId;
  turn: TurnId;
  /** Same callId as the run's `tool_call` transcript item. */
  callId: string;
  /** Same `parentCallId` as the run's `tool_call` transcript item: set on a call made by another call's tool. */
  parentCallId?: string;
  /** The tool name as the harness reports it (as in `tool_call` items). */
  name: string;
  /** The tool input, as complete as the harness's approval path passes it. */
  input: Json;
  /**
   * Absolute, normalised paths the call writes (relative inputs resolved against the session workspace); `[]` for a
   * call that writes nothing; "unknown" when the call may write but its targets cannot be derived (e.g. a shell command).
   */
  writes: string[] | "unknown";
};
/** A denied call does not run: its `tool_result` is an error whose output holds `reason`. */
export type ToolDecision =
  /**
   * `input` replaces the call's whole input: the tool runs with it. Absent: the call runs as the model made it. The
   * `tool_call` transcript item may show either input.
   */
  | { allow: true; input?: Json }
  | { allow: false; reason: string };

export type RunEnd = {
  session: SessionId;
  turn: TurnId;
  /** Outcome and usage, identical to what `awaitTurn(turn)` answers. */
  result: TurnResult;
  /** The run's last assistant text; null when it produced none. */
  finalText: string | null;
};
export type RunEndDecision = { action: "done" } | { action: "continue"; message: string } | { action: "stop" };

export type RunUsage = {
  session: SessionId;
  turn: TurnId;
  /**
   * Cumulative for the active run so far: the counts the harness reports while the run is active; a count it reports
   * only at the run's end is 0 until then.
   */
  run: TurnUsage;
  context: ContextUsage;
};
export type UsageDecision = "continue" | "stop";

/** A model answer whose tool calls all ended, before the harness asks the model again. */
export type RunStep = {
  session: SessionId;
  turn: TurnId;
  /** The calls of the step in order; `name` as in `tool_call` items. */
  calls: { callId: string; name: string; isError: boolean }[];
  /** Cumulative for the active run, this step included, as `RunUsage.run`. */
  run: TurnUsage;
};
export type StepDecision =
  /** `message` reaches the agent with the next request, as a steer does (a `user` item of the running turn). */
  | { action: "continue"; message?: string }
  /** The turn ends here without another request. */
  | { action: "stop" };

/** One answer of the model within a turn: what it cost and how it ended. */
export type ModelRequest = {
  turn: TurnId;
  model: ModelId;
  /** ISO 8601 UTC. When the model was asked, and when its answer ended. */
  startedAt: string;
  endedAt: string;
  /** This request's alone. null: the harness reports none for it. */
  usage: TurnUsage | null;
  /** `usage.costUsd` split by kind; null when the harness knows only the sum or nothing. */
  costsUsd: { input: number; output: number; cacheRead: number; cacheWrite: number } | null;
  /** callIds of the `tool_call` items this answer made, in order. */
  callIds: string[];
  /** `length`: cut at the output limit. */
  outcome: "answered" | "tool_calls" | "length" | "interrupted" | "failed";
  /** The provider's error text, only with `failed`. */
  error?: string;
};

/**
 * What the session's processes, the children of its tools included, used since `since`. It counts this session alone,
 * never the engine's service. A figure that cannot be told apart is null, never an estimate or zero. CPU and peaks
 * never fall while `since` stays the same.
 */
export type ResourceUsage = {
  /** ISO 8601 UTC: when the running processes of the session started. */
  since: string;
  cpuUserMs: number | null;
  cpuSystemMs: number | null;
  memoryBytes: number | null;
  memoryPeakBytes: number | null;
  processes: number | null;
  processesPeak: number | null;
};

export type Awaitable<T> = T | Promise<T>;
/**
 * Callbacks a client registers for a session on its Engine connection (`createSession`'s `hooks`, `attachHooks`).
 * - `beforeTool` (capability `toolHooks`): decides every gated tool call before it runs; a throwing `decide` denies
 * - `onRunEnd`: once per run end, after `turn.ended`; `continue` sends `message` as the next run, `stop` drops unread
 *   steer and queued messages (a dropped queued turn awaits as `interrupted`); a throwing callback counts as `done`
 * - `onUsage`: after each usage update of an active run, never overlapping per session, coalesced to the latest;
 *   `stop` interrupts the run; a throwing callback counts as `continue`
 * - `afterStep` (capability `stepHooks`): once per step another request would follow, never for the answer that ends
 *   the run; the next request waits for the decision, and no tool of the session runs meanwhile. While a connection
 *   with the hook attached is there, deciding has no time limit.
 *   `stop`: the turn's result is `completed` with its usage (with an output schema: `failed` / `output_missing`), its
 *   tool results stay in the conversation, `onRunEnd` follows and pending messages are handled as at any run end. A
 *   throwing callback counts as `continue`. Whether a session has it is fixed at `createSession`, as for `beforeTool`:
 *   `attachHooks` gives it exactly then, else `invalid_input`; a step waiting when its connection ends waits for the
 *   next one that attaches hooks, and when none does within a grace period of minutes its turn ends `interrupted`
 */
export type RunHooks = {
  beforeTool?: {
    /** Tool names the client wants to see in addition to every tool call that can write. Read at `createSession` only. */
    alsoTools?: string[];
    decide(call: ToolCallRequest): Awaitable<ToolDecision>;
  };
  onRunEnd?(run: RunEnd): Awaitable<RunEndDecision>;
  /**
   * The engine stopped following the session because it cannot be reached, so no further run end is reported; the calls
   * of `onRunEnd` have returned. Needs `onRunEnd` or `onUsage`.
   */
  onFollowLost?(error: EngineError): Awaitable<void>;
  onUsage?(usage: RunUsage): Awaitable<UsageDecision>;
  afterStep?(step: RunStep): Awaitable<StepDecision>;
};

/**
 * - Every connection to one engine sees the same sessions, and a cursor of one connection resumes on another
 * - An operation gated by a capability the session's harness lacks rejects `unsupported` with that capability before
 *   any other validation
 */
export interface Engine {
  readonly capabilities: ReadonlySet<Capability>;
  harnesses(): Promise<Harness[]>;
  /** A rejected call leaves no session. */
  createSession(input: {
    agent: AgentDefinition;
    harness: HarnessId;
    model: ModelId;
    thinking?: ThinkingLevel;
    workspace: string;
    title?: string;
    /** Default `listed`. A `hidden` session is so from its first event on; `hidden` needs the capability `visibility`. */
    visibility?: SessionVisibility;
    /** Registered on this connection; fixes whether the session's tool calls are gated (`beforeTool`) for its lifetime. */
    hooks?: RunHooks;
  }): Promise<SessionSummary>;
  /**
   * Registers `hooks` for an existing session on this connection, replacing this connection's earlier registration.
   * `beforeTool` must be given exactly when the session was created with it (else `invalid_input`); its `alsoTools`
   * is not read. Hooks end with `deleteSession` or `close`.
   */
  attachHooks(id: SessionId, hooks: RunHooks): Promise<void>;
  getSession(id: SessionId): Promise<SessionSummary>;
  /** Newest first by `updatedAt`, each entry as `getSession` answers it; a session that never ran is listed too. */
  list(opts?: {
    workspace?: string;
    archived?: boolean;
    pinned?: boolean;
    /** Absent lists the hidden sessions too. Capability `visibility`. */
    visibility?: SessionVisibility;
    cursor?: Cursor;
    limit?: number;
  }): Promise<Page<SessionSummary>>;
  /** `sessions` restricts the search to these sessions before `limit` applies: none match for an empty list, absent means all. */
  search(query: string, opts?: { workspace?: string; sessions?: SessionId[]; limit?: number }): Promise<SearchMatch[]>;
  archive(id: SessionId, archived: boolean): Promise<void>;
  pin(id: SessionId, pinned: boolean): Promise<void>;
  /** Announced by a `session.updated`; `updatedAt` stays. Capability `visibility`. */
  setVisibility(id: SessionId, visibility: SessionVisibility): Promise<void>;
  /** The name becomes the session's `title`, also in the harness's own UI; `updatedAt` stays. A blank one rejects `invalid_input`. */
  rename(id: SessionId, title: string): Promise<void>;
  /**
   * Answers the turn the message is part of. While a turn runs:
   * - default delivery `send` rejects `conflict`
   * - `steer` answers the running turn, and its text is in a `user` item of that turn; accepted as soon as the `send` that
   *   started the turn has resolved. Every steer still unread when the agent takes the next one reaches it in the same
   *   `user` item, oldest first, a blank line between them. Steers the turn ended without reading start the next turn
   * - `queue` answers a turn of its own that runs after the active one, also when that one fails
   * On an idle session `steer` and `queue` start a turn of their own, as `send` does.
   */
  send(
    id: SessionId,
    input: {
      message: UserContent[];
      delivery?: "send" | "steer" | "queue";
      outputSchema?: JsonSchema;
    },
  ): Promise<TurnId>;
  /**
   * Sends `message` to an idle session at most once per `key`, the caller's own id of it, unique in the session; so a
   * call that rejected or got no answer can be repeated with the same key. No capability.
   * - First call with a key: as `send` with the default delivery. Resolves only once the session's stored conversation
   *   holds the message, so an engine started anew recognises a repeat too
   * - Later call: adds and starts nothing, whatever its message says, also while the first call or its turn still runs
   * - The key is held as long as the message is in the conversation; after a rewind past it, it is free again. A fork
   *   that holds the message holds its key too and answers its own turn
   * - Rejects as `send`, `invalid_input` for an empty key, `unavailable` when the turn ended before the message was
   *   stored, `outdated` when the running engine service does not know the operation
   */
  sendOnce(id: SessionId, input: { message: UserContent[]; key: string }): Promise<SendOnceResult>;
  /**
   * The turn that `sendOnce` started with `key`, null while the session holds no message with it; changes nothing.
   * A first call still under way answers null or its turn. Rejects `not_found`, `invalid_input` for an empty key and
   * `outdated` as `sendOnce`.
   */
  sentTurn(id: SessionId, key: string): Promise<TurnId | null>;
  /**
   * Reuses the agent's entire context to create output on cached input, without adding to its conversation. Capability `btw`.
   * - The model answers from the context as the session's last request had it; no tool runs. A running turn goes on
   *   undisturbed, and what it has not sent yet is not known to the answer
   * - Leaves no item, event, turn or usage in the session: the agent never knows it was asked, the caller counts `usage`
   * - Rejects `not_found`, `invalid_input` for an empty message or a schema that is none; an asked question that got
   *   no usable answer resolves `failed`
   */
  btw(id: SessionId, input: { message: UserContent[]; outputSchema?: JsonSchema }): Promise<BtwResult>;
  /**
   * The session's work as a value of `schema`, asked of the agent that did it. Capability `handoff`; how the agent is
   * asked is the harness's own matter.
   * - `message` replaces the default request to hand off the work so far
   * - Adds nothing to the conversation; the caller counts `usage`
   * - Rejects `not_found` and `invalid_input` as `btw`; a handoff the agent did not give resolves `failed`
   */
  handoff(id: SessionId, input: { schema: JsonSchema; message?: UserContent[] }): Promise<HandoffResult>;
  interrupt(id: SessionId): Promise<void>;
  awaitTurn(turn: TurnId): Promise<TurnResult>;
  /**
   * The sums of what `awaitTurn` answers for the ended turns of the current conversation (after a rewind: the turns left).
   * - Counts only `completed` turns with a `usage`; the running turn is left out until it ended
   * - `costUsd` is null when no counted turn reported a cost; without a counted turn every token count is 0
   * - Needs no capability; an unknown session rejects `not_found`
   */
  sessionUsage(id: SessionId): Promise<TurnUsage>;
  /**
   * Oldest first, one entry per request the provider answered or failed, those of failed and interrupted turns and of
   * retried attempts the harness stored included; of the current conversation only, like `transcript`. The requests of
   * a completed turn plus the usage its tool results report sum to its `TurnResult.usage`. A `model.request` event
   * comes once, when the request ended, before the result items of its calls and before `turn.ended`.
   * Capability `modelRequests`.
   */
  modelRequests(id: SessionId, opts?: PageOptions): Promise<Page<ModelRequest>>;
  /** null: no process of the session runs. Capability `resourceUsage`. */
  resourceUsage(id: SessionId): Promise<ResourceUsage | null>;
  /**
   * `{ session }` carries every event of that session; `{ all: true }` carries `session.updated`, `session.deleted`,
   * `dialog.requested` and `dialog.ended` of every session, and no other kind.
   * - Every `dialog.requested` is followed by exactly one `dialog.ended`, unless the engine's service ended in between
   * - A `{ session }` subscription without a cursor gets the session's still open dialogs as `dialog.requested`, after
   *   its live values; an ended one never again. One with a cursor gets only the events after it, besides the live values
   * - A cursor resumes only the scope kind it came from: one of the other kind rejects `invalid_input`
   */
  events(scope: { session: SessionId } | { all: true }, from?: Cursor): AsyncIterable<EngineEvent>;
  transcript(id: SessionId, opts?: PageOptions): Promise<Page<TranscriptItem>>;
  image(id: ImageId): Promise<Uint8Array>;
  contextUsage(id: SessionId): Promise<ContextUsage>;
  checkpoints(id: SessionId): Promise<Checkpoint[]>;
  /**
   * Afterwards the transcript, `checkpoints` and `contextUsage` are those the session had at the checkpoint's turn.
   * `restoreFiles` (default `true`): `false` rewinds the conversation only and leaves the workspace files as they are.
   * Capability `checkpoints`; restoring files also needs `fileRestore`: without it `restoreFiles` true or omitted rejects
   * `unsupported` / `fileRestore` and changes nothing.
   */
  rewind(id: SessionId, checkpoint: CheckpointId, opts?: { restoreFiles?: boolean }): Promise<void>;
  /** The fork is `listed` unless `visibility` says otherwise, also that of a hidden session; `hidden` needs the capability `visibility`. */
  fork(id: SessionId, checkpoint?: CheckpointId, opts?: { visibility?: SessionVisibility }): Promise<SessionSummary>;
  setModel(id: SessionId, input: { model?: ModelId; thinking?: ThinkingLevel }): Promise<SessionSummary>;
  commands(id: SessionId): Promise<HarnessCommand[]>;
  /** Answers the turn the command starts, `null` when it runs without one. */
  runCommand(id: SessionId, input: { name: string; args?: string }): Promise<TurnId | null>;
  /** The open requests, oldest first. */
  pendingDialogs(id: SessionId): Promise<DialogRequest[]>;
  answerDialog(requestId: string, answer: DialogAnswer): Promise<void>;
  /** Interrupts a running turn, then removes the session; the workspace is left as it is. */
  deleteSession(id: SessionId): Promise<void>;
  /**
   * Rejects as `deleteSession` would refuse the session now, and changes nothing; no reservation, so `deleteSession`
   * may still refuse. Capability `delete`.
   */
  requireDeletable(id: SessionId): Promise<void>;
  /** Unread steer and follow-up messages, oldest first. Capability `steer` or `queue`. */
  pendingMessages(id: SessionId): Promise<PendingMessage[]>;
  /**
   * Removes one unread message and answers its content, so it can be changed and sent again; a follow-up's turn awaits
   * `interrupted`. Rejects `not_found` for a message that is not pending (any more), `conflict` for one the agent is
   * already taking. Capability `steer` or `queue`.
   */
  takeBackPending(id: SessionId, message: string): Promise<UserContent[]>;
  /**
   * Makes a follow-up a steer of the running turn: it keeps its id, and its turn awaits what the running turn gives.
   * Rejects as `takeBackPending`; a steer stays as it is. Needs the capabilities `steer` and `queue`.
   */
  steerPending(id: SessionId, message: string): Promise<void>;
  /**
   * Rewinds to the checkpoint before `turn` (for the first turn: the session's start) and answers the turns it drops:
   * `turn` and every later one, oldest first; afterwards the transcript ends before `turn`. `dryRun: true` answers the
   * same list and changes nothing.
   * `restoreFiles` as in `rewind` (default true), `fileRestore` included; a dry run answers whatever `restoreFiles` says.
   * Capability `checkpoints`.
   */
  removeTurn(id: SessionId, turn: TurnId, opts?: { dryRun?: boolean; restoreFiles?: boolean }): Promise<TurnId[]>;
  /** Capability `contextUsage`. Works before any turn too (`usedTokens` 0, `conversation` 0). */
  contextBreakdown(id: SessionId): Promise<ContextBreakdown>;
  /**
   * Replaces the session's agent definition; harness, model, thinking, workspace, title and history stay.
   * - Validated as `createSession` validates it for the session's harness, before anything changes; on any rejection
   *   the previous definition stays. `not_found` for an unknown session
   * - Every harness process started after it resolves uses the new definition; a running one keeps its setup until it
   *   ends, never interrupted. `contextBreakdown` and `fork` read the new one at once; context files are read now
   * - An equal definition changes nothing observable. No capability; no read-back: the consumer owns the definition
   */
  setAgent(id: SessionId, agent: AgentDefinition): Promise<void>;
  /**
   * Gives an idle session another workspace; id, history, agent definition, model and marks stay. The next turn runs there.
   * - Rejects before anything changes: `not_found`; `invalid_input` unless `workspace` is the absolute path of a
   *   directory; `conflict` / `running` while a turn runs
   * - The old workspace need not exist any more. Files are not copied. No capability
   * - `readOnly: true`: until the next move, no process started for the session, its tools and their children included,
   *   can change anything in `workspace`; every other path stays as it is, tools and system prompt too. A fork is
   *   read-only as well. Where that cannot be enforced, the process does not start and the turn fails
   * - Absent or false makes the session writable again. A move to the workspace it already has changes only this
   * - `outdated` when the running engine service does not know `readOnly`
   */
  moveSession(id: SessionId, workspace: string, opts?: { readOnly?: boolean }): Promise<SessionSummary>;
  /**
   * Gives the session's agent `input.text` and the user one `context_injected` item, `key` included. Capability
   * `injectContext`.
   * - Rejects before adding anything: `not_found`; `invalid_input` for an empty `text`, an empty `summary` or one with a
   *   line break; `unsupported` / `idleContext` for `react: false` on an idle session of a harness without it;
   *   `conflict` for a session whose only active turns are queued, none in progress yet (retry once one runs)
   * - Running turn: added between the agent's steps (`into: "running"`). When the turn ends before the agent read it:
   *   a user interrupt keeps it in the conversation without a turn, whatever `react` says (honoured with `idleContext`;
   *   without it the agent may never get it, its item stays); any other end handles it as on an idle session
   * - Idle session (`idle` or `failed`): `react: true` starts a turn whose first item is the injection
   *   (`into: "started"`); `react: false` adds it to the conversation for the next turn, before that turn's message
   *   (`into: "idle"`, the item's `turn` names no started turn)
   * - Never a user message: no `user` item, no `PendingMessage`, no `pending.updated` change. Its item arrives as
   *   `item.added` in the session scope of `events` and stays in `transcript`. The agent gets `text` verbatim,
   *   possibly wrapped
   *
   * With `input.key`, on every harness with the capability:
   * - Resolves only once the session's own stored conversation holds the injection: it is still there after a crash of
   *   the harness, the engine and the caller. So into a running turn it resolves after the agent's harness took it,
   *   which can take as long as a tool call runs
   * - An injection whose `key` the conversation already holds is not added again: `into: "held"`. "Holds" means anywhere
   *   in the stored conversation, also in a part that was rewound, folded or compacted
   * - A call with the `key` of an injection still under way joins it: one injection, both calls resolve once it is held
   * - A rejection says nothing about whether it was added. Repeating the call with the same `key` is always safe, also
   *   from another process and after a crash of the engine at any point
   * - What a turn's end or a user's interrupt does with an injection the agent has not read stays as above; the call
   *   resolves once the injection ended up in the conversation
   * - Rejects `invalid_input` for an empty `key`, and `outdated` when the running engine service does not know `key`,
   *   which it never ignores
   */
  injectContext(id: SessionId, input: InjectedContext): Promise<InjectResult>;
  close(): Promise<void>;
}

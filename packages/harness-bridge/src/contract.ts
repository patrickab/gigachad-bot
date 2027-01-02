// The engine contract: the operations of an `Engine`, the data they take and answer, and what each promises. Every
// adapter follows it and every consumer compiles against it. Also checks the agent dir paths in `PiExtras`.

import type { ConnectorSignIn } from "./connectors/connector";

declare const brand: unique symbol;
/** An id the engine gives out; a plain string becomes one only by a cast. */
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
/** Which page of a listing: from its first entry on, unless `cursor` or `skip` is given. Giving both rejects `invalid_input`. */
export type PageOptions = {
  /** The `nextCursor` of the page before, however that one was asked for. */
  cursor?: Cursor;
  /** Entries to leave out at the start; an empty page when there are no more. Not a whole number from 0: `invalid_input`. */
  skip?: number;
  limit?: number;
};

export type ErrorCode =
  | "unsupported"
  | "not_found"
  | "invalid_input"
  | "unauthorized"
  | "unavailable"
  /** The running service is an older version without the operation. It is replaced once it runs no turn: repeat the call. */
  | "outdated"
  /** The running service is a newer version that no longer has the operation. Only a restart of this program on the current version helps. */
  | "client_outdated"
  | "conflict"
  | "cursor_expired";

export type Capability =
  | "steer"
  | "queue"
  | "search"
  | "archive"
  | "pin"
  /** Sessions can be `hidden` (`SessionVisibility`). */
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
  /** The harness folds ranges of its conversation into summaries (`context_folded` items). */
  | "contextFold"
  /** The harness prunes tool outputs from its context (`context_pruned` items). */
  | "contextPrune"
  /** `RunHooks.beforeTool`. */
  | "toolHooks"
  | "injectContext"
  /** `injectContext` with `react: false` adds context to an idle session without starting a turn. */
  | "idleContext"
  /** `LiveEvent`s in a session's event stream. */
  | "liveProgress"
  /** `modelRequests` and the `model.request` events. */
  | "modelRequests"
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
  /**
   * Entries of the user's Pi agent dir (`~/.pi/agent`) linked into the thread's agent dir, so the thread shares them;
   * relative, no `..`, never `settings.json`.
   */
  agentDirEntries?: string[];
  /**
   * Files written into the thread's own agent dir at every open, as full UTF-8 content by path relative to it. The
   * thread's changes to them never reach the user's Pi agent dir. A path must pass `agentDirFileIssue` and not
   * overlap `agentDirEntries`.
   */
  agentDirFiles?: { [relativePath: string]: string };
  /** Keys copied from the user's Pi `settings.json` into the thread's own settings. */
  settingsKeys?: string[];
  /** Turns Pi's built-in codemode tool on for the session. Default: off. */
  codemode?: boolean;
  /**
   * Runs the session's shell commands without the launch environment's variables that `handedOnEnvironment` withholds.
   * The Pi process keeps them, so this is no sandbox. Default: on, for all agent threads, also those without `extras`
   * or an agent definition, from the next start of the engine service on.
   */
  withholdsSecrets?: boolean;
  /**
   * systemd user slice (`a-b.slice`) the session's Pi process runs in, with all it starts; ignored where the engine
   * starts no scope for a process. Default: the slice of the engine's service.
   */
  slice?: string;
};

/** Top-level agent dir files the harness writes itself. */
const RESERVED_AGENT_DIR_FILES = ["auth.json", "models.json", "models-store.json", "mcp.json", "settings.json"];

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

/** Why `path` is no valid path in `PiExtras.agentDirFiles` or a role's `agentDirCopies`, or `null` when it is valid. */
export function agentDirFileIssue(path: string): string | null {
  const pathIssue = agentDirPathIssue(path);
  if (pathIssue !== null) return pathIssue;
  const name = topLevelName(path);
  if (name !== null && RESERVED_AGENT_DIR_FILES.includes(name)) return `must not be ${name}`;
  return null;
}

/** The first of `entries` that `path` equals, lies under or contains, or `null` when none does. */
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

export type ConflictReason =
  | "running"
  | "diverged"
  /** The session has a writer outside the engine. */
  | "open_elsewhere";

/** The only error an engine operation rejects with. An `unsupported` one has either `capability` or `field` and `harness`. */
export class EngineError extends Error {
  override readonly name = "EngineError";
  /** The field of the agent definition that `harness` cannot apply. */
  readonly field?: string;
  readonly harness?: HarnessId;

  constructor(
    readonly code: ErrorCode,
    message: string,
    /** What the engine or the session's harness lacks. */
    readonly capability?: Capability,
    unappliedField?: UnappliedDefinitionField,
    /** The reason of a `conflict`, where the operation names one. */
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
  /** `path`: the absolute directory that holds its SKILL.md. */
  skills: { name: string; path: string }[];
  /**
   * Absolute paths. The agent gets one block per file, in order, after the system prompt with a blank line between
   * blocks, the path XML-escaped (`&` `"` `<`) and the content verbatim:
   * `<project_instructions path="<path>">\n<content>\n</project_instructions>`.
   * A file that cannot be read fails the session start.
   */
  contextFiles: { path: string }[];
  /** What only one harness knows: a Pi harness (`pi-bare`) reads `PiExtras`, other harnesses take none. */
  extras?: Json;
  /**
   * Which of the session's tools (built in, of MCP servers, of the extras) its agent gets, by the names of `tool_call`
   * items; absent: all. A tool outside the limit is not declared to the model and cannot be called, from a script of
   * another tool either. A name no tool has is ignored. Capability `toolLimit`; an engine service too old to know the
   * field ignores it.
   */
  toolLimit?: { only: string[] } | { except: string[] };
};

/**
 * Whether a consumer shows the session among the user's own; `hidden` is for one a program runs for itself, e.g. a
 * subagent. It guards nothing: every operation works on a hidden session by its id.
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
  /** Set by `moveSession` with `readOnly`. */
  isReadOnly: boolean;
  /** Non-empty once the session has run a turn. */
  title: string;
  /** ISO 8601 in UTC, as `Date.prototype.toISOString` writes it; `updatedAt` too. */
  createdAt: string;
  updatedAt: string;
  status: "idle" | "running" | "failed";
  archived: boolean;
  pinned: boolean;
  /**
   * Compare with `hidden`: a summary of an older service, also one in an event it stored, lacks the field and means
   * `listed`.
   */
  visibility: SessionVisibility;
  /** Set for a subagent or a fork. */
  parent?: SessionId;
  /**
   * The session's id in the harness's own CLI and tools (Pi: never the file path); may differ from `id`. Absent until
   * the harness has started the session, and it may change, e.g. by a rewind. A `session.updated` announces both.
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

/** `usage` is in no turn's or session's usage: the caller counts it. */
export type BtwResult =
  /** `text` is the whole answer, `output` its JSON value when a schema was given. */
  | { status: "completed"; text: string; output?: Json; usage: TurnUsage }
  | {
      status: "failed";
      /** `tool_call`: the model called a tool instead of answering; it never ran. */
      reason: "error" | "tool_call" | "output_invalid" | "output_missing";
      message: string;
      usage: TurnUsage | null;
    };

/** `output` is valid against the asked schema. `usage` as in `BtwResult`. */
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
 * A message sent with delivery `steer` or `queue` (a follow-up) that the agent has not taken yet. Until then it can be
 * taken back (`takeBackPending`) and a follow-up made a steer (`steerPending`).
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

/** Who injected a context. */
export type InjectionSource =
  /** A background process the consumer runs. */
  | { kind: "process"; name: string }
  | { kind: "toolServer"; server: string }
  | { kind: "consumer"; name: string };

export type InjectionOutcome = "info" | "success" | "warning" | "error";

/** A text for the session's agent that did not come from the user, with a one-line summary for the user. */
export type InjectedContext = {
  /** What the agent gets: verbatim, possibly wrapped. Non-empty. */
  text: string;
  /** One line for the user: non-empty, no line break. */
  summary: string;
  /** How the user should read the summary. */
  outcome: InjectionOutcome;
  source: InjectionSource;
  /** Whether the agent has to react: on an idle session `true` starts a turn, `false` never does (capability `idleContext`). */
  react: boolean;
  /**
   * The consumer's own id of this injection, unique in the session and non-empty. A session never gets two injections
   * with one key, so a call with it can be repeated at any time, also from another process and after a crash of the engine.
   */
  key?: string;
};

/** `turn`: the one the first `sendOnce` with the key started. `isRepeat`: this call added and started nothing. */
export type SendOnceResult = { turn: TurnId; isRepeat: boolean };

/** Where an injection went. A `failed` session counts as idle. */
export type InjectResult =
  /**
   * Added between the agent's steps in the running turn `turn`. When that turn ends before the agent read it:
   * - by the user's interrupt: it stays in the conversation and starts no turn, whatever `react` says. Without the
   *   capability `idleContext` the agent may never get it; its item stays
   * - by any other end: it is handled as on an idle session
   */
  | { into: "running"; turn: TurnId }
  /** The session was idle and `react` true: `turn` started, with the injection as its first item. */
  | { into: "started"; turn: TurnId }
  /**
   * The session was idle and `react` false: added to the conversation for the next turn, before that turn's message. Its
   * item's `turn` names no started turn.
   */
  | { into: "idle" }
  /**
   * The session's stored conversation already held an injection with this `key`, be it in a part that was rewound, folded
   * or compacted. Nothing was added.
   */
  | { into: "held" };

export type TokenCount = { tokens: number; estimated: boolean };
/** One named row inside a part (a tool, a skill). */
export type NamedTokenCount = { name: string } & TokenCount;
/**
 * What fills a session's context window. The optional fields are there wherever the engine has the data, for every
 * harness alike. Rows of a part sum to at most that part's `tokens`, largest first.
 */
export type ContextBreakdown = {
  /** `ContextUsage.usedTokens` at the time of the call. */
  usedTokens: number;
  windowTokens: number | null;
  /** Includes the skills' tokens. */
  systemPrompt: TokenCount;
  /** In `AgentDefinition.contextFiles` order. */
  contextFiles: ({ path: string } & TokenCount)[];
  /**
   * `tools`: one row per built-in tool. Rows the engine estimates are named by the definition's `BuiltinTool` ids, rows
   * the harness reports by the harness's own names.
   */
  builtinTools: TokenCount & { tools?: NamedTokenCount[] };
  /**
   * One per server of the definition. `tools`: one row per tool of the server, `name` as the server lists it, without any
   * harness prefix.
   */
  mcpServers: ({ name: string; tools?: NamedTokenCount[] } & TokenCount)[];
  /** `usedTokens` minus all other parts, floored at 0. */
  conversation: TokenCount;
  /** One row per skill: a detail of `systemPrompt`, no further part. */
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
  /** True when `freedTokens` is converted from characters, not counted by the harness. */
  freedTokensEstimated?: boolean;
  title?: string;
  /** Decisions and user constraints the fold keeps verbatim, oldest first. */
  ledger?: string[];
  /**
   * The earlier folds this fold covers, oldest first; absent when it covers none. Each is also an earlier
   * `context_folded` item of its own.
   */
  children?: ContextFold[];
};

export type ImageRef = { id: ImageId; mimeType: string };
export type TranscriptItem = { id: string; turn: TurnId; at: string } & (
  | { type: "user"; content: ({ type: "text"; text: string } | { type: "image"; image: ImageRef })[] }
  | { type: "assistant"; text: string }
  | { type: "reasoning"; text: string }
  | {
      type: "tool_call";
      callId: string;
      name: string;
      /**
       * While the agent still writes the call: what reads of it so far, so fields may be missing or cut off. `null` on a
       * nested call whose arguments are not kept.
       */
      input: Json;
      /**
       * Set on a nested call, one that another call's tool made while it ran (e.g. a script the agent wrote): the
       * `callId` of that other call. A nested call's items lie between its parent's `tool_call` and `tool_result`; one
       * without a `tool_result` did not finish.
       */
      parentCallId?: string;
    }
  | {
      type: "tool_result";
      callId: string;
      /** Empty on a nested call whose result is not kept. */
      output: string;
      isError: boolean;
      /** The unified patch of the file change the call made, for people: the agent did not read it. Absent when the harness reports none. */
      diff?: string;
      /**
       * What the tool offers people to see in place of `output`, in a shape between the tool and the consumer; the agent
       * did not read it. Absent when the tool gave none, and on a nested call.
       */
      card?: Json;
      /** How long the tool ran, without the model's time. Absent when it did not run, the harness kept none, and on a nested call. */
      durationMs?: number;
      images?: ImageRef[];
      /** As on the `tool_call`. */
      parentCallId?: string;
    }
  | { type: "native"; harness: HarnessId; kind: string; data: Json }
  | ({ type: "status" } & StatusLine)
  | ({ type: "notice" } & Notice)
  | ({ type: "context_folded" } & ContextFold)
  /** One per accepted `injectContext` call, the input's fields verbatim; never a `user` item. */
  | ({ type: "context_injected" } & InjectedContext)
  | {
      type: "context_pruned";
      /** The calls whose outputs left the context. */
      callIds: string[];
      summary: string;
      freedTokens: number | null;
      /** As in `ContextFold`. */
      freedTokensEstimated?: boolean;
    }
);

export type ContextUsage = { usedTokens: number; windowTokens: number | null };
export type Checkpoint = { id: CheckpointId; turn: TurnId; at: string };

export type HarnessCommand = {
  /** Without the leading slash. */
  name: string;
  description: string | null;
  /** `extension`: added by a plugin or extension of the harness; `prompt`: from a prompt template. */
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
/** `value` is one of a select's options or an input's text. */
export type DialogAnswer = { value: string } | { confirmed: boolean } | { cancelled: true };

/**
 * `item.added` and `item.updated` carry the whole item. One the harness streams (an assistant or reasoning text) arrives
 * as `item.added`, and while it grows as `item.appended` (text was only added) or `item.updated` (any other change, and
 * all an older engine service sends).
 * - A finished item that had an `item.appended` always arrives once more whole, as `item.updated`: a consumer that
 *   ignores `item.appended` ends with the right item
 * - `item.appended` is replayed like the other item events
 * - A `{ session }` subscription without a cursor first gets each item still being written whole, as `item.updated` with
 *   the cursor of the last stored event; `transcript` leaves these items out
 */
export type EngineEvent = { cursor: Cursor; session: SessionId; at: string } & (
  | { type: "session.updated"; summary: SessionSummary }
  | { type: "session.deleted" }
  | { type: "item.added" | "item.updated"; item: TranscriptItem }
  /**
   * `text` follows the first `offset` characters (UTF-16 units, as `string.length`) of the item's text, so the text
   * becomes `text.slice(0, offset) + event.text`. A consumer that does not know the item, or less than `offset` of its
   * text, ignores the event.
   */
  | { type: "item.appended"; itemId: TranscriptItem["id"]; offset: number; text: string }
  | { type: "turn.started"; turn: TurnId }
  | { type: "turn.ended"; turn: TurnId; result: TurnResult }
  | { type: "context.usage"; usage: ContextUsage }
  | { type: "dialog.requested"; request: DialogRequest }
  | { type: "dialog.ended"; requestId: string; outcome: "answered" | "cancelled" | "timed_out" }
  /** The whole list after every change, oldest first; `[]` when drained. */
  | { type: "pending.updated"; pending: PendingMessage[] }
  /**
   * Once per request, when it ended: before the result items of its calls and before `turn.ended`. Session scope only,
   * replayed like an item event. Capability `modelRequests`.
   */
  | { type: "model.request"; request: ModelRequest }
  | LiveEvent
);

/**
 * What a session shows only while it happens (capability `liveProgress`): one value per kind, for `tool.output` per
 * call, that every event replaces whole. `null`: there is none any more, as for all of them once the turn ended.
 * - Never replayed: a subscription gets the values of that moment, right after what its cursor replays
 * - Its cursor is that of the last stored event, so resuming from it misses nothing
 */
export type LiveEvent =
  | { type: "activity"; activity: SessionActivity | null }
  /** The output so far of a call still running, cut to its end. The call's `tool_result` holds the whole one. */
  | { type: "tool.output"; callId: string; output: string | null };

/** A tool call waiting for the decision of `RunHooks.beforeTool`; ids and `name` as in its `tool_call` item. */
export type ToolCallRequest = {
  session: SessionId;
  turn: TurnId;
  callId: string;
  parentCallId?: string;
  name: string;
  /** As complete as the harness's approval path passes it. */
  input: Json;
  /**
   * Absolute, normalised paths the call writes, relative inputs resolved against the session's workspace; `"unknown"` when
   * it may write but its targets cannot be derived (e.g. a shell command).
   */
  writes: string[] | "unknown";
};
export type ToolDecision =
  /**
   * The tool runs with `input` in place of the whole input the model gave; absent: with the model's. The call's
   * `tool_call` item may show either.
   */
  | { allow: true; input?: Json }
  /** The call does not run: its `tool_result` is an error whose output holds `reason`. */
  | { allow: false; reason: string };

export type RunEnd = {
  session: SessionId;
  turn: TurnId;
  /** What `awaitTurn(turn)` answers. */
  result: TurnResult;
  /** The run's last assistant text; null when it produced none. */
  finalText: string | null;
};
export type RunEndDecision =
  | { action: "done" }
  /** `message` is sent as the next run. */
  | { action: "continue"; message: string }
  /** Unread steer and queued messages are dropped; the turn of a queued one then awaits as `interrupted`. */
  | { action: "stop" };

/** A model answer whose tool calls all ended. */
export type RunStep = {
  session: SessionId;
  turn: TurnId;
  /** The calls of the step in order; `name` as in `tool_call` items. */
  calls: { callId: string; name: string; isError: boolean }[];
  /** Cumulative for the active run, this step included. */
  run: TurnUsage;
};
export type StepDecision =
  /** `message` reaches the agent with the next request, as a steer does (a `user` item of the running turn). */
  | { action: "continue"; message?: string }
  /**
   * The turn ends here without another request. Its result is `completed` with its usage (with an output schema: `failed` /
   * `output_missing`), and its tool results stay in the conversation. `onRunEnd` follows, and pending messages are
   * handled as at any run end.
   */
  | { action: "stop" };

/** One request to the model within a turn: what it cost and how its answer ended. */
export type ModelRequest = {
  turn: TurnId;
  model: ModelId;
  /** ISO 8601 UTC: when the model was asked. */
  startedAt: string;
  /** ISO 8601 UTC: when its answer ended. */
  endedAt: string;
  /** This request's alone. null: the harness reports none for it. */
  usage: TurnUsage | null;
  /** `usage.costUsd` split by kind; null when the harness knows only the sum or nothing. */
  costsUsd: { input: number; output: number; cacheRead: number; cacheWrite: number } | null;
  /** Of the `tool_call` items this answer made, in order. */
  callIds: string[];
  /** `length`: cut at the output limit. */
  outcome: "answered" | "tool_calls" | "length" | "interrupted" | "failed";
  /** The provider's error text, only with `failed`. */
  error?: string;
};

/**
 * What the session's processes, the children of its tools included, used since `since`; never what the engine's service
 * did. A figure that cannot be told apart is null, never an estimate or zero. CPU and peaks never fall while `since`
 * stays the same.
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
/** Callbacks a client registers for a session on its connection, until `deleteSession` or `close`. */
export type RunHooks = {
  /** Capability `toolHooks`. */
  beforeTool?: {
    /** Tools whose calls ask `decide` too, besides every call that can write. */
    alsoTools?: string[];
    /** Called before the tool runs. When it throws, the call is denied. */
    decide(call: ToolCallRequest): Awaitable<ToolDecision>;
  };
  /** Called once per run end, after `turn.ended`. Throwing counts as `done`. */
  onRunEnd?(run: RunEnd): Awaitable<RunEndDecision>;
  /**
   * The engine stopped following the session because it cannot be reached, so no further run end is reported; the calls
   * of `onRunEnd` have returned. Needs `onRunEnd`.
   */
  onFollowLost?(error: EngineError): Awaitable<void>;
  /**
   * Called once per step that another request would follow, never for the answer that ends the run. That request waits
   * for the decision, and no tool of the session runs meanwhile. Throwing counts as `continue`. Capability `stepHooks`.
   * - Deciding has no time limit while a connection with the hook is there
   * - A step whose connection ended waits for the next one that attaches hooks; when none does within a grace period of
   *   minutes, its turn ends `interrupted`
   */
  afterStep?(step: RunStep): Awaitable<StepDecision>;
};

/** Hooks for a session that exists: which tool calls ask `decide` was fixed when it was created. */
export type AttachedRunHooks = Omit<RunHooks, "beforeTool"> & {
  beforeTool?: Pick<NonNullable<RunHooks["beforeTool"]>, "decide">;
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
    /** Default `listed`. A `hidden` session is so from its first event on and needs the capability `visibility`. */
    visibility?: SessionVisibility;
    /** Fixes for the session's lifetime whether it has `beforeTool`, with which `alsoTools`, and whether it has `afterStep`. */
    hooks?: RunHooks;
  }): Promise<SessionSummary>;
  /**
   * Registers `hooks` for an existing session, in place of all this connection registered for it before. Rejects
   * `invalid_input` unless `beforeTool` and `afterStep` are each given exactly when the session was created with them.
   */
  attachHooks(id: SessionId, hooks: AttachedRunHooks): Promise<void>;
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
  search(
    query: string,
    opts?: {
      workspace?: string;
      /** Searches these sessions only, before `limit` applies: none for an empty list. */
      sessions?: SessionId[];
      limit?: number;
    },
  ): Promise<SearchMatch[]>;
  archive(id: SessionId, archived: boolean): Promise<void>;
  pin(id: SessionId, pinned: boolean): Promise<void>;
  /** Announced by a `session.updated`; `updatedAt` stays. Capability `visibility`. */
  setVisibility(id: SessionId, visibility: SessionVisibility): Promise<void>;
  /** Changes the title, also in the harness's own UI; `updatedAt` stays. A blank one rejects `invalid_input`. */
  rename(id: SessionId, title: string): Promise<void>;
  /**
   * Answers the turn the message is part of: on an idle session a new one, whatever the `delivery`.
   * A message the harness refuses to start a turn with, e.g. without a login, rejects `conflict` without a reason.
   */
  send(
    id: SessionId,
    input: {
      message: UserContent[];
      /**
       * What happens while a turn runs.
       * - `send` (default): rejects `conflict`
       * - `steer`: joins the running turn, as text of a `user` item; accepted as soon as the `send` that started the turn
       *   has resolved. The agent takes all unread steers at once, in one item, oldest first, a blank line between them.
       *   Steers the turn ended without reading start the next turn
       * - `queue`: gets a turn of its own after the active one, also when that one fails
       */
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
   * Asks a side question on the agent's whole context, on cached input. It leaves no item, event or turn in the session,
   * so the agent never knows. Capability `btw`.
   * - The model answers from the context of the session's last request; no tool runs. A running turn goes on undisturbed,
   *   and what it has not sent yet is not known to the answer
   * - Rejects `not_found`, and `invalid_input` for an empty message or an invalid schema. A question that got no usable
   *   answer resolves `failed`
   */
  btw(id: SessionId, input: { message: UserContent[]; outputSchema?: JsonSchema }): Promise<BtwResult>;
  /**
   * The session's work as a value of `schema`, asked of the agent that did it; adds nothing to the conversation.
   * `message` replaces the default request to hand off the work so far. Rejects as `btw`; a handoff the agent did not give
   * resolves `failed`. Capability `handoff`.
   */
  handoff(id: SessionId, input: { schema: JsonSchema; message?: UserContent[] }): Promise<HandoffResult>;
  interrupt(id: SessionId): Promise<void>;
  /**
   * Resolves once the turn ended. From then on, and from its `turn.ended` on, `transcript` holds every item of the turn
   * with its outputs, the usage figures include the turn, and the session takes the next `send`. Only what is added after
   * a turn (a wake, an injection into an idle session) arrives later.
   */
  awaitTurn(turn: TurnId): Promise<TurnResult>;
  /**
   * The sums of what `awaitTurn` answers for the ended turns of the current conversation (after a rewind: the turns left).
   * - Counts only `completed` turns with a `usage`
   * - `costUsd` is null when no counted turn reported a cost; without a counted turn every token count is 0
   * - Needs no capability; an unknown session rejects `not_found`
   */
  sessionUsage(id: SessionId): Promise<TurnUsage>;
  /**
   * The requests of the current conversation the provider answered or failed, oldest first, those of failed and
   * interrupted turns and of retried attempts the harness stored included. The requests of a completed turn plus the usage
   * its tool results report sum to its `TurnResult.usage`. Capability `modelRequests`.
   */
  modelRequests(id: SessionId, opts?: PageOptions): Promise<Page<ModelRequest>>;
  /** null: no process of the session runs. Capability `resourceUsage`. */
  resourceUsage(id: SessionId): Promise<ResourceUsage | null>;
  /**
   * `{ session }` carries every event of that session, `{ all: true }` only `session.updated`, `session.deleted`,
   * `dialog.requested` and `dialog.ended`, of every session.
   * - With `from` it starts with the events after that cursor. A cursor of the other kind of scope rejects `invalid_input`
   * - Without `from` a `{ session }` subscription gets the dialogs still open as `dialog.requested`, after the live values
   * - Every `dialog.requested` is followed by exactly one `dialog.ended`, unless the engine's service ended in between
   */
  events(scope: { session: SessionId } | { all: true }, from?: Cursor): AsyncIterable<EngineEvent>;
  transcript(id: SessionId, opts?: PageOptions): Promise<Page<TranscriptItem>>;
  image(id: ImageId): Promise<Uint8Array>;
  contextUsage(id: SessionId): Promise<ContextUsage>;
  checkpoints(id: SessionId): Promise<Checkpoint[]>;
  /**
   * Afterwards the transcript, `checkpoints` and `contextUsage` are those the session had at the checkpoint's turn.
   * `restoreFiles` (default `true`) restores the workspace files too, which needs the capability `fileRestore`: without it
   * only `false` is accepted. Capability `checkpoints`.
   */
  rewind(id: SessionId, checkpoint: CheckpointId, opts?: { restoreFiles?: boolean }): Promise<void>;
  /** The fork is `listed`, also that of a hidden session, unless `visibility` is `hidden` (capability `visibility`). */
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
   * Removes a pending message and answers its content, so it can be changed and sent again; a follow-up's turn awaits
   * `interrupted`. Rejects `not_found` for a message that is not pending (any more), `conflict` for one the agent is
   * already taking. Capability `steer` or `queue`.
   */
  takeBackPending(id: SessionId, message: string): Promise<UserContent[]>;
  /**
   * Makes a follow-up a steer of the running turn. It keeps its id, and its turn awaits what the running turn gives.
   * Rejects as `takeBackPending`; a steer stays as it is. Needs the capabilities `steer` and `queue`.
   */
  steerPending(id: SessionId, message: string): Promise<void>;
  /**
   * Rewinds to the checkpoint before `turn` (for the first turn: the session's start) and answers the turns it drops:
   * `turn` and every later one, oldest first. `restoreFiles` as in `rewind`. `dryRun` answers the same list and changes
   * nothing, whatever `restoreFiles` says. Capability `checkpoints`.
   */
  removeTurn(id: SessionId, turn: TurnId, opts?: { dryRun?: boolean; restoreFiles?: boolean }): Promise<TurnId[]>;
  /** Capability `contextUsage`. Works before any turn too (`usedTokens` 0, `conversation` 0). */
  contextBreakdown(id: SessionId): Promise<ContextBreakdown>;
  /**
   * Replaces the session's agent definition; harness, model, thinking, workspace, title and history stay.
   * - Validated as by `createSession`, its context files read now; on any rejection the previous definition stays
   * - Every harness process started after it resolves uses the new definition; a running one keeps its setup until it
   *   ends and is never interrupted. `contextBreakdown` and `fork` use the new one at once
   * - An equal definition changes nothing observable. The engine does not give a definition back: the consumer keeps it
   * - Rejects `not_found` for an unknown session. Needs no capability
   */
  setAgent(id: SessionId, agent: AgentDefinition): Promise<void>;
  /**
   * Gives an idle session another workspace, where its next turn runs; id, history, agent definition, model and marks
   * stay. The old workspace need not exist any more, and no files are copied.
   * - `readOnly: true`: until the next move no process started for the session, its tools and their children included, can
   *   change anything in `workspace`; every other path, the tools and the system prompt stay as they are. A fork is
   *   read-only as well. Where that cannot be enforced, the process does not start and the turn fails
   * - Without `readOnly` the session is writable again. A move to the workspace it already has changes only this
   * - Rejects before anything changes: `not_found`; `invalid_input` unless `workspace` is the absolute path of a
   *   directory; `conflict` / `running` while a turn runs; `outdated` when the running engine service does not know
   *   `readOnly`. Needs no capability
   */
  moveSession(id: SessionId, workspace: string, opts?: { readOnly?: boolean }): Promise<SessionSummary>;
  /**
   * Gives the session's agent `input.text` and the user one `context_injected` item, never a `user` item or a
   * `PendingMessage`. `InjectResult` says what happens in a running turn and on an idle session. Capability `injectContext`.
   * - Rejects before adding anything: `not_found`; `invalid_input` for an empty `text` or `key`, an empty `summary` or one
   *   with a line break; `unsupported` / `idleContext` for `react: false` on an idle session of a harness without it;
   *   `conflict` while the session's only active turns are queued and none runs yet (retry once one does); `outdated` when
   *   the running engine service does not know `key`
   * - With a `key` it resolves only once the session's stored conversation holds the injection, which is then still there
   *   after a crash of the harness, the engine and the caller. In a running turn that can take as long as a tool call runs
   * - Any other rejection of a call with a `key` says nothing about whether it was added: repeat the call
   * - A call with the `key` of an injection still under way joins it: one injection, both calls resolve once it is held
   */
  injectContext(id: SessionId, input: InjectedContext): Promise<InjectResult>;
  close(): Promise<void>;
}

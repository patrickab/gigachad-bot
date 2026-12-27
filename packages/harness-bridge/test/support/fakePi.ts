// A standalone stand-in for the Pi CLI that the Pi engine (`src/pi`) spawns, so turns run offline: a Pi 1.11 in RPC
// mode (LF-delimited JSON records on stdin and stdout) whose session file is the only copy of the conversation.
// `fakePiNativeCommand()` gives the command; its `--fake-pi-native` marks the fake's processes.
// - `--version` prints a semver
// - The file is `--session <path>` (a missing or empty one is new), else Pi's default under `--agent-dir` /
//   `PI_CODING_AGENT_DIR` / `~/.pi/agent`; written lazily at the first user or assistant message, then one line per
//   entry with Pi's key order; `--no-session` writes nothing. A start on a session without messages restores
//   neither model nor level from the file and records `model_change` and `thinking_level_change`, as Pi does
// - Every finished message is an entry (`message`, or `custom_message` for a custom one), appended after the
//   extensions' `message_end` handlers ran and its `message_end` was emitted; the conversation is the active branch,
//   `revealConversation` answers its user / assistant texts before the run
// - A `prompt` is acknowledged, then played as a turn scripted by the directives in its text; a prompt without
//   directives is answered by one assistant message `FAKE_PI_REPLY_PREFIX + <prompt text>`
// - Directives are `<fake-pi>{json step}</fake-pi>` blocks, written only by the exported builders below; they play
//   in prompt order within one turn, in the records the real Pi emits
// - `abort` ends a running turn at once as Pi does: assistant `stopReason: "aborted"`, `agent_settled` with `aborted`;
//   it answers once settled and leaves the queues as they are. `busyUntilAborted` may hold the `agent_settled` back
//   while the fake is idle already: the moment in which the service still takes the turn for running. As Pi, it then
//   takes a `prompt`, an extension command too, only once `agent_settled` is out; the other commands at once
// - A `prompt` while a turn runs without `streamingBehavior` is refused with Pi's error
// - `steer` / `follow_up` / a busy prompt's `streamingBehavior` queue user messages (`queue_update`); a turn reads one
//   steer after each tool result, `revealSteer` reads the oldest, and when the script ends every queued steer, then
//   follow-up, is read and plays its own directives. `clear_queue` answers the queued user texts and drops them
// - `heldInput` in a prompt or a steer stands for an extension's slow `input` handler: Pi neither queues nor runs the
//   message before it is done, and decides only then by whether a run is going; a turn plays it as nothing
// - `revealPrompt` and `revealSteer` answer the prompt or steer text as received; `revealSteer` may leave its steer
//   unread for a while first
// - The `loadedDefinition` directive answers what the process was started with, read from argv: tools from
//   `--tools` (`+a,+b` or an allowlist; none under `--no-tools`) and every tool of the HTTP servers in `mcp.json`, both
//   filtered as Pi's `--exclude-tools` and allowlist do, the system prompt and each context file from
//   `--system-prompt` / `--append-system-prompt` (a file's content when the value names an existing file, as Pi does),
//   skill names from the frontmatter of each `--skill <dir>`'s SKILL.md, MCP server names from `<--agent-dir>/mcp.json`
// - `listServerTools` / `callServerTool` act as Pi's MCP client on an HTTP entry of `<--agent-dir>/mcp.json` (shape
//   `{ mcpServers: { <name>: { url, headers, exposure } } }`, `$` before `$` or `!` escaped); a call shows as Pi's
//   MCP tool `mcp__<server>__<tool>`, a JSON-RPC error or `isError` result as a failed call
// - A step that throws (no such MCP entry, the server unreachable while listing) ends the turn as failed
// - `recoveredError` is an assistant message ending on a model error that the turn goes on after
// - Every assistant `message_end` carries Pi's `usage` (see below) and the current model's `provider` / `model`
// - Two models, both `reasoning: true`; `set_model` and `set_thinking_level` change what `get_state` reports, as Pi does
// - `set_model` then sets the thinking level as Pi 1.11 does: the agent dir's `settings.json` level for the model
//   (`modelThinkingLevels`), else its `defaultThinkingLevel`, else the current one; a changed level is a
//   `thinking_level_change` entry
// - `askDialog` sends one `extension_ui_request` and waits for its `extension_ui_response` (which, as in Pi, gets no
//   `response` record), then answers with what it received: the value, `true` / `false`, or `cancelled`
// - `get_commands` lists `FAKE_PI_COMMANDS`: a `/<turnless>` prompt is answered `disposition: "handled"` and plays
//   no turn; any other prompt, `/<turnStarting> ...` too, plays a turn. A process exits 0 when its stdin closes
// - Extension output plays as Pi's RPC mode sends it (shapes from Pi's rpc-mode):
//   `setStatus` / `notify` / `setWidget` as fire-and-forget `extension_ui_request`s (a cleared status or widget omits
//   its text or lines), `sendMessage` as `message_start` + `message_end` of a `role: "custom"` message, after the open
//   assistant message ends (Pi delivers it between messages)
// - `reportContextUsage` is the context-usage extension's widget `context_usage` (one line, the event's JSON); parts
//   get 4 chars per token, so each item's share of its category's tokens by chars is exact. Rows the report omits are
//   invented: one built-in tool `read`, one tool `tool` per MCP server, one skill `fake-skill` holding the part of
//   `systemPrompt` above its rounded-up half; omitted conversation counts are 0, an omitted reserve is 0 (enabled)
// - `foldContext` and `pruneToolCalls` are pi-context-prune's `context-fold` / `context-prune-summary` messages; a
//   fold names turns by their position among the turns this process played (their prompt times are its timestamps),
//   a prune names every tool call played earlier in its turn
// - A fold covers every earlier fold of this process that is not yet covered and lies within its turns: their ids are
//   its `children` (kind `epoch`) and their ledgers come first in its own, as pi-context-prune copies them forward.
//   Only a fold given `freedTokens` carries `beforeChars` / `afterChars`, `freedTokens * 4` apart
// - An assistant message streams as Pi 1.11's RPC wire does (its `toJsonEvent`): `message_start` carries the message
//   without content and the `timestamp` of its final message and entry; every `message_update` carries only `usage`
//   and `assistantMessageEvent` (no `message`, no `partial`). Its `usage` is the open message's, cumulative as Pi's:
//   `FAKE_PI_UNREPORTED_USAGE` (zero) until `reportUsage` reports one, then the last reported until the message
//   ends. Pi 1.11 sends the partial message's `usage` (coding-agent src/modes/json-event.ts:58), which a provider
//   zero-initialises and overwrites in place when it reports (ai src/api/anthropic-messages.ts:727, :875, :1005;
//   openai-completions.ts:473), never resetting it. Unlike Pi's it has no `cost`, which would turn a run's unknown
//   cost into 0. A tool call streams as `toolcall_start` (with `id` and `toolName`), one `toolcall_delta` of its
//   serialized arguments and `toolcall_end`
// - A run's answer always ends with an assistant message: a script whose steps end otherwise (on a tool result, a
//   read or custom message such as a fold, or `reply("")`) is closed with one assistant message without content, as
//   Pi's next model call would close it
// - Extension host: each `--extension` module gets `on` (handlers by event name; `tool_call`, `message_end` and `turn_end` run),
//   `registerCommand` (a `/name args` prompt, also during a run, answers `handled`), `appendEntry`, `sendMessage`
//   (Pi's delivery by `deliverAs` / `triggerTurn`); handlers get `cwd`, `isIdle`, `abort`, `ui` and a `sessionManager` subset,
//   with `PI_CODING_AGENT_DIR` set from `--agent-dir` as Pi sets it.
//   Once all are loaded, `import("@earendil-works/pi-coding-agent")` gives an extension only Pi's message helpers.
//   The engine's `shellDescriptionExtension.ts` is skipped: it only declares a tool, and loads Pi's whole package.
//   A throwing command handler is an `extension_error` (`extensionPath: "command:<name>"`) and its prompt `handled`
// - A test's extension disturbs the records by replacing `send(line)` or `receive(line)` of the global `fakePiWire`;
//   the fake uses neither `process.stdin` nor `process.stdout`
// - Each run fires `context` once, after its first messages, with the branch's messages; what a handler returns goes to
//   the next one only (the fake's turns read no context)
// - `modelRegistry.streamSimple` answers one request outside the session, played from the first directive of its last
//   message: `reply`, `toolCall` (as a tool call), `failingTurn`, `revealConversation` (the texts of the request's messages
//   before it), else the last `outsideReply` of the conversation (a turn plays it as nothing), else the echo
// - Gating: the `tool_call` handlers run for every tool step after `tool_execution_start`, as in Pi; their `ui.input`
//   is an `extension_ui_request` (`input`) answered like a dialog's, undefined when cancelled. A blocked call does
//   not run: its result is an error holding the block reason. A tool runs with the arguments as the handlers left them
// - A step ends after each tool result (with its assistant message) and after the script's answer: the `turn_end`
//   handlers run, then queued messages are read. A handler's `abort` ends the run there
// - `navigateTree(targetId)` on the command handlers' context (as Pi: no other handler gets it) moves the leaf as Pi 1.11 does (options not read): idle only,
//   an unknown entry throws, a user message or `custom_message` target leaves the leaf at its parent, any other at
//   itself; nothing is appended, the next entry chains to the new leaf, the next run answers the moved branch. A
//   loaded file's leaf is its last line
// - Tool loadout as Pi 1.11's (sdk.ts, agent-session.ts, agent-loop.ts): registered are Pi's built-ins and the names
//   `--tools` lists, nothing under `--no-tools`; active at start are `--tools`' names, `+`/`-` applied to no defaults
//   (the fake has none). A launch without `--no-tools`, `--no-builtin-tools` or a plain `--tools` list starts with the
//   loadout the branch recorded instead, the modifiers applied. A run first declares how the active tools differ from
//   the recorded loadout, as a `system` message (`toolsAdded` / `toolsRemoved`) read before its first message; none
//   when they equal it, so a launch without tools records nothing. `navigateTree` restores the moved branch's
//   recorded loadout (unregistered names ignored), unless it records none. Extensions get `getActiveTools` /
//   `setActiveTools`; `revealActiveTools` answers the active tools as the run starts. Not modelled: tools of
//   extensions, a tool's changed definition
// - `codemodeToolCall({ calls, usage?, continuesAfterFailure?, code? })` plays one codemode call as Pi 1.11 does; the
//   fake runs no JavaScript, `calls` script what the script calls (`CodemodeNestedCall`: a tool step's fields plus
//   an optional `usage`). `codemode` is registered only with `--extension builtin:codemode` (also for
//   `loadedDefinition`) and plays only when active at the run's start, else it ends as `Tool codemode not found`
//   Its `tool_call` handlers run first; a block ends it without a nested call
//   - Nested call n is `<callerId>/<n>`: `tool_execution_start`, the `tool_call` handlers, `tool_execution_end`, all
//     with `parentToolCallId`; no message, no entry. A built-in that is not active, or an MCP tool of a server
//     missing from `mcp.json`, fails the script (`TypeError: tools.<name> does not exist`) without any event
//   - A failed or blocked call fails the script, unless `continuesAfterFailure`; later calls do not run
//   - The result message (`Script completed` / `Script failed: <reason>`) carries `details.calls`, `nestedCalls`
//     when a call ran, and `usage`: the ran calls' usages plus the script's, absent when none. Each
//     `tool_execution_end.result.usage` holds only its own part (the outer one the script's)
//   - Not played: nested calls of nested calls, concurrent calls, `tool_execution_update`, the 8/32 KiB, 256-call
//     and 500-char limits of `nestedCalls`, abort during a script, `codemode-store` entries
// - An assistant message's usage answers its conversation: `FAKE_PI_MESSAGE_USAGE` for one message on the active
//   branch (`system` messages not counted), `FAKE_PI_INPUT_TOKENS_PER_MESSAGE` more `input` and `totalTokens` per
//   further message. `get_session_stats` reports the last assistant message's `totalTokens` on the active branch (0
//   before any)
// - `revealInjectedContext` answers the texts of the branch's `harness-bridge.injected-context` custom messages as
//   the run starts (the Pi engine's stored injected context)
// - `compactContext` is Pi's threshold compaction after the assistant message so far: the message ends, then
//   `compaction_start`, the `compaction` entry (keeping only the entry before it) and `compaction_end` with its result;
//   the agent's context stays uncompacted (`revealConversation` still answers every text)
// - Not played: `turn_start`, retries; `compact`, `new_session`, `fork`, `clone` answer plain success
// Imported by tests for `fakePiNativeCommand` and the directive builders. Must stay free of dependencies: the Pi
// engine runs it as its own process.
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync, writeSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";

import type {
  ConformanceScenarios,
  LoadedDefinition,
  ReportedContextUsage,
  ReportedRow,
  ScenarioFold,
} from "../../src/conformance/subject";
import type { Json } from "../../src/contract";
import type { ToolHookExtensionApi } from "../../src/pi/toolHookExtension";
import { callMcpTool, initializeMcp, listMcpTools, type McpHttpEntry, type McpToolResult } from "./mcpClient";

export const FAKE_PI_REPLY_PREFIX = "fake reply to: ";
/** The model the fake starts on, named `<provider>/<id>`. */
export const FAKE_PI_MODEL = { provider: "fake", id: "echo", name: "Fake echo" };
/** The other model the fake lists, so a model switch has a target. */
export const FAKE_PI_SECOND_MODEL = { provider: "fake", id: "echo-2", name: "Second fake echo" };
/** Pi's `usage` on every assistant `message_end`; distinct values so a field mix-up shows. */
export const FAKE_PI_MESSAGE_USAGE = { input: 120, output: 45, cacheRead: 30, cacheWrite: 7, totalTokens: 202 };
/** The commands `get_commands` lists, by name without the slash. */
export const FAKE_PI_COMMANDS = {
  /** A prompt template: Pi expands it and plays a turn. */
  turnStarting: "fake-review",
  /** An extension command: Pi handles it without a turn. */
  turnless: "fake-status",
};
/** Pause between two streamed text deltas unless a directive sets its own. */
export const DEFAULT_STREAM_PAUSE_MS = 300;

const SHELL_DESCRIPTION_EXTENSION = "shellDescriptionExtension.ts";
const FAKE_PI_VERSION = "0.84.3";
const FAKE_CONTEXT_WINDOW_TOKENS = 200_000;
const FILE_POLL_INTERVAL_MS = 20;
const PI_PACKAGE = "@earendil-works/pi-coding-agent";
const ABORTED_ERROR_MESSAGE = "Request was aborted";
const BUSY_PROMPT_ERROR =
  "Agent is already processing. Specify streamingBehavior ('steer' or 'followUp') to queue the message.";
const DIRECTIVE_PATTERN = /<fake-pi>(.*?)<\/fake-pi>/gs;
const FRONTMATTER_NAME_PATTERN = /^---\n[\s\S]*?^name:\s*(.+?)\s*$[\s\S]*?^---$/m;
const FAKE_PI_MODELS = [FAKE_PI_MODEL, FAKE_PI_SECOND_MODEL].map((model) => ({
  ...model,
  contextWindow: FAKE_CONTEXT_WINDOW_TOKENS,
  reasoning: true,
}));
const LISTED_COMMANDS = [
  { name: FAKE_PI_COMMANDS.turnStarting, description: "Review the workspace", source: "prompt" },
  { name: FAKE_PI_COMMANDS.turnless, description: "Show the extension's status", source: "extension" },
];
const CANCELLED_DIALOG_ANSWER = "cancelled";
/** Pi's codemode tool and the `--extension` value that loads it. */
const CODEMODE_TOOL = "codemode";
const CODEMODE_EXTENSION = "builtin:codemode";
/** The context-usage extension's widget key and event fields. */
const CONTEXT_USAGE_WIDGET_KEY = "context_usage";
const CONTEXT_USAGE_EVENT_VERSION = 1;
const CHARS_PER_TOKEN = 4;
/** The context-usage extension's categories in its order, by group. */
const PROMPT_CATEGORY_IDS = ["system", "contextFiles", "skills", "tools"] as const;
const CONVERSATION_CATEGORY_IDS = [
  "user",
  "assistant",
  "thinking",
  "toolCalls",
  "toolResults",
  "summaries",
  "other",
] as const;
const FAKE_BUILTIN_TOOL_ITEM = "read";
const FAKE_SKILL_ITEM = "fake-skill";
const FAKE_SYSTEM_ITEM = "(untagged)";
/** The system item of a definition's context files, which Pi gets inside the system prompt. */
const PROJECT_INSTRUCTIONS_ITEM = "project_instructions";
const FAKE_MCP_TOOL = "tool";
/** pi-context-prune's custom message types. */
const CONTEXT_FOLD_TYPE = "context-fold";
const CONTEXT_PRUNE_SUMMARY_TYPE = "context-prune-summary";
/** The custom message type the Pi engine stores an injected context as (`src/pi/transcriptItems.ts`). */
const INJECTED_CONTEXT_TYPE = "harness-bridge.injected-context";

type PiRecord = Record<string, unknown>;
type PiModel = (typeof FAKE_PI_MODELS)[number];
type ToolCallHandler = Parameters<ToolHookExtensionApi["on"]>[1];

/** A dialog as the conformance scenario names it. */
export type FakePiDialog =
  | { kind: "select"; title: string; options: string[] }
  | { kind: "confirm"; title: string; message: string }
  | { kind: "input"; title: string; multiline: boolean; prefill?: string };

/** Pi's `usage` shape: tokens and their cost in USD. */
export type FakePiUsage = {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
  totalTokens: number;
  cost: { input: number; output: number; cacheRead: number; cacheWrite: number; total: number };
};

/** One tool call, played as the agent's own call or as a call a codemode script makes. */
type ToolStep =
  | {
      kind: "tool";
      name: string;
      input: Record<string, unknown>;
      output: string;
      isError?: boolean;
      details?: PiRecord;
      inputPauseMs?: number;
      partialOutputs?: string[];
    }
  | { kind: "writeFile"; path: string; content: string }
  | { kind: "readFile"; path: string }
  | { kind: "callServerTool"; server: string; tool: string; input: { [key: string]: Json } };

/** A call a scripted codemode script makes, as its tool step would play it; `usage` is what its result reports. */
export type CodemodeNestedCall = ToolStep & { usage?: FakePiUsage };

/**
 * A scripted codemode call: its nested `calls` in order, the script's own `usage` (its `models.*` calls), and
 * whether the script catches a failed call's rejection and goes on (`continuesAfterFailure`) or fails with it.
 */
export type CodemodeScript = {
  code: string;
  calls: CodemodeNestedCall[];
  usage?: FakePiUsage;
  continuesAfterFailure: boolean;
};

/** One scripted part of a turn; a prompt carries them as directives. */
type FakePiStep =
  | { kind: "text"; chunks: string[]; pauseMs: number; heldBy?: string }
  | { kind: "reasoning"; text: string }
  | ToolStep
  | ({ kind: "codemode" } & CodemodeScript)
  | { kind: "fail"; message: string }
  | { kind: "recoveredError"; message: string }
  | { kind: "busy"; settledHeldBy?: string }
  | { kind: "childProcess"; cpuMs: number }
  | { kind: "reportUsage"; totalTokens: number[]; pauseMs: number }
  | { kind: "reply"; text: string }
  | { kind: "outsideReply"; text: string; heldBy?: string }
  | { kind: "heldInput"; heldBy: string }
  | { kind: "loadedDefinition" }
  | { kind: "listServerTools"; server: string }
  | { kind: "revealPrompt" }
  | { kind: "revealConversation" }
  | { kind: "revealInjectedContext" }
  | { kind: "revealActiveTools" }
  | { kind: "revealSteer"; unreadMs: number; queuedMs: number }
  | { kind: "dialog"; request: PiRecord }
  | { kind: "extensionUi"; request: PiRecord }
  | { kind: "customMessage"; customType: string; content: string; display: boolean; details?: Json }
  | ({ kind: "fold" } & ScenarioFold)
  | { kind: "prune"; summary: string }
  | { kind: "compact"; summary: string };

/** pi-context-prune's `FoldDetails`, as the fake writes it. */
type PiFold = {
  id: string;
  kind: "qa" | "epoch";
  title: string;
  summary: string;
  ledger: { id: string; text: string }[];
  supersedes: string[];
  fromTs: number;
  toTs: number;
  fromTurn: number;
  toTurn: number;
  children: string[];
  beforeChars?: number;
  afterChars?: number;
};

function directive(step: FakePiStep): string {
  return `<fake-pi>${JSON.stringify(step)}</fake-pi>`;
}

/**
 * Assistant text streamed as one delta per chunk, `pauseMs` apart (also before the first).
 * `heldBy`: a path; after the first of several chunks the stream writes `<path>.asked` and goes on once the file
 * `<path>` exists.
 */
export function streamedText(chunks: string[], options: { pauseMs?: number; heldBy?: string } = {}): string {
  const { pauseMs = DEFAULT_STREAM_PAUSE_MS, heldBy } = options;
  return directive({ kind: "text", chunks, pauseMs, heldBy });
}

/** A thinking block streamed in one delta. */
export function reasoning(text: string): string {
  return directive({ kind: "reasoning", text });
}

/**
 * A tool call with its result; `isError` makes Pi report the execution as failed, `details` is the result's own data.
 * With `inputPauseMs` the arguments stream in two halves, that long apart; `partialOutputs` are what the running tool
 * reports so far, one every `PARTIAL_OUTPUT_PAUSE_MS`.
 */
export function toolCall(call: {
  name: string;
  input: Record<string, unknown>;
  output: string;
  isError?: boolean;
  details?: PiRecord;
  inputPauseMs?: number;
  partialOutputs?: string[];
}): string {
  return directive({ kind: "tool", ...call, isError: call.isError ?? false });
}

/** Pi's `write` tool: the fake really writes `content` to `path`, relative to the session's working directory. */
export function writeFileToolCall(path: string, content: string): string {
  return directive({ kind: "writeFile", path, content });
}

/** Pi's `read` tool: the fake really reads `path`, relative to the session's working directory. */
export function readFileToolCall(path: string): string {
  return directive({ kind: "readFile", path });
}

const SCRIPTED_CODEMODE_SOURCE = "// a script the fake Pi plays, not runs";

/**
 * Pi's `codemode` tool: one script whose nested `calls` play in order as Pi 1.11 plays them; see the header.
 * `code` is the script's source as the call's arguments show it; the fake never runs it.
 */
export function codemodeToolCall(script: {
  calls: CodemodeNestedCall[];
  usage?: FakePiUsage;
  continuesAfterFailure?: boolean;
  code?: string;
}): string {
  const { calls, usage, continuesAfterFailure = false, code = SCRIPTED_CODEMODE_SOURCE } = script;
  return directive({ kind: "codemode", code, calls, usage, continuesAfterFailure });
}

/** Ends the turn with a model error: the assistant message stops with `stopReason: "error"`. */
export function failingTurn(message: string): string {
  return directive({ kind: "fail", message });
}

/** An assistant message that ends on a model error the turn survives: its later steps still play. */
export function recoveredError(message: string): string {
  return directive({ kind: "recoveredError", message });
}

/**
 * Keeps the turn running, without settling, until an `abort` request arrives. With `settledHeldBy` (a path) the fake is
 * then idle, writes `<path>.asked` and emits its `agent_settled` only once the file `<path>` exists.
 */
export function busyUntilAborted(options: { settledHeldBy?: string } = {}): string {
  return directive({ kind: "busy", ...options });
}

/** A child process of the fake that uses `cpuMs` of CPU time and lives until the turn is aborted. */
export function childProcess(cpuMs: number): string {
  return directive({ kind: "childProcess", cpuMs });
}

/** Live token totals the `reportUsage` scenario streams, one per text delta. */
const REPORTED_USAGE_TOTAL_TOKENS = [1_100, 1_200, 1_300];

/** Text streamed as one delta per total, each reporting the open message's live usage of that many tokens. */
export function streamedUsage(totalTokens: number[], options: { pauseMs?: number } = {}): string {
  return directive({ kind: "reportUsage", totalTokens, pauseMs: options.pauseMs ?? DEFAULT_STREAM_PAUSE_MS });
}

/** The conformance scenario `reportUsage`: streams live usage with its text deltas, then runs until aborted. */
export function reportUsage(): string {
  return fakePiPrompt(streamedUsage(REPORTED_USAGE_TOTAL_TOKENS), busyUntilAborted());
}

/** One assistant message of exactly `text`, in one delta; `""` plays no assistant message at all. */
export function reply(text: string): string {
  return directive({ kind: "reply", text });
}

/** One assistant message holding the JSON of the `LoadedDefinition` this process was started with. */
export function loadedDefinition(): string {
  return directive({ kind: "loadedDefinition" });
}

/** One assistant message holding the JSON array of the tool names MCP server `server` lists to this thread. */
export function listServerTools(server: string): string {
  return directive({ kind: "listServerTools", server });
}

/** One call of `tool` on MCP server `server`, shown as Pi's tool `mcp__<server>__<tool>` with the result's text. */
export function callServerTool(server: string, tool: string, input: { [key: string]: Json }): string {
  return directive({ kind: "callServerTool", server, tool, input });
}

/** One assistant message holding the whole prompt text this turn received. */
export function revealPrompt(): string {
  return directive({ kind: "revealPrompt" });
}

/**
 * Nothing in the turn; what a later request outside the session without directives of its own is answered with.
 * `heldBy`: a path; the request writes `<path>.asked` and is answered once the file `<path>` exists.
 */
export function outsideReply(text: string, options: { heldBy?: string } = {}): string {
  return directive({ kind: "outsideReply", text, ...options });
}

/** The message it is in writes `<heldBy>.asked` and is taken once the file `<heldBy>` exists; see the header. */
export function heldInput(heldBy: string): string {
  return directive({ kind: "heldInput", heldBy });
}

/** One assistant message holding the JSON array of the conversation's texts before this turn; see the header. */
export function revealConversation(): string {
  return directive({ kind: "revealConversation" });
}

/**
 * The conformance scenario `revealInjectedContext`: one assistant message holding the JSON array of the injected
 * context texts (custom messages `harness-bridge.injected-context`) the conversation holds at this turn's start.
 */
export function revealInjectedContext(): string {
  return directive({ kind: "revealInjectedContext" });
}

/** One assistant message holding the JSON array of the tool names active as this run starts. */
export function revealActiveTools(): string {
  return directive({ kind: "revealActiveTools" });
}

/**
 * Keeps the turn running until a steer arrives, leaves it unread for `unreadMs`, then reads it and answers one
 * assistant message holding the steer's text. `queuedMs`: how long the steer then stays in Pi's own queue, as while Pi
 * compacts; one dropped from it meanwhile is waited for anew.
 */
export function revealSteer(options: { unreadMs?: number; queuedMs?: number } = {}): string {
  return directive({ kind: "revealSteer", unreadMs: options.unreadMs ?? 0, queuedMs: options.queuedMs ?? 0 });
}

/** How long `holdSteer` leaves its steer unread: long enough for a test to see it pending. */
export const STEER_UNREAD_MS = 3_000;
/** How long a step of the agent lasts while `revealSteer` waits for a steer. */
const STEP_MS = 50;
/** Longer than the engine's interval between two outputs of one call, so each is announced. */
const PARTIAL_OUTPUT_PAUSE_MS = 400;

/** Its first assistant message: once it shows, the turn runs at the harness and a steer reaches it. */
const HOLD_STEER_READY_TEXT = "waiting for a steer";

/** The conformance scenario `holdSteer`: after its first message a steer stays pending for `STEER_UNREAD_MS`. */
export function holdSteer(): string {
  return fakePiPrompt(reply(HOLD_STEER_READY_TEXT), revealSteer({ unreadMs: STEER_UNREAD_MS }));
}

/**
 * One extension dialog, then one assistant message holding the answer Pi received.
 * Pi's `input` has no prefill, only its `editor` (`multiline`) does: an input with `prefill` is refused.
 */
export function askDialog(dialog: FakePiDialog): string {
  return directive({ kind: "dialog", request: extensionUiRequestOf(dialog) });
}

/** Extension `setStatus`: sets line `key` to `text`, or clears it with `null`. */
export function setStatusLine(key: string, text: string | null): string {
  const statusText = text ?? undefined;
  return directive({ kind: "extensionUi", request: { method: "setStatus", statusKey: key, statusText } });
}

/** Extension `notify` with Pi's `notifyType`. */
export function notify(level: "info" | "warning" | "error", message: string): string {
  return directive({ kind: "extensionUi", request: { method: "notify", message, notifyType: level } });
}

/** Extension `setWidget`: shows `lines` under `key`, or clears the widget with `null`. */
export function setWidget(key: string, lines: string[] | null, placement?: string): string {
  const widgetLines = lines ?? undefined;
  return directive({
    kind: "extensionUi",
    request: { method: "setWidget", widgetKey: key, widgetLines, widgetPlacement: placement },
  });
}

/** Extension `sendMessage`: one custom message. */
export function sendCustomMessage(
  customType: string,
  content: string,
  options: { display: boolean; details?: Json },
): string {
  return directive({ kind: "customMessage", customType, content, ...options });
}

/** The context-usage extension's widget, reporting `report` as its breakdown. */
export function reportContextUsage(report: ReportedContextUsage): string {
  const event = { type: CONTEXT_USAGE_WIDGET_KEY, version: CONTEXT_USAGE_EVENT_VERSION, breakdown: piBreakdownOf(report) };
  return setWidget(CONTEXT_USAGE_WIDGET_KEY, [JSON.stringify(event)]);
}

/** pi-context-prune's fold of this process's turns `fromTurn`..`toTurn` (1-based, the running one included). */
export function foldContext(fold: ScenarioFold): string {
  return directive({ kind: "fold", ...fold });
}

/** pi-context-prune's summary pruning every tool call played earlier in the turn. */
export function pruneToolCalls(summary: string): string {
  return directive({ kind: "prune", summary });
}

/** Pi's threshold compaction with `summary`, after the assistant message so far; see the header. */
export function compactContext(summary: string): string {
  return directive({ kind: "compact", summary });
}

const EXTENSION_OUTPUT_REPLY = "done";
/** A tool output of the prune scenario: long enough that pruning it frees more than a short summary takes. */
const PRUNED_LOOKUP_OUTPUT = `found:\n${"a line the lookup matched\n".repeat(20)}`;

/** The Pi subject's conformance scenarios of extension output: status lines, notices, context usage, fold, prune. */
export const FAKE_PI_EXTENSION_SCENARIOS = {
  setStatus: (key, text) => fakePiPrompt(setStatusLine(key, text), reply(EXTENSION_OUTPUT_REPLY)),
  notify: ({ level, text }) => fakePiPrompt(notify(level, text), reply(EXTENSION_OUTPUT_REPLY)),
  reportContextUsage: (report) => fakePiPrompt(reportContextUsage(report), reply(EXTENSION_OUTPUT_REPLY)),
  foldContext,
  pruneContext: (summary) =>
    fakePiPrompt(
      toolCall({ name: "lookup", input: { query: "first" }, output: PRUNED_LOOKUP_OUTPUT }),
      toolCall({ name: "lookup", input: { query: "second" }, output: PRUNED_LOOKUP_OUTPUT }),
      pruneToolCalls(summary),
    ),
} satisfies Pick<
  Required<ConformanceScenarios>,
  "setStatus" | "notify" | "reportContextUsage" | "foldContext" | "pruneContext"
>;

type PiContextItem = { name: string; chars: number };

/** The context-usage extension's `ContextBreakdown` holding `report`'s tokens, at 4 chars per token. */
function piBreakdownOf(report: ReportedContextUsage): PiRecord {
  const itemsOf = (rows: ReportedRow[], prefix = ""): PiContextItem[] =>
    rows.map((row) => ({ name: `${prefix}${row.name}`, chars: row.tokens * CHARS_PER_TOKEN }));
  const skills = report.skills ?? [
    { name: FAKE_SKILL_ITEM, tokens: report.systemPrompt - Math.ceil(report.systemPrompt / 2) },
  ];
  const skillTokens = skills.reduce((sum, skill) => sum + skill.tokens, 0);
  const builtinTools = report.builtinToolRows ?? [{ name: FAKE_BUILTIN_TOOL_ITEM, tokens: report.builtinTools }];
  const mcpToolItems = report.mcpServers.flatMap((server) =>
    itemsOf(server.tools ?? [{ name: FAKE_MCP_TOOL, tokens: server.tokens }], `mcp__${server.name}__`),
  );
  const contextFileTokens = report.contextFiles.reduce((sum, file) => sum + file.tokens, 0);
  const itemsByCategory: Record<(typeof PROMPT_CATEGORY_IDS)[number], PiContextItem[]> = {
    system: itemsOf([
      { name: FAKE_SYSTEM_ITEM, tokens: report.systemPrompt - skillTokens },
      { name: PROJECT_INSTRUCTIONS_ITEM, tokens: contextFileTokens },
    ]),
    skills: itemsOf(skills),
    contextFiles: [],
    tools: [...itemsOf(builtinTools), ...mcpToolItems],
  };
  const promptCategories = PROMPT_CATEGORY_IDS.map((id) => {
    const items = itemsByCategory[id].filter((part) => part.chars > 0);
    const chars = items.reduce((sum, part) => sum + part.chars, 0);
    return { id, label: id, group: "prompt", chars, tokens: chars / CHARS_PER_TOKEN, images: 0, items };
  });
  const conversationTokens = conversationTokensOf(report);
  const conversationCategories = CONVERSATION_CATEGORY_IDS.map((id) => {
    const chars = conversationTokens[id] * CHARS_PER_TOKEN;
    return { id, label: id, group: "conversation", chars, tokens: chars / CHARS_PER_TOKEN, images: 0 };
  });
  const categories = [...promptCategories, ...conversationCategories];
  const totalChars = categories.reduce((sum, category) => sum + category.chars, 0);
  const tokens = totalChars / CHARS_PER_TOKEN;
  return {
    model: `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}`,
    contextWindow: FAKE_CONTEXT_WINDOW_TOKENS,
    usedTokens: tokens,
    tokens,
    estimated: false,
    charsPerToken: { value: CHARS_PER_TOKEN, source: "session", samples: 0 },
    compaction: { enabled: true, reserveTokens: report.compactionReserveTokens ?? 0 },
    totalChars,
    categories,
  };
}

/** The tokens of each conversation category; all 0 when the report names no conversation. */
function conversationTokensOf(report: ReportedContextUsage): Record<(typeof CONVERSATION_CATEGORY_IDS)[number], number> {
  const conversation = report.conversation;
  return {
    user: conversation?.user ?? 0,
    assistant: conversation?.assistant ?? 0,
    thinking: conversation?.thinking ?? 0,
    toolCalls: conversation?.toolCalls ?? 0,
    toolResults: conversation?.toolResults ?? 0,
    summaries: 0,
    other: conversation?.other ?? 0,
  };
}

/** The characters a fold given `freedTokens` replaced and replaced them with: its summary, `freedTokens * 4` fewer. */
function freedCharsOf(request: ScenarioFold): Pick<PiFold, "beforeChars" | "afterChars"> {
  if (request.freedTokens === undefined) return {};
  const afterChars = request.summary.length;
  return { beforeChars: afterChars + request.freedTokens * CHARS_PER_TOKEN, afterChars };
}

function extensionUiRequestOf(dialog: FakePiDialog): PiRecord {
  switch (dialog.kind) {
    case "select":
      return { method: "select", title: dialog.title, options: dialog.options };
    case "confirm":
      return { method: "confirm", title: dialog.title, message: dialog.message };
    case "input":
      if (dialog.multiline) return { method: "editor", title: dialog.title, prefill: dialog.prefill ?? "" };
      if (dialog.prefill !== undefined) {
        throw new Error(`Pi's single-line input dialog takes no prefill, got '${dialog.prefill}'`);
      }
      return { method: "input", title: dialog.title };
  }
}

/** The answer of an `extension_ui_response` as text: the value, `true` / `false`, or `cancelled`. */
function dialogAnswerText(response: PiRecord): string {
  if (typeof response.value === "string") return response.value;
  if (typeof response.confirmed === "boolean") return String(response.confirmed);
  return CANCELLED_DIALOG_ANSWER;
}

type PiMessageContent = string | { type: string; text?: string }[];

function textOf(content: PiMessageContent): string {
  if (typeof content === "string") return content;
  return content.map((part) => (part.type === "text" ? (part.text ?? "") : "")).join("");
}

/** Joins directives (and any plain text) into one prompt. */
export function fakePiPrompt(...parts: string[]): string {
  return parts.join("\n");
}

function stepsOf(promptText: string): FakePiStep[] {
  const steps = [...promptText.matchAll(DIRECTIVE_PATTERN)].map((match) => JSON.parse(match[1]!) as FakePiStep);
  if (steps.length > 0) return steps;
  return [{ kind: "text", chunks: [`${FAKE_PI_REPLY_PREFIX}${promptText}`], pauseMs: 0 }];
}

/** Resolves after `milliseconds`, or at once when `signal` aborts. */
function pause(milliseconds: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolvePause) => {
    if (signal.aborted) return resolvePause();
    const timer = setTimeout(resolvePause, milliseconds);
    signal.addEventListener("abort", () => {
      clearTimeout(timer);
      resolvePause();
    }, { once: true });
  });
}

/** The answers to the extension dialogs this process asked, by request id. */
class DialogAnswers {
  private readonly waiting = new Map<string, (response: PiRecord | undefined) => void>();

  /** Resolves the answer to request `id`, or `undefined` when `signal` aborts first. */
  awaitAnswer(id: string, signal: AbortSignal): Promise<PiRecord | undefined> {
    return new Promise((resolveAnswer) => {
      this.waiting.set(id, resolveAnswer);
      void untilAborted(signal).then(() => {
        this.waiting.delete(id);
        resolveAnswer(undefined);
      });
    });
  }

  /** Hands an `extension_ui_response` to the step waiting for it; one for no open request is dropped, as in Pi. */
  deliver(response: PiRecord): void {
    const id = String(response.id);
    const resolveAnswer = this.waiting.get(id);
    this.waiting.delete(id);
    resolveAnswer?.(response);
  }
}

/** Tells a test by the file `<heldBy>.asked` that the fake waits, until the file `heldBy` exists or `signal` aborts. */
async function untilReleased(heldBy: string, signal?: AbortSignal): Promise<void> {
  await writeFile(`${heldBy}.asked`, "");
  await untilFileExists(heldBy, signal);
}

async function untilFileExists(path: string, signal?: AbortSignal): Promise<void> {
  while (!existsSync(path) && !signal?.aborted) await Bun.sleep(FILE_POLL_INTERVAL_MS);
}

async function runChildProcess(cpuMs: number, signal: AbortSignal): Promise<void> {
  const usedMicroseconds = "process.cpuUsage().user + process.cpuUsage().system";
  const script = `while (${usedMicroseconds} < ${cpuMs * 1000}); setInterval(() => {}, 1000);`;
  const child = Bun.spawn([process.execPath, "-e", script], { stdin: "ignore", stdout: "ignore" });
  await untilAborted(signal);
  child.kill();
  await child.exited;
}

function untilAborted(signal: AbortSignal): Promise<void> {
  return new Promise((resolveWait) => {
    if (signal.aborted) return resolveWait();
    signal.addEventListener("abort", () => resolveWait(), { once: true });
  });
}

/** What one turn plays against: its process's state, and where its records go. */
type TurnSetup = {
  emit: (record: PiRecord) => void;
  signal: AbortSignal;
  launchArguments: string[];
  /** The text of the message that started the turn, as received. */
  promptText: string;
  dialogs: DialogAnswers;
  /** The model whose `provider` / `model` each assistant message reports. */
  currentModel: () => PiModel;
  /** When each turn this process played got its prompt, in ms, this one last. */
  turnStartTimes: readonly number[];
  /** Every fold this process made, oldest first; a fold this turn makes is appended. */
  madeFolds: PiFold[];
  /** The loaded extensions' `tool_call` handlers, in load order. */
  toolCallHandlers: ToolCallHandler[];
  /** The conversation's texts before this turn, oldest first. */
  conversation: readonly string[];
  /** The texts of the injected contexts the conversation holds as this turn starts, oldest first. */
  injectedContexts: readonly string[];
  /** The tool names active as this run starts. */
  activeTools: readonly string[];
};

/** A tool call ready to play: the tool's name and arguments as Pi shows them, and what running it answers. */
type ToolInvocation = {
  toolName: string;
  args: Record<string, unknown>;
  run: () => Promise<McpToolResult>;
  details?: PiRecord;
  inputPauseMs?: number;
  partialOutputs?: string[];
};

function toolInvocationOf(step: ToolStep, launchArguments: string[]): ToolInvocation {
  switch (step.kind) {
    case "tool": {
      const result = { text: step.output, isError: step.isError ?? false };
      const { details, inputPauseMs, partialOutputs } = step;
      return { toolName: step.name, args: step.input, run: async () => result, details, inputPauseMs, partialOutputs };
    }
    case "writeFile": {
      const args = { path: step.path, content: step.content };
      // Run from `args`, which a `tool_call` handler may change, as in Pi
      return { toolName: "write", args, run: () => writeWorkspaceFile(args.path, args.content) };
    }
    case "readFile": {
      const args = { path: step.path };
      return { toolName: "read", args, run: () => readWorkspaceFile(args.path) };
    }
    case "callServerTool": {
      const args = { ...step.input };
      return {
        toolName: `mcp__${step.server}__${step.tool}`,
        args,
        run: () => runMcpToolCall(launchArguments, step.server, step.tool, args),
      };
    }
  }
}

/** Pi's `write`: really writes `content` to `path`, relative to the session's working directory. */
async function writeWorkspaceFile(path: string, content: string): Promise<McpToolResult> {
  const target = resolve(process.cwd(), path);
  await mkdir(dirname(target), { recursive: true });
  await writeFile(target, content);
  return { text: `Successfully wrote ${Buffer.byteLength(content)} bytes to ${path}`, isError: false };
}

/** Pi's `read`: really reads `path`, relative to the session's working directory. */
async function readWorkspaceFile(path: string): Promise<McpToolResult> {
  const target = resolve(process.cwd(), path);
  if (!existsSync(target)) return { text: `File not found: ${path}`, isError: true };
  return { text: await readFile(target, "utf8"), isError: false };
}

/** The event a `tool_call` handler gets; a codemode script's nested call names its caller. */
type ToolCallEvent = Parameters<ToolCallHandler>[0] & { parentToolCallId?: string };

/** Pi's record of one nested call on the codemode result's `nestedCalls`. */
type NestedCallRecord = {
  id: string;
  name: string;
  status: "ok" | "error";
  arguments: Record<string, unknown>;
  durationMs: number;
  error?: string;
};

/** The nested calls a script made: their records, the usages they reported, and why the script failed, if it did. */
type ScriptCallsRun = { records: NestedCallRecord[]; usages: FakePiUsage[]; failure?: string };

/** The sum of `usages` field by field; `undefined` for none. */
function summedUsage(usages: FakePiUsage[]): FakePiUsage | undefined {
  if (usages.length === 0) return undefined;
  const sumOf = (field: (usage: FakePiUsage) => number) => usages.reduce((sum, usage) => sum + field(usage), 0);
  return {
    input: sumOf((usage) => usage.input),
    output: sumOf((usage) => usage.output),
    cacheRead: sumOf((usage) => usage.cacheRead),
    cacheWrite: sumOf((usage) => usage.cacheWrite),
    totalTokens: sumOf((usage) => usage.totalTokens),
    cost: {
      input: sumOf((usage) => usage.cost.input),
      output: sumOf((usage) => usage.cost.output),
      cacheRead: sumOf((usage) => usage.cost.cacheRead),
      cacheWrite: sumOf((usage) => usage.cost.cacheWrite),
      total: sumOf((usage) => usage.cost.total),
    },
  };
}

/** How a list of steps ended. */
type StepsEnding = { kind: "completed" } | { kind: "failed"; message: string } | { kind: "aborted" };

/** Plays steps in the records Pi emits; its subclass decides what a finished message, a steer and the end do. */
abstract class TurnPlayer {
  private content: PiRecord[] | null = null;
  /** When the open assistant message began: the `timestamp` of all its records. */
  protected openedAt = 0;
  /** The open assistant message's live usage, as its `message_update`s carry it; see the header. */
  private openMessageUsage: PiRecord = FAKE_PI_UNREPORTED_USAGE;
  private readonly toolCallIds: string[] = [];
  protected lastFinishedMessage: PiRecord | null = null;
  protected readonly answerTexts: string[] = [];
  /** The file the turn's `agent_settled` waits for, if any. */
  protected settledHeldBy: string | undefined;
  protected readonly emit: (record: PiRecord) => void;
  protected readonly signal: AbortSignal;

  constructor(protected readonly setup: TurnSetup) {
    this.emit = setup.emit;
    this.signal = setup.signal;
  }

  /** Plays the steps as one turn; ends it as settled, failed or aborted. */
  abstract play(steps: FakePiStep[]): Promise<void>;

  /** Emits the `message_end` of `message`, and whatever else Pi does with a finished message. */
  protected abstract finishMessage(message: PiRecord): Promise<void>;

  /** Reads the steer a `revealSteer` step waits for; its text, `undefined` when the turn aborts first. */
  protected abstract readRevealedSteer(unreadMs: number, queuedMs: number): Promise<string | undefined>;

  /** Runs once the result message of `answer`'s tool call ended, before the next model call. */
  protected abstract afterToolResult(answer: PiRecord, toolResult: PiRecord): Promise<void>;

  /** Emits the records that end the turn. */
  protected abstract settle(extra?: PiRecord): Promise<void>;

  /** Compacts the context with `summary` as Pi's threshold compaction does. */
  protected abstract compact(summary: string): Promise<void>;

  protected async playSteps(steps: FakePiStep[]): Promise<StepsEnding> {
    for (const step of steps) {
      if (this.signal.aborted) break;
      if (step.kind === "fail") return { kind: "failed", message: step.message };
      try {
        await this.playStep(step);
      } catch (error) {
        return { kind: "failed", message: error instanceof Error ? error.message : String(error) };
      }
    }
    return this.signal.aborted ? { kind: "aborted" } : { kind: "completed" };
  }

  protected endUnfinished(ending: Exclude<StepsEnding, { kind: "completed" }>): Promise<void> {
    return ending.kind === "failed" ? this.endFailed(ending.message) : this.endAborted();
  }

  private async playStep(step: Exclude<FakePiStep, { kind: "fail" }>): Promise<void> {
    switch (step.kind) {
      case "text":
        return this.streamText(step.chunks, step.pauseMs, step.heldBy);
      case "reasoning":
        return this.streamReasoning(step.text);
      case "tool":
      case "writeFile":
      case "readFile":
      case "callServerTool":
        return this.executeTool(toolInvocationOf(step, this.setup.launchArguments));
      case "codemode":
        return this.executeCodemode(step);
      case "listServerTools": {
        const entry = await mcpEntryOf(this.setup.launchArguments, step.server);
        await initializeMcp(entry);
        const toolNames = (await listMcpTools(entry)).map((tool) => tool.name);
        return this.streamText([JSON.stringify(toolNames)], 0);
      }
      case "recoveredError":
        this.openMessage();
        return this.endMessage({ stopReason: "error", errorMessage: step.message });
      case "busy":
        this.settledHeldBy = step.settledHeldBy;
        return untilAborted(this.signal);
      case "childProcess":
        return runChildProcess(step.cpuMs, this.signal);
      case "reportUsage":
        return this.streamUsage(step.totalTokens, step.pauseMs);
      case "reply":
        if (step.text === "") return;
        return this.streamText([step.text], 0);
      case "outsideReply":
      case "heldInput":
        return;
      case "loadedDefinition": {
        const loaded = await readLoadedDefinition(this.setup.launchArguments);
        return this.streamText([JSON.stringify(loaded)], 0);
      }
      case "revealPrompt":
        return this.streamText([this.setup.promptText], 0);
      case "revealConversation":
        return this.streamText([JSON.stringify(this.setup.conversation)], 0);
      case "revealInjectedContext":
        return this.streamText([JSON.stringify(this.setup.injectedContexts)], 0);
      case "revealActiveTools":
        return this.streamText([JSON.stringify(this.setup.activeTools)], 0);
      case "revealSteer": {
        const steerText = await this.readRevealedSteer(step.unreadMs, step.queuedMs);
        if (steerText === undefined) return;
        return this.streamText([steerText], 0);
      }
      case "dialog": {
        const id = `fake-dialog-${crypto.randomUUID()}`;
        this.emit({ type: "extension_ui_request", id, ...step.request });
        const response = await this.setup.dialogs.awaitAnswer(id, this.signal);
        if (response === undefined) return;
        return this.streamText([dialogAnswerText(response)], 0);
      }
      case "extensionUi":
        this.emit({ type: "extension_ui_request", id: crypto.randomUUID(), ...step.request });
        return;
      case "customMessage":
        return this.sendCustomMessage(step.customType, step.content, step.display, step.details);
      case "fold":
        return this.sendFold(step);
      case "prune": {
        const toolCallRefs = this.toolCallIds.map((toolCallId, index) => ({ shortId: `t${index + 1}`, toolCallId }));
        const details = { toolCallRefs, turnIndex: this.setup.turnStartTimes.length, timestamp: Date.now() };
        return this.sendCustomMessage(CONTEXT_PRUNE_SUMMARY_TYPE, step.summary, false, details);
      }
      case "compact":
        return this.compact(step.summary);
    }
  }

  /** As Pi reads a queued message: between messages, so an open assistant message ends first. */
  protected async readMessage(message: PiRecord): Promise<void> {
    await this.endMessage({ stopReason: "stop" });
    this.emit({ type: "message_start", message });
    await this.finishMessage(message);
  }

  /** As Pi's `sendMessage`: delivered between messages. */
  private sendCustomMessage(customType: string, content: string, display: boolean, details?: unknown): Promise<void> {
    return this.readMessage({ role: "custom", customType, content, display, details, timestamp: Date.now() });
  }

  private sendFold(request: ScenarioFold): Promise<void> {
    const { summary, fromTurn, toTurn } = request;
    const turnStartTimes = this.setup.turnStartTimes;
    const fromTs = turnStartTimes[fromTurn - 1];
    const toTs = turnStartTimes[toTurn - 1];
    if (fromTs === undefined || toTs === undefined || fromTurn > toTurn) {
      throw new Error(`No turns ${fromTurn}..${toTurn} to fold: this process played ${turnStartTimes.length}`);
    }
    const id = `fold-${crypto.randomUUID().slice(0, 8)}`;
    const children = this.uncoveredFoldsWithin(fromTurn, toTurn);
    const addedLedger = (request.ledger ?? []).map((text, index) => ({ id: `${id}-L${index + 1}`, text }));
    const fold: PiFold = {
      id,
      kind: children.length > 0 ? "epoch" : "qa",
      title: request.title ?? summary,
      summary,
      ledger: [...children.flatMap((child) => child.ledger), ...addedLedger],
      supersedes: [],
      fromTs,
      toTs,
      fromTurn,
      toTurn,
      children: children.map((child) => child.id),
      ...freedCharsOf(request),
    };
    this.setup.madeFolds.push(fold);
    return this.sendCustomMessage(CONTEXT_FOLD_TYPE, `[folded ${id}]`, false, { folds: [fold] });
  }

  /** The folds made so far that no other fold covers and whose turns lie within `fromTurn`..`toTurn`. */
  private uncoveredFoldsWithin(fromTurn: number, toTurn: number): PiFold[] {
    const madeFolds = this.setup.madeFolds;
    const coveredIds = new Set(madeFolds.flatMap((fold) => fold.children));
    const isWithin = (fold: PiFold) => fold.fromTurn >= fromTurn && fold.toTurn <= toTurn;
    return madeFolds.filter((fold) => !coveredIds.has(fold.id) && isWithin(fold));
  }

  private async streamText(chunks: string[], pauseMs: number, heldBy?: string): Promise<void> {
    const contentIndex = this.openMessage().length;
    this.emitDelta({ type: "text_start", contentIndex });
    let text = "";
    for (const [index, chunk] of chunks.entries()) {
      if (heldBy !== undefined && index === 1) await untilReleased(heldBy, this.signal);
      if (pauseMs > 0) await pause(pauseMs, this.signal);
      if (this.signal.aborted) break;
      text += chunk;
      this.emitDelta({ type: "text_delta", contentIndex, delta: chunk });
    }
    this.emitDelta({ type: "text_end", contentIndex, content: text });
    this.openMessage().push({ type: "text", text });
    this.answerTexts.push(text);
  }

  /** One text delta per total, each carrying the message's cumulative `usage` as Pi 0.84.2+ attaches it. */
  private async streamUsage(totals: number[], pauseMs: number): Promise<void> {
    const contentIndex = this.openMessage().length;
    this.emitDelta({ type: "text_start", contentIndex });
    let text = "";
    for (const [index, totalTokens] of totals.entries()) {
      if (pauseMs > 0) await pause(pauseMs, this.signal);
      if (this.signal.aborted) break;
      const delta = `usage ${index + 1}\n\n`;
      text += delta;
      const outputTokens = index + 1;
      this.openMessageUsage = { input: totalTokens - outputTokens, output: outputTokens, cacheRead: 0, cacheWrite: 0, totalTokens };
      this.emitDelta({ type: "text_delta", contentIndex, delta });
    }
    this.emitDelta({ type: "text_end", contentIndex, content: text });
    this.openMessage().push({ type: "text", text });
    this.answerTexts.push(text);
  }

  private streamReasoning(text: string): void {
    const contentIndex = this.openMessage().length;
    this.emitDelta({ type: "thinking_start", contentIndex });
    this.emitDelta({ type: "thinking_delta", contentIndex, delta: text });
    this.emitDelta({ type: "thinking_end", contentIndex, content: text });
    this.openMessage().push({ type: "thinking", thinking: text });
  }

  /** As Pi: the assistant message ends on the tool call, the tool runs, its result is a message of its own. */
  private async executeTool({ toolName, args, run, details, inputPauseMs, partialOutputs = [] }: ToolInvocation): Promise<void> {
    const toolCallId = await this.startToolCall(toolName, args, inputPauseMs);
    const blockReason = await this.toolCallBlockReason({ toolCallId, toolName, input: args });
    for (const text of partialOutputs) {
      const partialResult = { content: [{ type: "text", text }] };
      this.emit({ type: "tool_execution_update", toolCallId, toolName, args, partialResult });
      await pause(PARTIAL_OUTPUT_PAUSE_MS, this.signal);
    }
    const outcome = blockReason === undefined ? await run() : { text: blockReason, isError: true };
    await this.endToolCall(toolCallId, toolName, outcome, details && { result: { details }, message: { details } });
  }

  /**
   * As Pi 1.11 plays a codemode call: a tool the turn lacks when codemode is not active, else gated as any tool, then
   * its nested calls between its own `tool_execution_start` and `_end`; its result carries their records and usage.
   */
  private async executeCodemode(script: CodemodeScript): Promise<void> {
    const toolName = CODEMODE_TOOL;
    const args = { code: script.code };
    const toolCallId = await this.startToolCall(toolName, args);
    if (!this.isActive(toolName)) {
      return this.endToolCall(toolCallId, toolName, { text: `Tool ${toolName} not found`, isError: true });
    }
    const blockReason = await this.toolCallBlockReason({ toolCallId, toolName, input: args });
    if (blockReason !== undefined) return this.endToolCall(toolCallId, toolName, { text: blockReason, isError: true });
    const { records, usages, failure } = await this.runScriptCalls(toolCallId, script);
    const text = failure === undefined ? "Script completed" : `Script failed: ${failure}`;
    const details = { calls: records };
    const scriptUsage = script.usage === undefined ? {} : { usage: script.usage };
    const nestedCalls = records.length > 0 ? { nestedCalls: { calls: records, complete: true } } : {};
    const totalUsage = summedUsage(script.usage === undefined ? usages : [...usages, script.usage]);
    const usage = totalUsage === undefined ? {} : { usage: totalUsage };
    await this.endToolCall(toolCallId, toolName, { text, isError: failure !== undefined }, {
      result: { details, ...scriptUsage },
      // Pi emits the stored object itself, so `message_start` already carries its timestamp.
      message: { details, ...nestedCalls, ...usage, timestamp: Date.now() },
    });
  }

  /** Plays the script's calls in order until one fails it; answers the records and usages of those that ran. */
  private async runScriptCalls(callerId: string, script: CodemodeScript): Promise<ScriptCallsRun> {
    const run: ScriptCallsRun = { records: [], usages: [] };
    for (const [index, call] of script.calls.entries()) {
      const invocation = toolInvocationOf(call, this.setup.launchArguments);
      if (!(await this.isReachableByScript(call, invocation.toolName))) {
        run.failure = `TypeError: tools.${invocation.toolName} does not exist`;
        return run;
      }
      const { record, usage } = await this.runNestedCall(`${callerId}/${index + 1}`, callerId, invocation, call.usage);
      run.records.push(record);
      if (usage !== undefined) run.usages.push(usage);
      if (record.status === "error" && !script.continuesAfterFailure) {
        run.failure = record.error;
        return run;
      }
    }
    return run;
  }

  /** One nested call as Pi plays it: events with `parentToolCallId`, gated, no message and no entry. */
  private async runNestedCall(
    toolCallId: string,
    parentToolCallId: string,
    { toolName, args, run }: ToolInvocation,
    reportedUsage: FakePiUsage | undefined,
  ): Promise<{ record: NestedCallRecord; usage?: FakePiUsage }> {
    const startedAt = Date.now();
    this.emit({ type: "tool_execution_start", toolCallId, toolName, args, parentToolCallId });
    const blockReason = await this.toolCallBlockReason({ toolCallId, toolName, input: args, parentToolCallId });
    const isBlocked = blockReason !== undefined;
    const { text, isError } = isBlocked ? { text: blockReason, isError: true } : await run();
    const usage = isBlocked ? undefined : reportedUsage;
    const durationMs = Date.now() - startedAt;
    const result = { content: [{ type: "text", text }], ...(usage === undefined ? {} : { usage }) };
    this.emit({ type: "tool_execution_end", toolCallId, toolName, result, isError, durationMs, parentToolCallId });
    const status = isError ? "error" : "ok";
    const error = isError ? { error: text } : {};
    const record: NestedCallRecord = { id: toolCallId, name: toolName, status, arguments: args, durationMs, ...error };
    return { record, usage };
  }

  /** As codemode's tool proxy: an MCP tool of a server `mcp.json` lists, an active built-in, any other named tool. */
  private async isReachableByScript(call: ToolStep, toolName: string): Promise<boolean> {
    if (call.kind === "callServerTool") {
      const serverNames = await mcpServerNamesIn(valuesOf(this.setup.launchArguments, "--agent-dir").at(-1));
      return serverNames.includes(call.server);
    }
    return !PI_BUILTIN_TOOLS.includes(toolName) || this.isActive(toolName);
  }

  /** Whether the run started with `toolName` active. */
  private isActive(toolName: string): boolean {
    return this.setup.activeTools.includes(toolName);
  }

  /** The assistant message ends on a tool call, which starts executing; answers the call's id. */
  private async startToolCall(toolName: string, args: Record<string, unknown>, inputPauseMs = 0): Promise<string> {
    // Unique as Pi's are: the Pi engine keys its tool items by this id across all threads.
    const toolCallId = `fake-tool-call-${crypto.randomUUID()}`;
    this.toolCallIds.push(toolCallId);
    const contentIndex = this.openMessage().length;
    const toolCall = { type: "toolCall", id: toolCallId, name: toolName, arguments: args };
    this.emitDelta({ type: "toolcall_start", contentIndex, id: toolCallId, toolName });
    const input = JSON.stringify(args);
    const firstLength = inputPauseMs > 0 ? Math.ceil(input.length / 2) : input.length;
    this.emitDelta({ type: "toolcall_delta", contentIndex, delta: input.slice(0, firstLength) });
    if (inputPauseMs > 0) {
      await pause(inputPauseMs, this.signal);
      this.emitDelta({ type: "toolcall_delta", contentIndex, delta: input.slice(firstLength) });
    }
    this.emitDelta({ type: "toolcall_end", contentIndex, toolCall });
    this.openMessage().push(toolCall);
    await this.endMessage({ stopReason: "toolUse" });
    this.emit({ type: "tool_execution_start", toolCallId, toolName, args });
    return toolCallId;
  }

  /** The call's execution ends with `outcome`, then its result message plays; `extras` add to both. */
  private async endToolCall(
    toolCallId: string,
    toolName: string,
    { text, isError }: McpToolResult,
    extras: { result?: PiRecord; message?: PiRecord } = {},
  ): Promise<void> {
    const content = [{ type: "text", text }];
    this.emit({ type: "tool_execution_end", toolCallId, toolName, isError, result: { content, ...extras.result } });
    const toolResult = { role: "toolResult", toolCallId, toolName, content, isError, ...extras.message };
    this.emit({ type: "message_start", message: toolResult });
    const answer = this.lastFinishedMessage!;
    await this.finishMessage(toolResult);
    await this.afterToolResult(answer, toolResult);
  }

  /** As Pi: each `tool_call` handler in turn; the first block's reason, `undefined` when none blocks. */
  private async toolCallBlockReason(event: ToolCallEvent): Promise<string | undefined> {
    const askForInput = (title: string, placeholder?: string) =>
      askInput(this.emit, this.setup.dialogs, this.signal, title, placeholder);
    const context = { ui: { input: askForInput } };
    for (const handler of this.setup.toolCallHandlers) {
      const outcome = await handler(event, context);
      if (outcome?.block) return outcome.reason;
    }
    return undefined;
  }

  private async endFailed(errorMessage: string): Promise<void> {
    this.openMessage();
    await this.endMessage({ stopReason: "error", errorMessage });
    await this.settle();
  }

  protected async endAborted(): Promise<void> {
    this.openMessage();
    await this.endMessage({ stopReason: "aborted", errorMessage: ABORTED_ERROR_MESSAGE });
    await this.settle({ aborted: true });
  }

  private openMessage(): PiRecord[] {
    if (this.content === null) {
      this.content = [];
      this.openedAt = Date.now();
      this.openMessageUsage = FAKE_PI_UNREPORTED_USAGE;
      this.emit({ type: "message_start", message: this.assistantMessageOf([], { stopReason: "stop" }) });
    }
    return this.content;
  }

  /** An assistant message without content: a model call that answered nothing. */
  protected async answerNothing(): Promise<void> {
    this.openMessage();
    await this.endMessage({ stopReason: "stop" });
  }

  protected async endMessage(ending: AssistantEnding): Promise<void> {
    if (this.content === null) return;
    const content = this.content;
    this.content = null;
    await this.finishMessage(this.assistantMessageOf(content, ending));
  }

  protected assistantMessageOf(content: PiRecord[], ending: AssistantEnding): PiRecord {
    const { provider, id: model } = this.setup.currentModel();
    return { role: "assistant", content, provider, model, usage: FAKE_PI_MESSAGE_USAGE, ...ending };
  }

  private emitDelta(assistantMessageEvent: PiRecord): void {
    this.emit({ type: "message_update", usage: this.openMessageUsage, assistantMessageEvent });
  }
}

type AssistantEnding = { stopReason: string; errorMessage?: string };

/** Pi's `ui.input` in RPC mode: the value answered, `undefined` when cancelled or `signal` aborts. */
async function askInput(
  emit: (record: PiRecord) => void,
  dialogs: DialogAnswers,
  signal: AbortSignal,
  title: string,
  placeholder: string | undefined,
): Promise<string | undefined> {
  const id = `fake-dialog-${crypto.randomUUID()}`;
  emit({ type: "extension_ui_request", id, method: "input", title, placeholder });
  const response = await dialogs.awaitAnswer(id, signal);
  return typeof response?.value === "string" ? response.value : undefined;
}

function runFakePi(argv: string[]): void {
  if (argv.includes("--version")) {
    console.log(FAKE_PI_VERSION);
    return;
  }
  void runNativeFakePi(argv);
}

function isModelNamed(model: PiModel, request: PiRecord): boolean {
  return model.provider === request.provider && model.id === request.modelId;
}

/** A prompt invoking the turnless command, with or without arguments. */
function isTurnlessCommand(prompt: PiRecord): boolean {
  const commandName = /^\/(\S+)/.exec(String(prompt.message ?? ""))?.[1];
  return prompt.type === "prompt" && commandName === FAKE_PI_COMMANDS.turnless;
}

/** What the launch passed this process; see the header for where each part comes from. */
async function readLoadedDefinition(argv: string[]): Promise<LoadedDefinition> {
  const tools = [...selectedToolsOf(argv), ...(await keptMcpToolsOf(argv))];
  const promptSources = [...valuesOf(argv, "--system-prompt"), ...valuesOf(argv, "--append-system-prompt")];
  const prompts = await Promise.all(promptSources.map(textOrFileContent));
  const skillNames = await Promise.all(valuesOf(argv, "--skill").map(skillName));
  const mcpServerNames = await mcpServerNamesIn(valuesOf(argv, "--agent-dir").at(-1));
  const instructions = [...prompts, ...skillNames, ...mcpServerNames].filter((part) => part.trim() !== "");
  return { tools, instructions: instructions.join("\n\n") };
}

/** The built-in and extension tools `--tools` turns on and `--exclude-tools` leaves. */
function selectedToolsOf(argv: string[]): string[] {
  const selectedNames = toolSelectionOf(argv).map((entry) => entry.replace(/^\+/, ""));
  const isRegistered = (name: string) =>
    PI_BUILTIN_TOOLS.includes(name) || (name === CODEMODE_TOOL && isCodemodeLoaded(argv));
  return selectedNames.filter((name) => isRegistered(name) && !isExcludedTool(argv, name));
}

/**
 * The MCP tools Pi keeps registered, and so callable: an allowlist drops an unlisted one only when one of its entries
 * starts with `mcp__`.
 */
async function keptMcpToolsOf(argv: string[]): Promise<string[]> {
  if (argv.includes("--no-tools")) return [];
  const selection = toolSelectionOf(argv);
  const isFilteringAllowlist = !selection.some(isToolModifier) && selection.some((entry) => entry.startsWith("mcp__"));
  const config = await readPiMcpConfig(valuesOf(argv, "--agent-dir").at(-1));
  const httpServers = Object.entries(config.mcpServers ?? {}).filter(([, entry]) => entry.url !== undefined);
  const toolNames = await Promise.all(
    httpServers.map(async ([server]) => {
      const entry = await mcpEntryOf(argv, server);
      await initializeMcp(entry);
      return (await listMcpTools(entry)).map((tool) => `mcp__${server}__${tool.name}`);
    }),
  );
  return toolNames
    .flat()
    .filter((name) => !isExcludedTool(argv, name) && (!isFilteringAllowlist || selection.includes(name)));
}

function isExcludedTool(argv: string[], name: string): boolean {
  return valuesOf(argv, "--exclude-tools").at(-1)?.split(",").includes(name) ?? false;
}

/** Every value that follows `flag` in `argv`, in order. */
function valuesOf(argv: string[], flag: string): string[] {
  return argv.flatMap((argument, index) => (argument === flag && index + 1 < argv.length ? [argv[index + 1]!] : []));
}

/** As Pi reads a prompt argument: the file's content when it names an existing file, else the text itself. */
async function textOrFileContent(value: string): Promise<string> {
  return value !== "" && existsSync(value) ? readFile(value, "utf8") : value;
}

async function skillName(skillDirectory: string): Promise<string> {
  const skillFile = await readFile(join(skillDirectory, "SKILL.md"), "utf8");
  const name = FRONTMATTER_NAME_PATTERN.exec(skillFile)?.[1];
  if (name === undefined) throw new Error(`${skillDirectory}/SKILL.md has no frontmatter name`);
  return name;
}

/** `mcp.json` in the thread's agent dir; only the fields the fake reads. */
type PiMcpConfig = { mcpServers?: Record<string, { url?: string; headers?: Record<string, string> }> };

async function readPiMcpConfig(agentDirectory: string | undefined): Promise<PiMcpConfig> {
  const configPath = agentDirectory === undefined ? undefined : join(agentDirectory, "mcp.json");
  if (configPath === undefined || !existsSync(configPath)) return {};
  return JSON.parse(await readFile(configPath, "utf8")) as PiMcpConfig;
}

async function mcpServerNamesIn(agentDirectory: string | undefined): Promise<string[]> {
  const config = await readPiMcpConfig(agentDirectory);
  return Object.keys(config.mcpServers ?? {});
}

/** The HTTP entry of `server` in the agent dir's `mcp.json`, its header values unescaped as Pi does. */
async function mcpEntryOf(argv: string[], server: string): Promise<McpHttpEntry> {
  const config = await readPiMcpConfig(valuesOf(argv, "--agent-dir").at(-1));
  const entry = config.mcpServers?.[server];
  if (entry?.url === undefined) throw new Error(`mcp.json has no HTTP MCP server '${server}'`);
  const headers = Object.entries(entry.headers ?? {}).map(([name, value]) => [name, value.replace(/\$([$!])/g, "$1")]);
  return { url: entry.url, headers: Object.fromEntries(headers) };
}

/** One MCP tool call; any failure to reach the server is a failed call holding its message. */
async function runMcpToolCall(
  argv: string[],
  server: string,
  tool: string,
  input: { [key: string]: Json },
): Promise<McpToolResult> {
  try {
    const entry = await mcpEntryOf(argv, server);
    await initializeMcp(entry);
    return await callMcpTool(entry, tool, input);
  } catch (error) {
    return { text: error instanceof Error ? error.message : String(error), isError: true };
  }
}

/** The argv flag on the fake's command line, by which a test finds its running processes. */
export const FAKE_PI_NATIVE_FLAG = "--fake-pi-native";

/** The command running the fake, without Pi's own arguments: the Pi engine's `piCommand`. */
export function fakePiNativeCommand(): string[] {
  return [process.execPath, import.meta.path, FAKE_PI_NATIVE_FLAG];
}

/** Pi's `usage.cost` on every assistant message, in USD. */
export const FAKE_PI_MESSAGE_COST = { input: 0.0006, output: 0.0009, cacheRead: 0.00003, cacheWrite: 0.00004, total: 0.00157 };
/** Input tokens an assistant message's usage adds per message of the conversation it answers beyond the first. */
export const FAKE_PI_INPUT_TOKENS_PER_MESSAGE = 50;
const FAKE_PI_API = "fake-messages";
/** A `message_update`'s `usage` until `reportUsage` reports one: Pi's zero usage before the provider reports one, without `cost`. */
const FAKE_PI_UNREPORTED_USAGE = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 };
const FAKE_PI_START_THINKING_LEVEL = "off";
const STDOUT_DESCRIPTOR = 1;
const SESSION_FORMAT_VERSION = 3;
const ENTRY_ID_LENGTH = 8;
const UNKNOWN_EXTENSION_PATH = "<fake-pi>";
/** Entry types whose own fields Pi writes before `id`, `parentId` and `timestamp`. */
const PAYLOAD_FIRST_ENTRY_TYPES = new Set(["custom", "custom_message"]);
const EXTENSION_COMMAND_PATTERN = /^\/(\S+)(?:\s+([\s\S]*))?$/;

type SessionHeader = { type: "session"; version: number; id: string; timestamp: string; cwd: string };
type SessionEntry = PiRecord & { type: string; id: string; parentId: string | null; timestamp: string };

/** Pi's session manager: the file's entries in memory, the file written lazily and then appended line by line. */
class NativeSession {
  private readonly entryById = new Map<string, SessionEntry>();
  leafId: string | null = null;

  private constructor(
    readonly path: string,
    readonly header: SessionHeader,
    readonly entries: SessionEntry[],
    /** False under `--no-session`: nothing reaches a file. */
    private readonly isPersisted: boolean,
    /** Whether the file holds the header and every entry so far. */
    private isFlushed: boolean,
  ) {
    for (const entry of entries) this.entryById.set(entry.id, entry);
    this.leafId = entries.at(-1)?.id ?? null;
  }

  /** The session the launch names: `--session <path>` (loaded when it has content), else a new one. */
  static open(argv: string[]): NativeSession {
    const isPersisted = !argv.includes("--no-session");
    const newSessionId = valuesOf(argv, "--session-id").at(-1);
    const namedSession = valuesOf(argv, "--session").at(-1);
    if (namedSession === undefined) {
      const header = newSessionHeader(newSessionId);
      return new NativeSession(defaultSessionPath(argv, header), header, [], isPersisted, false);
    }
    if (!isSessionPath(namedSession)) throw new Error(`The fake Pi opens sessions by path only, got '${namedSession}'`);
    return NativeSession.load(resolve(namedSession), isPersisted, newSessionId);
  }

  /** The session file at `path`; a missing or empty one is a new session bound to it. */
  static load(path: string, isPersisted: boolean, newSessionId?: string): NativeSession {
    const lines = existsSync(path) ? readFileSync(path, "utf8").split("\n").filter((line) => line.trim() !== "") : [];
    const [headerLine, ...entryLines] = lines;
    if (headerLine === undefined) return new NativeSession(path, newSessionHeader(newSessionId), [], isPersisted, false);
    const header = parsedLine(headerLine);
    if (header?.type !== "session") throw new Error(`${path} does not start with a session header`);
    const entries = entryLines.flatMap((line) => parsedLine(line) ?? []) as SessionEntry[];
    return new NativeSession(path, header as SessionHeader, entries, isPersisted, true);
  }

  get name(): string | undefined {
    const latest = this.entries.findLast((entry) => entry.type === "session_info");
    return latest === undefined ? undefined : String(latest.name);
  }

  /** Appends an entry of `type` holding `fields`, chained to the leaf, with Pi's key order. */
  append(type: string, fields: PiRecord): SessionEntry {
    const base = { id: this.newEntryId(), parentId: this.leafId, timestamp: new Date().toISOString() };
    const ordered = PAYLOAD_FIRST_ENTRY_TYPES.has(type) ? { type, ...fields, ...base } : { type, ...base, ...fields };
    const entry = ordered as SessionEntry;
    this.entries.push(entry);
    this.entryById.set(entry.id, entry);
    this.leafId = entry.id;
    this.persist(entry);
    return entry;
  }

  /** Appends a finished message: a `custom_message` entry for a custom one, else a `message` entry. */
  appendMessage(message: PiRecord): SessionEntry {
    if (message.role !== "custom") return this.append("message", { message });
    const { customType, content, display, details } = message;
    return this.append("custom_message", { customType, content, display, details });
  }

  /** The active branch: the walk from the leaf to the root, oldest first. */
  branch(): SessionEntry[] {
    const path: SessionEntry[] = [];
    for (let entry = this.entryAt(this.leafId); entry !== undefined; entry = this.entryAt(entry.parentId)) {
      path.push(entry);
    }
    return path.reverse();
  }

  /**
   * Moves the leaf as Pi's tree navigation does: onto `targetId`, or onto its parent for a user message or a
   * custom message (Pi puts their text back into the editor). Appends nothing; throws for an unknown entry.
   */
  navigateTo(targetId: string): void {
    const target = this.entryById.get(targetId);
    if (target === undefined) throw new Error(`Entry ${targetId} not found`);
    const isUserMessage = target.type === "message" && (target.message as PiRecord).role === "user";
    const isLeftAtParent = isUserMessage || target.type === "custom_message";
    this.leafId = isLeftAtParent ? target.parentId : target.id;
  }

  /** The active branch's messages as Pi's agent holds them. */
  messages(): PiRecord[] {
    return this.branch().flatMap((entry) => {
      if (entry.type === "message") return [entry.message as PiRecord];
      if (entry.type !== "custom_message") return [];
      const { customType, content, display, details } = entry;
      return [{ role: "custom", customType, content, display, details, timestamp: Date.parse(entry.timestamp) }];
    });
  }

  /** The entries appended after entry `since` (all without it); `undefined` for an unknown id. */
  entriesAfter(since: string | undefined): SessionEntry[] | undefined {
    if (since === undefined) return [...this.entries];
    const index = this.entries.findIndex((entry) => entry.id === since);
    return index === -1 ? undefined : this.entries.slice(index + 1);
  }

  private entryAt(id: string | null): SessionEntry | undefined {
    return id === null ? undefined : this.entryById.get(id);
  }

  /** As Pi: nothing is written before the first user or assistant message, then the whole file at once. */
  private persist(entry: SessionEntry): void {
    if (!this.isPersisted) return;
    if (this.isFlushed) return appendFileSync(this.path, `${JSON.stringify(entry)}\n`);
    if (!this.hasConversation()) return;
    mkdirSync(dirname(this.path), { recursive: true });
    writeFileSync(this.path, [this.header, ...this.entries].map((line) => `${JSON.stringify(line)}\n`).join(""));
    this.isFlushed = true;
  }

  private hasConversation(): boolean {
    return this.entries.some((entry) => {
      const role = (entry.message as PiRecord | undefined)?.role;
      return entry.type === "message" && (role === "user" || role === "assistant");
    });
  }

  private newEntryId(): string {
    while (true) {
      const id = crypto.randomUUID().slice(0, ENTRY_ID_LENGTH);
      if (!this.entryById.has(id)) return id;
    }
  }
}

function newSessionHeader(sessionId: string | undefined): SessionHeader {
  const id = sessionId ?? Bun.randomUUIDv7();
  return { type: "session", version: SESSION_FORMAT_VERSION, id, timestamp: new Date().toISOString(), cwd: process.cwd() };
}

/** As Pi reads `--session`: a value with `/` or ending `.jsonl` is a path, anything else a session id. */
function isSessionPath(value: string): boolean {
  return value.includes("/") || value.endsWith(".jsonl");
}

/** Pi's default location: `<agentDir>/sessions/--<cwd>--/<timestamp>_<id>.jsonl`. */
function defaultSessionPath(argv: string[], header: SessionHeader): string {
  const agentDirectory = agentDirectoryOf(argv);
  const cwdFolder = `--${header.cwd.replace(/^\//, "").replace(/[/\\:]/g, "-")}--`;
  const fileName = `${header.timestamp.replace(/[:.]/g, "-")}_${header.id}.jsonl`;
  return join(agentDirectory, "sessions", cwdFolder, fileName);
}

/**
 * As Pi's `set_model`: the agent dir's `settings.json` level for `model` (`modelThinkingLevels`), else its
 * `defaultThinkingLevel`, else the current level. Pi's clamping to the model's levels is left out.
 */
function thinkingLevelForModelSwitch(argv: string[], model: PiModel, currentLevel: string): string {
  const settingsPath = join(agentDirectoryOf(argv), "settings.json");
  if (!existsSync(settingsPath)) return currentLevel;
  const settings = JSON.parse(readFileSync(settingsPath, "utf8")) as {
    defaultThinkingLevel?: string;
    modelThinkingLevels?: Record<string, string>;
  };
  return settings.modelThinkingLevels?.[`${model.provider}/${model.id}`] ?? settings.defaultThinkingLevel ?? currentLevel;
}

/** As Pi: `--agent-dir` beats `PI_CODING_AGENT_DIR` beats `~/.pi/agent`. */
function agentDirectoryOf(argv: string[]): string {
  const named = valuesOf(argv, "--agent-dir").at(-1) ?? process.env.PI_CODING_AGENT_DIR;
  return resolve(named ?? join(process.env.HOME ?? "", ".pi", "agent"));
}

/** A JSON line of a session file; `undefined` for a line cut off mid-write, which Pi skips. */
function parsedLine(line: string): PiRecord | undefined {
  try {
    return JSON.parse(line) as PiRecord;
  } catch {
    return undefined;
  }
}

/** A message Pi holds for a running turn: a user's steer or follow-up, or an extension's custom message. */
type QueuedMessage = { message: PiRecord; isUserInput: boolean };
type QueueBehavior = "steer" | "followUp";

/** Pi's steering and follow-up queues; as in Pi only user input shows in `queue_update` and counts as pending. */
class MessageQueues {
  private readonly steering: QueuedMessage[] = [];
  private readonly followUp: QueuedMessage[] = [];

  queue(behavior: QueueBehavior, queued: QueuedMessage): void {
    (behavior === "steer" ? this.steering : this.followUp).push(queued);
    if (queued.isUserInput) this.emitUpdate();
  }

  get hasSteer(): boolean {
    return this.steering.length > 0;
  }

  get pendingCount(): number {
    const { steering, followUp } = this.userTexts();
    return steering.length + followUp.length;
  }

  userTexts(): { steering: string[]; followUp: string[] } {
    const textsOf = (queue: QueuedMessage[]) =>
      queue.filter((queued) => queued.isUserInput).map((queued) => contentText(queued.message.content));
    return { steering: textsOf(this.steering), followUp: textsOf(this.followUp) };
  }

  /** Empties both queues, custom messages too; answers the user texts that were queued. */
  clear(): { steering: string[]; followUp: string[] } {
    const cleared = this.userTexts();
    this.steering.splice(0);
    this.followUp.splice(0);
    this.emitUpdate();
    return cleared;
  }

  takeSteer(): QueuedMessage | undefined {
    return this.take(this.steering);
  }

  /** What Pi reads when the model stops: the oldest steer, else the oldest follow-up. */
  takeNext(): QueuedMessage | undefined {
    return this.take(this.steering) ?? this.take(this.followUp);
  }

  private take(queue: QueuedMessage[]): QueuedMessage | undefined {
    const queued = queue.shift();
    if (queued?.isUserInput) this.emitUpdate();
    return queued;
  }

  private emitUpdate(): void {
    emitRecord({ type: "queue_update", ...this.userTexts() });
  }
}

/** What a native turn needs of its process beyond the shared setup. */
type NativeTurnHost = {
  queues: MessageQueues;
  /** The messages the turn starts with: a declaration of changed tools, if any, then its prompt or custom message. */
  firstMessages: PiRecord[];
  /** The number of messages on the active branch: the conversation the next assistant message answers. */
  conversationLength(): number;
  /** Runs the `message_end` handlers, emits the message's end and appends its entry. */
  finishMessage(message: PiRecord): Promise<void>;
  /** Runs the `agent_start` handlers, which Pi awaits before the run's first message. */
  beginRun(): Promise<void>;
  /** Runs the `turn_end` handlers, which Pi awaits right before it reads steers. */
  endStep(message: PiRecord | null, toolResults: PiRecord[]): Promise<void>;
  /** Runs the `context` handlers, as Pi does before a model call. */
  requestModel(): Promise<void>;
  settle(isAborted: boolean, settledHeldBy: string | undefined): Promise<void>;
  compact(summary: string): void;
};

/** A turn of the native Pi: every finished message becomes an entry, queued messages are read as Pi reads them. */
class NativeTurnPlayer extends TurnPlayer {
  constructor(
    setup: TurnSetup,
    private readonly host: NativeTurnHost,
  ) {
    super(setup);
  }

  async play(steps: FakePiStep[]): Promise<void> {
    await this.host.beginRun();
    this.emit({ type: "agent_start" });
    for (const message of this.host.firstMessages) await this.readMessage(message);
    await this.host.requestModel();
    let ending = await this.playSteps(steps);
    while (ending.kind === "completed") {
      await this.endMessage({ stopReason: "stop" });
      if (!this.isAnswered()) await this.answerNothing();
      await this.host.endStep(this.lastFinishedMessage, []);
      if (this.signal.aborted) return this.endAborted();
      // Pi calls the model again for every steer or follow-up still queued, one at a time.
      const queued = this.host.queues.takeNext();
      if (queued === undefined) return this.settle();
      await this.readMessage(queued.message);
      ending = await this.playSteps(stepsOf(contentText(queued.message.content)));
    }
    return this.endUnfinished(ending);
  }

  protected finishMessage(message: PiRecord): Promise<void> {
    this.lastFinishedMessage = message;
    return this.host.finishMessage(message);
  }

  /**
   * Whether the last message ends a model answer. As Pi: a tool result, a read message or an extension's custom
   * message is followed by one more model call, so the script's steps stand for an answer that may say nothing.
   */
  private isAnswered(): boolean {
    const message = this.lastFinishedMessage;
    return message?.role === "assistant" && message.stopReason !== "toolUse";
  }

  protected async readRevealedSteer(unreadMs: number, queuedMs: number): Promise<string | undefined> {
    if (unreadMs > 0) await pause(unreadMs, this.signal);
    // Stands for an agent working on step by step: at each step's end it asks for steers.
    while (!this.signal.aborted && !this.host.queues.hasSteer) {
      await this.host.endStep(this.lastFinishedMessage, []);
      await pause(this.host.queues.hasSteer ? queuedMs : STEP_MS, this.signal);
    }
    if (this.signal.aborted) return undefined;
    await this.endMessage({ stopReason: "stop" });
    const queued = this.host.queues.takeSteer();
    if (queued === undefined) return undefined;
    await this.readMessage(queued.message);
    return contentText(queued.message.content);
  }

  /** Pi reads one steer after a tool's result, before the next model call. */
  protected async afterToolResult(answer: PiRecord, toolResult: PiRecord): Promise<void> {
    await this.host.endStep(answer, [toolResult]);
    if (this.signal.aborted) return;
    const queued = this.host.queues.takeSteer();
    if (queued !== undefined) await this.readMessage(queued.message);
  }

  protected async settle(extra: PiRecord = {}): Promise<void> {
    await this.host.settle(extra.aborted === true, this.settledHeldBy);
  }

  /** As Pi: a threshold compaction runs once an assistant message ended. */
  protected async compact(summary: string): Promise<void> {
    await this.endMessage({ stopReason: "stop" });
    this.host.compact(summary);
  }

  protected assistantMessageOf(content: PiRecord[], ending: AssistantEnding): PiRecord {
    const usage = { ...usageAnswering(this.host.conversationLength()), cost: FAKE_PI_MESSAGE_COST };
    return { ...super.assistantMessageOf(content, ending), api: FAKE_PI_API, usage, timestamp: this.openedAt };
  }
}

/** The answer to a request made outside the session; see the header. */
async function outsideAnswerOf(model: PiModel, messages: PiRecord[]): Promise<PiRecord> {
  const answer = (content: PiRecord[], ending: AssistantEnding): PiRecord => ({
    role: "assistant",
    content,
    provider: model.provider,
    model: model.id,
    usage: { ...FAKE_PI_MESSAGE_USAGE, cost: FAKE_PI_MESSAGE_COST },
    ...ending,
  });
  const answerText = (text: string) => answer([{ type: "text", text }], { stopReason: "stop" });
  const question = contentText(messages.at(-1)?.content);
  const [step] = stepsOf(question);
  if (step?.kind === "reply") return answerText(step.text);
  if (step?.kind === "fail") return answer([], { stopReason: "error", errorMessage: step.message });
  if (step?.kind === "tool") {
    return answer([{ type: "toolCall", id: "outside-call", name: step.name, arguments: step.input }], { stopReason: "toolUse" });
  }
  if (step?.kind !== "revealConversation") {
    const scripted = messages.slice(0, -1).flatMap((message) => stepsOf(contentText(message.content))).findLast((earlierStep) => earlierStep.kind === "outsideReply");
    if (scripted?.heldBy !== undefined) await untilReleased(scripted.heldBy);
    return answerText(scripted?.text ?? `${FAKE_PI_REPLY_PREFIX}${question}`);
  }
  const earlier = messages.slice(0, -1).filter((message) => message.role !== "system");
  return answerText(JSON.stringify(earlier.map((message) => contentText(message.content))));
}

/** The usage of an assistant message answering `conversationLength` messages: `FAKE_PI_MESSAGE_USAGE` for one. */
function usageAnswering(conversationLength: number): typeof FAKE_PI_MESSAGE_USAGE {
  const extraInputTokens = Math.max(0, conversationLength - 1) * FAKE_PI_INPUT_TOKENS_PER_MESSAGE;
  const { input, totalTokens } = FAKE_PI_MESSAGE_USAGE;
  return { ...FAKE_PI_MESSAGE_USAGE, input: input + extraInputTokens, totalTokens: totalTokens + extraInputTokens };
}

/** The context Pi hands an extension's handlers and commands; the subset the fake offers. */
type ExtensionContext = {
  cwd: string;
  hasUI: boolean;
  isIdle(): boolean;
  abort(): void;
  sessionManager: {
    getCwd(): string;
    getSessionId(): string;
    getSessionFile(): string;
    getSessionName(): string | undefined;
    getHeader(): SessionHeader;
    getEntries(): SessionEntry[];
    getBranch(): SessionEntry[];
    getLeafId(): string | null;
    buildSessionProjection(): { entries: { sourceEntry: SessionEntry }[]; messages: PiRecord[] };
  };
  model: PiModel;
  modelRegistry: { streamSimple(model: PiModel, request: { messages: PiRecord[] }): { result(): Promise<PiRecord> } };
  getSystemPrompt(): string;
  ui: {
    input(title: string, placeholder?: string): Promise<string | undefined>;
    notify(message: string, notifyType?: string): void;
    setStatus(statusKey: string, statusText?: string): void;
  };
};
/** Pi gives `navigateTree` to command handlers only. Options are not read. */
type CommandContext = ExtensionContext & {
  navigateTree(targetId: string, options?: PiRecord): Promise<{ cancelled: boolean }>;
};
type ExtensionHandler = (event: PiRecord, context: ExtensionContext) => unknown;
type ExtensionCommand = { description?: string; handler: (args: string, context: CommandContext) => unknown };
type CustomMessageInput = { customType: string; content?: unknown; display?: boolean; details?: unknown };
type SendMessageOptions = { triggerTurn?: boolean; deliverAs?: QueueBehavior };
/** Pi's extension API; the subset the fake offers. */
type ExtensionApi = {
  on(event: string, handler: ExtensionHandler): void;
  registerCommand(name: string, command: ExtensionCommand): void;
  appendEntry(customType: string, data?: unknown): void;
  sendMessage(message: CustomMessageInput, options?: SendMessageOptions): void;
  getThinkingLevel(): string;
  getActiveTools(): string[];
  setActiveTools(toolNames: string[]): void;
};
type ToolCallOutcome = Awaited<ReturnType<ToolCallHandler>>;

/** One run of the native Pi: from a prompt (or a custom message) to `agent_settled`. */
type NativeRun = { controller: AbortController; settled: ReturnType<typeof Promise.withResolvers<void>> };
/** Answers one RPC request. */
type Reply = { answer(data?: unknown): void; refuse(error: string): void };

/**
 * The fake's records on the wire, as JSON lines. Read from Bun's `console` and written to the descriptor: loading
 * `process.stdin` with `node:readline`, and `process.stdout`, would add half again to the CPU time of the fake's start.
 */
class RecordWire {
  /** Takes stdin's next record; replaced by `NativeFakePi`. */
  receive: (line: string) => void = () => {};

  send(line: string): void {
    writeSync(STDOUT_DESCRIPTOR, `${line}\n`);
  }

  /** Hands stdin's records on until it closes. */
  async readStdin(): Promise<void> {
    for await (const line of console) {
      if (line.trim().length > 0) this.receive(line);
    }
  }
}

const wire = new RecordWire();

function emitRecord(record: PiRecord): void {
  wire.send(JSON.stringify(record));
}

async function runNativeFakePi(argv: string[]): Promise<void> {
  try {
    await new NativeFakePi(argv).start();
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    process.exit(1);
  }
}

/**
 * Answers a later `import("@earendil-works/pi-coding-agent")`, as the engine's extension does for `convertToLlm`, with
 * Pi's one module holding it: a real Pi has the package loaded already, here loading it whole would take a third of a
 * second of CPU time per process.
 */
function narrowLaterPiPackageImports(): void {
  const importMessagesModule = () => {
    const packageEntry = Bun.resolveSync(PI_PACKAGE, import.meta.dir);
    return import(join(dirname(packageEntry), "core", "messages.js"));
  };
  Bun.plugin({
    name: "narrow-pi-package",
    setup: (build) => void build.module(PI_PACKAGE, async () => ({ loader: "object", exports: await importMessagesModule() })),
  });
}

/** The fake Pi: its RPC commands, its runs and its extension host. */
class NativeFakePi {
  private readonly session: NativeSession;
  private run: NativeRun | null = null;
  private model: PiModel;
  private thinkingLevel: string;
  private readonly registeredTools: ReadonlySet<string>;
  private activeTools: string[];
  private readonly queues = new MessageQueues();
  private readonly dialogs = new DialogAnswers();
  private readonly handlersByEvent = new Map<string, ExtensionHandler[]>();
  private readonly commands = new Map<string, ExtensionCommand>();
  private readonly turnStartTimes: number[] = [];
  private readonly madeFolds: PiFold[] = [];
  /** `sendMessage` with `triggerTurn: false` during a run: appended once the run ends. */
  private readonly pendingCustomMessages: PiRecord[] = [];
  /** Resolves once the `agent_settled` being emitted is out; `null` when none is. */
  private settledEmitted: Promise<void> | null = null;

  constructor(private readonly argv: string[]) {
    this.session = NativeSession.open(argv);
    const branch = this.session.branch();
    const restoredEntries = hasMessages(branch) ? branch : [];
    this.model = startModelOf(argv, restoredEntries);
    const recordedLevel = restoredEntries.findLast((entry) => entry.type === "thinking_level_change")?.thinkingLevel;
    this.thinkingLevel = valuesOf(argv, "--thinking").at(-1) ?? String(recordedLevel ?? FAKE_PI_START_THINKING_LEVEL);
    this.registeredTools = registeredToolsOf(argv);
    this.activeTools = this.registeredOnly(startToolsOf(argv, branch));
    this.recordStartSelection();
  }

  /** Loads the extensions, then answers stdin's records until it closes. */
  async start(): Promise<void> {
    wire.receive = (line) => this.receive(JSON.parse(line) as PiRecord);
    Object.assign(globalThis, { fakePiWire: wire });
    await this.loadExtensions();
    await wire.readStdin();
    process.exit(0);
  }

  private receive(record: PiRecord): void {
    if (record.type === "extension_ui_response") return this.dialogs.deliver(record);
    const reply = replyTo(record);
    void this.handle(record, reply).catch((error) => reply.refuse(errorText(error)));
  }

  /** As Pi at startup: a session without messages records its model and thinking level, another a missing level. */
  private recordStartSelection(): void {
    const hasThinkingEntry = this.session.entries.some((entry) => entry.type === "thinking_level_change");
    const isExistingSession = hasMessages(this.session.branch());
    if (!isExistingSession) this.session.append("model_change", { provider: this.model.provider, modelId: this.model.id });
    if (!isExistingSession || !hasThinkingEntry) {
      this.session.append("thinking_level_change", { thinkingLevel: this.thinkingLevel });
    }
  }

  private async handle(request: PiRecord, reply: Reply): Promise<void> {
    switch (request.type) {
      case "get_state":
        return reply.answer(this.state());
      case "get_available_models":
        return reply.answer({ models: FAKE_PI_MODELS });
      case "set_model":
        return this.setModel(request, reply);
      case "set_thinking_level":
        this.setThinkingLevel(String(request.level));
        return reply.answer();
      case "set_session_name":
        return this.setSessionName(String(request.name ?? ""), reply);
      case "get_commands":
        return reply.answer({ commands: [...LISTED_COMMANDS, ...this.listedExtensionCommands()] });
      case "get_entries": {
        const entries = this.session.entriesAfter(request.since as string | undefined);
        if (entries === undefined) return reply.refuse(`Entry not found: ${request.since}`);
        return reply.answer({ entries, leafId: this.session.leafId });
      }
      case "get_session_stats": {
        const lastAnswer = this.session.messages().findLast((message) => message.role === "assistant");
        const tokens = (lastAnswer?.usage as typeof FAKE_PI_MESSAGE_USAGE | undefined)?.totalTokens ?? 0;
        return reply.answer({ contextUsage: { tokens, contextWindow: FAKE_CONTEXT_WINDOW_TOKENS } });
      }
      case "clear_queue":
        return reply.answer(this.queues.clear());
      case "steer":
        return this.queueUserInput(request, "steer", reply);
      case "follow_up":
        return this.queueUserInput(request, "followUp", reply);
      case "prompt":
        return this.prompt(request, reply);
      case "abort":
        await this.abort();
        return reply.answer();
      default:
        return reply.answer();
    }
  }

  private state(): PiRecord {
    return {
      model: this.model,
      thinkingLevel: this.thinkingLevel,
      isStreaming: this.run !== null,
      isCompacting: false,
      steeringMode: "one-at-a-time",
      followUpMode: "one-at-a-time",
      sessionFile: this.session.path,
      sessionId: this.session.header.id,
      sessionName: this.session.name,
      autoCompactionEnabled: true,
      messageCount: this.session.messages().length,
      pendingMessageCount: this.queues.pendingCount,
    };
  }

  /** As Pi: a `model_change` entry every time, then the thinking level Pi's settings give a model switch. */
  private setModel(request: PiRecord, reply: Reply): void {
    const model = FAKE_PI_MODELS.find((candidate) => isModelNamed(candidate, request));
    if (model === undefined) return reply.refuse(`Model not found: ${request.provider}/${request.modelId}`);
    this.model = model;
    this.session.append("model_change", { provider: model.provider, modelId: model.id });
    this.setThinkingLevel(thinkingLevelForModelSwitch(this.argv, model, this.thinkingLevel));
    reply.answer(model);
  }

  private setThinkingLevel(level: string): void {
    if (level === this.thinkingLevel) return;
    this.thinkingLevel = level;
    this.session.append("thinking_level_change", { thinkingLevel: level });
    emitRecord({ type: "thinking_level_changed", level });
  }

  private setSessionName(requestedName: string, reply: Reply): void {
    const name = requestedName.replace(/[\r\n]+/g, " ").trim();
    this.session.append("session_info", { name });
    emitRecord({ type: "session_info_changed", name });
    reply.answer();
  }

  private listedExtensionCommands(): PiRecord[] {
    return [...this.commands].map(([name, command]) => ({ name, description: command.description, source: "extension" }));
  }

  private async prompt(request: PiRecord, reply: Reply): Promise<void> {
    if (this.settledEmitted !== null) await this.settledEmitted;
    const text = String(request.message ?? "");
    if (await this.ranExtensionCommand(text)) return reply.answer({ disposition: "handled" });
    if (isTurnlessCommand(request)) return reply.answer({ disposition: "handled" });
    const heldInputStep = stepsOf(text).find((step) => step.kind === "heldInput");
    if (heldInputStep !== undefined) await untilReleased(heldInputStep.heldBy);
    const message = userMessageOf(text, request.images);
    if (this.run === null) {
      reply.answer({ disposition: "started" });
      return this.startRun(message);
    }
    const behavior = request.streamingBehavior;
    if (behavior !== "steer" && behavior !== "followUp") return reply.refuse(BUSY_PROMPT_ERROR);
    this.queues.queue(behavior, { message, isUserInput: true });
    reply.answer({ disposition: "queued" });
  }

  /** As Pi's `steer` / `follow_up`: queued whether a run is going or not, never an extension command. */
  private queueUserInput(request: PiRecord, behavior: QueueBehavior, reply: Reply): void {
    const text = String(request.message ?? "");
    if (this.extensionCommandOf(text) !== undefined) {
      return reply.refuse(`Extension commands are not allowed in ${request.type}; use prompt`);
    }
    this.queues.queue(behavior, { message: userMessageOf(text, request.images), isUserInput: true });
    reply.answer({ disposition: "queued" });
  }

  /**
   * Runs the registered command `text` invokes, at once also during a run; `false` when it invokes none.
   * As Pi: a throwing handler is an `extension_error` and the command still counts as run.
   */
  private async ranExtensionCommand(text: string): Promise<boolean> {
    const invocation = this.extensionCommandOf(text);
    if (invocation === undefined) return false;
    try {
      await invocation.command.handler(invocation.args, this.commandContext());
    } catch (error) {
      const extensionPath = `command:${invocation.name}`;
      emitRecord({ type: "extension_error", extensionPath, event: "command", error: errorText(error) });
    }
    return true;
  }

  private extensionCommandOf(text: string): { name: string; command: ExtensionCommand; args: string } | undefined {
    const match = EXTENSION_COMMAND_PATTERN.exec(text);
    const name = match?.[1];
    if (name === undefined) return undefined;
    const command = this.commands.get(name);
    if (command === undefined) return undefined;
    return { name, command, args: match?.[2]?.trim() ?? "" };
  }

  /** As Pi's `navigateTree` without a summary: idle only, the leaf moved, nothing appended or emitted. */
  private async navigateTree(targetId: string): Promise<{ cancelled: boolean }> {
    if (this.run !== null) throw new Error("Wait for the current response to finish before navigating the session tree.");
    this.session.navigateTo(targetId);
    const recordedTools = recordedToolsOf(this.session.branch());
    if (recordedTools !== undefined) this.activeTools = this.registeredOnly(recordedTools);
    return { cancelled: false };
  }

  /** As Pi's `setActiveTools`: names no tool is registered under are ignored. */
  private registeredOnly(toolNames: string[]): string[] {
    return [...new Set(toolNames)].filter((name) => this.registeredTools.has(name));
  }

  /** As Pi's agent loop: the `system` message declaring how the active tools differ from the branch's record. */
  private toolChangesMessage(): PiRecord | undefined {
    const recordedTools = recordedToolsOf(this.session.branch()) ?? [];
    const added = this.activeTools.filter((name) => !recordedTools.includes(name));
    const removed = recordedTools.filter((name) => !this.activeTools.includes(name));
    if (added.length === 0 && removed.length === 0) return undefined;
    return {
      role: "system",
      content: "",
      ...(added.length > 0 ? { toolsAdded: added.map(toolDeclarationOf) } : {}),
      ...(removed.length > 0 ? { toolsRemoved: removed.map(toolDeclarationOf) } : {}),
      timestamp: Date.now(),
    };
  }

  /** As Pi: answers once the run settled; queued messages stay queued for the next run. */
  private async abort(): Promise<void> {
    const run = this.run;
    if (run === null) return;
    run.controller.abort();
    await run.settled.promise;
  }

  private startRun(firstMessage: PiRecord): void {
    const run: NativeRun = { controller: new AbortController(), settled: Promise.withResolvers<void>() };
    const conversation = this.conversationTexts();
    this.run = run;
    this.turnStartTimes.push(Date.now());
    const promptText = contentText(firstMessage.content);
    const setup: TurnSetup = {
      emit: emitRecord,
      signal: run.controller.signal,
      launchArguments: this.argv,
      promptText,
      dialogs: this.dialogs,
      currentModel: () => this.model,
      turnStartTimes: this.turnStartTimes,
      madeFolds: this.madeFolds,
      toolCallHandlers: this.toolCallHandlers(),
      conversation,
      injectedContexts: this.injectedContextTexts(),
      activeTools: [...this.activeTools],
    };
    const toolChanges = this.toolChangesMessage();
    const toolDeclarations = toolChanges === undefined ? [] : [toolChanges];
    const host: NativeTurnHost = {
      queues: this.queues,
      firstMessages: [...toolDeclarations, firstMessage],
      conversationLength: () => this.session.messages().filter((message) => message.role !== "system").length,
      finishMessage: (message) => this.finishMessage(message),
      beginRun: () => this.runHandlers("agent_start", { type: "agent_start" }),
      endStep: (message, toolResults) => this.runHandlers("turn_end", { type: "turn_end", message, toolResults }),
      requestModel: () => this.runContextHandlers(),
      settle: (isAborted, settledHeldBy) => this.settle(run, isAborted, settledHeldBy),
      compact: (summary) => this.compact(summary),
    };
    const player = new NativeTurnPlayer(setup, host);
    void player.play(stepsOf(promptText)).finally(() => run.settled.resolve());
  }

  /** As Pi's agent loop: the `message_end` handlers run, then the event, then the entry is appended. */
  private async finishMessage(message: PiRecord): Promise<void> {
    const stamped = message.timestamp === undefined ? { ...message, timestamp: Date.now() } : message;
    await this.runHandlers("message_end", { type: "message_end", message: stamped });
    emitRecord({ type: "message_end", message: stamped });
    this.session.appendMessage(stamped);
  }

  private async settle(run: NativeRun, isAborted: boolean, settledHeldBy: string | undefined): Promise<void> {
    emitRecord({ type: "agent_end", messages: [], willRetry: false });
    for (const message of this.pendingCustomMessages.splice(0)) this.appendCustomMessage(message);
    if (this.run === run) this.run = null;
    const emitted = Promise.withResolvers<void>();
    this.settledEmitted = emitted.promise;
    await this.runHandlers("agent_settled", { type: "agent_settled", aborted: isAborted });
    if (settledHeldBy !== undefined) await untilReleased(settledHeldBy);
    emitRecord({ type: "agent_settled", aborted: isAborted });
    this.settledEmitted = null;
    emitted.resolve();
  }

  /** As Pi's threshold compaction: its entry is appended between `compaction_start` and `compaction_end`. */
  private compact(summary: string): void {
    const reason = "threshold";
    emitRecord({ type: "compaction_start", reason });
    const firstKeptEntryId = this.session.leafId;
    const tokensBefore = FAKE_PI_MESSAGE_USAGE.totalTokens;
    const details = {};
    this.session.append("compaction", { summary, firstKeptEntryId, tokensBefore, details, fromHook: false });
    const estimatedTokensAfter = Math.ceil(summary.length / CHARS_PER_TOKEN);
    const result = { summary, firstKeptEntryId, tokensBefore, estimatedTokensAfter, details };
    emitRecord({ type: "compaction_end", reason, result, aborted: false, willRetry: false });
  }

  /** The user and assistant texts of the active branch, oldest first. */
  private conversationTexts(): string[] {
    const messages = this.session.messages().filter((message) => message.role === "user" || message.role === "assistant");
    return messages.map((message) => contentText(message.content)).filter((text) => text !== "");
  }

  /** The texts of the active branch's injected contexts, oldest first. */
  private injectedContextTexts(): string[] {
    const isInjectedContext = (message: PiRecord) =>
      message.role === "custom" && message.customType === INJECTED_CONTEXT_TYPE;
    return this.session.messages().filter(isInjectedContext).map((message) => contentText(message.content));
  }

  /** As Pi's `sendMessage`: by `deliverAs`, `triggerTurn` and whether a run is going. */
  private sendMessage(input: CustomMessageInput, options: SendMessageOptions = {}): void {
    const { customType, content, display, details } = input;
    const message = { role: "custom", customType, content: content ?? [], display, details, timestamp: Date.now() };
    const isStreaming = this.run !== null;
    if (isStreaming && options.triggerTurn !== false) {
      const behavior = options.deliverAs === "followUp" ? "followUp" : "steer";
      return this.queues.queue(behavior, { message, isUserInput: false });
    }
    if (options.triggerTurn === true) return this.startRun(message);
    if (isStreaming) return void this.pendingCustomMessages.push(message);
    this.appendCustomMessage(message);
  }

  /** As Pi outside a run: appended first, then emitted, without `message_end` handlers. */
  private appendCustomMessage(message: PiRecord): void {
    this.session.appendMessage(message);
    emitRecord({ type: "message_start", message });
    emitRecord({ type: "message_end", message });
  }

  private async loadExtensions(): Promise<void> {
    const agentDirectory = valuesOf(this.argv, "--agent-dir").at(-1);
    if (agentDirectory !== undefined) process.env.PI_CODING_AGENT_DIR = agentDirectory;
    const modulePaths = valuesOf(this.argv, "--extension").filter(
      (path) => !path.startsWith("builtin:") && basename(path) !== SHELL_DESCRIPTION_EXTENSION,
    );
    const api = this.extensionApi();
    for (const modulePath of modulePaths) {
      const extension = (await import(resolve(modulePath))) as { default: (pi: ExtensionApi) => unknown };
      await extension.default(api);
    }
    narrowLaterPiPackageImports();
  }

  private extensionApi(): ExtensionApi {
    return {
      on: (event, handler) => this.handlersByEvent.set(event, [...(this.handlersByEvent.get(event) ?? []), handler]),
      registerCommand: (name, command) => this.commands.set(name, command),
      appendEntry: (customType, data) => {
        const entry = this.session.append("custom", { customType, data });
        emitRecord({ type: "entry_appended", entry });
      },
      sendMessage: (message, options) => this.sendMessage(message, options),
      getThinkingLevel: () => this.thinkingLevel,
      getActiveTools: () => [...this.activeTools],
      setActiveTools: (toolNames) => {
        this.activeTools = this.registeredOnly(toolNames);
      },
    };
  }

  /** Runs the handlers of `eventName` in load order; a throwing handler is reported as Pi's `extension_error`. */
  private async runHandlers(eventName: string, event: PiRecord): Promise<void> {
    for (const handler of this.handlersByEvent.get(eventName) ?? []) {
      try {
        await handler(event, this.extensionContext());
      } catch (error) {
        emitRecord({ type: "extension_error", extensionPath: UNKNOWN_EXTENSION_PATH, event: eventName, error: errorText(error) });
      }
    }
  }

  private async runContextHandlers(): Promise<void> {
    let messages = structuredClone(this.session.messages().filter((message) => message.role !== "system"));
    for (const handler of this.handlersByEvent.get("context") ?? []) {
      const outcome = (await handler({ type: "context", messages }, this.extensionContext())) as { messages?: PiRecord[] } | undefined;
      messages = outcome?.messages ?? messages;
    }
  }

  /** The `tool_call` handlers as the turn player runs them, each given the full context with the turn's `ui.input`. */
  private toolCallHandlers(): ToolCallHandler[] {
    return (this.handlersByEvent.get("tool_call") ?? []).map((handler) => async (event, turnContext) => {
      const context = this.extensionContext();
      const outcome = await handler(event, { ...context, ui: { ...context.ui, ...turnContext.ui } });
      return outcome as ToolCallOutcome;
    });
  }

  private commandContext(): CommandContext {
    return { ...this.extensionContext(), navigateTree: (targetId) => this.navigateTree(targetId) };
  }

  private extensionContext(): ExtensionContext {
    const signal = this.run?.controller.signal ?? new AbortController().signal;
    const uiRequest = (fields: PiRecord) => emitRecord({ type: "extension_ui_request", id: crypto.randomUUID(), ...fields });
    return {
      cwd: process.cwd(),
      hasUI: true,
      isIdle: () => this.run === null,
      abort: () => this.run?.controller.abort(),
      sessionManager: {
        getCwd: () => this.session.header.cwd,
        getSessionId: () => this.session.header.id,
        getSessionFile: () => this.session.path,
        getSessionName: () => this.session.name,
        getHeader: () => this.session.header,
        getEntries: () => [...this.session.entries],
        getBranch: () => this.session.branch(),
        getLeafId: () => this.session.leafId,
        buildSessionProjection: () => ({
          entries: this.session.branch().map((sourceEntry) => ({ sourceEntry })),
          messages: this.session.messages(),
        }),
      },
      model: this.model,
      modelRegistry: {
        streamSimple: (model, { messages }) => ({ result: async () => outsideAnswerOf(model, messages) }),
      },
      getSystemPrompt: () => "",
      ui: {
        input: (title, placeholder) => askInput(emitRecord, this.dialogs, signal, title, placeholder),
        notify: (message, notifyType = "info") => uiRequest({ method: "notify", message, notifyType }),
        setStatus: (statusKey, statusText) => uiRequest({ method: "setStatus", statusKey, statusText }),
      },
    };
  }
}

function replyTo(request: PiRecord): Reply {
  const response: PiRecord = { type: "response", id: request.id, command: request.type, success: true };
  return {
    answer: (data) => emitRecord(data === undefined ? response : { ...response, data }),
    refuse: (error) => emitRecord({ ...response, success: false, error }),
  };
}

/** Pi restores a session's model and thinking level only when its branch holds a message. */
function hasMessages(branch: SessionEntry[]): boolean {
  return branch.some((entry) => entry.type === "message" || entry.type === "custom_message");
}

/** The model a launch starts on: `--model` (`<provider>/<id>`, or an id with `--provider`), else the branch's. */
function startModelOf(argv: string[], branch: SessionEntry[]): PiModel {
  const modelArgument = valuesOf(argv, "--model").at(-1);
  if (modelArgument === undefined) {
    const recorded = branch.findLast((entry) => entry.type === "model_change");
    const recordedModel = recorded && FAKE_PI_MODELS.find((model) => isModelNamed(model, recorded));
    return recordedModel ?? FAKE_PI_MODELS[0]!;
  }
  const slashIndex = modelArgument.indexOf("/");
  const provider = slashIndex === -1 ? (valuesOf(argv, "--provider").at(-1) ?? FAKE_PI_MODEL.provider) : modelArgument.slice(0, slashIndex);
  const modelId = modelArgument.slice(slashIndex + 1);
  const model = FAKE_PI_MODELS.find((candidate) => isModelNamed(candidate, { provider, modelId }));
  if (model === undefined) throw new Error(`Model not found: ${provider}/${modelId}`);
  return model;
}

/** Pi's built-in tools: registered under `--no-builtin-tools` too, which only leaves them inactive. */
const PI_BUILTIN_TOOLS = ["read", "bash", "powershell", "edit", "write", "grep", "find", "ls"];

/** The entries of the launch's `--tools`, `+name` / `-name` modifiers as given. */
function toolSelectionOf(argv: string[]): string[] {
  return valuesOf(argv, "--tools").at(-1)?.split(",") ?? [];
}

function isToolModifier(entry: string): boolean {
  return entry.startsWith("+") || entry.startsWith("-");
}

/** As Pi's `applyToolModifiers`: `+name` adds a missing tool, `-name` removes one, other entries are ignored. */
function applyToolModifiers(base: readonly string[], entries: readonly string[]): string[] {
  const tools = [...base];
  for (const entry of entries.filter(isToolModifier)) {
    const name = entry.slice(1);
    const index = tools.indexOf(name);
    if (entry.startsWith("+") && index === -1 && name !== "") tools.push(name);
    else if (entry.startsWith("-") && index !== -1) tools.splice(index, 1);
  }
  return tools;
}

/**
 * The tools the launch makes callable: Pi's built-ins and the names `--tools` lists, `codemode` only with its
 * extension loaded (Pi ignores it silently otherwise); none under `--no-tools`.
 */
function registeredToolsOf(argv: string[]): Set<string> {
  if (argv.includes("--no-tools")) return new Set();
  const selectedNames = toolSelectionOf(argv).map((entry) => (isToolModifier(entry) ? entry.slice(1) : entry));
  const registeredNames = selectedNames.filter((name) => name !== CODEMODE_TOOL || isCodemodeLoaded(argv));
  return new Set([...PI_BUILTIN_TOOLS, ...registeredNames]);
}

function isCodemodeLoaded(argv: string[]): boolean {
  return valuesOf(argv, "--extension").includes(CODEMODE_EXTENSION);
}

/** The tools a launch starts with, as Pi picks them; see the header. */
function startToolsOf(argv: string[], branch: SessionEntry[]): string[] {
  const selection = toolSelectionOf(argv);
  const isModifierSelection = selection.some(isToolModifier);
  const selectedTools = isModifierSelection ? applyToolModifiers([], selection) : selection;
  const isToolDefaultOff = argv.includes("--no-tools") || argv.includes("--no-builtin-tools");
  const usesDefaultTools = (selection.length === 0 || isModifierSelection) && !isToolDefaultOff;
  const recordedTools = recordedToolsOf(branch);
  if (!usesDefaultTools || recordedTools === undefined) return selectedTools;
  return applyToolModifiers(recordedTools, selection);
}

/** The tool names the branch's `system` messages declare, replayed in order; `undefined` when it holds none. */
function recordedToolsOf(branch: SessionEntry[]): string[] | undefined {
  const systemMessages = branch.flatMap((entry) => {
    const message = entry.message as PiRecord | undefined;
    return entry.type === "message" && message?.role === "system" ? [message] : [];
  });
  if (systemMessages.length === 0) return undefined;
  const tools = new Set<string>();
  for (const message of systemMessages) {
    for (const tool of (message.toolsRemoved ?? []) as PiRecord[]) tools.delete(String(tool.name));
    for (const tool of (message.toolsAdded ?? []) as PiRecord[]) tools.add(String(tool.name));
  }
  return [...tools];
}

/** A tool as a `system` message declares it; the fake's tools take no parameters. */
function toolDeclarationOf(name: string): PiRecord {
  return { name, description: `The fake's ${name} tool`, parameters: { type: "object", properties: {} } };
}

function userMessageOf(text: string, images: unknown): PiRecord {
  const imageBlocks = Array.isArray(images) ? images : [];
  return { role: "user", content: [{ type: "text", text }, ...imageBlocks], timestamp: Date.now() };
}

/** The text parts of a message's content, joined; a string content is its own text. */
function contentText(content: unknown): string {
  return textOf((content ?? "") as PiMessageContent);
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

if (import.meta.main) runFakePi(process.argv.slice(2));

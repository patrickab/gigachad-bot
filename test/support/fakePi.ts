// A standalone stand-in for the Pi CLI that the fork's `pi-bare` provider spawns, so turns run offline.
// Run as a program it speaks Pi's RPC mode: LF-delimited JSON records on stdin and stdout.
// - `--version` prints a semver; any other argv (also the launcher's `--launcher <path>` marker) is taken as `--mode rpc`
// - Every request that carries an `id` is answered `success: true` (the fork waits up to 30 s otherwise)
// - `get_state` must carry `sessionFile`, or the fork refuses the thread; `isStreaming` must turn false on settle,
//   the fork probes it before it ends a run
// - The session file is the one the fork names: `--session <path>` in argv, later `switch_session { sessionPath }`;
//   without either a constant file in the cwd. A played turn appends its prompt (`user`) and answer (`assistant`) as
//   Pi `message` entries before it settles, only when the file exists: the fake never creates a session file, so a
//   workspace holds only what scenarios write into it. `appendNativePiExchange` appends an exchange the same way
// - The conversation the process holds is the user / assistant message texts of its session file as read when it
//   attached the file (at spawn, at `switch_session`), then the exchanges it played; `revealConversation` answers it.
//   An attached file is never read again for it, as a real Pi keeps its context in memory
// - A `prompt` is acknowledged, then played as a turn scripted by the directives in its text; a prompt without
//   directives is answered by one assistant message `FAKE_PI_REPLY_PREFIX + <prompt text>`
// - History the fork inlines ahead of the user's text (up to `User message:`) is context: its directives never play
// - Directives are `<fake-pi>{json step}</fake-pi>` blocks, written only by the exported builders below; they play
//   in prompt order within one turn, in the records the real Pi emits (shapes from the fork's `provider-pi`)
// - `abort` ends a running turn at once as Pi does: assistant `stopReason: "aborted"`, `agent_settled` with `aborted`
// - `get_session_stats` reports context usage that grows by a fixed amount with every turn played
// - A `prompt` while a turn runs without `streamingBehavior` is refused with Pi's error; steer/queue are not played
// - A steer into a running turn is answered `data.disposition: "queued"` (the fork then marks it pending) and held
//   unread: Pi reads it, as the user message's `message_start` / `message_end`, at a `revealSteer` step or else just
//   before the turn settles. `clear_queue` answers the held steers' texts and drops them (the fork sends it on Stop)
// - `revealPrompt` and `revealSteer` answer the prompt or steer text as the fork sent it, after its context expansion;
//   `revealSteer` may leave its steer unread for a while first
// - The `loadedDefinition` directive answers what the process was started with, read from the argv the fork's bare
//   launch passes: tools from `--tools +a,+b` (none under `--no-tools`), the system prompt and each context file from
//   `--system-prompt` / `--append-system-prompt` (a file's content when the value names an existing file, as Pi does),
//   skill names from the frontmatter of each `--skill <dir>`'s SKILL.md, MCP server names from `<--agent-dir>/mcp.json`
// - `listServerTools` / `callServerTool` act as Pi's MCP client on an HTTP entry of `<--agent-dir>/mcp.json` (shape of
//   the fork's `piMcpConfig`: `{ mcpServers: { <name>: { url, headers, exposure } } }`, `$` before `$` or `!` escaped);
//   a call shows as Pi's MCP tool `mcp__<server>__<tool>`, a JSON-RPC error or `isError` result as a failed call
// - A step that throws (no such MCP entry, the server unreachable while listing) ends the turn as failed
// - `reportUsage` streams text deltas whose `message_update` carries Pi's live `usage` (growing `totalTokens`), which
//   the fork reports as the running provider turn's token usage; no other step streams usage
// - Every assistant `message_end` carries Pi's `usage` (`FAKE_PI_MESSAGE_USAGE`) and the current model's
//   `provider` / `model`; the fork sums the usage per turn and records the model as the provider turn's
// - Two models, both `reasoning: true` (the fork then offers thinking levels off..high); `set_model` and
//   `set_thinking_level` change what `get_state` reports, as Pi does
// - `askDialog` sends one `extension_ui_request` and waits for its `extension_ui_response` (which, as in Pi, gets no
//   `response` record), then answers with what it received: the value, `true` / `false`, or `cancelled`
// - Gating: of the `--extension` paths in argv the fake loads only harness-bridge's tool hook extension
//   (`toolHookExtension.ts`, which the adapter adds to a session created with `beforeTool`), with `PI_CODING_AGENT_DIR`
//   set from `--agent-dir` as Pi sets it. Its `tool_call` handler runs for every tool step after
//   `tool_execution_start`, as in Pi; its `ui.input` is an `extension_ui_request` (`input`) answered like a dialog's,
//   undefined when cancelled. A blocked call does not run: its result is an error holding the block reason
// - `get_commands` lists `FAKE_PI_COMMANDS`: a `/<turnless>` prompt is answered `disposition: "handled"` and plays
//   no turn; any other prompt, `/<turnStarting> ...` too, plays a turn. A process that gets no prompt (the fork's
//   short-lived command lister) exits 0 when its stdin closes
// - Extension output plays as Pi's RPC mode sends it (shapes from Pi's rpc-mode and the fork's fakePi.testkit):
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
// Imported by tests for `writeFakePiLauncher`, whose launcher the rig sets as `pi-bare`'s `binaryPath`, and for the
// directive builders. Must stay free of dependencies: the fork's server runs it as its own process.
import { appendFileSync, existsSync, readFileSync } from "node:fs";
import { chmod, mkdir, readFile, writeFile } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import { createInterface } from "node:readline";

import type {
  ConformanceScenarios,
  LoadedDefinition,
  ReportedContextUsage,
  ReportedRow,
  ScenarioFold,
} from "../../src/conformance/subject";
import type { Json } from "../../src/contract";
import type { ToolHookExtensionApi } from "../../src/t3/toolHookExtension";
import { callMcpTool, initializeMcp, listMcpTools, type McpHttpEntry, type McpToolResult } from "./mcpClient";

export const FAKE_PI_REPLY_PREFIX = "fake reply to: ";
/** The model the fake starts on; the fork names it `<provider>/<id>`. */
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

/** The id of a session no file was named for; as in real Pi, its file's name ends with it. */
const FRESH_SESSION_ID = "00000000-0000-4000-8000-000000000001";
const FAKE_PI_VERSION = "0.84.3";
const FAKE_CONTEXT_WINDOW_TOKENS = 200_000;
/** Context tokens `get_session_stats` reports before any turn, and what each played turn adds. */
export const FAKE_BASE_CONTEXT_TOKENS = 1_000;
export const FAKE_CONTEXT_TOKENS_PER_TURN = 500;
const ABORTED_ERROR_MESSAGE = "Request was aborted";
const BUSY_PROMPT_ERROR =
  "Agent is already processing. Specify streamingBehavior ('steer' or 'followUp') to queue the message.";
const DIRECTIVE_PATTERN = /<fake-pi>(.*?)<\/fake-pi>/gs;
/** Ends the history the fork inlines ahead of the user's text (a fork whose native fork failed, a handoff). */
const INLINE_CONTEXT_SEPARATOR = "\n\nUser message:\n";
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
/** The file name of harness-bridge's tool hook extension: the one extension the fake loads. */
const TOOL_HOOK_EXTENSION_FILE = "toolHookExtension.ts";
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
const FAKE_MCP_TOOL = "tool";
/** pi-context-prune's custom message types. */
const CONTEXT_FOLD_TYPE = "context-fold";
const CONTEXT_PRUNE_SUMMARY_TYPE = "context-prune-summary";

type PiRecord = Record<string, unknown>;
type PiModel = (typeof FAKE_PI_MODELS)[number];
type ToolCallHandler = Parameters<ToolHookExtensionApi["on"]>[1];

/** A dialog as the conformance scenario names it. */
export type FakePiDialog =
  | { kind: "select"; title: string; options: string[] }
  | { kind: "confirm"; title: string; message: string }
  | { kind: "input"; title: string; multiline: boolean; prefill?: string };

/** One scripted part of a turn; a prompt carries them as directives. */
type FakePiStep =
  | { kind: "text"; chunks: string[]; pauseMs: number }
  | { kind: "reasoning"; text: string }
  | { kind: "tool"; name: string; input: Record<string, unknown>; output: string; isError: boolean }
  | { kind: "writeFile"; path: string; content: string }
  | { kind: "readFile"; path: string }
  | { kind: "fail"; message: string }
  | { kind: "busy" }
  | { kind: "reportUsage"; totalTokens: number[]; pauseMs: number }
  | { kind: "reply"; text: string }
  | { kind: "loadedDefinition" }
  | { kind: "listServerTools"; server: string }
  | { kind: "callServerTool"; server: string; tool: string; input: { [key: string]: Json } }
  | { kind: "revealPrompt" }
  | { kind: "revealConversation" }
  | { kind: "revealSteer"; unreadMs: number }
  | { kind: "dialog"; request: PiRecord }
  | { kind: "extensionUi"; request: PiRecord }
  | { kind: "customMessage"; customType: string; content: string; display: boolean; details?: Json }
  | ({ kind: "fold" } & ScenarioFold)
  | { kind: "prune"; summary: string };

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

/** Assistant text streamed as one delta per chunk, `pauseMs` apart (also before the first). */
export function streamedText(chunks: string[], options: { pauseMs?: number } = {}): string {
  return directive({ kind: "text", chunks, pauseMs: options.pauseMs ?? DEFAULT_STREAM_PAUSE_MS });
}

/** A thinking block streamed in one delta. */
export function reasoning(text: string): string {
  return directive({ kind: "reasoning", text });
}

/** A tool call with its result; `isError` makes Pi report the execution as failed. */
export function toolCall(call: {
  name: string;
  input: Record<string, unknown>;
  output: string;
  isError?: boolean;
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

/** Ends the turn with a model error: the assistant message stops with `stopReason: "error"`. */
export function failingTurn(message: string): string {
  return directive({ kind: "fail", message });
}

/** Keeps the turn running, without settling, until an `abort` request arrives. */
export function busyUntilAborted(): string {
  return directive({ kind: "busy" });
}

/** Live token totals the `reportUsage` scenario streams, one per text delta. */
const REPORTED_USAGE_TOTAL_TOKENS = [1_100, 1_200, 1_300];

/** The conformance scenario `reportUsage`: streams live usage with its text deltas, then runs until aborted. */
export function reportUsage(): string {
  const step = directive({ kind: "reportUsage", totalTokens: REPORTED_USAGE_TOTAL_TOKENS, pauseMs: DEFAULT_STREAM_PAUSE_MS });
  return fakePiPrompt(step, busyUntilAborted());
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

/** One assistant message holding the JSON array of the conversation's texts before this turn; see the header. */
export function revealConversation(): string {
  return directive({ kind: "revealConversation" });
}

/**
 * Keeps the turn running until a steer arrives, leaves it unread for `unreadMs`, then reads it and answers one
 * assistant message holding the steer's text.
 */
export function revealSteer(options: { unreadMs?: number } = {}): string {
  return directive({ kind: "revealSteer", unreadMs: options.unreadMs ?? 0 });
}

/** How long `holdSteer` leaves its steer unread: long enough for a test to see it pending. */
export const STEER_UNREAD_MS = 3_000;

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
  const itemsByCategory: Record<(typeof PROMPT_CATEGORY_IDS)[number], PiContextItem[]> = {
    system: itemsOf([{ name: FAKE_SYSTEM_ITEM, tokens: report.systemPrompt - skillTokens }]),
    skills: itemsOf(skills),
    contextFiles: itemsOf(report.contextFiles.map((file) => ({ name: file.path, tokens: file.tokens }))),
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

/**
 * Writes a native Pi session file into `directory`: the header for `cwd` and one finished exchange.
 * Resolves its absolute path.
 */
export async function writeNativePiSession(directory: string, cwd: string): Promise<string> {
  const sessionId = crypto.randomUUID();
  const timestamp = new Date().toISOString();
  const path = join(resolve(directory), `${timestamp.replace(/[:.]/g, "-")}_${sessionId}.jsonl`);
  const header = { type: "session", version: 3, id: sessionId, timestamp, cwd };
  const question = piMessageEntry("user", "What is in this workspace?", null);
  const answer = piMessageEntry("assistant", "Nothing yet.", question.id);
  await writeFile(path, [header, question, answer].map((entry) => `${JSON.stringify(entry)}\n`).join(""));
  return path;
}

function piMessageEntry(role: "user" | "assistant", text: string, parentId: string | null) {
  const id = crypto.randomUUID().slice(0, 8);
  const message = { role, content: [{ type: "text", text }] };
  return { type: "message", id, parentId, timestamp: new Date().toISOString(), message };
}

/** One finished exchange of a Pi session: a user message, then the assistant's answer. */
export type PiExchange = { user: string; assistant: string };

/**
 * Appends `exchange` to the session file at `path` as Pi writes it: two `message` entries, the user's chained to the
 * file's last entry. As when the session is continued outside the engine.
 */
export async function appendNativePiExchange(path: string, exchange: PiExchange): Promise<void> {
  appendExchange(path, exchange);
}

/** Appends one played turn to the session file at `path` when it exists. */
function appendPlayedTurn(path: string, exchange: PiExchange): void {
  if (existsSync(path)) appendExchange(path, exchange);
}

function appendExchange(path: string, exchange: PiExchange): void {
  const lastLine = readFileSync(path, "utf8").trimEnd().split("\n").at(-1) ?? "";
  const lastEntryId = (JSON.parse(lastLine) as { id?: string }).id ?? null;
  const question = piMessageEntry("user", exchange.user, lastEntryId);
  const reply = piMessageEntry("assistant", exchange.assistant, question.id);
  appendFileSync(path, `${JSON.stringify(question)}\n${JSON.stringify(reply)}\n`);
}

type PiMessageContent = string | { type: string; text?: string }[];

/** The texts of the user and assistant messages of the session file at `path`, oldest first; none without a file. */
function conversationIn(path: string): string[] {
  if (!existsSync(path)) return [];
  const lines = readFileSync(path, "utf8").split("\n").filter((line) => line.trim() !== "");
  type Entry = { type?: string; message?: { role?: string; content?: PiMessageContent } };
  const entries = lines.flatMap((line) => {
    try {
      return [JSON.parse(line) as Entry];
    } catch {
      return []; // a line cut off mid-write, which Pi skips
    }
  });
  return entries.flatMap((entry) => {
    const isConversationMessage = entry.message?.role === "user" || entry.message?.role === "assistant";
    if (entry.type !== "message" || !isConversationMessage) return [];
    const text = textOf(entry.message?.content ?? "");
    return text === "" ? [] : [text]; // Pi keeps no message without text
  });
}

function textOf(content: PiMessageContent): string {
  if (typeof content === "string") return content;
  return content.map((part) => (part.type === "text" ? (part.text ?? "") : "")).join("");
}

/** Joins directives (and any plain text) into one prompt. */
export function fakePiPrompt(...parts: string[]): string {
  return parts.join("\n");
}

/**
 * Writes an executable `pi` launcher into `directory` that runs this file with the current bun binary.
 * The fork's server runs with PATH limited to system dirs, so the launcher names bun by absolute path.
 * The exec'd command line carries `--launcher <launcher path>`, so a test finds a running fake by its directory.
 */
export async function writeFakePiLauncher(directory: string): Promise<string> {
  const launcherPath = join(directory, "pi");
  const launcher = `#!/bin/sh\nexec '${process.execPath}' '${import.meta.path}' --launcher '${launcherPath}' "$@"\n`;
  await writeFile(launcherPath, launcher);
  await chmod(launcherPath, 0o755);
  return launcherPath;
}

function stepsOf(promptText: string): FakePiStep[] {
  const userText = promptText.split(INLINE_CONTEXT_SEPARATOR).at(-1)!;
  const steps = [...userText.matchAll(DIRECTIVE_PATTERN)].map((match) => JSON.parse(match[1]!) as FakePiStep);
  if (steps.length > 0) return steps;
  return [{ kind: "text", chunks: [`${FAKE_PI_REPLY_PREFIX}${userText}`], pauseMs: 0 }];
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

/** The steer texts that reach one running turn, held unread until the turn reads them or `clear_queue` drops them. */
class SteerInbox {
  private readonly held: string[] = [];
  private onArrival: (() => void) | null = null;

  deliver(text: string): void {
    this.held.push(text);
    const onArrival = this.onArrival;
    this.onArrival = null;
    onArrival?.();
  }

  /** Resolves once a steer is held (`true`), or `false` when `signal` aborts first. */
  arrival(signal: AbortSignal): Promise<boolean> {
    if (this.held.length > 0) return Promise.resolve(true);
    return new Promise((resolveArrival) => {
      this.onArrival = () => resolveArrival(true);
      void untilAborted(signal).then(() => {
        this.onArrival = null;
        resolveArrival(false);
      });
    });
  }

  /** Takes the oldest held steer, if any. */
  takeOldest(): string | undefined {
    return this.held.shift();
  }

  /** Takes every held steer, oldest first. */
  takeAll(): string[] {
    return this.held.splice(0);
  }
}

function untilAborted(signal: AbortSignal): Promise<void> {
  return new Promise((resolveWait) => {
    if (signal.aborted) return resolveWait();
    signal.addEventListener("abort", () => resolveWait(), { once: true });
  });
}

class TurnPlayer {
  private content: PiRecord[] | null = null;
  private readonly answerTexts: string[] = [];
  private readonly toolCallIds: string[] = [];

  constructor(
    private readonly emit: (record: PiRecord) => void,
    /** Called with the turn's assistant text just before it settles. */
    private readonly onSettling: (answer: string) => void,
    private readonly signal: AbortSignal,
    private readonly launchArguments: string[],
    private readonly promptText: string,
    private readonly steers: SteerInbox,
    private readonly dialogs: DialogAnswers,
    /** The model whose `provider` / `model` each assistant message reports. */
    private readonly currentModel: () => PiModel,
    /** When each turn this process played got its prompt, in ms, this one last. */
    private readonly turnStartTimes: readonly number[],
    /** Every fold this process made, oldest first; a fold this turn makes is appended. */
    private readonly madeFolds: PiFold[],
    /** The loaded extensions' `tool_call` handlers, in load order. */
    private readonly toolCallHandlers: ToolCallHandler[],
    /** The conversation's texts before this turn, oldest first. */
    private readonly conversation: readonly string[],
  ) {}

  /** Plays the steps as one turn; ends it as settled, failed or aborted. */
  async play(steps: FakePiStep[]): Promise<void> {
    this.emit({ type: "agent_start" });
    for (const step of steps) {
      if (this.signal.aborted) break;
      if (step.kind === "fail") return this.endFailed(step.message);
      try {
        await this.playStep(step);
      } catch (error) {
        return this.endFailed(error instanceof Error ? error.message : String(error));
      }
    }
    if (this.signal.aborted) return this.endAborted();
    this.endMessage({ stopReason: "stop" });
    // Pi reads every queued steer before it settles.
    for (const steerText of this.steers.takeAll()) this.readSteer(steerText);
    this.settle();
  }

  private async playStep(step: Exclude<FakePiStep, { kind: "fail" }>): Promise<void> {
    switch (step.kind) {
      case "text":
        return this.streamText(step.chunks, step.pauseMs);
      case "reasoning":
        return this.streamReasoning(step.text);
      case "tool":
        return this.executeTool(step.name, step.input, async () => ({ text: step.output, isError: step.isError }));
      case "writeFile":
        return this.executeTool("write", { path: step.path, content: step.content }, async () => {
          const target = resolve(process.cwd(), step.path);
          await mkdir(dirname(target), { recursive: true });
          await writeFile(target, step.content);
          return { text: `Successfully wrote ${Buffer.byteLength(step.content)} bytes to ${step.path}`, isError: false };
        });
      case "readFile":
        return this.executeTool("read", { path: step.path }, async () => {
          const target = resolve(process.cwd(), step.path);
          if (!existsSync(target)) return { text: `File not found: ${step.path}`, isError: true };
          return { text: await readFile(target, "utf8"), isError: false };
        });
      case "listServerTools": {
        const entry = await mcpEntryOf(this.launchArguments, step.server);
        await initializeMcp(entry);
        const toolNames = (await listMcpTools(entry)).map((tool) => tool.name);
        return this.streamText([JSON.stringify(toolNames)], 0);
      }
      case "callServerTool":
        return this.executeTool(`mcp__${step.server}__${step.tool}`, step.input, () =>
          runMcpToolCall(this.launchArguments, step.server, step.tool, step.input),
        );
      case "busy":
        return untilAborted(this.signal);
      case "reportUsage":
        return this.streamUsage(step.totalTokens, step.pauseMs);
      case "reply":
        if (step.text === "") return;
        return this.streamText([step.text], 0);
      case "loadedDefinition": {
        const loaded = await readLoadedDefinition(this.launchArguments);
        return this.streamText([JSON.stringify(loaded)], 0);
      }
      case "revealPrompt":
        return this.streamText([this.promptText], 0);
      case "revealConversation":
        return this.streamText([JSON.stringify(this.conversation)], 0);
      case "revealSteer": {
        if (!(await this.steers.arrival(this.signal))) return;
        if (step.unreadMs > 0) await pause(step.unreadMs, this.signal);
        const steerText = this.steers.takeOldest();
        if (this.signal.aborted || steerText === undefined) return;
        this.readSteer(steerText);
        return this.streamText([steerText], 0);
      }
      case "dialog": {
        const id = `fake-dialog-${crypto.randomUUID()}`;
        this.emit({ type: "extension_ui_request", id, ...step.request });
        const response = await this.dialogs.awaitAnswer(id, this.signal);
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
        const details = { toolCallRefs, turnIndex: this.turnStartTimes.length, timestamp: Date.now() };
        return this.sendCustomMessage(CONTEXT_PRUNE_SUMMARY_TYPE, step.summary, false, details);
      }
    }
  }

  /** As Pi reads a queued steer: between messages, as a user message of its own. */
  private readSteer(text: string): void {
    this.endMessage({ stopReason: "stop" });
    const message = { role: "user", content: [{ type: "text", text }], timestamp: Date.now() };
    this.emit({ type: "message_start", message });
    this.emit({ type: "message_end", message });
  }

  /** As Pi's `sendMessage`: delivered between messages, so an open assistant message ends first. */
  private sendCustomMessage(customType: string, content: string, display: boolean, details?: unknown): void {
    this.endMessage({ stopReason: "stop" });
    const message = { role: "custom", customType, content, display, details, timestamp: Date.now() };
    this.emit({ type: "message_start", message });
    this.emit({ type: "message_end", message });
  }

  private sendFold(request: ScenarioFold): void {
    const { summary, fromTurn, toTurn } = request;
    const fromTs = this.turnStartTimes[fromTurn - 1];
    const toTs = this.turnStartTimes[toTurn - 1];
    if (fromTs === undefined || toTs === undefined || fromTurn > toTurn) {
      throw new Error(`No turns ${fromTurn}..${toTurn} to fold: this process played ${this.turnStartTimes.length}`);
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
    this.madeFolds.push(fold);
    this.sendCustomMessage(CONTEXT_FOLD_TYPE, `[folded ${id}]`, false, { folds: [fold] });
  }

  /** The folds made so far that no other fold covers and whose turns lie within `fromTurn`..`toTurn`. */
  private uncoveredFoldsWithin(fromTurn: number, toTurn: number): PiFold[] {
    const coveredIds = new Set(this.madeFolds.flatMap((fold) => fold.children));
    const isWithin = (fold: PiFold) => fold.fromTurn >= fromTurn && fold.toTurn <= toTurn;
    return this.madeFolds.filter((fold) => !coveredIds.has(fold.id) && isWithin(fold));
  }

  private async streamText(chunks: string[], pauseMs: number): Promise<void> {
    const contentIndex = this.openMessage().length;
    this.emitDelta({ type: "text_start", contentIndex });
    let text = "";
    for (const chunk of chunks) {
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
      const usage = { input: totalTokens - outputTokens, output: outputTokens, cacheRead: 0, cacheWrite: 0, totalTokens };
      this.emit({ type: "message_update", assistantMessageEvent: { type: "text_delta", contentIndex, delta }, usage });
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
  private async executeTool(
    toolName: string,
    args: Record<string, unknown>,
    run: () => Promise<McpToolResult>,
  ): Promise<void> {
    // Unique as Pi's are: the fork keys its tool items by this id across all threads.
    const toolCallId = `fake-tool-call-${crypto.randomUUID()}`;
    this.toolCallIds.push(toolCallId);
    this.openMessage().push({ type: "toolCall", id: toolCallId, name: toolName, arguments: args });
    this.endMessage({ stopReason: "toolUse" });
    this.emit({ type: "tool_execution_start", toolCallId, toolName, args });
    const blockReason = await this.toolCallBlockReason(toolCallId, toolName, args);
    const { text, isError } = blockReason === undefined ? await run() : { text: blockReason, isError: true };
    const result = { content: [{ type: "text", text }] };
    this.emit({ type: "tool_execution_end", toolCallId, toolName, isError, result });
    const toolResult = { role: "toolResult", toolCallId, toolName, content: result.content, isError };
    this.emit({ type: "message_start", message: toolResult });
    this.emit({ type: "message_end", message: toolResult });
  }

  /** As Pi: each `tool_call` handler in turn; the first block's reason, `undefined` when none blocks. */
  private async toolCallBlockReason(
    toolCallId: string,
    toolName: string,
    input: Record<string, unknown>,
  ): Promise<string | undefined> {
    const context = { ui: { input: (title: string, placeholder?: string) => this.askInput(title, placeholder) } };
    for (const handler of this.toolCallHandlers) {
      const outcome = await handler({ toolCallId, toolName, input }, context);
      if (outcome?.block) return outcome.reason;
    }
    return undefined;
  }

  /** Pi's `ui.input` in RPC mode: the value answered, `undefined` when cancelled or the turn aborts. */
  private async askInput(title: string, placeholder: string | undefined): Promise<string | undefined> {
    const id = `fake-dialog-${crypto.randomUUID()}`;
    this.emit({ type: "extension_ui_request", id, method: "input", title, placeholder });
    const response = await this.dialogs.awaitAnswer(id, this.signal);
    return typeof response?.value === "string" ? response.value : undefined;
  }

  private endFailed(errorMessage: string): void {
    this.openMessage();
    this.endMessage({ stopReason: "error", errorMessage });
    this.settle();
  }

  private endAborted(): void {
    this.openMessage();
    this.endMessage({ stopReason: "aborted", errorMessage: ABORTED_ERROR_MESSAGE });
    this.settle({ aborted: true });
  }

  private settle(extra: PiRecord = {}): void {
    this.onSettling(this.answerTexts.join("\n"));
    this.emit({ type: "agent_end", messages: [], willRetry: false });
    this.emit({ type: "agent_settled", ...extra });
  }

  private openMessage(): PiRecord[] {
    if (this.content === null) {
      this.content = [];
      this.emit({ type: "message_start", message: { role: "assistant", content: [] } });
    }
    return this.content;
  }

  private endMessage(ending: { stopReason: string; errorMessage?: string }): void {
    if (this.content === null) return;
    const { provider, id: model } = this.currentModel();
    const message = { role: "assistant", content: this.content, provider, model, usage: FAKE_PI_MESSAGE_USAGE };
    this.emit({ type: "message_end", message: { ...message, ...ending } });
    this.content = null;
  }

  private emitDelta(assistantMessageEvent: PiRecord): void {
    this.emit({ type: "message_update", assistantMessageEvent });
  }
}

function runFakePi(argv: string[]): void {
  if (argv.includes("--version")) {
    console.log(FAKE_PI_VERSION);
    return;
  }
  const namedSessionFile = valuesOf(argv, "--session").at(-1);
  const sessionFile = resolve(namedSessionFile ?? join(process.cwd(), `.fake-pi-session_${FRESH_SESSION_ID}.jsonl`));
  const session = { sessionFile, conversation: conversationIn(sessionFile) };
  let runningTurn: AbortController | null = null;
  let runningTurnSteers: SteerInbox | null = null;
  let playedTurnCount = 0;
  const turnStartTimes: number[] = [];
  const madeFolds: PiFold[] = [];
  let currentModel: PiModel = FAKE_PI_MODELS[0]!;
  let thinkingLevel = "off";
  const dialogs = new DialogAnswers();
  const emit = (record: PiRecord) => process.stdout.write(`${JSON.stringify(record)}\n`);
  const toolCallHandlers = loadToolHookExtension(argv);

  const respond = (request: PiRecord): PiRecord => {
    const response: PiRecord = { type: "response", id: request.id, command: request.type, success: true };
    switch (request.type) {
      case "get_state":
        return {
          ...response,
          data: {
            sessionFile: session.sessionFile,
            sessionId: FRESH_SESSION_ID,
            model: currentModel,
            thinkingLevel,
            isStreaming: runningTurn !== null,
            isCompacting: false,
            steeringMode: "one-at-a-time",
            followUpMode: "one-at-a-time",
            autoCompactionEnabled: true,
            messageCount: 0,
            pendingMessageCount: 0,
          },
        };
      case "get_available_models":
        return {
          ...response,
          data: { models: FAKE_PI_MODELS },
        };
      case "set_model": {
        const model = FAKE_PI_MODELS.find((candidate) => isModelNamed(candidate, request));
        if (model === undefined) {
          return { ...response, success: false, error: `Model not found: ${request.provider}/${request.modelId}` };
        }
        currentModel = model;
        return { ...response, data: model };
      }
      case "set_thinking_level":
        thinkingLevel = String(request.level);
        return response;
      case "get_commands":
        return { ...response, data: { commands: LISTED_COMMANDS } };
      case "get_entries":
        return { ...response, data: { entries: [], leafId: null } };
      case "get_session_stats": {
        const tokens = FAKE_BASE_CONTEXT_TOKENS + playedTurnCount * FAKE_CONTEXT_TOKENS_PER_TURN;
        return { ...response, data: { contextUsage: { tokens, contextWindow: FAKE_CONTEXT_WINDOW_TOKENS } } };
      }
      case "switch_session":
        session.sessionFile = resolve(String(request.sessionPath));
        session.conversation = conversationIn(session.sessionFile);
        return { ...response, data: { cancelled: false } };
      case "clear_queue":
        return { ...response, data: { steering: runningTurnSteers?.takeAll() ?? [], followUp: [] } };
      case "prompt":
        if (runningTurn !== null && request.streamingBehavior === undefined) {
          return { ...response, success: false, error: BUSY_PROMPT_ERROR };
        }
        if (runningTurn !== null && request.streamingBehavior === "steer") {
          return { ...response, data: { disposition: "queued" } };
        }
        if (isTurnlessCommand(request)) return { ...response, data: { disposition: "handled" } };
        return response;
      default:
        return response;
    }
  };

  const playTurn = async (prompt: PiRecord) => {
    const turn = new AbortController();
    const steers = new SteerInbox();
    runningTurn = turn;
    runningTurnSteers = steers;
    playedTurnCount += 1;
    turnStartTimes.push(Date.now());
    const emitWhileRunning = (record: PiRecord) => {
      // Pi reports idle from the moment it settles.
      if (record.type === "agent_settled") runningTurn = null;
      emit(record);
    };
    const promptText = String(prompt.message ?? "");
    const conversationBefore = [...session.conversation];
    const recordTurn = (answer: string) => {
      appendPlayedTurn(session.sessionFile, { user: promptText, assistant: answer });
      session.conversation.push(...[promptText, answer].filter((text) => text !== ""));
    };
    const player = new TurnPlayer(
      emitWhileRunning,
      recordTurn,
      turn.signal,
      argv,
      promptText,
      steers,
      dialogs,
      () => currentModel,
      turnStartTimes,
      madeFolds,
      await toolCallHandlers,
      conversationBefore,
    );
    await player.play(stepsOf(promptText));
  };

  const input = createInterface({ input: process.stdin });
  input.on("line", (line) => {
    if (line.trim().length === 0) return;
    const record = JSON.parse(line) as PiRecord;
    if (record.type === "extension_ui_response") return dialogs.deliver(record);
    const isNewTurn = record.type === "prompt" && runningTurn === null && !isTurnlessCommand(record);
    const isSteer = record.type === "prompt" && runningTurn !== null && record.streamingBehavior === "steer";
    if (record.id !== undefined) emit(respond(record));
    if (record.type === "abort") runningTurn?.abort();
    if (isSteer) runningTurnSteers?.deliver(String(record.message ?? ""));
    if (isNewTurn) void playTurn(record);
  });
  input.on("close", () => process.exit(0));
}

/** The `tool_call` handlers of the tool hook extension when argv names it; see the header. */
async function loadToolHookExtension(argv: string[]): Promise<ToolCallHandler[]> {
  const extensionPath = valuesOf(argv, "--extension").find((path) => basename(path) === TOOL_HOOK_EXTENSION_FILE);
  if (extensionPath === undefined) return [];
  const agentDirectory = valuesOf(argv, "--agent-dir").at(-1);
  if (agentDirectory !== undefined) process.env.PI_CODING_AGENT_DIR = agentDirectory;
  const extension = (await import(extensionPath)) as { default: (pi: ToolHookExtensionApi) => void };
  const handlers: ToolCallHandler[] = [];
  extension.default({ on: (_event, handler) => handlers.push(handler) });
  return handlers;
}

function isModelNamed(model: PiModel, request: PiRecord): boolean {
  return model.provider === request.provider && model.id === request.modelId;
}

/** A prompt invoking the turnless command, with or without arguments. */
function isTurnlessCommand(prompt: PiRecord): boolean {
  const commandName = /^\/(\S+)/.exec(String(prompt.message ?? ""))?.[1];
  return prompt.type === "prompt" && commandName === FAKE_PI_COMMANDS.turnless;
}

/** What the fork's bare launch passed this process; see the header for where each part comes from. */
async function readLoadedDefinition(argv: string[]): Promise<LoadedDefinition> {
  const toolSelection = valuesOf(argv, "--tools").at(-1);
  const tools = toolSelection === undefined ? [] : toolSelection.split(",").map((tool) => tool.replace(/^\+/, ""));
  const promptSources = [...valuesOf(argv, "--system-prompt"), ...valuesOf(argv, "--append-system-prompt")];
  const prompts = await Promise.all(promptSources.map(textOrFileContent));
  const skillNames = await Promise.all(valuesOf(argv, "--skill").map(skillName));
  const mcpServerNames = await mcpServerNamesIn(valuesOf(argv, "--agent-dir").at(-1));
  const instructions = [...prompts, ...skillNames, ...mcpServerNames].filter((part) => part.trim() !== "");
  return { tools, instructions: instructions.join("\n\n") };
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

/** `mcp.json` as the fork writes it into the thread's agent dir; only the fields the fake reads. */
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

if (import.meta.main) runFakePi(process.argv.slice(2));

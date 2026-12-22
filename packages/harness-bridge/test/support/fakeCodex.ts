// A standalone stand-in for the Codex CLI that the fork's `codex-bare` provider spawns, so turns run offline.
// Run as a program it speaks the Codex app-server protocol: JSON-RPC messages, one JSON object per line, on
// stdin and stdout (no `jsonrpc` key, as the real app-server).
// - `--version` prints a `codex-cli <semver>` line; any other argv (`app-server`, the launcher's `--launcher <path>`
//   marker) is taken as app-server mode
// - The fork decodes every response and notification with Codex's generated schemas: a response of the wrong shape
//   fails the request, a notification of the wrong shape is dropped silently. Shapes here follow the fork's
//   `packages/effect-codex-app-server/src/_generated/schema.gen.ts`
// - The provider probe lists the harness as installed from `initialize` (`userAgent` carries the version),
//   `account/read` (a ChatGPT login, so it is ready), `model/list` (the two fake models), `skills/list`,
//   `config/read` and `configRequirements/read`
// - Usage limits: an empty `config/read` routes to OpenAI itself, so with the ChatGPT login the fork asks
//   `account/rateLimits/read` and turns `FAKE_CODEX_RATE_LIMITS` into the instance's `usageLimits`;
//   `FAKE_CODEX_USAGE_METERS` are those windows as contract meters. `models_cache.json` is stamped in `CODEX_HOME`
//   on `model/list`, as Codex refreshes its catalog: the fork waits for that stamp on a ChatGPT login
// - `thread/start`, `thread/resume` and `thread/fork` record what the thread was started with: the bare fork puts
//   the definition's system prompt, context files and skill listing into `baseInstructions` and its MCP servers
//   into `config["mcp_servers.<name>"]`; `loadedDefinition` reports both
// - `listServerTools` / `callServerTool` act as Codex's MCP client on an HTTP entry of that config (shape of the
//   fork's `codexBare.ts`: `{ url, http_headers }`); a call shows as Codex's `mcpToolCall` item, `status` `failed`
//   with `error.message` for a JSON-RPC error, an `isError` result or an unreachable server
// - A step that throws (no such MCP entry, the server unreachable while listing) ends the turn as failed
// - A `turn/start` switches its thread to the request's `model` when it names one (the fork sends the selection
//   with every turn), is answered with the in-progress turn, then played as a turn scripted by the directives in its
//   text; a text without directives is answered by one agent message `FAKE_CODEX_REPLY_PREFIX + <text>`
// - Directives are `<fake-codex>{json step}</fake-codex>` blocks, written only by the exported builders below; they
//   play in order within one turn. Plain text beside them (e.g. the fork's output instructions) is ignored
// - `turn/interrupt` ends the running turn of its thread at once with `turn/completed` status `interrupted`
// - Every turn adds `TOKENS_PER_TURN` to its thread's context and announces it by `thread/tokenUsage/updated`
//   (`last` = the context, `total` = all tokens ever used) right after its `turn/started`: the fork drops usage that
//   arrives after the turn ended
// - Rewind as the fork drives it: `thread/read` answers a loaded thread with paginated history, `thread/turns/list`
//   the ended turns newest first in one page, `thread/revert` drops `beforeTurnId` and every later turn
// - Any other request is answered with an empty result
// Imported by tests for `writeFakeCodexLauncher`, whose launcher the rig sets as `codex-bare`'s `binaryPath`, and for
// the scenario builders. Must stay free of dependencies: the fork's server runs it as its own process.
import { chmod, mkdir, writeFile as writeFileToDisk } from "node:fs/promises";
import { writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { createInterface } from "node:readline";

import type { Json, UsageMeter } from "../../src/contract";
import { callMcpTool, initializeMcp, listMcpTools, type McpHttpEntry, type McpToolResult } from "./mcpClient";

export const FAKE_CODEX_REPLY_PREFIX = "fake reply to: ";
/** The fake's default model; the fork names it by `model`. */
export const FAKE_CODEX_MODEL = { model: "fake-codex", displayName: "Fake Codex" };
/** The other model the fake lists, for a model switch. */
export const FAKE_CODEX_SECOND_MODEL = { model: "fake-codex-second", displayName: "Fake Codex Second" };

const SESSION_WINDOW_MINUTES = 300;
const WEEK_WINDOW_MINUTES = 7 * 24 * 60;
/** 2100-01-01T00:00:00Z: a reset that never passes while a test runs. */
const RATE_LIMIT_RESETS_AT_EPOCH_SECONDS = 4_102_444_800;
/** `account/rateLimits/read` of a Pro login: a 5-hour window at 25 %, a weekly one at 60 %. */
export const FAKE_CODEX_RATE_LIMITS = {
  rateLimits: {
    limitId: "codex",
    planType: "pro",
    primary: { usedPercent: 25, windowDurationMins: SESSION_WINDOW_MINUTES, resetsAt: RATE_LIMIT_RESETS_AT_EPOCH_SECONDS },
    secondary: { usedPercent: 60, windowDurationMins: WEEK_WINDOW_MINUTES, resetsAt: RATE_LIMIT_RESETS_AT_EPOCH_SECONDS },
  },
  rateLimitsByLimitId: null,
};
/** The fork's windows of `FAKE_CODEX_RATE_LIMITS` (labels by window length) as contract meters, in order. */
export const FAKE_CODEX_USAGE_METERS: UsageMeter[] = [
  { label: "Session", usedFraction: 0.25, resetsAt: "2100-01-01T00:00:00.000Z" },
  { label: "Weekly", usedFraction: 0.6, resetsAt: "2100-01-01T00:00:00.000Z" },
];
/** Pause between two streamed text deltas of `slowReply`. */
export const SLOW_REPLY_PAUSE_MS = 400;

const FAKE_CODEX_VERSION = "0.179.0";
const FAKE_MODEL_PROVIDER = "fake";
const REASONING_TEXT = "thinking it over";
const TOOL_COMMAND = "lookup x";
const FAIL_MESSAGE = "scripted failure";
const SLOW_REPLY_CHUNKS = ["one\n\n", "two\n\n", "three"];
const DIRECTIVE_PATTERN = /<fake-codex>(.*?)<\/fake-codex>/gs;
const MCP_SERVER_CONFIG_PREFIX = "mcp_servers.";
const JSON_RPC_INVALID_PARAMS = -32602;
const TOKENS_PER_TURN = 100;
const MODEL_CONTEXT_WINDOW_TOKENS = 200_000;
const CHATGPT_ACCOUNT = { type: "chatgpt", email: "fake@codex.invalid", planType: "pro" };
const MODELS_CACHE_FILE = "models_cache.json";

type JsonRecord = Record<string, unknown>;

/** One scripted part of a turn; a message carries them as directives. */
type FakeCodexStep =
  | { kind: "text"; chunks: string[]; pauseMs: number }
  | { kind: "reasoning"; text: string }
  | { kind: "command"; command: string; output: string; isError: boolean }
  | { kind: "writeFile"; path: string; content: string }
  | { kind: "fail"; message: string }
  | { kind: "busy" }
  | { kind: "loadedDefinition" }
  | { kind: "turnModel" }
  | { kind: "listServerTools"; server: string }
  | { kind: "callServerTool"; server: string; tool: string; input: { [key: string]: Json } };

/** What a fake harness process reports of its own start (the `LoadedDefinition` of the conformance subject). */
type LoadedDefinition = { tools: string[]; instructions: string };

function directive(step: FakeCodexStep): string {
  return `<fake-codex>${JSON.stringify(step)}</fake-codex>`;
}

/** Streams assistant text in several deltas over about a second, then completes. */
export function slowReply(): string {
  return directive({ kind: "text", chunks: SLOW_REPLY_CHUNKS, pauseMs: SLOW_REPLY_PAUSE_MS });
}

/** Completes with a reasoning item before its assistant text. */
export function reasoning(): string {
  return [directive({ kind: "reasoning", text: REASONING_TEXT }), reply("done")].join("\n");
}

/** Completes with one command execution, Codex's own tool, failed with exit code 1 when `fails`. */
export function toolCall({ fails = false }: { fails?: boolean } = {}): string {
  const output = fails ? "not found" : "found";
  return directive({ kind: "command", command: TOOL_COMMAND, output, isError: fails });
}

/** Completes after a file change that really writes `content` to `path`, relative to the thread's cwd. */
export function writeFile(path: string, content: string): string {
  return directive({ kind: "writeFile", path, content });
}

/** Ends the turn `failed` with a model error. */
export function fail(): string {
  return directive({ kind: "fail", message: FAIL_MESSAGE });
}

/** Keeps the turn running until a `turn/interrupt` arrives. */
export function busy(): string {
  return directive({ kind: "busy" });
}

/** Runs until interrupted; like every turn it reports its token usage once, right after it starts. */
export function reportUsage(): string {
  return busy();
}

/** Completes with `text` as its only assistant message; with `""` without any assistant message. */
export function reply(text: string): string {
  return directive({ kind: "text", chunks: text === "" ? [] : [text], pauseMs: 0 });
}

/** Completes with one assistant message whose text is the JSON of the thread's `LoadedDefinition`. */
export function loadedDefinition(): string {
  return directive({ kind: "loadedDefinition" });
}

/** Completes with one assistant message whose text is the model the turn runs on. */
export function turnModel(): string {
  return directive({ kind: "turnModel" });
}

/** Completes with one assistant message holding the JSON array of the tool names MCP server `server` lists. */
export function listServerTools(server: string): string {
  return directive({ kind: "listServerTools", server });
}

/** Completes after one call of `tool` on MCP server `server`, shown as Codex's `mcpToolCall` item. */
export function callServerTool(server: string, tool: string, input: { [key: string]: Json }): string {
  return directive({ kind: "callServerTool", server, tool, input });
}

/**
 * Writes an executable `codex` launcher into `directory` that runs this file with the current bun binary.
 * The fork's server runs with PATH limited to system dirs, so the launcher names bun by absolute path.
 * The exec'd command line carries `--launcher <launcher path>`, so a test finds a running fake by its directory.
 */
export async function writeFakeCodexLauncher(directory: string): Promise<string> {
  const launcherPath = join(directory, "codex");
  const launcher = `#!/bin/sh\nexec '${process.execPath}' '${import.meta.path}' --launcher '${launcherPath}' "$@"\n`;
  await writeFileToDisk(launcherPath, launcher);
  await chmod(launcherPath, 0o755);
  return launcherPath;
}

function stepsOf(messageText: string): FakeCodexStep[] {
  const steps = [...messageText.matchAll(DIRECTIVE_PATTERN)].map((match) => JSON.parse(match[1]!) as FakeCodexStep);
  if (steps.length > 0) return steps;
  return [{ kind: "text", chunks: [`${FAKE_CODEX_REPLY_PREFIX}${messageText}`], pauseMs: 0 }];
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

function untilAborted(signal: AbortSignal): Promise<void> {
  return new Promise((resolveWait) => {
    if (signal.aborted) return resolveWait();
    signal.addEventListener("abort", () => resolveWait(), { once: true });
  });
}

function nowSeconds(): number {
  return Math.floor(Date.now() / 1000);
}

function newId(kind: string): string {
  // Unique across processes: the fork keys native items by these ids.
  return `fake-codex-${kind}-${crypto.randomUUID()}`;
}

/** An ended turn of a thread's history, with the thread's context size after it. */
type EndedTurn = { record: JsonRecord; contextTokens: number };

/** A thread as the fake knows it: where it runs, what it was started with, its history, its running turn. */
type FakeThread = {
  id: string;
  cwd: string;
  model: string;
  loaded: LoadedDefinition;
  /** The thread request's `config`, where the fork puts the MCP servers. */
  config: JsonRecord;
  turns: EndedTurn[];
  /** Every token the thread ever used; unlike the context, a revert never lowers it. */
  totalTokens: number;
  runningTurn: { id: string; abort: AbortController } | null;
};

type Notify = (method: string, params: JsonRecord) => void;

class TurnPlayer {
  constructor(
    private readonly thread: FakeThread,
    private readonly turnId: string,
    private readonly notify: Notify,
    private readonly signal: AbortSignal,
  ) {}

  /** Plays the steps as one turn; ends it as completed, failed or interrupted. */
  async play(steps: FakeCodexStep[]): Promise<void> {
    const startedAt = nowSeconds();
    this.notify("turn/started", { threadId: this.thread.id, turn: turnRecord(this.turnId, "inProgress", startedAt) });
    this.announceTokenUsage();
    for (const step of steps) {
      if (this.signal.aborted) break;
      if (step.kind === "fail") return this.endFailed(step.message, startedAt);
      try {
        await this.playStep(step);
      } catch (error) {
        return this.endFailed(error instanceof Error ? error.message : String(error), startedAt);
      }
    }
    this.complete(this.signal.aborted ? "interrupted" : "completed", startedAt);
  }

  private async playStep(step: Exclude<FakeCodexStep, { kind: "fail" }>): Promise<void> {
    switch (step.kind) {
      case "text":
        return this.streamAgentMessage(step.chunks, step.pauseMs);
      case "loadedDefinition":
        return this.streamAgentMessage([JSON.stringify(this.thread.loaded)], 0);
      case "turnModel":
        return this.streamAgentMessage([this.thread.model], 0);
      case "reasoning":
        return this.reason(step.text);
      case "command":
        return this.runCommand(step.command, step.output, step.isError);
      case "writeFile":
        return this.changeFile(step.path, step.content);
      case "busy":
        return untilAborted(this.signal);
      case "listServerTools": {
        const entry = mcpEntryOf(this.thread.config, step.server);
        await initializeMcp(entry);
        const toolNames = (await listMcpTools(entry)).map((tool) => tool.name);
        return this.streamAgentMessage([JSON.stringify(toolNames)], 0);
      }
      case "callServerTool":
        return this.callMcpServerTool(step.server, step.tool, step.input);
    }
  }

  /** As Codex's app-server reports an MCP tool call; the fork drops an item of any other shape. */
  private async callMcpServerTool(server: string, tool: string, input: { [key: string]: Json }): Promise<void> {
    const id = newId("mcp");
    const item = { type: "mcpToolCall", id, server, tool, arguments: input };
    this.itemStarted({ ...item, status: "inProgress", result: null, error: null });
    const { text, isError } = await runMcpToolCall(this.thread.config, server, tool, input);
    const outcome = isError
      ? { status: "failed", result: null, error: { message: text } }
      : { status: "completed", result: { content: [{ type: "text", text }] }, error: null };
    this.itemCompleted({ ...item, ...outcome, durationMs: 1 });
  }

  private async streamAgentMessage(chunks: string[], pauseMs: number): Promise<void> {
    if (chunks.length === 0) return;
    const id = newId("message");
    this.itemStarted({ type: "agentMessage", id, text: "" });
    let text = "";
    for (const chunk of chunks) {
      if (pauseMs > 0) await pause(pauseMs, this.signal);
      if (this.signal.aborted) break;
      text += chunk;
      this.notify("item/agentMessage/delta", { ...this.turnRef(), itemId: id, delta: chunk });
    }
    this.itemCompleted({ type: "agentMessage", id, text });
  }

  private reason(text: string): void {
    const id = newId("reasoning");
    this.itemStarted({ type: "reasoning", id, summary: [], content: [] });
    this.notify("item/reasoning/textDelta", { ...this.turnRef(), itemId: id, contentIndex: 0, delta: text });
    this.itemCompleted({ type: "reasoning", id, summary: [], content: [text] });
  }

  private runCommand(command: string, output: string, isError: boolean): void {
    const id = newId("command");
    const item = { type: "commandExecution", id, command, cwd: this.thread.cwd, commandActions: [], source: "agent" };
    this.itemStarted({ ...item, status: "inProgress", aggregatedOutput: null, exitCode: null });
    this.itemCompleted({
      ...item,
      status: isError ? "failed" : "completed",
      aggregatedOutput: output,
      exitCode: isError ? 1 : 0,
      durationMs: 1,
    });
  }

  private async changeFile(path: string, content: string): Promise<void> {
    const id = newId("patch");
    const target = resolve(this.thread.cwd, path);
    const changes = [{ path: target, kind: { type: "add" }, diff: content }];
    this.itemStarted({ type: "fileChange", id, status: "inProgress", changes });
    await mkdir(dirname(target), { recursive: true });
    await writeFileToDisk(target, content);
    this.itemCompleted({ type: "fileChange", id, status: "completed", changes });
  }

  /** As Codex on a model error: an `error` notification, then the turn completes `failed` with that error. */
  private endFailed(message: string, startedAt: number): void {
    const error = { message, codexErrorInfo: null, additionalDetails: null };
    this.notify("error", { ...this.turnRef(), error, willRetry: false });
    this.complete("failed", startedAt, error);
  }

  private complete(status: string, startedAt: number, error: JsonRecord | null = null): void {
    this.thread.runningTurn = null;
    const turn = { ...turnRecord(this.turnId, status, startedAt), error, completedAt: nowSeconds() };
    this.thread.turns.push({ record: turn, contextTokens: this.contextTokensWithThisTurn() });
    this.notify("turn/completed", { threadId: this.thread.id, turn });
  }

  /** As Codex after the model's response, well before the turn ends: the fork drops usage of a turn it has finalized. */
  private announceTokenUsage(): void {
    this.thread.totalTokens += TOKENS_PER_TURN;
    const tokenUsage = {
      last: tokenUsageBreakdown(this.contextTokensWithThisTurn()),
      total: tokenUsageBreakdown(this.thread.totalTokens),
      modelContextWindow: MODEL_CONTEXT_WINDOW_TOKENS,
    };
    this.notify("thread/tokenUsage/updated", { ...this.turnRef(), tokenUsage });
  }

  private contextTokensWithThisTurn(): number {
    return (this.thread.turns.at(-1)?.contextTokens ?? 0) + TOKENS_PER_TURN;
  }

  private itemStarted(item: JsonRecord): void {
    this.notify("item/started", { ...this.turnRef(), startedAtMs: Date.now(), item });
  }

  private itemCompleted(item: JsonRecord): void {
    this.notify("item/completed", { ...this.turnRef(), completedAtMs: Date.now(), item });
  }

  private turnRef(): { threadId: string; turnId: string } {
    return { threadId: this.thread.id, turnId: this.turnId };
  }
}

function turnRecord(id: string, status: string, startedAt: number): JsonRecord {
  return { id, items: [], itemsView: "notLoaded", status, error: null, startedAt, completedAt: null, durationMs: null };
}

/** All `tokens` counted as input: the fake has no output or reasoning of its own to tell apart. */
function tokenUsageBreakdown(tokens: number): JsonRecord {
  return { inputTokens: tokens, cachedInputTokens: 0, outputTokens: 0, reasoningOutputTokens: 0, totalTokens: tokens };
}

/** Drops `beforeTurnId` and every later turn from the thread's history. */
function revertThread(thread: FakeThread, beforeTurnId: string): void {
  const index = thread.turns.findIndex((turn) => turn.record.id === beforeTurnId);
  if (index === -1) throw new Error(`turn not found: ${beforeTurnId}`);
  thread.turns.splice(index);
}

/** The HTTP entry of MCP server `server` as the fork puts it into the thread's config. */
function mcpEntryOf(config: JsonRecord, server: string): McpHttpEntry {
  const entry = config[`${MCP_SERVER_CONFIG_PREFIX}${server}`] as { url?: string; http_headers?: Record<string, string> };
  if (entry?.url === undefined) throw new Error(`thread config has no HTTP MCP server '${server}'`);
  return { url: entry.url, headers: entry.http_headers ?? {} };
}

/** One MCP tool call; any failure to reach the server is a failed call holding its message. */
async function runMcpToolCall(
  config: JsonRecord,
  server: string,
  tool: string,
  input: { [key: string]: Json },
): Promise<McpToolResult> {
  try {
    const entry = mcpEntryOf(config, server);
    await initializeMcp(entry);
    return await callMcpTool(entry, tool, input);
  } catch (error) {
    return { text: error instanceof Error ? error.message : String(error), isError: true };
  }
}

/** What a thread-loading request starts the thread with, as the fake can see it. */
function loadedDefinitionOf(params: JsonRecord): LoadedDefinition {
  const config = (params.config ?? {}) as JsonRecord;
  const mcpServerNames = Object.keys(config)
    .filter((key) => key.startsWith(MCP_SERVER_CONFIG_PREFIX))
    .map((key) => key.slice(MCP_SERVER_CONFIG_PREFIX.length));
  const baseInstructions = typeof params.baseInstructions === "string" ? params.baseInstructions : "";
  // Codex is told no tool list: its built-ins cannot be switched off or chosen.
  return { tools: [], instructions: [baseInstructions, ...mcpServerNames].join("\n") };
}

function threadRecord(thread: FakeThread): JsonRecord {
  const createdAt = nowSeconds();
  return {
    id: thread.id,
    sessionId: thread.id,
    cliVersion: FAKE_CODEX_VERSION,
    createdAt,
    updatedAt: createdAt,
    cwd: thread.cwd,
    ephemeral: false,
    modelProvider: FAKE_MODEL_PROVIDER,
    preview: "",
    projectId: null,
    source: "appServer",
    status: { type: "idle" },
    // The fork reverts only paginated history; the generated schema leaves this key out, so it is read raw.
    historyMode: "paginated",
    turns: [],
  };
}

function threadResponse(thread: FakeThread): JsonRecord {
  return {
    thread: threadRecord(thread),
    model: thread.model,
    modelProvider: FAKE_MODEL_PROVIDER,
    cwd: thread.cwd,
    approvalPolicy: "never",
    approvalsReviewer: "user",
    sandbox: { type: "dangerFullAccess" },
  };
}

function modelListEntry(model: { model: string; displayName: string }, isDefault: boolean): JsonRecord {
  return {
    id: model.model,
    model: model.model,
    displayName: model.displayName,
    description: "Plays scripted turns offline",
    hidden: false,
    isDefault,
    defaultReasoningEffort: "medium",
    supportedReasoningEfforts: [{ reasoningEffort: "medium", description: "Medium" }],
  };
}

const MODEL_LIST_RESPONSE = {
  data: [modelListEntry(FAKE_CODEX_MODEL, true), modelListEntry(FAKE_CODEX_SECOND_MODEL, false)],
  nextCursor: null,
};

/** Stamps the catalog cache as just refreshed; only in a `CODEX_HOME` the fork gave, never in a working dir. */
function stampModelsCache(): void {
  const codexHome = process.env.CODEX_HOME;
  if (codexHome === undefined) return;
  const stamp = { fetched_at: new Date().toISOString(), models: [] };
  writeFileSync(join(codexHome, MODELS_CACHE_FILE), JSON.stringify(stamp));
}

function textOfInput(input: unknown): string {
  if (!Array.isArray(input)) return "";
  return input
    .filter((part: JsonRecord) => part.type === "text")
    .map((part: JsonRecord) => String(part.text))
    .join("\n");
}

function runFakeCodex(argv: string[]): void {
  if (argv.includes("--version")) {
    console.log(`codex-cli ${FAKE_CODEX_VERSION}`);
    return;
  }
  const threads = new Map<string, FakeThread>();
  const write = (message: JsonRecord) => process.stdout.write(`${JSON.stringify(message)}\n`);
  const notify: Notify = (method, params) => write({ method, params });

  const loadThread = (id: string, params: JsonRecord): FakeThread => {
    const thread: FakeThread = {
      id,
      cwd: typeof params.cwd === "string" ? params.cwd : process.cwd(),
      model: typeof params.model === "string" ? params.model : FAKE_CODEX_MODEL.model,
      loaded: loadedDefinitionOf(params),
      config: (params.config ?? {}) as JsonRecord,
      turns: threads.get(id)?.turns ?? [],
      totalTokens: threads.get(id)?.totalTokens ?? 0,
      runningTurn: threads.get(id)?.runningTurn ?? null,
    };
    threads.set(id, thread);
    return thread;
  };

  const startTurn = (params: JsonRecord): JsonRecord => {
    const thread = threads.get(String(params.threadId));
    if (thread === undefined) throw new Error(`thread not found: ${String(params.threadId)}`);
    if (typeof params.model === "string") thread.model = params.model;
    const turnId = newId("turn");
    const abort = new AbortController();
    thread.runningTurn = { id: turnId, abort };
    const steps = stepsOf(textOfInput(params.input));
    // After the response: Codex answers `turn/start` before it streams the turn.
    setTimeout(() => void new TurnPlayer(thread, turnId, notify, abort.signal).play(steps), 0);
    return { turn: turnRecord(turnId, "inProgress", nowSeconds()) };
  };

  const threadOf = (params: JsonRecord): FakeThread => {
    const thread = threads.get(String(params.threadId));
    if (thread === undefined) throw new Error(`thread not found: ${String(params.threadId)}`);
    return thread;
  };

  const resultOf = (method: string, params: JsonRecord): JsonRecord => {
    switch (method) {
      case "initialize":
        return {
          userAgent: `codex_cli_rs/${FAKE_CODEX_VERSION} (fake)`,
          codexHome: process.env.CODEX_HOME ?? process.cwd(),
          platformFamily: "unix",
          platformOs: "linux",
        };
      case "account/read":
        return { account: CHATGPT_ACCOUNT, requiresOpenaiAuth: true };
      case "account/rateLimits/read":
        return FAKE_CODEX_RATE_LIMITS;
      case "model/list":
        stampModelsCache();
        return MODEL_LIST_RESPONSE;
      case "skills/list":
        return { data: [] };
      case "config/read":
        return { config: {}, origins: {} };
      case "configRequirements/read":
        return { requirements: null };
      case "thread/start":
      case "thread/fork":
        return threadResponse(loadThread(newId("thread"), params));
      case "thread/resume":
        return threadResponse(loadThread(String(params.threadId), params));
      case "thread/read":
        return { thread: threadRecord(threadOf(params)) };
      case "thread/turns/list": {
        const newestFirst = threadOf(params).turns.map((turn) => turn.record).reverse();
        return { data: newestFirst, nextCursor: null };
      }
      case "thread/revert": {
        const thread = threadOf(params);
        revertThread(thread, String(params.beforeTurnId));
        return { thread: threadRecord(thread) };
      }
      case "turn/start":
        return startTurn(params);
      case "turn/interrupt":
        threads.get(String(params.threadId))?.runningTurn?.abort.abort();
        return {};
      default:
        return {};
    }
  };

  const input = createInterface({ input: process.stdin });
  input.on("line", (line) => {
    if (line.trim().length === 0) return;
    const message = JSON.parse(line) as JsonRecord;
    const isRequest = typeof message.method === "string" && message.id !== undefined;
    if (!isRequest) return;
    try {
      write({ id: message.id, result: resultOf(String(message.method), (message.params ?? {}) as JsonRecord) });
    } catch (error) {
      write({ id: message.id, error: { code: JSON_RPC_INVALID_PARAMS, message: String(error) } });
    }
  });
  input.on("close", () => process.exit(0));
}

if (import.meta.main) runFakeCodex(process.argv.slice(2));

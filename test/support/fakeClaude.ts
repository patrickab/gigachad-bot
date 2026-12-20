// A standalone stand-in for the Claude Code CLI that the fork's `claude-bare` instance starts, so turns run offline.
// Run as a program it speaks the Agent SDK's stream-json protocol: LF-delimited JSON on stdin and stdout.
// - `--version` prints `<semver> (Claude Code)`; the fork lists the harness as installed from it
// - Every `control_request` is answered `success`; `initialize` must carry an `account`, or the fork's probe reports
//   the harness unauthenticated
// - Permissions as the CLI asks in its ask-before-acting modes: started with `--permission-prompt-tool stdio` and a
//   `--permission-mode` other than `bypassPermissions`, every tool use but the read-only built-ins sends the host a
//   `can_use_tool` control request after its tool use and waits for the `control_response`: `allow` runs the tool,
//   `deny` makes its `message` the tool's error result without running it
// - A `user` message is played as a turn scripted by the directives in its text; a message without directives is
//   answered by one assistant message `FAKE_CLAUDE_REPLY_PREFIX + <message text>`
// - Directives are `<fake-claude>{json step}</fake-claude>` blocks, written only by the exported scenario builders;
//   they play in message order within one turn, as the records the real CLI emits with partial messages on
// - History the fork inlines ahead of the user's text (up to `User message:`, after a fork) is context: its
//   directives never play
// - A `user` message while a turn runs is a steer (the fork offers it with the prompt's `uuid` and marks it pending):
//   held unread until a `holdSteer` step reads it, as the CLI does with a `command_lifecycle` record of state
//   `started` naming that uuid. Steers still unread when the turn completes start right after it, each with such a
//   record; an interrupt drops them unread, as the CLI's Stop does
// - The fork reads a turn's end only from its `result` record: `subtype: "success"` completes it, an error subtype
//   fails it, and `terminal_reason: "aborted_streaming"` (sent after an `interrupt` control request) interrupts it
// - What the process was started with (for `loadedDefinition`): `--tools=` lists the built-in tools, `initialize`'s
//   `systemPrompt` holds the system prompt with the context files appended by the fork, `--plugin-dir` points at the
//   plugin whose `skills/*/SKILL.md` are the skills, `--mcp-config` and `mcp_set_servers` name the MCP servers
// - `spawnSubagent` plays a foreground Agent tool call as the CLI does: the root `Agent` tool use, `task_started`, the
//   subagent's assistant message with `parent_tool_use_id` set to that tool use, `task_notification`, the root tool
//   result; the fork turns it into a `subagent` turn item with a child thread
// - `get_usage` answers filled `five_hour` / `seven_day` rate limits, which the fork reports as `usageLimits`;
//   `FAKE_CLAUDE_USAGE_METERS` are the contract's meters for them
// - `set_model` switches the model every later record names (`init`, assistant messages)
// - `listServerTools` / `callServerTool` act as Claude Code's MCP client on an HTTP entry the fork passes in
//   `--mcp-config` (`{ mcpServers: { <name>: { type: "http", url, headers } } }`) or `mcp_set_servers` (`servers`);
//   a call shows as Claude Code's tool use `mcp__<server>__<tool>`, a JSON-RPC error or an unreachable server as a
//   failed tool result; listing on a missing entry or unreachable server throws and the process exits
// Imported by tests for `writeFakeClaudeLauncher`, whose launcher the rig sets as `claude-bare`'s `binaryPath`, and for
// the scenario builders. Must stay free of dependencies (the shared MCP client ./mcpClient.ts is too): the fork's
// server runs it as its own process.
import { randomUUID } from "node:crypto";
import { chmod, mkdir, readdir, readFile as readFileFromDisk, writeFile as writeFileToDisk } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { createInterface } from "node:readline";

import type { Json, UsageMeter } from "../../src/contract";
import { callMcpTool, initializeMcp, listMcpTools, type McpHttpEntry, type McpToolResult } from "./mcpClient";

export const FAKE_CLAUDE_REPLY_PREFIX = "fake reply to: ";
/** A model of the fork's bundled Claude catalog, so `harnesses()` lists it; the fake answers on any model. */
export const FAKE_CLAUDE_MODEL = "claude-opus-5-5";
/** Another model of that catalog, for switching the model of a session. */
export const FAKE_CLAUDE_OTHER_MODEL = "claude-sonnet-5-5";

// `get_usage` reports utilization in percent; the fork labels `five_hour` "Session" and `seven_day` "Weekly".
const SESSION_USED_PERCENT = 37.5;
const WEEKLY_USED_PERCENT = 62.5;
const SESSION_RESETS_AT = "2030-01-01T05:00:00.000Z";
const WEEKLY_RESETS_AT = "2030-01-07T00:00:00.000Z";
/** The meters `usage("claude-bare")` answers for the fake's `get_usage` rate limits, in the fork's order. */
export const FAKE_CLAUDE_USAGE_METERS: UsageMeter[] = [
  { label: "Session", usedFraction: SESSION_USED_PERCENT / 100, resetsAt: SESSION_RESETS_AT },
  { label: "Weekly", usedFraction: WEEKLY_USED_PERCENT / 100, resetsAt: WEEKLY_RESETS_AT },
];

const FAKE_CLAUDE_VERSION = "2.1.353";
// The fork streams assistant text at paragraph boundaries, at most every 400ms: each chunk ends a paragraph.
const SLOW_REPLY_CHUNKS = ["one\n\n", "two\n\n", "three"];
const SLOW_REPLY_PAUSE_MS = 450;
const INTERRUPTED_ERROR = "[Request interrupted by user]";
const DIRECTIVE_PATTERN = /<fake-claude>(.*?)<\/fake-claude>/gs;
const INLINE_CONTEXT_SEPARATOR = "\n\nUser message:\n";
const SKILL_NAME_PATTERN = /^---\n[\s\S]*?^name:\s*(.+?)\s*$[\s\S]*?^---/m;
const USAGE = { input_tokens: 1, cache_creation_input_tokens: 0, cache_read_input_tokens: 0, output_tokens: 1 };
const BYPASS_PERMISSION_MODE = "bypassPermissions";
/** Claude Code's built-in tools that never ask for permission. */
const READ_ONLY_TOOLS: ReadonlySet<string> = new Set(["Read", "Grep", "Glob", "LS", "Agent"]);

type ClaudeRecord = Record<string, unknown>;
/** An MCP server as `--mcp-config` and `mcp_set_servers` carry it; only HTTP entries have a `url`. */
type ClaudeMcpServerConfig = { type?: string; url?: string; headers?: Record<string, string> };

/** One scripted part of a turn; a message carries them as directives. */
type FakeClaudeStep =
  | { kind: "text"; chunks: string[]; pauseMs: number }
  | { kind: "reasoning"; text: string }
  | { kind: "tool"; name: string; input: Record<string, unknown>; output: string; isError: boolean }
  | { kind: "writeFile"; path: string; content: string }
  | { kind: "readFile"; path: string }
  | { kind: "subagent"; reply: string }
  | { kind: "loadedDefinition" }
  | { kind: "listServerTools"; server: string }
  | { kind: "callServerTool"; server: string; tool: string; input: { [key: string]: Json } }
  | { kind: "fail"; message: string }
  | { kind: "busy" }
  | { kind: "holdSteer"; unreadMs: number };

/** A steer as the CLI receives it: the user message's text and `uuid`. */
type FakeClaudeSteer = { uuid: string; text: string };

/** How long `holdSteer` leaves its steer unread: long enough for a test to see it pending. */
export const STEER_UNREAD_MS = 3_000;

function directive(step: FakeClaudeStep): string {
  return `<fake-claude>${JSON.stringify(step)}</fake-claude>`;
}

/** Completes with `text` as its only assistant message; with `""` it completes without any assistant message. */
export function reply(text: string): string {
  return directive({ kind: "text", chunks: text.length === 0 ? [] : [text], pauseMs: 0 });
}

/** Streams assistant text in several steps over about a second, then completes. */
export function slowReply(): string {
  return directive({ kind: "text", chunks: SLOW_REPLY_CHUNKS, pauseMs: SLOW_REPLY_PAUSE_MS });
}

/** Completes with a thinking block before its assistant text. */
export function reasoning(): string {
  return directive({ kind: "reasoning", text: "thinking it over" }) + reply("answer");
}

/** Completes with one tool call and its result (`is_error` when `fails`). */
export function toolCall(options: { fails?: boolean } = {}): string {
  const isError = options.fails ?? false;
  const output = isError ? "lookup failed" : "found";
  return directive({ kind: "tool", name: "lookup", input: { query: "fake" }, output, isError }) + reply("done");
}

/** Claude's `Write` tool: the fake really writes `content` to `path`, relative to the session's working directory. */
export function writeFile(path: string, content: string): string {
  return directive({ kind: "writeFile", path, content }) + reply("written");
}

/** Claude's `Read` tool on `path`, relative to the session's working directory; it never asks for permission. */
export function readFile(path: string): string {
  return directive({ kind: "readFile", path }) + reply("read");
}

/** Runs one foreground subagent whose only assistant message is `reply`, then completes with a reply of its own. */
export function spawnSubagent(subagentReply: string): string {
  return directive({ kind: "subagent", reply: subagentReply }) + reply("subagent finished");
}

/** Ends the turn with an error result. */
export function fail(): string {
  return directive({ kind: "fail", message: "the model broke" });
}

/** Keeps the turn running until an `interrupt` control request arrives. */
export function busy(): string {
  return directive({ kind: "busy" });
}

/** Messages of `reportUsage`: each `message_start` carries usage, which the fork reports as the turn's token usage. */
const REPORTED_USAGE_MESSAGES = ["usage 1", "usage 2", "usage 3"];

/** Streams one assistant message per usage report, `SLOW_REPLY_PAUSE_MS` apart, then runs until interrupted. */
export function reportUsage(): string {
  const messages = REPORTED_USAGE_MESSAGES.map((text) => directive({ kind: "text", chunks: [text], pauseMs: SLOW_REPLY_PAUSE_MS }));
  return messages.join("") + busy();
}

/**
 * Answers one assistant message, then runs until a steer arrives, leaves it unread for `STEER_UNREAD_MS`, then reads
 * it and completes with its text.
 */
export function holdSteer(): string {
  return reply("waiting for a steer") + directive({ kind: "holdSteer", unreadMs: STEER_UNREAD_MS });
}

/** Completes with one assistant message whose text is the JSON of a `LoadedDefinition` of this process's start. */
export function loadedDefinition(): string {
  return directive({ kind: "loadedDefinition" });
}

/** Completes with one assistant message holding the JSON array of the tool names MCP server `server` lists. */
export function listServerTools(server: string): string {
  return directive({ kind: "listServerTools", server });
}

/** One call of `tool` on MCP server `server`, shown as Claude Code's tool use `mcp__<server>__<tool>`, then completes. */
export function callServerTool(server: string, tool: string, input: { [key: string]: Json }): string {
  return directive({ kind: "callServerTool", server, tool, input }) + reply("done");
}

/**
 * Writes an executable `claude` launcher into `directory` that runs this file with the current bun binary.
 * The fork's server runs with PATH limited to system dirs, so the launcher names bun by absolute path.
 * The exec'd command line carries `--launcher <launcher path>`, so a test finds a running fake by its directory.
 */
export async function writeFakeClaudeLauncher(directory: string): Promise<string> {
  const launcherPath = join(directory, "claude");
  const launcher = `#!/bin/sh\nexec '${process.execPath}' '${import.meta.path}' --launcher '${launcherPath}' "$@"\n`;
  await writeFileToDisk(launcherPath, launcher);
  await chmod(launcherPath, 0o755);
  return launcherPath;
}

function stepsOf(messageText: string): FakeClaudeStep[] {
  const userText = messageText.split(INLINE_CONTEXT_SEPARATOR).at(-1)!;
  const steps = [...userText.matchAll(DIRECTIVE_PATTERN)].map((match) => JSON.parse(match[1]!) as FakeClaudeStep);
  if (steps.length > 0) return steps;
  return [{ kind: "text", chunks: [`${FAKE_CLAUDE_REPLY_PREFIX}${userText}`], pauseMs: 0 }];
}

/** Every value of `flag` in `argv`, given as `--flag value` or `--flag=value`. */
function flagValues(argv: string[], flag: string): string[] {
  return argv.flatMap((argument, index) => {
    if (argument.startsWith(`${flag}=`)) return [argument.slice(flag.length + 1)];
    if (argument === flag && index + 1 < argv.length) return [argv[index + 1]!];
    return [];
  });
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

/** The steers that reach one running turn, held unread until the turn reads them. */
class SteerInbox {
  private readonly held: FakeClaudeSteer[] = [];
  private onArrival: (() => void) | null = null;

  deliver(steer: FakeClaudeSteer): void {
    this.held.push(steer);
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

  takeOldest(): FakeClaudeSteer | undefined {
    return this.held.shift();
  }

  takeAll(): FakeClaudeSteer[] {
    return this.held.splice(0);
  }
}

/** The host's answer to a `can_use_tool` request; `message` is the tool's error text when denied. */
type PermissionVerdict = { isAllowed: boolean; message: string };

/** The tool permissions this process asks its host for: `can_use_tool` control requests awaiting their responses. */
class PermissionAsker {
  private readonly pending = new Map<string, (verdict: PermissionVerdict) => void>();

  constructor(private readonly emit: (record: ClaudeRecord) => void) {}

  /** Asks whether tool use `toolUseId` may run; an interrupt meanwhile denies it. */
  ask(toolUseId: string, name: string, input: Record<string, unknown>, signal: AbortSignal): Promise<PermissionVerdict> {
    const requestId = randomUUID();
    return new Promise((resolveVerdict) => {
      this.pending.set(requestId, resolveVerdict);
      void untilAborted(signal).then(() => {
        if (this.pending.delete(requestId)) resolveVerdict({ isAllowed: false, message: INTERRUPTED_ERROR });
      });
      const request = { subtype: "can_use_tool", tool_name: name, input, permission_suggestions: [], tool_use_id: toolUseId };
      this.emit({ type: "control_request", request_id: requestId, request });
    });
  }

  /** Settles the request the `response` of a `control_response` record answers. */
  answer(response: ClaudeRecord): void {
    const requestId = String(response.request_id);
    const settle = this.pending.get(requestId);
    if (settle === undefined) return;
    this.pending.delete(requestId);
    const result = (response.response ?? {}) as ClaudeRecord;
    const isAllowed = response.subtype === "success" && result.behavior === "allow";
    settle({ isAllowed, message: String(result.message ?? response.error ?? "Permission denied") });
  }
}

/** What this process was started with, as `LoadedDefinition` reports it. */
class StartedWith {
  readonly tools: string[];
  /** By name, in the order they arrived; a later entry of one name replaces the earlier one. */
  readonly mcpServers = new Map<string, ClaudeMcpServerConfig>();
  readonly permissionMode: string;
  /** Whether tool uses ask the host before they run. */
  readonly asksPermission: boolean;
  systemPrompt = "";

  constructor(private readonly argv: string[]) {
    this.permissionMode = flagValues(argv, "--permission-mode")[0] ?? "default";
    const isPromptToolStdio = flagValues(argv, "--permission-prompt-tool")[0] === "stdio";
    this.asksPermission = isPromptToolStdio && this.permissionMode !== BYPASS_PERMISSION_MODE;
    const [toolList] = flagValues(argv, "--tools");
    this.tools = toolList === undefined || toolList === "" ? [] : toolList.split(",");
    for (const mcpConfig of flagValues(argv, "--mcp-config")) {
      const { mcpServers = {} } = JSON.parse(mcpConfig) as { mcpServers?: Record<string, ClaudeMcpServerConfig> };
      this.addMcpServers(mcpServers);
    }
  }

  get mcpServerNames(): string[] {
    return [...this.mcpServers.keys()];
  }

  addMcpServers(servers: Record<string, ClaudeMcpServerConfig>): void {
    for (const [name, config] of Object.entries(servers)) this.mcpServers.set(name, config);
  }

  /** The HTTP entry of MCP server `server`; throws when the process has none of that name. */
  mcpEntryOf(server: string): McpHttpEntry {
    const config = this.mcpServers.get(server);
    if (config?.url === undefined) throw new Error(`no HTTP MCP server '${server}' was configured`);
    return { url: config.url, headers: config.headers ?? {} };
  }

  async loadedDefinition(): Promise<{ tools: string[]; instructions: string }> {
    const skillNames = await this.skillNames();
    const instructions = [this.systemPrompt, ...skillNames, ...this.mcpServerNames].join("\n");
    return { tools: this.tools, instructions };
  }

  /** The frontmatter `name` of each SKILL.md in the plugins `--plugin-dir` points at. */
  private async skillNames(): Promise<string[]> {
    const pluginDirectories = [
      ...flagValues(this.argv, "--plugin-dir"),
      ...flagValues(this.argv, "--plugin-dir-no-mcp"),
    ];
    const names: string[] = [];
    for (const pluginDirectory of pluginDirectories) {
      const skillsDirectory = join(pluginDirectory, "skills");
      for (const skillDirectory of await readdir(skillsDirectory)) {
        const skillFile = await readFileFromDisk(join(skillsDirectory, skillDirectory, "SKILL.md"), "utf8");
        const name = SKILL_NAME_PATTERN.exec(skillFile)?.[1];
        if (name !== undefined) names.push(name);
      }
    }
    return names;
  }
}

class TurnPlayer {
  private readonly signal: AbortSignal;
  private lastText = "";

  constructor(
    private readonly emit: (record: ClaudeRecord) => void,
    private readonly startedWith: StartedWith,
    private readonly sessionId: string,
    private readonly model: string,
    private readonly usage: typeof USAGE,
    turn: AbortController,
    private readonly steers: SteerInbox,
    private readonly permissions: PermissionAsker,
  ) {
    this.signal = turn.signal;
  }

  /** Plays the steps as one turn and ends it with its `result`: completed, failed or interrupted. */
  async play(steps: FakeClaudeStep[]): Promise<void> {
    this.emitInit();
    for (const step of steps) {
      if (this.signal.aborted) break;
      if (step.kind === "fail") return this.endFailed(step.message);
      await this.playStep(step);
    }
    if (this.signal.aborted) return this.endInterrupted();
    this.emitResult({ subtype: "success", is_error: false, result: this.lastText, stop_reason: "end_turn" });
  }

  private async playStep(step: Exclude<FakeClaudeStep, { kind: "fail" }>): Promise<void> {
    switch (step.kind) {
      case "text":
        return this.streamText(step.chunks, step.pauseMs);
      case "reasoning":
        return this.streamThinking(step.text);
      case "tool":
        return this.useTool(step.name, step.input, async () => ({ text: step.output, isError: step.isError }));
      case "writeFile": {
        const filePath = resolve(process.cwd(), step.path);
        return this.useTool("Write", { file_path: filePath, content: step.content }, async () => {
          await mkdir(dirname(filePath), { recursive: true });
          await writeFileToDisk(filePath, step.content);
          return { text: `File created successfully at: ${filePath}`, isError: false };
        });
      }
      case "readFile": {
        const filePath = resolve(process.cwd(), step.path);
        return this.useTool("Read", { file_path: filePath }, async () => ({
          text: await readFileFromDisk(filePath, "utf8"),
          isError: false,
        }));
      }
      case "subagent":
        return this.runSubagent(step.reply);
      case "loadedDefinition":
        return this.streamText([JSON.stringify(await this.startedWith.loadedDefinition())], 0);
      case "listServerTools": {
        const entry = this.startedWith.mcpEntryOf(step.server);
        await initializeMcp(entry);
        const toolNames = (await listMcpTools(entry)).map((tool) => tool.name);
        return this.streamText([JSON.stringify(toolNames)], 0);
      }
      case "callServerTool":
        return this.useTool(`mcp__${step.server}__${step.tool}`, step.input, () =>
          this.callServerTool(step.server, step.tool, step.input),
        );
      case "busy":
        return untilAborted(this.signal);
      case "holdSteer": {
        if (!(await this.steers.arrival(this.signal))) return;
        await pause(step.unreadMs, this.signal);
        const steer = this.steers.takeOldest();
        if (this.signal.aborted || steer === undefined) return;
        emitSteerStarted(this.emit, this.sessionId, steer.uuid);
        return this.streamText([steer.text], 0);
      }
    }
  }

  private async streamText(chunks: string[], pauseMs: number): Promise<void> {
    if (chunks.length === 0) return;
    const messageId = this.startMessage({ type: "text", text: "" });
    let text = "";
    for (const chunk of chunks) {
      if (pauseMs > 0) await pause(pauseMs, this.signal);
      if (this.signal.aborted) break;
      text += chunk;
      this.emitStreamEvent({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: chunk } });
    }
    this.endMessage(messageId, { type: "text", text });
    this.lastText = text;
  }

  private streamThinking(thinking: string): void {
    const messageId = this.startMessage({ type: "thinking", thinking: "", signature: "" });
    this.emitStreamEvent({ type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking } });
    this.endMessage(messageId, { type: "thinking", thinking, signature: "" });
  }

  /** As the CLI runs a foreground Agent tool call: the subagent's records name the tool use as their parent. */
  private runSubagent(subagentReply: string): void {
    const toolUseId = this.newToolUseId();
    const taskId = `a${randomUUID().replaceAll("-", "").slice(0, 16)}`;
    const description = "Fake subagent";
    const prompt = "Answer as the fake subagent.";
    const input = { description, subagent_type: "general-purpose", prompt };
    this.emitAssistant(this.newMessageId(), [{ type: "tool_use", id: toolUseId, name: "Agent", input }]);
    this.emitSystem({
      subtype: "task_started",
      task_id: taskId,
      tool_use_id: toolUseId,
      description,
      task_type: "local_agent",
      subagent_type: "general-purpose",
      is_backgrounded: false,
      spawn_depth: 1,
      prompt,
    });
    this.emitAssistant(this.newMessageId(), [{ type: "text", text: subagentReply }], toolUseId);
    this.emitSystem({
      subtype: "task_notification",
      task_id: taskId,
      tool_use_id: toolUseId,
      status: "completed",
      output_file: "",
      summary: subagentReply,
    });
    this.emitToolResult(toolUseId, [{ type: "text", text: subagentReply }], false);
  }

  /** One MCP tool call; any failure to reach the server is a failed call holding its message. */
  private async callServerTool(server: string, tool: string, input: { [key: string]: Json }): Promise<McpToolResult> {
    try {
      const entry = this.startedWith.mcpEntryOf(server);
      await initializeMcp(entry);
      return await callMcpTool(entry, tool, input);
    } catch (error) {
      return { text: error instanceof Error ? error.message : String(error), isError: true };
    }
  }

  /**
   * As the CLI: the assistant message holds the tool use, then the host is asked where the CLI would ask; the result
   * (the denial's message when denied) comes back as a user message.
   */
  private async useTool(
    name: string,
    input: Record<string, unknown>,
    run: () => Promise<McpToolResult>,
  ): Promise<void> {
    const toolUseId = this.newToolUseId();
    this.emitAssistant(this.newMessageId(), [{ type: "tool_use", id: toolUseId, name, input }]);
    if (this.startedWith.asksPermission && !READ_ONLY_TOOLS.has(name)) {
      const verdict = await this.permissions.ask(toolUseId, name, input, this.signal);
      if (!verdict.isAllowed) return this.emitToolResult(toolUseId, verdict.message, true);
    }
    const { text, isError } = await run();
    this.emitToolResult(toolUseId, text, isError);
  }

  private emitToolResult(toolUseId: string, content: string | ClaudeRecord[], isError: boolean): void {
    this.emit({
      type: "user",
      message: { role: "user", content: [{ type: "tool_result", tool_use_id: toolUseId, content, is_error: isError }] },
      parent_tool_use_id: null,
      session_id: this.sessionId,
      uuid: randomUUID(),
    });
  }

  private endFailed(message: string): void {
    this.emitResult({ subtype: "error_during_execution", is_error: true, errors: [message] });
  }

  private endInterrupted(): void {
    this.emitResult({
      subtype: "error_during_execution",
      is_error: true,
      errors: [INTERRUPTED_ERROR],
      terminal_reason: "aborted_streaming",
    });
  }

  private emitInit(): void {
    this.emit({
      type: "system",
      subtype: "init",
      apiKeySource: "none",
      claude_code_version: FAKE_CLAUDE_VERSION,
      cwd: process.cwd(),
      tools: this.startedWith.tools,
      mcp_servers: this.startedWith.mcpServerNames.map((name) => ({ name, status: "connected" })),
      model: this.model,
      permissionMode: this.startedWith.permissionMode,
      slash_commands: [],
      output_style: "default",
      skills: [],
      plugins: [],
      agents: [],
      uuid: randomUUID(),
      session_id: this.sessionId,
    });
  }

  private startMessage(emptyBlock: ClaudeRecord): string {
    const messageId = this.newMessageId();
    const message = { id: messageId, type: "message", role: "assistant", model: this.model, content: [], usage: this.usage };
    this.emitStreamEvent({ type: "message_start", message });
    this.emitStreamEvent({ type: "content_block_start", index: 0, content_block: emptyBlock });
    return messageId;
  }

  private endMessage(messageId: string, block: ClaudeRecord): void {
    this.emitStreamEvent({ type: "content_block_stop", index: 0 });
    this.emitAssistant(messageId, [block]);
    this.emitStreamEvent({ type: "message_stop" });
  }

  /** `parentToolUseId`: the Agent tool use whose subagent speaks, `null` for the main agent. */
  private emitAssistant(messageId: string, content: ClaudeRecord[], parentToolUseId: string | null = null): void {
    this.emit({
      type: "assistant",
      message: {
        id: messageId,
        type: "message",
        role: "assistant",
        model: this.model,
        content,
        stop_reason: null,
        stop_sequence: null,
        usage: this.usage,
      },
      parent_tool_use_id: parentToolUseId,
      session_id: this.sessionId,
      uuid: randomUUID(),
    });
  }

  private emitSystem(record: ClaudeRecord): void {
    this.emit({ type: "system", ...record, uuid: randomUUID(), session_id: this.sessionId });
  }

  private emitStreamEvent(event: ClaudeRecord): void {
    this.emit({ type: "stream_event", event, parent_tool_use_id: null, session_id: this.sessionId, uuid: randomUUID() });
  }

  private emitResult(ending: ClaudeRecord): void {
    this.emit({
      type: "result",
      duration_ms: 0,
      duration_api_ms: 0,
      num_turns: 1,
      session_id: this.sessionId,
      total_cost_usd: 0,
      usage: this.usage,
      modelUsage: {},
      permission_denials: [],
      uuid: randomUUID(),
      ...ending,
    });
  }

  /** Unique as Claude's are: the fork keys its tool items by this id. */
  private newToolUseId(): string {
    return `toolu_${randomUUID().replaceAll("-", "")}`;
  }

  private newMessageId(): string {
    return `msg_${randomUUID().replaceAll("-", "").slice(0, 24)}`;
  }
}

function controlResponse(request: ClaudeRecord, startedWith: StartedWith): ClaudeRecord {
  switch (request.subtype) {
    case "initialize": {
      const systemPrompt = request.systemPrompt;
      startedWith.systemPrompt = Array.isArray(systemPrompt) ? systemPrompt.join("\n\n") : String(systemPrompt ?? "");
      return {
        commands: [],
        output_style: "default",
        available_output_styles: ["default"],
        models: [],
        account: { email: "fake@example.com", subscriptionType: "max", tokenSource: "claude.ai" },
      };
    }
    case "mcp_set_servers": {
      const servers = (request.servers ?? {}) as Record<string, ClaudeMcpServerConfig>;
      startedWith.addMcpServers(servers);
      return { added: Object.keys(servers), removed: [], errors: {} };
    }
    case "get_usage":
      return {
        session: {
          total_cost_usd: 0,
          total_api_duration_ms: 0,
          total_duration_ms: 0,
          total_lines_added: 0,
          total_lines_removed: 0,
          model_usage: {},
        },
        subscription_type: "max",
        rate_limits_available: true,
        rate_limits: {
          five_hour: { utilization: SESSION_USED_PERCENT, resets_at: SESSION_RESETS_AT },
          seven_day: { utilization: WEEKLY_USED_PERCENT, resets_at: WEEKLY_RESETS_AT },
        },
      };
    case "mcp_status":
      return { mcpServers: startedWith.mcpServerNames.map((name) => ({ name, status: "connected" })) };
    default:
      return {};
  }
}

/** The CLI's record that it started a queued prompt: the fork then counts the steer as read. */
function emitSteerStarted(emit: (record: ClaudeRecord) => void, sessionId: string, steerUuid: string): void {
  emit({ type: "command_lifecycle", command_uuid: steerUuid, state: "started", uuid: randomUUID(), session_id: sessionId });
}

function messageText(record: ClaudeRecord): string {
  const content = (record.message as { content?: unknown } | undefined)?.content;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.map((block: { text?: string }) => block.text ?? "").join("\n");
}

function runFakeClaude(argv: string[]): void {
  if (argv.includes("--version")) {
    console.log(`${FAKE_CLAUDE_VERSION} (Claude Code)`);
    return;
  }
  const startedWith = new StartedWith(argv);
  const sessionId = flagValues(argv, "--session-id")[0] ?? flagValues(argv, "--resume")[0] ?? randomUUID();
  let model = flagValues(argv, "--model")[0] ?? FAKE_CLAUDE_MODEL;
  const emit = (record: ClaudeRecord) => process.stdout.write(`${JSON.stringify(record)}\n`);
  const permissions = new PermissionAsker(emit);
  let runningTurn: AbortController | null = null;
  let runningTurnSteers: SteerInbox | null = null;
  let turns = Promise.resolve();
  // One input token per character of every message this process played, so each turn reports a larger usage; a
  // process the fork restarts (after a rewind) counts anew from its own first message.
  let contextTokens = 0;

  /** Plays `text` as a turn; a steer started after its turn first says so. */
  const playTurn = async (text: string, steerUuid?: string) => {
    const turn = new AbortController();
    const steers = new SteerInbox();
    runningTurn = turn;
    runningTurnSteers = steers;
    if (steerUuid !== undefined) emitSteerStarted(emit, sessionId, steerUuid);
    contextTokens += text.length;
    const usage = { ...USAGE, input_tokens: contextTokens };
    await new TurnPlayer(emit, startedWith, sessionId, model, usage, turn, steers, permissions).play(stepsOf(text));
    runningTurn = null;
    runningTurnSteers = null;
    if (turn.signal.aborted) return;
    for (const steer of steers.takeAll()) turns = turns.then(() => playTurn(steer.text, steer.uuid));
  };

  const input = createInterface({ input: process.stdin, crlfDelay: Number.POSITIVE_INFINITY });
  input.on("line", (line) => {
    if (line.trim().length === 0) return;
    const record = JSON.parse(line) as ClaudeRecord;
    if (record.type === "control_response") return permissions.answer((record.response ?? {}) as ClaudeRecord);
    if (record.type === "control_request") {
      const request = (record.request ?? {}) as ClaudeRecord;
      const response = { subtype: "success", request_id: record.request_id, response: controlResponse(request, startedWith) };
      emit({ type: "control_response", response });
      if (request.subtype === "interrupt") runningTurn?.abort();
      if (request.subtype === "set_model" && typeof request.model === "string") model = request.model;
      return;
    }
    if (record.type === "user") {
      const text = messageText(record);
      if (runningTurnSteers !== null) runningTurnSteers.deliver({ uuid: String(record.uuid ?? randomUUID()), text });
      else turns = turns.then(() => playTurn(text));
    }
  });
  input.on("close", () => void turns.then(() => process.exit(0)));
}

if (import.meta.main) runFakeClaude(process.argv.slice(2));

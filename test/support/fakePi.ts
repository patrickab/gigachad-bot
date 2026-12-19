// A standalone stand-in for the Pi CLI that the fork's `pi-bare` provider spawns, so turns run offline.
// Run as a program it speaks Pi's RPC mode: LF-delimited JSON records on stdin and stdout.
// - `--version` prints a semver; any other argv (also the launcher's `--launcher <path>` marker) is taken as `--mode rpc`
// - Every request that carries an `id` is answered `success: true` (the fork waits up to 30 s otherwise)
// - `get_state` must carry `sessionFile`, or the fork refuses the thread; `isStreaming` must turn false on settle,
//   the fork probes it before it ends a run
// - A `prompt` is acknowledged, then played as a turn scripted by the directives in its text; a prompt without
//   directives is answered by one assistant message `FAKE_PI_REPLY_PREFIX + <prompt text>`
// - Directives are `<fake-pi>{json step}</fake-pi>` blocks, written only by the exported builders below; they play
//   in prompt order within one turn, in the records the real Pi emits (shapes from the fork's `provider-pi`)
// - `abort` ends a running turn at once as Pi does: assistant `stopReason: "aborted"`, `agent_settled` with `aborted`
// - `get_session_stats` reports context usage that grows by a fixed amount with every turn played
// - A `prompt` while a turn runs without `streamingBehavior` is refused with Pi's error; steer/queue are not played
// Imported by tests for `writeFakePiLauncher`, whose launcher the rig sets as `pi-bare`'s `binaryPath`, and for the
// directive builders. Must stay free of dependencies: the fork's server runs it as its own process.
import { chmod, mkdir, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { createInterface } from "node:readline";

export const FAKE_PI_REPLY_PREFIX = "fake reply to: ";
/** The one model the fake lists; the fork names it `<provider>/<id>`. */
export const FAKE_PI_MODEL = { provider: "fake", id: "echo", name: "Fake echo" };
/** Pause between two streamed text deltas unless a directive sets its own. */
export const DEFAULT_STREAM_PAUSE_MS = 300;

const FAKE_PI_VERSION = "0.84.3";
const FAKE_CONTEXT_WINDOW_TOKENS = 200_000;
/** Context tokens `get_session_stats` reports before any turn, and what each played turn adds. */
export const FAKE_BASE_CONTEXT_TOKENS = 1_000;
export const FAKE_CONTEXT_TOKENS_PER_TURN = 500;
const ABORTED_ERROR_MESSAGE = "Request was aborted";
const BUSY_PROMPT_ERROR =
  "Agent is already processing. Specify streamingBehavior ('steer' or 'followUp') to queue the message.";
const DIRECTIVE_PATTERN = /<fake-pi>(.*?)<\/fake-pi>/gs;

type PiRecord = Record<string, unknown>;

/** One scripted part of a turn; a prompt carries them as directives. */
type FakePiStep =
  | { kind: "text"; chunks: string[]; pauseMs: number }
  | { kind: "reasoning"; text: string }
  | { kind: "tool"; name: string; input: Record<string, unknown>; output: string; isError: boolean }
  | { kind: "writeFile"; path: string; content: string }
  | { kind: "fail"; message: string }
  | { kind: "busy" };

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

/** Ends the turn with a model error: the assistant message stops with `stopReason: "error"`. */
export function failingTurn(message: string): string {
  return directive({ kind: "fail", message });
}

/** Keeps the turn running, without settling, until an `abort` request arrives. */
export function busyUntilAborted(): string {
  return directive({ kind: "busy" });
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

function untilAborted(signal: AbortSignal): Promise<void> {
  return new Promise((resolveWait) => {
    if (signal.aborted) return resolveWait();
    signal.addEventListener("abort", () => resolveWait(), { once: true });
  });
}

class TurnPlayer {
  private content: PiRecord[] | null = null;

  constructor(
    private readonly emit: (record: PiRecord) => void,
    private readonly signal: AbortSignal,
  ) {}

  /** Plays the steps as one turn; ends it as settled, failed or aborted. */
  async play(steps: FakePiStep[]): Promise<void> {
    this.emit({ type: "agent_start" });
    for (const step of steps) {
      if (this.signal.aborted) break;
      if (step.kind === "fail") return this.endFailed(step.message);
      await this.playStep(step);
    }
    if (this.signal.aborted) return this.endAborted();
    this.endMessage({ stopReason: "stop" });
    this.settle();
  }

  private async playStep(step: Exclude<FakePiStep, { kind: "fail" }>): Promise<void> {
    switch (step.kind) {
      case "text":
        return this.streamText(step.chunks, step.pauseMs);
      case "reasoning":
        return this.streamReasoning(step.text);
      case "tool":
        return this.executeTool(step.name, step.input, step.isError, async () => step.output);
      case "writeFile":
        return this.executeTool("write", { path: step.path, content: step.content }, false, async () => {
          const target = resolve(process.cwd(), step.path);
          await mkdir(dirname(target), { recursive: true });
          await writeFile(target, step.content);
          return `Successfully wrote ${Buffer.byteLength(step.content)} bytes to ${step.path}`;
        });
      case "busy":
        return untilAborted(this.signal);
    }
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
    isError: boolean,
    run: () => Promise<string>,
  ): Promise<void> {
    // Unique as Pi's are: the fork keys its tool items by this id across all threads.
    const toolCallId = `fake-tool-call-${crypto.randomUUID()}`;
    this.openMessage().push({ type: "toolCall", id: toolCallId, name: toolName, arguments: args });
    this.endMessage({ stopReason: "toolUse" });
    this.emit({ type: "tool_execution_start", toolCallId, toolName, args });
    const result = { content: [{ type: "text", text: await run() }] };
    this.emit({ type: "tool_execution_end", toolCallId, toolName, isError, result });
    const toolResult = { role: "toolResult", toolCallId, toolName, content: result.content, isError };
    this.emit({ type: "message_start", message: toolResult });
    this.emit({ type: "message_end", message: toolResult });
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
    this.emit({ type: "message_end", message: { role: "assistant", content: this.content, ...ending } });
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
  const session = { sessionFile: join(process.cwd(), ".fake-pi-session.jsonl") };
  let runningTurn: AbortController | null = null;
  let playedTurnCount = 0;
  const emit = (record: PiRecord) => process.stdout.write(`${JSON.stringify(record)}\n`);

  const respond = (request: PiRecord): PiRecord => {
    const response: PiRecord = { type: "response", id: request.id, command: request.type, success: true };
    switch (request.type) {
      case "get_state":
        return {
          ...response,
          data: {
            sessionFile: session.sessionFile,
            sessionId: "00000000-0000-4000-8000-000000000001",
            thinkingLevel: "off",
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
          data: { models: [{ ...FAKE_PI_MODEL, contextWindow: FAKE_CONTEXT_WINDOW_TOKENS, reasoning: false }] },
        };
      case "get_commands":
        return { ...response, data: { commands: [] } };
      case "get_entries":
        return { ...response, data: { entries: [], leafId: null } };
      case "get_session_stats": {
        const tokens = FAKE_BASE_CONTEXT_TOKENS + playedTurnCount * FAKE_CONTEXT_TOKENS_PER_TURN;
        return { ...response, data: { contextUsage: { tokens, contextWindow: FAKE_CONTEXT_WINDOW_TOKENS } } };
      }
      case "prompt":
        if (runningTurn !== null && request.streamingBehavior === undefined) {
          return { ...response, success: false, error: BUSY_PROMPT_ERROR };
        }
        return response;
      default:
        return response;
    }
  };

  const playTurn = async (prompt: PiRecord) => {
    const turn = new AbortController();
    runningTurn = turn;
    playedTurnCount += 1;
    const emitWhileRunning = (record: PiRecord) => {
      // Pi reports idle from the moment it settles.
      if (record.type === "agent_settled") runningTurn = null;
      emit(record);
    };
    await new TurnPlayer(emitWhileRunning, turn.signal).play(stepsOf(String(prompt.message ?? "")));
  };

  const input = createInterface({ input: process.stdin });
  input.on("line", (line) => {
    if (line.trim().length === 0) return;
    const record = JSON.parse(line) as PiRecord;
    const isNewTurn = record.type === "prompt" && runningTurn === null;
    if (record.id !== undefined) emit(respond(record));
    if (record.type === "abort") runningTurn?.abort();
    if (isNewTurn) void playTurn(record);
  });
  input.on("close", () => process.exit(0));
}

if (import.meta.main) runFakePi(process.argv.slice(2));

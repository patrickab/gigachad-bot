/**
 * An engine thread's transcript in Pi's shapes, so every reader of Pi messages, entries and usage reads a thread as a Pi
 * session (contract thread-live-events). Nothing of a thread is copied: its data is read through harness-bridge's
 * `Engine` on demand.
 * - `agentSessionEntries` is the one reader of a session's entries: its file's entries (a Pi session's whole file, a
 *   thread coder's task log of factory entries) merged in time order with every thread of the session
 *   (`sessionThreads`) mapped to Pi message entries. Without an engine, or a thread the engine lost, the file's only
 * - `piMessages` maps one turn's items: user, assistant text, tool call (the factory tool server's `mcp__` prefix
 *   stripped, as Pi names its tools), tool result; reasoning and native items are dropped; a failed turn ends with an
 *   assistant error, so `rateLimitError` (`role-child.ts`) reads it as on Pi
 * - Usage: a turn's known usage goes on its first assistant message only, so sums (`metrics.ts`) count each turn once;
 *   unknown usage (a running turn, a failed one, none reported) is left off, never invented as zero
 * - `askThread` asks a session's thread outside its conversation (harness-bridge `btw`: the thread's whole context on
 *   cached input). No transcript holds what that cost, so it goes to `<session id>.btw.jsonl` in the session's dir as
 *   Pi `usage` entries, which `agentSessionEntries` merges in
 * - A thread whose engine session runs has its last turn open: its result is not awaited, so a view never blocks
 */
import { appendFile } from "node:fs/promises";
import { join } from "node:path";
import { EngineError, type Engine, type Json, type SessionId, type TranscriptItem, type TurnResult, type TurnUsage } from "harness-bridge";
import type { PiEvent } from "../pool/pi-slot-host.ts";
import { connectEngine } from "../base/engine.ts";
import { errorText, readJsonl } from "../base/util.ts";
import type { AgentSession } from "./agent-contexts.ts";
import { sessionFile, sessionThread, sessionThreads } from "./agent-runs.ts";
import { TOOL_SERVER_NAME } from "./tool-server.ts";

/** How a thread's harness names a tool of the factory's tool server; events carry the bare name, as on Pi. */
const SERVER_TOOL_PREFIX = `mcp__${TOOL_SERVER_NAME}__`;

type Entry = Record<string, unknown>;

/** Every item of the thread's transcript, oldest first, over all its pages. */
export async function transcriptItems(engine: Engine, thread: SessionId): Promise<TranscriptItem[]> {
  const items: TranscriptItem[] = [];
  let page = await engine.transcript(thread);
  items.push(...page.items);
  while (page.nextCursor !== null) {
    page = await engine.transcript(thread, { cursor: page.nextCursor });
    items.push(...page.items);
  }
  return items;
}

export type PiMessage = Record<string, unknown> & { role: string };

function piMessageUsage(usage: TurnUsage) {
  const { inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens, costUsd } = usage;
  const totalTokens = inputTokens + outputTokens + cacheReadTokens + cacheWriteTokens;
  return { input: inputTokens, output: outputTokens, cacheRead: cacheReadTokens, cacheWrite: cacheWriteTokens, totalTokens, cost: { total: costUsd ?? 0 } };
}

/**
 * A turn's transcript items as Pi messages: a user message, one assistant message per text or tool call, one tool
 * result per result, and for a failed turn an assistant error at its last item's time. `result`: null for a turn still
 * running.
 */
export function piMessages(items: readonly TranscriptItem[], result: TurnResult | null, model: string): PiMessage[] {
  const slash = model.indexOf("/");
  const assistant = (content: Json[], stopReason: string, timestamp: number): PiMessage => ({ role: "assistant", content, provider: model.slice(0, slash), model: model.slice(slash + 1), stopReason, timestamp });
  const toolNames = new Map<string, string>();
  const messages: PiMessage[] = [];
  for (const item of items) {
    const timestamp = Date.parse(item.at);
    if (item.type === "user") messages.push({ role: "user", content: item.content.filter((part) => part.type === "text"), timestamp });
    if (item.type === "assistant") messages.push(assistant([{ type: "text", text: item.text }], "stop", timestamp));
    if (item.type === "tool_call") {
      const name = item.name.startsWith(SERVER_TOOL_PREFIX) ? item.name.slice(SERVER_TOOL_PREFIX.length) : item.name;
      toolNames.set(item.callId, name);
      messages.push(assistant([{ type: "toolCall", id: item.callId, name, arguments: item.input }], "toolUse", timestamp));
    }
    if (item.type === "tool_result") messages.push({ role: "toolResult", toolCallId: item.callId, toolName: toolNames.get(item.callId) ?? "", content: [{ type: "text", text: item.output }], isError: item.isError, timestamp });
  }
  if (result?.status === "failed") {
    const lastAt = items.length === 0 ? Date.now() : Date.parse(items[items.length - 1].at);
    messages.push({ ...assistant([], "error", lastAt), errorMessage: result.message });
  }
  const firstAnswer = messages.find((message) => message.role === "assistant");
  if (firstAnswer !== undefined && result?.status === "completed" && result.usage !== null) firstAnswer.usage = piMessageUsage(result.usage);
  return messages;
}

/** Pi's events of `messages`: each one's `message_end`, a tool result's `tool_execution_end` before it. */
export function piEvents(messages: readonly PiMessage[]): PiEvent[] {
  return messages.flatMap((message): PiEvent[] => {
    const end = { type: "message_end", message };
    if (message.role !== "toolResult") return [end];
    const { toolCallId, toolName, isError, content } = message;
    return [{ type: "tool_execution_end", toolCallId, toolName, isError, result: { content } }, end];
  });
}

/**
 * The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as
 * message entries. A file entry keeps its place before a thread message of the same time.
 */
export async function agentSessionEntries(session: AgentSession): Promise<Entry[]> {
  const path = await sessionFile(session);
  const fileEntries = path === null ? [] : await readJsonl<Entry>(path);
  const threads = await sessionThreads(session);
  if (threads.length === 0) return fileEntries;
  // A view has no log of its own; the engine's absence is logged by the runs that need it.
  const engine = await connectEngine(() => {});
  if (engine === null) return fileEntries;
  const threadEntries = (await Promise.all(threads.map((thread) => threadEntriesOf(engine, thread)))).flat();
  const askedEntries = await readJsonl<Entry>(askedUsagePath(session));
  const timeOf = (entry: Entry) => Date.parse(String(entry.timestamp));
  return [...fileEntries, ...threadEntries, ...askedEntries].sort((a, b) => timeOf(a) - timeOf(b));
}

const askedUsagePath = ({ dir, id }: AgentSession): string => join(dir, `${id}.btw.jsonl`);

/**
 * The text the session's last thread answers `question` with, outside its conversation; null, logged, when it has no
 * thread or gives no answer: the caller then asks in a turn.
 */
export async function askThread(engine: Engine, session: AgentSession, question: string, log: (line: string) => void): Promise<string | null> {
  const thread = await sessionThread(session);
  if (thread === null) return null;
  try {
    const { model } = await engine.getSession(thread);
    const result = await engine.btw(thread, { message: [{ type: "text", text: question }] });
    if (result.usage !== null) await recordAskedUsage(session, model, result.usage);
    if (result.status === "completed") return result.text;
    log(`the thread ${thread} gave no answer outside its conversation: ${result.message}`);
  } catch (error) {
    log(`the thread ${thread} could not be asked outside its conversation: ${errorText(error)}`);
  }
  return null;
}

/** Counts what asking the session's thread outside its turns cost. */
export async function recordAskedUsage(session: AgentSession, modelId: string, usage: TurnUsage): Promise<void> {
  const slash = modelId.indexOf("/");
  const model = { provider: modelId.slice(0, slash), model: modelId.slice(slash + 1) };
  const entry: Entry = { type: "usage", id: crypto.randomUUID(), timestamp: new Date().toISOString(), ...model, usage: piMessageUsage(usage) };
  await appendFile(askedUsagePath(session), `${JSON.stringify(entry)}\n`);
}

/**
 * The thread's transcript as Pi message entries, oldest first, each with the `turn` it belongs to: a message steered into
 * a running turn shares that turn. None when the engine lost the thread.
 */
async function threadEntriesOf(engine: Engine, thread: SessionId): Promise<Entry[]> {
  try {
    const summary = await engine.getSession(thread);
    const turns = Map.groupBy(await transcriptItems(engine, thread), (item) => item.turn);
    const lastTurn = [...turns.keys()].at(-1);
    const messages: { turn: string; message: PiMessage }[] = [];
    for (const [turn, items] of turns) {
      const isOpen = turn === lastTurn && summary.status === "running";
      const turnMessages = piMessages(items, isOpen ? null : await engine.awaitTurn(turn), summary.model);
      messages.push(...turnMessages.map((message) => ({ turn, message })));
    }
    return messages.map(({ turn, message }, index) => ({ type: "message", id: `${thread}:${index}`, turn, timestamp: new Date(message.timestamp as number).toISOString(), message }));
  } catch (error) {
    if (error instanceof EngineError && error.code === "not_found") return [];
    throw error;
  }
}

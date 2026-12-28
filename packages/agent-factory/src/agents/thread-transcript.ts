/**
 * An engine thread's transcript in Pi's shapes, so every reader of Pi messages, entries and usage reads a thread as a Pi
 * session (contract factory-thread-agents, events). Nothing of a thread is copied: its data is read through
 * harness-bridge's `Engine` on demand.
 * - `agentSessionEntries` is the one reader of a session's entries: its file's entries (a Pi session's whole file, a
 *   thread coder's task log of factory entries) merged in time order with every thread of the session
 *   (`sessionThreads`) mapped to Pi message entries. Without an engine, or a thread the engine lost, the file's only
 * - `answeredMessages` maps one turn: one assistant message per model request (reasoning, text and tool calls, with that
 *   request's usage, stop reason and times), user messages and tool results. The factory tool server's `mcp__` prefix is
 *   stripped, as Pi names its tools; native items and the calls a tool made itself are dropped, as Pi's session holds
 *   none (`ThreadFollower` still ends each such call with a `tool_execution_end`, as Pi does)
 * - A thread's entries only grow at their end (the task timeline counts them): an answer shows once its request ended,
 *   and an entry's time is never before the one of the entry ahead of it
 * - `ThreadFollower` delivers a run's Pi events while it goes on, each once, and writes the run facts a Pi agent's process
 *   writes itself (prices, context changes, failed tool calls); provider events come from its observer (`recordLaunch`),
 *   which reads each event's `at`. A compaction shows in the live events only: the transcript keeps none
 * - A dialog an extension opens in a followed thread is cancelled, as the task runner does on Pi: nobody can answer it,
 *   and its turn would wait without end
 * - A follower reads only what is new (`ThreadReader`). It relies on the conversation only growing while followed: the
 *   factory never rewinds such a thread
 * - `askThread` (text) and `askThreadFor` (a contract's value) ask a session's thread outside its conversation
 *   (harness-bridge `btw` and `handoff`: the thread's whole context on cached input). No transcript holds what that cost, so it goes to `<session id>.btw.jsonl` in the session's dir as
 *   Pi `usage` entries, which `agentSessionEntries` merges in
 * - A thread whose engine session runs has its last turn open: its result is not awaited, so a view never blocks
 * - The activity marker (`threadActivityPath`, contract thread-activity) tells readers in other processes that a session
 *   has news, so that they need not read its threads to find out: `ThreadFollower` and `recordAskedUsage` rewrite it
 * - The news file (`threadNewsPath`, contract change-topics) lets a page that watches it show news at once: only
 *   `ThreadFollower` rewrites it, far more often than the activity marker, whose readers would else read busy threads anew
 *   at every read
 */
import { appendFile, mkdir, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import type { AgentContract } from "agent-definitions/contracts";
import { EngineError, type BtwResult, type Engine, type EngineEvent, type Json, type JsonSchema, type ModelRequest, type SessionId, type TranscriptItem, type TurnId, type TurnResult, type TurnUsage } from "harness-bridge";
import type { PiEvent } from "../base/pi-events.ts";
import { viewEngine } from "../base/engine.ts";
import { factoryHome } from "../base/home.ts";
import { recordRunFact, type TokenPrices } from "../base/run-facts.ts";
import { recordToolFailure } from "./tool-failures.ts";
import { errorText, readJsonl } from "../base/util.ts";
import type { AgentSession } from "./agent-contexts.ts";
import { sessionFile, sessionThread, sessionThreads } from "./agent-runs.ts";
import { TOOL_SERVER_NAME } from "./tool-server.ts";

/** How a thread's harness names a tool of the factory's tool server; events carry the bare name, as on Pi. */
export const SERVER_TOOL_PREFIX = `mcp__${TOOL_SERVER_NAME}__`;

type Entry = Record<string, unknown>;

/** The thread's transcript items after the first `skip`, oldest first, over all their pages. */
export async function transcriptItems(engine: Engine, thread: SessionId, skip = 0): Promise<TranscriptItem[]> {
  let page = await engine.transcript(thread, { skip });
  const items = [...page.items];
  while (page.nextCursor !== null) {
    page = await engine.transcript(thread, { cursor: page.nextCursor });
    items.push(...page.items);
  }
  return items;
}

export type PiMessage = Record<string, unknown> & { role: string };

/** A message of a turn: when it ended (ms) and, on an answer of the model, the request behind it. */
export type TurnMessage = { message: PiMessage; endedAt: number; request?: ModelRequest };

const STOP_REASONS: Record<ModelRequest["outcome"], string> = { answered: "stop", tool_calls: "toolUse", length: "length", interrupted: "aborted", failed: "error" };

function piMessageUsage(usage: TurnUsage, costsUsd: ModelRequest["costsUsd"] = null) {
  const { inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens, costUsd } = usage;
  const totalTokens = inputTokens + outputTokens + cacheReadTokens + cacheWriteTokens;
  return { input: inputTokens, output: outputTokens, cacheRead: cacheReadTokens, cacheWrite: cacheWriteTokens, totalTokens, cost: { ...costsUsd, total: costUsd ?? 0 } };
}

function assistantMessage(model: string, content: Json[], stopReason: string, timestamp: number): PiMessage {
  const slash = model.indexOf("/");
  return { role: "assistant", content, provider: model.slice(0, slash), model: model.slice(slash + 1), stopReason, timestamp };
}

function requestMessage(request: ModelRequest, content: Json[]): TurnMessage {
  const message = assistantMessage(request.model, content, STOP_REASONS[request.outcome], Date.parse(request.startedAt));
  if (request.usage !== null) message.usage = piMessageUsage(request.usage, request.costsUsd);
  if (request.error !== undefined) message.errorMessage = request.error;
  return { message, endedAt: Date.parse(request.endedAt), request };
}

type AnswerItem = Extract<TranscriptItem, { type: "assistant" | "reasoning" | "tool_call" }>;

const isAnswerItem = (item: TranscriptItem): item is AnswerItem => item.type === "assistant" || item.type === "reasoning" || item.type === "tool_call";

/** A call a tool made while it ran, or its result: no request of the model's and no message of a Pi session. */
const isNestedItem = (item: TranscriptItem): boolean => "parentCallId" in item && item.parentCallId !== undefined;

/** The request an answer item belongs to: the one naming its call, else the one it was written during. */
function requestOf(item: AnswerItem, requests: readonly ModelRequest[]): ModelRequest | undefined {
  if (item.type === "tool_call") return requests.find((request) => request.callIds.includes(item.callId));
  const at = Date.parse(item.at);
  return requests.findLast((request) => Date.parse(request.startedAt) <= at && at <= Date.parse(request.endedAt));
}

function answerBlock(item: AnswerItem): Json {
  if (item.type === "assistant") return { type: "text", text: item.text };
  if (item.type === "reasoning") return { type: "thinking", thinking: item.text };
  return { type: "toolCall", id: item.callId, name: bareToolName(item.name), arguments: item.input };
}

export const bareToolName = (name: string): string => (name.startsWith(SERVER_TOOL_PREFIX) ? name.slice(SERVER_TOOL_PREFIX.length) : name);

/** An answer of the model that the running turn holds back until its request ended. */
const isUnrequested = (item: TranscriptItem, requests: readonly ModelRequest[]): boolean =>
  isAnswerItem(item) && !isNestedItem(item) && requestOf(item, requests) === undefined;

/**
 * A turn's transcript items and model requests as Pi messages, oldest first. `items` may be a later part of the turn:
 * `toolNames` then holds the calls of the earlier parts. An open turn ends before the first answer whose request has not
 * ended. `model`: of the answers no request tells of.
 */
export function answeredMessages(items: readonly TranscriptItem[], requests: readonly ModelRequest[], isOpen: boolean, model: string, toolNames: Map<string, string>): TurnMessage[] {
  const ownItems = items.filter((item) => !isNestedItem(item));
  const contents = new Map<ModelRequest, Json[]>(requests.map((request) => [request, []]));
  const requestsWithItems = new Set(ownItems.filter(isAnswerItem).map((item) => requestOf(item, requests)));
  const emptyRequests = requests.filter((request) => !requestsWithItems.has(request));
  const messages: TurnMessage[] = [];
  const addEmptyRequestsBefore = (time: number) => {
    while (emptyRequests.length > 0 && Date.parse(emptyRequests[0].startedAt) < time) messages.push(requestMessage(emptyRequests.shift()!, []));
  };
  const addedRequests = new Set<ModelRequest>();
  for (const item of ownItems) {
    const timestamp = Date.parse(item.at);
    addEmptyRequestsBefore(timestamp);
    if (item.type === "user") messages.push({ message: { role: "user", content: item.content.filter((part) => part.type === "text"), timestamp }, endedAt: timestamp });
    if (item.type === "tool_result") {
      const content = [{ type: "text", text: item.output }];
      messages.push({ message: { role: "toolResult", toolCallId: item.callId, toolName: toolNames.get(item.callId) ?? "", content, isError: item.isError, timestamp }, endedAt: timestamp });
    }
    if (!isAnswerItem(item)) continue;
    if (item.type === "tool_call") toolNames.set(item.callId, bareToolName(item.name));
    const request = requestOf(item, requests);
    if (request === undefined) {
      if (isOpen) return messages;
      messages.push({ message: assistantMessage(model, [answerBlock(item)], item.type === "tool_call" ? "toolUse" : "stop", timestamp), endedAt: timestamp });
      continue;
    }
    contents.get(request)!.push(answerBlock(item));
    if (!addedRequests.has(request)) messages.push(requestMessage(request, contents.get(request)!));
    addedRequests.add(request);
  }
  addEmptyRequestsBefore(Infinity);
  return messages;
}

const isAnswer = ({ message }: TurnMessage): boolean => message.role === "assistant";

/**
 * A failed turn's `messages` end with an assistant error, added when no request failed, so `rateLimitError`
 * (`base/pi-events.ts`) reads it as on Pi.
 */
function withFailure(messages: TurnMessage[], result: TurnResult | null, model: string): TurnMessage[] {
  if (result?.status !== "failed" || messages.findLast(isAnswer)?.message.stopReason === "error") return messages;
  const lastAt = messages.at(-1)?.endedAt ?? Date.now();
  return [...messages, { message: { ...assistantMessage(model, [], "error", lastAt), errorMessage: result.message }, endedAt: lastAt }];
}

/**
 * Pi's events of a turn's `messages`, each with its time `at` (ms): a request's start and, after a failed one, its
 * retry; each message's `message_end`, a tool result's `tool_execution_end` before it.
 */
function piEvents(messages: readonly TurnMessage[], previousRequest: ModelRequest | undefined): PiEvent[] {
  let previous = previousRequest;
  return messages.flatMap(({ message, endedAt, request }): PiEvent[] => {
    const end = { type: "message_end", message, at: endedAt };
    if (message.role === "toolResult") {
      const { toolCallId, toolName, isError, content } = message;
      return [{ type: "tool_execution_end", toolCallId, toolName, isError, result: { content }, at: endedAt }, end];
    }
    if (request === undefined) return [end];
    const at = Date.parse(request.startedAt);
    const isRetry = previous?.outcome === "failed" && previous.turn === request.turn;
    const retry = isRetry ? [{ type: "auto_retry_start", errorMessage: previous!.error, at }] : [];
    previous = request;
    return [...retry, { type: "turn_start", at }, end];
  });
}

/** The model requests of the thread's conversation after the first `skip`, oldest first, over all their pages. */
export async function modelRequests(engine: Engine, thread: SessionId, skip = 0): Promise<ModelRequest[]> {
  let page = await engine.modelRequests(thread, { skip });
  const requests = [...page.items];
  while (page.nextCursor !== null) {
    page = await engine.modelRequests(thread, { cursor: page.nextCursor });
    requests.push(...page.items);
  }
  return requests;
}

type EndedTurn = { turn: TurnId; result: TurnResult };
type ContextEdit = Extract<TranscriptItem, { type: "context_pruned" | "context_folded" }>;
type NestedResult = Extract<TranscriptItem, { type: "tool_result" }> & { name: string; args: unknown };
/** What a thread shows beside its messages. */
type SideItem = ContextEdit | NestedResult;
type ThreadMessage = TurnMessage & { turn: TurnId };

const isContextEdit = (item: TranscriptItem): item is ContextEdit => item.type === "context_pruned" || item.type === "context_folded";

/** The prunes, folds and ended nested calls among `items`, oldest first. */
function sideItems(items: readonly TranscriptItem[]): SideItem[] {
  const calls = new Map(items.flatMap((item) => (item.type === "tool_call" ? [[item.callId, item] as const] : [])));
  return items.flatMap((item): SideItem[] => {
    if (isContextEdit(item)) return [item];
    if (item.type !== "tool_result" || !isNestedItem(item)) return [];
    const call = calls.get(item.callId);
    return [{ ...item, name: bareToolName(call?.name ?? ""), args: call?.input }];
  });
}

/** Items the engine lists after the conversation's: they give no message and do not count towards a read position. */
const isServiceItem = (item: TranscriptItem): boolean => item.type === "status" || item.type === "notice";

/** Stands for the result of an earlier turn whose messages are only counted. */
const UNREAD_RESULT: TurnResult = { status: "completed", usage: null };

interface ReadOptions {
  /** The last turn stays open until its result is told (`ended`), whether or not the session still runs. */
  isFollowing?: boolean;
  ended?: EndedTurn;
  /** What is read now was delivered by others: earlier turns are not awaited. */
  isSkipping?: boolean;
}

/**
 * Reads a thread's messages over all its turns, and what it shows beside them, each read going on where the one before
 * stopped. The last turn is open while its session runs; what it holds back is read again.
 */
class ThreadReader {
  readonly #engine: Engine;
  readonly #thread: SessionId;
  readonly #toolNames = new Map<string, string>();
  readonly #readTurns = new Set<TurnId>();
  #itemCount = 0;
  #requestCount = 0;
  /** The last turn read, which the next read may go on with: its last answer and last message, for `withFailure`. */
  #lastTurn: { turn: TurnId; tail: TurnMessage[] } | undefined;

  constructor(engine: Engine, thread: SessionId) {
    this.#engine = engine;
    this.#thread = thread;
  }

  async read({ isFollowing = false, ended, isSkipping = false }: ReadOptions = {}): Promise<{ messages: ThreadMessage[]; sides: SideItem[] }> {
    const { model, status } = await this.#engine.getSession(this.#thread);
    // The requests first: the items of each one listed are then in the transcript.
    const requests = await modelRequests(this.#engine, this.#thread, this.#requestCount);
    const items = (await transcriptItems(this.#engine, this.#thread, this.#itemCount)).filter((item) => !isServiceItem(item));
    const turns = new Map<TurnId, TranscriptItem[]>(this.#lastTurn && [[this.#lastTurn.turn, []]]);
    for (const item of items) {
      // An injected context may name an earlier turn, which must not pass for the last one. A turn it opens counts.
      if (item.type === "context_injected" && this.#readTurns.has(item.turn)) continue;
      if (!turns.has(item.turn)) turns.set(item.turn, []);
      turns.get(item.turn)!.push(item);
    }
    const lastTurn = [...turns.keys()].at(-1);
    // An earlier turn had ended before the items were read, so only a second read surely lists all its requests.
    const endedTurnRequests = turns.size > 1 ? await modelRequests(this.#engine, this.#thread, this.#requestCount) : requests;

    const messages: ThreadMessage[] = [];
    let heldItem: TranscriptItem | undefined;
    for (const [turn, turnItems] of turns) {
      const isLast = turn === lastTurn;
      const isEndTold = turn === ended?.turn;
      const isOpen = isLast && !isEndTold && (isFollowing || status === "running");
      let result: TurnResult | null = null;
      if (isEndTold) result = ended!.result;
      else if (!isOpen) result = isSkipping && !isLast ? UNREAD_RESULT : await this.#engine.awaitTurn(turn);

      const turnRequests = (isLast ? requests : endedTurnRequests).filter((request) => request.turn === turn);
      const earlier = this.#lastTurn?.turn === turn ? this.#lastTurn.tail : [];
      const answered = answeredMessages(turnItems, turnRequests, isOpen, model, this.#toolNames);
      const turnMessages = withFailure([...earlier, ...answered], result, model);
      messages.push(...turnMessages.slice(earlier.length).map((message) => ({ ...message, turn })));
      if (isOpen) heldItem = turnItems.find((item) => isUnrequested(item, turnRequests));
      if (isLast) {
        const tail = [turnMessages.findLast(isAnswer), turnMessages.at(-1)].filter((message) => message !== undefined);
        this.#lastTurn = { turn, tail };
      }
    }
    for (const turn of turns.keys()) this.#readTurns.add(turn);
    this.#requestCount += messages.filter((message) => message.request !== undefined).length;
    this.#itemCount += heldItem === undefined ? items.length : items.indexOf(heldItem);
    return { messages, sides: sideItems(items) };
  }
}

/** The session's entries (`readSessionEntries`); its file's only while the engine is unreachable. */
export async function agentSessionEntries(session: AgentSession): Promise<Entry[]> {
  return (await readSessionEntries(session)).entries;
}

/**
 * The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as
 * message entries. A file entry keeps its place before a thread message of the same time.
 * `isComplete`: false when the engine was unreachable, so that the threads' messages are missing.
 */
export async function readSessionEntries(session: AgentSession): Promise<{ entries: Entry[]; isComplete: boolean }> {
  const path = await sessionFile(session);
  const fileEntries = path === null ? [] : await readJsonl<Entry>(path);
  const threads = await sessionThreads(session);
  if (threads.length === 0) return { entries: fileEntries, isComplete: true };
  // A view has no log of its own; the engine's absence is logged by the runs that need it.
  const engine = await viewEngine();
  if (engine === null) return { entries: fileEntries, isComplete: false };
  let threadEntries: Entry[];
  try {
    threadEntries = (await Promise.all(threads.map((thread) => threadEntriesOf(engine, thread)))).flat();
  } catch (error) {
    // A connection made before the engine went down: the same as no engine, so views and retries still answer.
    if (error instanceof EngineError && error.code === "unavailable") return { entries: fileEntries, isComplete: false };
    throw error;
  }
  const askedEntries = await readJsonl<Entry>(askedUsagePath(session));
  const timeOf = (entry: Entry) => Date.parse(String(entry.timestamp));
  const entries = [...fileEntries, ...threadEntries, ...askedEntries].sort((a, b) => timeOf(a) - timeOf(b));
  return { entries, isComplete: true };
}

/** The session's activity marker: an empty file whose mtime tells when its threads last had news. */
export const threadActivityPath = (sessionId: string): string => join(factoryHome(), "thread-activity", sessionId);

/** The session's news file: as the activity marker, but rewritten soon enough for a page to show the news. */
export const threadNewsPath = (sessionId: string): string => join(factoryHome(), "thread-news", sessionId);

/** Rewrites an empty marker file; a failure is only logged, as it must not disturb the agent. */
async function writeMarker(path: string): Promise<void> {
  try {
    await mkdir(dirname(path), { recursive: true });
    await writeFile(path, "");
  } catch (error) {
    console.error(`factory: writing the marker ${path}: ${errorText(error)}`);
  }
}

const ACTIVITY_INTERVAL_MS = 10_000;
const NEWS_INTERVAL_MS = 1000;

/** Rewrites a marker file while news goes on: the first at once, then once per interval. */
class NewsMarker {
  readonly #path: string;
  readonly #intervalMs: number;
  #nextMarkAt = 0;
  #pendingMark: NodeJS.Timeout | undefined;

  constructor(path: string, intervalMs: number) {
    this.#path = path;
    this.#intervalMs = intervalMs;
  }

  noteNews(): void {
    if (this.#pendingMark !== undefined) return;
    const waitMs = this.#nextMarkAt - performance.now();
    if (waitMs <= 0) {
      void this.mark();
      return;
    }
    this.#pendingMark = setTimeout(() => void this.mark(), waitMs);
    this.#pendingMark.unref();
  }

  /** Marks now, whatever the interval; stands for the pending mark too. */
  async mark(): Promise<void> {
    clearTimeout(this.#pendingMark);
    this.#pendingMark = undefined;
    this.#nextMarkAt = performance.now() + this.#intervalMs;
    await writeMarker(this.#path);
  }
}

const askedUsagePath = ({ dir, id }: AgentSession): string => join(dir, `${id}.btw.jsonl`);

/**
 * The text the session's last thread answers `question` with, outside its conversation; null, logged, when it has no
 * thread or gives no answer: the caller then asks in a turn.
 */
export async function askThread(engine: Engine, session: AgentSession, question: string, log: (line: string) => void): Promise<string | null> {
  const ask = (thread: SessionId) => engine.btw(thread, { message: [{ type: "text", text: question }] });
  const answer = await askAside(engine, session, ask, log);
  return answer === null ? null : answer.text;
}

/** What the session's last thread answers `question` with outside its conversation, as a value of `contract`; null, logged, when it has no thread or gives no value that fits. */
export async function askThreadFor<T>(engine: Engine, session: AgentSession, contract: AgentContract<T>, question: string, log: (line: string) => void): Promise<T | null> {
  const ask = (thread: SessionId) => engine.handoff(thread, { schema: contract.schema as JsonSchema, message: [{ type: "text", text: question }] });
  const answer = await askAside(engine, session, ask, log);
  return answer === null ? null : (answer.output as T);
}

type FailedAside = Extract<BtwResult, { status: "failed" }>;

/** Asks the session's last thread through `ask` and counts what it cost; null, logged, without a thread or an answer. */
async function askAside<Completed extends { status: "completed"; usage: TurnUsage }>(
  engine: Engine,
  session: AgentSession,
  ask: (thread: SessionId) => Promise<Completed | FailedAside>,
  log: (line: string) => void,
): Promise<Completed | null> {
  const thread = await sessionThread(session);
  if (thread === null) return null;
  try {
    const { model } = await engine.getSession(thread);
    const result = await ask(thread);
    if (result.usage !== null) await recordAskedUsage(session, model, result.usage);
    if (result.status === "completed") return result;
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
  await writeMarker(threadActivityPath(session.id));
}

/**
 * The thread's transcript as Pi message entries, oldest first, each with the `turn` it belongs to: a message steered into
 * a running turn shares that turn. None when the engine lost the thread.
 */
async function threadEntriesOf(engine: Engine, thread: SessionId): Promise<Entry[]> {
  try {
    const { messages } = await new ThreadReader(engine, thread).read();
    let latest = 0;
    return messages.map(({ turn, message, endedAt }, index) => {
      latest = Math.max(latest, endedAt);
      return { type: "message", id: `${thread}:${index}`, turn, timestamp: new Date(latest).toISOString(), message };
    });
  } catch (error) {
    if (error instanceof EngineError && error.code === "not_found") return [];
    throw error;
  }
}

const TOKENS_PER_PRICE = 1_000_000;
const PRICE_DECIMALS = 6;
const contextTokensOf = ({ inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens }: TurnUsage): number =>
  inputTokens + outputTokens + cacheReadTokens + cacheWriteTokens;
const TOKEN_COUNTS = { input: "inputTokens", output: "outputTokens", cacheRead: "cacheReadTokens", cacheWrite: "cacheWriteTokens" } as const;

type ContextChange = { at: string; tool: string; beforeTokens: number | null; turn: TurnId | null };

/** Whom the run facts of a followed thread are about: the factory session, and the role and plan of its agent. */
export type FollowedAgent = { session: string; role: string; plan: string | null };

/** The run facts a Pi agent's process records itself, derived from a thread's messages. */
class ThreadRunFacts {
  readonly #agent: FollowedAgent;
  readonly #prices = new Map<string, Partial<TokenPrices>>();
  readonly #toolArguments = new Map<string, unknown>();
  #pending: ContextChange[] = [];
  #contextTokens: number | null = null;

  constructor(agent: FollowedAgent) {
    this.#agent = agent;
  }

  /** What the thread's earlier messages told: nothing of them is recorded again. */
  seed(messages: readonly ThreadMessage[]): void {
    for (const { request } of messages) {
      if (request === undefined || request.usage === null) continue;
      this.#addPrices(request);
      this.#contextTokens = contextTokensOf(request.usage);
    }
  }

  addCompaction(at: string, beforeTokens: number | null): void {
    this.#pending.push({ at, tool: "compaction", turn: null, beforeTokens });
  }

  /** Takes a prune or fold, which applies with the next answer or turn, or a nested call's end. */
  async takeSideItem(item: SideItem): Promise<void> {
    if (item.type === "tool_result") {
      if (item.isError) await this.#recordFailure(item.name, item.args, item.output);
      return;
    }
    const isFurtherFold = item.id.includes("#");
    if (isFurtherFold) return;
    const isFold = item.type === "context_folded";
    const tool = isFold ? "context_fold" : "context_prune";
    this.#pending.push({ at: item.at, tool, turn: isFold ? item.turn : null, beforeTokens: this.#contextTokens });
  }

  async takeMessage({ message, request, turn }: ThreadMessage): Promise<void> {
    if (message.role === "toolResult") await this.#takeToolResult(message);
    if (message.role !== "assistant") return;
    for (const block of message.content as { type: string; id?: string; arguments?: unknown }[]) {
      if (block.type === "toolCall") this.#toolArguments.set(block.id!, block.arguments);
    }
    if (request === undefined || request.usage === null) return;
    if (this.#addPrices(request)) await this.#recordPrices(request.model);
    this.#contextTokens = contextTokensOf(request.usage);
    const isApplied = (change: ContextChange) => change.turn !== turn;
    const applied = this.#pending.filter(isApplied);
    this.#pending = this.#pending.filter((change) => !isApplied(change));
    await this.#recordChanges(applied, this.#contextTokens);
  }

  /** Records the changes no answer came after. */
  async close(): Promise<void> {
    await this.#recordChanges(this.#pending.splice(0), null);
  }

  /** Takes in the prices per million tokens of the kinds the request is the first to show; true when it showed one. */
  #addPrices({ model, usage, costsUsd }: ModelRequest): boolean {
    if (usage === null || costsUsd === null) return false;
    const known = this.#prices.get(model) ?? {};
    const kinds = Object.keys(TOKEN_COUNTS) as (keyof typeof TOKEN_COUNTS)[];
    const found = kinds.filter((kind) => known[kind] === undefined && usage[TOKEN_COUNTS[kind]] > 0);
    for (const kind of found) known[kind] = Number(((costsUsd[kind] / usage[TOKEN_COUNTS[kind]]) * TOKENS_PER_PRICE).toFixed(PRICE_DECIMALS));
    this.#prices.set(model, known);
    return found.length > 0;
  }

  /** A kind without tokens so far is 0 until a later fact of the launch holds its price. */
  async #recordPrices(model: string): Promise<void> {
    const prices = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, ...this.#prices.get(model) };
    await recordRunFact({ fact: "prices", session: this.#agent.session, at: new Date().toISOString(), prices });
  }

  async #takeToolResult(message: PiMessage): Promise<void> {
    const { toolCallId, toolName, isError, content } = message as PiMessage & { toolCallId: string; toolName: string; isError: boolean; content: { text: string }[] };
    const args = this.#toolArguments.get(toolCallId);
    this.#toolArguments.delete(toolCallId);
    if (isError) await this.#recordFailure(toolName, args, content[0].text);
  }

  async #recordFailure(tool: string, args: unknown, output: string): Promise<void> {
    const { session, role, plan } = this.#agent;
    const result = { content: [{ type: "text", text: output }] };
    await recordToolFailure({ tool, args, result, agent: session }, async () => ({ role, plan }));
  }

  async #recordChanges(changes: readonly ContextChange[], afterTokens: number | null): Promise<void> {
    for (const { turn: _turn, ...change } of changes) await recordRunFact({ fact: "context_change", session: this.#agent.session, ...change, afterTokens });
  }
}

const isThreadNews = (event: EngineEvent): boolean =>
  event.type === "model.request" || event.type === "turn.ended" || (event.type === "item.added" && event.item.type !== "assistant" && event.item.type !== "reasoning");

export interface FollowOptions {
  agent: FollowedAgent;
  /** A thread this process just started: all it holds is news. Else only what comes after now. */
  isNewThread: boolean;
  /** Each event once, in order. */
  onEvent: (event: PiEvent) => void | Promise<void>;
  /** The least time between two activity markers while news goes on; tests shorten it. */
  activityIntervalMs?: number;
}

/** Follows a thread's runs, delivering their Pi events while they go on. */
export class ThreadFollower {
  readonly #engine: Engine;
  readonly #thread: SessionId;
  readonly #onEvent: FollowOptions["onEvent"];
  readonly #facts: ThreadRunFacts;
  /** The session's activity marker and news file. */
  readonly #markers: NewsMarker[];
  readonly #events: AsyncIterator<EngineEvent>;
  readonly #reader: ThreadReader;
  /** What was read and is not delivered yet: a failed delivery is tried again with the next read. */
  readonly #undeliveredMessages: ThreadMessage[] = [];
  readonly #undeliveredSides: SideItem[] = [];
  /** A side item may be read again, with a turn's held back answers. */
  readonly #readSideIds = new Set<string>();
  #lastRequest: ModelRequest | undefined;
  /** The events delivered since the last run ended. */
  #runEvents: PiEvent[] = [];
  /** Reads and compactions, one at a time, in the order asked. */
  #queue: Promise<void> = Promise.resolve();
  #isReadQueued = false;
  #isCompacting = false;
  /** The context's size as last told above 0; null before. */
  #usedTokens: number | null = null;
  #watching: Promise<void> = Promise.resolve();

  private constructor(engine: Engine, thread: SessionId, { agent, onEvent, activityIntervalMs = ACTIVITY_INTERVAL_MS }: FollowOptions) {
    this.#engine = engine;
    this.#thread = thread;
    this.#onEvent = onEvent;
    this.#facts = new ThreadRunFacts(agent);
    this.#markers = [new NewsMarker(threadActivityPath(agent.session), activityIntervalMs), new NewsMarker(threadNewsPath(agent.session), NEWS_INTERVAL_MS)];
    this.#events = engine.events({ session: thread })[Symbol.asyncIterator]();
    this.#reader = new ThreadReader(engine, thread);
  }

  static async follow(engine: Engine, thread: SessionId, options: FollowOptions): Promise<ThreadFollower> {
    const follower = new ThreadFollower(engine, thread, options);
    if (options.isNewThread) follower.#noteNews();
    else await follower.#skipPresent();
    follower.#watching = follower.#watch().catch((error: unknown) => console.error(`factory: following the thread ${thread}: ${errorText(error)}`));
    // Those opened before the events were watched.
    for (const { requestId } of await engine.pendingDialogs(thread)) await follower.#cancelDialog(requestId);
    return follower;
  }

  /** Delivers what is left of the run that ended `turn`; answers all events of the run. */
  async endRun(turn: TurnId, result: TurnResult): Promise<PiEvent[]> {
    await this.#markNow();
    await this.#enqueue(() => this.#deliverNews({ turn, result }));
    return this.#runEvents.splice(0);
  }

  async close(): Promise<void> {
    await this.#events.return?.();
    await this.#watching;
    await this.#queue.catch(() => {});
    await this.#markNow();
    await this.#facts.close();
  }

  #noteNews(): void {
    for (const marker of this.#markers) marker.noteNews();
  }

  async #markNow(): Promise<void> {
    await Promise.all(this.#markers.map((marker) => marker.mark()));
  }

  async #skipPresent(): Promise<void> {
    const { messages, sides } = await this.#reader.read({ isSkipping: true });
    this.#lastRequest = messages.findLast((message) => message.request !== undefined)?.request;
    for (const item of sides) this.#readSideIds.add(item.id);
    this.#facts.seed(messages);
    const { usedTokens } = await this.#engine.contextUsage(this.#thread);
    this.#usedTokens = usedTokens || null;
  }

  async #watch(): Promise<void> {
    const logFailure = (error: unknown) => console.error(`factory: following the thread ${this.#thread}: ${errorText(error)}`);
    for (let step = await this.#events.next(); !step.done; step = await this.#events.next()) {
      const event = step.value;
      if (event.type === "activity" && event.activity?.kind === "compacting") this.#isCompacting = true;
      if (event.type === "context.usage") this.#takeContextSize(event.usage.usedTokens, event.at)?.catch(logFailure);
      if (event.type === "dialog.requested") this.#cancelDialog(event.request.requestId).catch(logFailure);
      if (!isThreadNews(event)) continue;
      this.#noteNews();
      if (this.#isReadQueued) continue;
      this.#isReadQueued = true;
      this.#enqueue(() => {
        this.#isReadQueued = false;
        return this.#deliverNews();
      }).catch(logFailure);
    }
  }

  async #cancelDialog(requestId: string): Promise<void> {
    try {
      await this.#engine.answerDialog(requestId, { cancelled: true });
    } catch (error) {
      // Ended in the meantime, by its turn or by the other of the two places that cancel.
      if (!(error instanceof EngineError && error.code === "not_found")) throw error;
    }
  }

  /** A compaction empties the context; a failed one leaves its size as it was. */
  #takeContextSize(usedTokens: number, at: string): Promise<void> | undefined {
    const isCompacted = this.#isCompacting && usedTokens === 0;
    this.#isCompacting = false;
    const beforeTokens = this.#usedTokens;
    if (usedTokens > 0) this.#usedTokens = usedTokens;
    if (!isCompacted) return undefined;
    return this.#enqueue(async () => {
      this.#facts.addCompaction(at, beforeTokens);
      await this.#deliver({ type: "compaction_end", at: Date.parse(at) });
    });
  }

  /** A failed task does not stop the ones after it. */
  #enqueue(task: () => Promise<void>): Promise<void> {
    this.#queue = this.#queue.catch(() => {}).then(task);
    return this.#queue;
  }

  /** Delivers what of the thread was not delivered yet. */
  async #deliverNews(ended?: EndedTurn): Promise<void> {
    const { messages, sides } = await this.#reader.read({ isFollowing: true, ended });
    this.#undeliveredMessages.push(...messages);
    for (const item of sides) {
      if (this.#readSideIds.has(item.id)) continue;
      this.#readSideIds.add(item.id);
      this.#undeliveredSides.push(item);
    }
    while (this.#undeliveredMessages.length > 0) {
      const message = this.#undeliveredMessages[0];
      await this.#takeSideItems(message.endedAt);
      await this.#facts.takeMessage(message);
      for (const event of piEvents([message], this.#lastRequest)) await this.#deliver(event);
      this.#lastRequest = message.request ?? this.#lastRequest;
      this.#undeliveredMessages.shift();
    }
    await this.#takeSideItems(Infinity);
  }

  /** Takes the side items made by `time`: a nested call ends before the result of the call that made it. */
  async #takeSideItems(time: number): Promise<void> {
    const items = this.#undeliveredSides;
    while (items.length > 0 && Date.parse(items[0].at) <= time) {
      const item = items.shift()!;
      await this.#facts.takeSideItem(item);
      if (item.type !== "tool_result") continue;
      const { callId, name, isError, output, at } = item;
      const result = { content: [{ type: "text", text: output }] };
      await this.#deliver({ type: "tool_execution_end", toolCallId: callId, toolName: name, isError, result, at: Date.parse(at) });
    }
  }

  async #deliver(event: PiEvent): Promise<void> {
    this.#runEvents.push(event);
    await this.#onEvent(event);
  }
}

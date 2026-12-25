/**
 * An engine thread's transcript in Pi's shapes, so every reader of Pi messages, entries and usage reads a thread as a Pi
 * session (contract factory-thread-agents, events). Nothing of a thread is copied: its data is read through
 * harness-bridge's `Engine` on demand.
 * - `agentSessionEntries` is the one reader of a session's entries: its file's entries (a Pi session's whole file, a
 *   thread coder's task log of factory entries) merged in time order with every thread of the session
 *   (`sessionThreads`) mapped to Pi message entries. Without an engine, or a thread the engine lost, the file's only
 * - `piMessages` maps one turn: one assistant message per model request (reasoning, text and tool calls, with that
 *   request's usage, stop reason and times), user messages and tool results. The factory tool server's `mcp__` prefix is
 *   stripped, as Pi names its tools; native items and the calls a tool made itself are dropped, as Pi's session holds
 *   none (`ThreadFollower` still ends each such call with a `tool_execution_end`, as Pi does)
 * - A thread's entries only grow at their end (the task timeline counts them): an answer shows once its request ended,
 *   and an entry's time is never before the one of the entry ahead of it
 * - `ThreadFollower` delivers a run's Pi events while it goes on, each once, and writes the run facts a Pi agent's process
 *   writes itself (prices, context changes, failed tool calls); provider events come from its observer (`recordLaunch`),
 *   which reads each event's `at`. A compaction shows in the live events only: the transcript keeps none
 * - `askThread` asks a session's thread outside its conversation (harness-bridge `btw`: the thread's whole context on
 *   cached input). No transcript holds what that cost, so it goes to `<session id>.btw.jsonl` in the session's dir as
 *   Pi `usage` entries, which `agentSessionEntries` merges in
 * - A thread whose engine session runs has its last turn open: its result is not awaited, so a view never blocks
 */
import { appendFile } from "node:fs/promises";
import { join } from "node:path";
import { EngineError, type Engine, type EngineEvent, type Json, type ModelRequest, type SessionId, type TranscriptItem, type TurnId, type TurnResult, type TurnUsage } from "harness-bridge";
import type { PiEvent } from "../pool/pi-slot-host.ts";
import { viewEngine } from "../base/engine.ts";
import { recordRunFact, type TokenPrices } from "../base/run-facts.ts";
import { recordToolFailure } from "./tool-failures.ts";
import { errorText, readJsonl } from "../base/util.ts";
import type { AgentSession } from "./agent-contexts.ts";
import { sessionFile, sessionThread, sessionThreads } from "./agent-runs.ts";
import { TOOL_SERVER_NAME } from "./tool-server.ts";

/** How a thread's harness names a tool of the factory's tool server; events carry the bare name, as on Pi. */
export const SERVER_TOOL_PREFIX = `mcp__${TOOL_SERVER_NAME}__`;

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

/**
 * A turn's transcript items and model requests as Pi messages, oldest first. A failed turn ends with an assistant error,
 * also when no request failed, so `rateLimitError` (`role-child.ts`) reads it as on Pi.
 *
 * `result`: null for a turn still running, which ends before the first answer whose request has not ended.
 * `model`: of the answers no request tells of.
 */
export function piMessages(items: readonly TranscriptItem[], requests: readonly ModelRequest[], result: TurnResult | null, model: string): TurnMessage[] {
  const ownItems = items.filter((item) => !isNestedItem(item));
  const contents = new Map<ModelRequest, Json[]>(requests.map((request) => [request, []]));
  const requestsWithItems = new Set(ownItems.filter(isAnswerItem).map((item) => requestOf(item, requests)));
  const emptyRequests = requests.filter((request) => !requestsWithItems.has(request));
  const messages: TurnMessage[] = [];
  const addEmptyRequestsBefore = (time: number) => {
    while (emptyRequests.length > 0 && Date.parse(emptyRequests[0].startedAt) < time) messages.push(requestMessage(emptyRequests.shift()!, []));
  };
  const toolNames = new Map<string, string>();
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
      if (result === null) return messages;
      messages.push({ message: assistantMessage(model, [answerBlock(item)], item.type === "tool_call" ? "toolUse" : "stop", timestamp), endedAt: timestamp });
      continue;
    }
    contents.get(request)!.push(answerBlock(item));
    if (!addedRequests.has(request)) messages.push(requestMessage(request, contents.get(request)!));
    addedRequests.add(request);
  }
  addEmptyRequestsBefore(Infinity);
  const lastAnswer = messages.findLast(({ message }) => message.role === "assistant");
  if (result?.status === "failed" && lastAnswer?.message.stopReason !== "error") {
    const lastAt = messages.at(-1)?.endedAt ?? Date.now();
    messages.push({ message: { ...assistantMessage(model, [], "error", lastAt), errorMessage: result.message }, endedAt: lastAt });
  }
  return messages;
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

/** Every model request of the thread's conversation, oldest first, over all its pages. */
export async function modelRequests(engine: Engine, thread: SessionId): Promise<ModelRequest[]> {
  let page = await engine.modelRequests(thread);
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

/**
 * The thread's messages over all its turns, and what it shows beside them. Its last turn is open while its session runs,
 * for a follower until it holds the turn's result (`ended`).
 */
async function readThread(engine: Engine, thread: SessionId, { isFollowing = false, ended }: { isFollowing?: boolean; ended?: EndedTurn } = {}): Promise<{ messages: ThreadMessage[]; sides: SideItem[] }> {
  const summary = await engine.getSession(thread);
  // The requests first: the items of each one listed are then in the transcript.
  const requests = Map.groupBy(await modelRequests(engine, thread), (request) => request.turn);
  const items = await transcriptItems(engine, thread);
  const turns = Map.groupBy(items, (item) => item.turn);
  const lastTurn = [...turns.keys()].at(-1);
  const messages: ThreadMessage[] = [];
  for (const [turn, turnItems] of turns) {
    const isOpen = turn === lastTurn && turn !== ended?.turn && (isFollowing || summary.status === "running");
    const result = turn === ended?.turn ? ended.result : isOpen ? null : await engine.awaitTurn(turn);
    messages.push(...piMessages(turnItems, requests.get(turn) ?? [], result, summary.model).map((message) => ({ ...message, turn })));
  }
  return { messages, sides: sideItems(items) };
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
  const engine = await viewEngine();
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
    const { messages } = await readThread(engine, thread);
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

/** The run facts a Pi agent's process records itself (`pi/factory-agent.ts`), derived from a thread's messages. */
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
}

/** Follows a thread's runs, delivering their Pi events while they go on. */
export class ThreadFollower {
  readonly #engine: Engine;
  readonly #thread: SessionId;
  readonly #onEvent: FollowOptions["onEvent"];
  readonly #facts: ThreadRunFacts;
  readonly #events: AsyncIterator<EngineEvent>;
  readonly #seenSideIds = new Set<string>();
  #deliveredCount = 0;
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

  private constructor(engine: Engine, thread: SessionId, { agent, onEvent }: FollowOptions) {
    this.#engine = engine;
    this.#thread = thread;
    this.#onEvent = onEvent;
    this.#facts = new ThreadRunFacts(agent);
    this.#events = engine.events({ session: thread })[Symbol.asyncIterator]();
  }

  static async follow(engine: Engine, thread: SessionId, options: FollowOptions): Promise<ThreadFollower> {
    const follower = new ThreadFollower(engine, thread, options);
    if (!options.isNewThread) await follower.#skipPresent();
    follower.#watching = follower.#watch().catch((error: unknown) => console.error(`factory: following the thread ${thread}: ${errorText(error)}`));
    return follower;
  }

  /** Delivers what is left of the run that ended `turn`; answers all events of the run. */
  async endRun(turn: TurnId, result: TurnResult): Promise<PiEvent[]> {
    await this.#enqueue(() => this.#deliverNews({ turn, result }));
    return this.#runEvents.splice(0);
  }

  async close(): Promise<void> {
    await this.#events.return?.();
    await this.#watching;
    await this.#queue.catch(() => {});
    await this.#facts.close();
  }

  async #skipPresent(): Promise<void> {
    const { messages, sides } = await readThread(this.#engine, this.#thread);
    this.#deliveredCount = messages.length;
    this.#lastRequest = messages.findLast((message) => message.request !== undefined)?.request;
    for (const item of sides) this.#seenSideIds.add(item.id);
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
      if (!isThreadNews(event) || this.#isReadQueued) continue;
      this.#isReadQueued = true;
      this.#enqueue(() => {
        this.#isReadQueued = false;
        return this.#deliverNews();
      }).catch(logFailure);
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
    const { messages, sides } = await readThread(this.#engine, this.#thread, { isFollowing: true, ended });
    const newSides = sides.filter((item) => !this.#seenSideIds.has(item.id));
    for (const message of messages.slice(this.#deliveredCount)) {
      await this.#takeSideItems(newSides, message.endedAt);
      await this.#facts.takeMessage(message);
      for (const event of piEvents([message], this.#lastRequest)) await this.#deliver(event);
      this.#lastRequest = message.request ?? this.#lastRequest;
      this.#deliveredCount += 1;
    }
    await this.#takeSideItems(newSides, Infinity);
  }

  /** Takes those made by `time` out of `items`: a nested call ends before the result of the call that made it. */
  async #takeSideItems(items: SideItem[], time: number): Promise<void> {
    while (items.length > 0 && Date.parse(items[0].at) <= time) {
      const item = items.shift()!;
      this.#seenSideIds.add(item.id);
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

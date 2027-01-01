// What an adapter passes to `runConformance`, and the helpers the suites share.
import { afterAll, beforeAll, expect } from "bun:test";
import {
  EngineError,
  type AgentDefinition,
  type BuiltinTool,
  type Capability,
  type Engine,
  type EngineEvent,
  type HarnessId,
  type Json,
  type ModelId,
  type SessionId,
  type SessionSummary,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
  type TurnUsage,
  type UserContent,
} from "harness-bridge";

/** Suites start the engine themselves; allow a slow adapter to connect. */
export const CONNECT_TIMEOUT_MS = 30_000;

export const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

const TRANSCRIPT_POLL_MS = 100;
const TRANSCRIPT_WAIT_MS = 15_000;

/**
 * Polls until the transcript satisfies `isAdded`, for items added while a turn runs or after it.
 * A turn's own items need no wait once it ended.
 */
export async function transcriptWhen(
  engine: Engine,
  session: SessionId,
  isAdded: (items: TranscriptItem[]) => boolean,
): Promise<TranscriptItem[]> {
  const deadline = Date.now() + TRANSCRIPT_WAIT_MS;
  while (true) {
    const { items } = await engine.transcript(session);
    if (isAdded(items)) return items;
    if (Date.now() > deadline) {
      throw new Error(`The transcript of ${session} did not complete within ${TRANSCRIPT_WAIT_MS} ms`);
    }
    await pause(TRANSCRIPT_POLL_MS);
  }
}

export function pause(milliseconds: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

export function textMessage(text: string): UserContent[] {
  return [{ type: "text", text }];
}

/** Creates a session of the subject's harness and model, by default with an empty agent in a fresh workspace. */
export async function createSubjectSession(
  engine: Engine,
  subject: ConformanceSubject,
  options: Partial<Parameters<Engine["createSession"]>[0]> = {},
): Promise<SessionSummary> {
  return engine.createSession({
    agent: EMPTY_AGENT,
    harness: subject.harness,
    model: subject.model,
    ...options,
    workspace: options.workspace ?? (await subject.workspace()),
  });
}

/** Creates a session as `createSubjectSession` does and answers its id. */
export async function newSubjectSession(
  engine: Engine,
  subject: ConformanceSubject,
  options?: Parameters<typeof createSubjectSession>[2],
): Promise<SessionId> {
  return (await createSubjectSession(engine, subject, options)).id;
}

/** Sends `text` and answers how its turn ended. */
export async function turnResultOf(engine: Engine, session: SessionId, text: string): Promise<TurnResult> {
  return engine.awaitTurn(await engine.send(session, { message: textMessage(text) }));
}

/** Sends `text` and expects its turn to complete. */
export async function completeTurn(engine: Engine, session: SessionId, text: string): Promise<TurnId> {
  const turn = await engine.send(session, { message: textMessage(text) });
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  return turn;
}

/** `usages` added up, without the null ones; `costUsd` is null when none reported a cost. */
export function summedUsage(usages: readonly (TurnUsage | null)[]): TurnUsage {
  const reported = usages.filter((usage) => usage !== null);
  const sumOf = (count: (usage: TurnUsage) => number) => reported.reduce((sum, usage) => sum + count(usage), 0);
  const hasCost = reported.some((usage) => usage.costUsd !== null);
  return {
    inputTokens: sumOf((usage) => usage.inputTokens),
    outputTokens: sumOf((usage) => usage.outputTokens),
    cacheReadTokens: sumOf((usage) => usage.cacheReadTokens),
    cacheWriteTokens: sumOf((usage) => usage.cacheWriteTokens),
    costUsd: hasCost ? sumOf((usage) => usage.costUsd ?? 0) : null,
  };
}

/** The rejection of `operation`; fails the test unless it rejects with an `EngineError`. */
export async function rejectionOf(operation: Promise<unknown>): Promise<EngineError> {
  const rejection = await operation.then(
    (value) => {
      throw new Error(`Expected a rejection, the operation resolved with ${JSON.stringify(value)}`);
    },
    (error: unknown) => error,
  );
  expect(rejection).toBeInstanceOf(EngineError);
  return rejection as EngineError;
}

export async function expectAllNotFound(operations: (() => Promise<unknown>)[]): Promise<void> {
  // One at a time: a rejection started early would stand unhandled while another is awaited.
  for (const operation of operations) {
    expect((await rejectionOf(operation())).code).toBe("not_found");
  }
}

export async function transcriptOf(engine: Engine, session: SessionId): Promise<TranscriptItem[]> {
  return (await engine.transcript(session)).items;
}

export async function assistantTextsOf(engine: Engine, session: SessionId, turn: TurnId): Promise<string[]> {
  const items = await transcriptOf(engine, session);
  return items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : []));
}

/** The turn of each transcript item, in transcript order. */
export async function turnsOfTranscript(engine: Engine, session: SessionId): Promise<TurnId[]> {
  return (await transcriptOf(engine, session)).map((item) => item.turn);
}

/** The items of `item.added` and `item.updated` events up to the end of `turn`. */
export async function itemEventsUntilEnded(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<TranscriptItem[]> {
  const seen = await eventsUntil(events, isEndOf(turn));
  return seen.flatMap((event) => (event.type === "item.added" || event.type === "item.updated" ? [event.item] : []));
}

/** The items as a client holds them after merging `events` in order, by first sight; unknown items' additions are ignored. */
export function mergedItemsOf(events: readonly EngineEvent[]): TranscriptItem[] {
  const itemsById = new Map<string, TranscriptItem>();
  for (const event of events) {
    if (event.type === "item.added" || event.type === "item.updated") itemsById.set(event.item.id, event.item);
    if (event.type !== "item.appended") continue;
    const known = itemsById.get(event.itemId);
    const isStreamedText = known?.type === "assistant" || known?.type === "reasoning";
    if (!isStreamedText || event.offset > known.text.length) continue;
    itemsById.set(known.id, { ...known, text: known.text.slice(0, event.offset) + event.text });
  }
  return [...itemsById.values()];
}

/** The result the `turn.ended` event of `turn` carries. */
export async function endedResultOf(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<TurnResult> {
  return (await readEvents({ [Symbol.asyncIterator]: () => events }).until(isEndOf(turn))).result;
}

type TurnEnded = Extract<EngineEvent, { type: "turn.ended" }>;

export function isEndOf(turn: TurnId): (event: EngineEvent) => event is TurnEnded {
  return (event): event is TurnEnded => event.type === "turn.ended" && event.turn === turn;
}

export function isAssistantItemAdded(event: EngineEvent): boolean {
  return event.type === "item.added" && event.item.type === "assistant";
}

/**
 * Each scenario returns the text of a user message; sent to a session, it makes the subject's (typically fake) harness
 * play the described turn. Without an optional scenario, its tests fail or are skipped, as noted on each.
 */
export type ConformanceScenarios = {
  /** Streams assistant text in several steps over about a second, then completes. */
  slowReply(): string;
  /** Completes with a reasoning item before its assistant text. */
  reasoning(): string;
  /** Completes with one tool call and its result (`isError` when `fails`). */
  toolCall(opts?: { fails?: boolean }): string;
  /** Completes after writing `content` to `path` (relative to the session's workspace). */
  writeFile(path: string, content: string): string;
  /** Calls the built-in read tool once on `path` (relative to the workspace). Fails without it on `toolHooks`. */
  readFile?(path: string): string;
  /** Ends `failed` with reason `error`. */
  fail(): string;
  /** Keeps running until interrupted. */
  busy(): string;
  /**
   * Runs a tool whose child process uses `cpuMs` of CPU time, then keeps running until interrupted. The CPU time test
   * of `resourceUsage` is skipped without it.
   */
  childProcess?(cpuMs: number): string;
  /** Reports token usage at least once (several times where streamed), then keeps running until interrupted. */
  reportUsage(): string;
  /** Completes with `text` as its only assistant message; with `""` it completes without any assistant message. */
  reply(text: string): string;
  /** Completes with one assistant message whose text is the JSON of a `LoadedDefinition`. */
  loadedDefinition(): string;
  /**
   * Answers one assistant message, then runs until a steer arrives, holds it pending for a few seconds, reads it and
   * completes with one more assistant message; an interrupt drops the unread steer. The steer tests of pending
   * messages are skipped without it.
   */
  holdSteer?(): string;
  /**
   * Completes with one assistant message: the JSON array of the injected context texts in the session's conversation,
   * oldest first, each as received (engine wrapping included). Without it, what an idle injection gave the agent goes
   * unchecked.
   */
  revealInjectedContext?(): string;
  /**
   * Completes with one assistant message holding the whole prompt received. Without it, what an injection that started
   * a turn gave the agent goes unchecked.
   */
  revealPrompt?(): string;
  /**
   * Runs until a steer arrives, then completes with one assistant message holding the steer as received. Without it,
   * what an injection into a running turn gave the agent goes unchecked.
   */
  revealSteer?(): string;
  /**
   * Completes with one assistant message: the JSON array of the tool names MCP server `server` lists to this session.
   * The tool server suite is skipped without it and `callServerTool`.
   */
  listServerTools?(server: string): string;
  /**
   * Calls `tool` of MCP server `server` with `input` as one tool call (a `tool_call` and its `tool_result`, `output` the
   * result's text), then completes; a JSON-RPC error answer is a failed call (`isError`) holding its message.
   */
  callServerTool?(server: string, tool: string, input: { [key: string]: Json }): string;
  /**
   * Asks the user through one extension dialog, then completes with one assistant message holding the answer as
   * received: the value for select and input, `true` / `false` for confirm, `cancelled` for a cancelled or ended
   * request. Fails without it on `dialogs`.
   */
  askDialog?(
    dialog:
      | { kind: "select"; title: string; options: string[] }
      | { kind: "confirm"; title: string; message: string }
      | { kind: "input"; title: string; multiline: boolean; prefill?: string },
  ): string;
  /**
   * Sets the harness's own status line `key` to `text`, or clears it with `null`, then completes with one assistant
   * message. Fails without it on `statusItems`.
   */
  setStatus?(key: string, text: string | null): string;
  /** Raises one harness notice, then completes with one assistant message. The notice suite is skipped without it. */
  notify?(notice: { level: "info" | "warning" | "error"; text: string }): string;
  /**
   * Reports the harness's own token counts of its context parts, then completes with one assistant message. The tests
   * of reported counts are skipped without it.
   */
  reportContextUsage?(report: ReportedContextUsage): string;
  /**
   * Folds the session's turns `fromTurn`..`toTurn` (1-based, the running turn included) into `summary`, then completes.
   * Earlier folds within the range become the new fold's children. Fails without it on `contextFold`.
   */
  foldContext?(fold: ScenarioFold): string;
  /**
   * Calls two tools with outputs long enough that pruning frees tokens, prunes both outputs into `summary`, then
   * completes. Fails without it on `contextPrune`.
   */
  pruneContext?(summary: string): string;
};

export type ScenarioFold = {
  summary: string;
  fromTurn: number;
  toTurn: number;
  title?: string;
  /** The ledger entries the fold adds, oldest first. */
  ledger?: string[];
  /** The harness records the fold as freeing this many tokens. */
  freedTokens?: number;
};

export type ReportedRow = { name: string; tokens: number };

/** Token counts a harness reports for the parts of its context that a `ContextBreakdown` names. */
export type ReportedContextUsage = {
  /** Includes the skills' tokens. */
  systemPrompt: number;
  contextFiles: { path: string; tokens: number }[];
  builtinTools: number;
  /** `tools`: the server's tools by the name the server lists, summing to `tokens`. */
  mcpServers: { name: string; tokens: number; tools?: ReportedRow[] }[];
  /** The built-in tools, summing to `builtinTools`. */
  builtinToolRows?: ReportedRow[];
  /** The skills, summing to at most `systemPrompt`. */
  skills?: ReportedRow[];
  conversation?: { user: number; assistant: number; thinking: number; toolCalls: number; toolResults: number; other?: number };
  compactionReserveTokens?: number;
};

/** What a fake harness process reports of its own start. */
export type LoadedDefinition = {
  /**
   * The built-in tools it was told to enable, by the harness's own names; may hold more than the definition lists where
   * the harness adds its own (Claude's `Skill`). With `toolLimit` also the tools of HTTP MCP servers and of extras it
   * would declare or let be called, as `tool_call` items name them.
   */
  tools: string[];
  /** One text holding what else it was started with, however it got it (arguments, files it was pointed to, requests): the system prompt and each context file's labelled `<project_instructions path="...">` block as the model gets them, the `name` of each skill's SKILL.md frontmatter, each MCP server's name. */
  instructions: string;
};

export type ConformanceSubject = {
  /** Prefixes the suites' names. */
  name: string;
  connect(): Promise<Engine>;
  /** Ends what serves the engine behind its connections, if anything does, so that a later `connect` starts it anew; no turn runs. */
  stopEngine(): Promise<void>;
  /** The harness and model the suites run sessions on. */
  harness: HarnessId;
  model: ModelId;
  /** A fresh, empty git repository (one initial commit) owned by the caller, one per call. */
  workspace(): Promise<string>;
  scenarios: ConformanceScenarios;
  /** The harness's own name of each built-in tool it can enable; a tool absent here must reject `unsupported`, field `tools`. */
  toolNames: Partial<Record<BuiltinTool, string>>;
  /** An `extras` value the harness applies; absent when it takes none. */
  extras?: Json;
  /** Required with the capability `toolLimit`. */
  toolLimit?: {
    /** An `extras` value that gives the session the tool `extrasTool`. */
    extras: Json;
    extrasTool: string;
    /** The name `tool_call` items give `tool` of MCP server `server`. */
    mcpToolName(server: string, tool: string): string;
  };
  /** Whether the harness's `extras` are `PiExtras`: then invalid `agentDirEntries` and `agentDirFiles` must be refused. */
  readsPiExtras?: boolean;
  /** Whether a completed turn of the harness carries token counts; when false they go unchecked. */
  reportsTurnUsage: boolean;
  /** Two commands a fresh session lists, by name without the slash. Required with the capability `commands`. */
  commands?: {
    /** Starts a turn that completes with an assistant message. */
    turnStarting: string;
    /** Runs without an assistant message. */
    turnless: string;
  };
  /**
   * Ends the idle `session`'s harness process as an idle close does, so its next turn starts a fresh one. The check
   * that a new process loads a replaced definition is skipped without it.
   */
  closeIdleProcess?(session: SessionId): Promise<void>;
};

export function requiredScenario<Name extends keyof ConformanceScenarios>(
  subject: ConformanceSubject,
  name: Name,
): NonNullable<ConformanceScenarios[Name]> {
  const scenario = subject.scenarios[name];
  if (scenario === undefined) {
    throw new Error(`${subject.name}: the harness declares the capability, so scenarios.${name} is required`);
  }
  return scenario;
}

/** Connects before the enclosing `describe`'s tests and closes after them; answers a getter for use inside tests. */
export function useEngine(subject: ConformanceSubject): () => Engine {
  let engine: Engine | undefined;
  beforeAll(async () => {
    engine = await subject.connect();
  }, CONNECT_TIMEOUT_MS);
  afterAll(async () => {
    await engine?.close();
  });
  return () => {
    if (engine === undefined) throw new Error(`${subject.name}: the engine did not connect`);
    return engine;
  };
}

/** Options of `rewind` / `removeTurn`: the default where the harness restores files, conversation-only where not. */
export function conversationOnlyUnlessFileRestore(
  capabilities: ReadonlySet<Capability>,
): { restoreFiles: false } | undefined {
  return capabilities.has("fileRestore") ? undefined : { restoreFiles: false };
}

/**
 * The capabilities `harnesses()` lists for the subject's harness, which may be fewer than the engine's; suites gate on
 * these. Call after `useEngine`; answers a getter for use inside tests.
 */
export function useHarnessCapabilities(
  subject: ConformanceSubject,
  engine: () => Engine,
): () => ReadonlySet<Capability> {
  let capabilities: ReadonlySet<Capability> | undefined;
  beforeAll(async () => {
    const harness = (await engine().harnesses()).find((candidate) => candidate.id === subject.harness);
    if (harness === undefined) throw new Error(`${subject.name}: the engine does not list harness ${subject.harness}`);
    capabilities = harness.capabilities;
  }, CONNECT_TIMEOUT_MS);
  return () => {
    if (capabilities === undefined) throw new Error(`${subject.name}: the harness's capabilities were not read`);
    return capabilities;
  };
}

/** A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled. */
export type EventReader = {
  seen: EngineEvent[];
  until<Wanted extends EngineEvent>(isWanted: (event: EngineEvent) => event is Wanted): Promise<Wanted>;
  until(isWanted: (event: EngineEvent) => boolean): Promise<EngineEvent>;
  close(): Promise<void>;
};

export function readEvents(stream: AsyncIterable<EngineEvent>): EventReader {
  const iterator = stream[Symbol.asyncIterator]();
  const seen: EngineEvent[] = [];
  return {
    seen,
    async until(isWanted: (event: EngineEvent) => boolean) {
      const earlier = seen.find(isWanted);
      if (earlier !== undefined) return earlier;
      while (true) {
        const step = await iterator.next();
        if (step.done) throw new Error("The session's events ended before the awaited event");
        seen.push(step.value);
        if (isWanted(step.value)) return step.value;
      }
    },
    async close() {
      await iterator.return?.();
    },
  };
}

/** The events up to and including the first one `isLast` accepts. */
export async function eventsUntil(
  events: AsyncIterator<EngineEvent>,
  isLast: (event: EngineEvent) => boolean,
): Promise<EngineEvent[]> {
  const reader = readEvents({ [Symbol.asyncIterator]: () => events });
  await reader.until(isLast);
  return reader.seen;
}

/** Whether `event` is a live event, which no replay holds. */
export function isLiveEvent(event: EngineEvent): boolean {
  return event.type === "activity" || event.type === "tool.output";
}

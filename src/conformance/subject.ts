// What a conformance suite is run against, and the per-suite engine connection and event reader every suite file shares.
// Suites use only the `Engine` contract, never anything of an adapter.
// A suite gates on the capabilities of the subject's harness as `harnesses()` lists it, never on the engine's whole set.
import { afterAll, beforeAll } from "bun:test";
import type {
  BuiltinTool,
  Capability,
  Engine,
  EngineEvent,
  HarnessId,
  Json,
  ModelId,
  SessionId,
  TranscriptItem,
  UsageMeter,
} from "harness-bridge";

/** Suites start the engine themselves; allow a slow adapter to connect. */
export const CONNECT_TIMEOUT_MS = 30_000;

const TRANSCRIPT_POLL_MS = 100;
const TRANSCRIPT_WAIT_MS = 15_000;

/** The session's transcript once `isComplete` holds for it; items and their outputs land after the turn ends. */
export async function transcriptWhen(
  engine: Engine,
  session: SessionId,
  isComplete: (items: TranscriptItem[]) => boolean,
): Promise<TranscriptItem[]> {
  const deadline = Date.now() + TRANSCRIPT_WAIT_MS;
  while (true) {
    const { items } = await engine.transcript(session);
    if (isComplete(items)) return items;
    if (Date.now() > deadline) {
      throw new Error(`The transcript of ${session} did not complete within ${TRANSCRIPT_WAIT_MS} ms`);
    }
    await new Promise((resolve) => setTimeout(resolve, TRANSCRIPT_POLL_MS));
  }
}

/** The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that turn. */
export type ConformanceScenarios = {
  /** Streams assistant text in several steps over about a second, then completes. */
  slowReply(): string;
  /** Completes with a reasoning item before its assistant text. */
  reasoning(): string;
  /** Completes with one tool call and its result (`isError` when `fails`). */
  toolCall(opts?: { fails?: boolean }): string;
  /** Completes after writing `content` to `path` (relative to the session's workspace). */
  writeFile(path: string, content: string): string;
  /** Completes after one call of the harness's built-in read tool on `path` (relative to the session's workspace); needed with `toolHooks`. */
  readFile?(path: string): string;
  /** Ends `failed` with reason `error`. */
  fail(): string;
  /** Keeps running until interrupted. */
  busy(): string;
  /** Reports its token usage at least once while it runs (several times where the harness streams it), then keeps running until interrupted. */
  reportUsage(): string;
  /** Completes with `text` as its only assistant message; with `""` it completes without any assistant message. */
  reply(text: string): string;
  /** Completes with one assistant message whose text is the JSON of a `LoadedDefinition`. */
  loadedDefinition(): string;
  /**
   * Answers one assistant message, then runs until a steer arrives, leaves it unread for a few seconds (the harness
   * holds it pending), then reads it and completes with one more assistant message; an interrupt drops the unread
   * steer. Needed for the steer tests of the pending messages suite.
   */
  holdSteer?(): string;
  /**
   * Completes with one assistant message whose text is the JSON array of the texts of the user and assistant messages
   * the harness holds as the session's conversation before this turn, oldest first; needed with `resyncSessions`.
   */
  revealConversation?(): string;
  /**
   * Completes with one assistant message whose text is the JSON array of the injected context texts (`InjectedContext.text`)
   * the harness holds in the session's conversation at this turn, oldest first, each as received (any wrapping the engine
   * adds included, so a suite checks containment). Needed with `idleContext`.
   */
  revealInjectedContext?(): string;
  /** Completes with one assistant message holding the whole prompt the harness received; needed with `contextInjection`. */
  revealPrompt?(): string;
  /** Runs until a steer arrives, then completes with one assistant message holding the steer as the harness received it; needed with `contextInjection`. */
  revealSteer?(): string;
  /** Completes with one assistant message whose text is the JSON array of the tool names MCP server `server` of the session's definition lists to this session; needed with `callServerTool` for the tool server suite. */
  listServerTools?(server: string): string;
  /** Calls `tool` of MCP server `server` with `input` as one tool call (a `tool_call` and its `tool_result`, `output` the result's text), then completes; a JSON-RPC error answer is a failed call (`isError`) holding its message. */
  callServerTool?(server: string, tool: string, input: { [key: string]: Json }): string;
  /** Asks the user through one extension dialog, then completes with one assistant message holding the answer as the harness received it: the value for select and input, `true` / `false` for confirm, `cancelled` for a cancelled or ended request; needed with `dialogs`. */
  askDialog?(
    dialog:
      | { kind: "select"; title: string; options: string[] }
      | { kind: "confirm"; title: string; message: string }
      | { kind: "input"; title: string; multiline: boolean; prefill?: string },
  ): string;
  /** Runs one subagent of the harness whose only assistant message is `reply`, then completes; needed with `subagents`. */
  spawnSubagent?(reply: string): string;
  /** Sets the harness's own status line `key` to `text`, or clears it with `null`, then completes with one assistant message; needed with `statusItems`. */
  setStatus?(key: string, text: string | null): string;
  /** Raises one notice of the harness, then completes with one assistant message; needed with `statusItems`. */
  notify?(notice: { level: "info" | "warning" | "error"; text: string }): string;
  /** Reports the harness's own token counts of its context parts, then completes with one assistant message; needed with `contextUsage` where the harness reports numbers. */
  reportContextUsage?(report: ReportedContextUsage): string;
  /**
   * Folds the session's turns `fromTurn`..`toTurn` (1-based, in the session's turn order, the running turn included)
   * into `summary`, then completes; needed with `contextFold`. A fold whose range contains earlier folds of the session
   * covers them: they become its children (an epoch).
   */
  foldContext?(fold: ScenarioFold): string;
  /** Calls two tools with outputs long enough that pruning them frees tokens, then prunes both calls' outputs from its context into `summary`, then completes; needed with `contextPrune`. */
  pruneContext?(summary: string): string;
};

/** A fold the `foldContext` scenario makes. */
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

/** A named token count a harness reports inside a part. */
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
  /** The built-in tools it was told to enable, by the harness's own names; may hold more than the definition lists where the harness adds its own (Claude's `Skill`). */
  tools: string[];
  /** One text holding what else it was started with, however it got it (arguments, files it was pointed to, requests): the system prompt and each context file's labelled `<project_instructions path="...">` block as the model gets them, the `name` of each skill's SKILL.md frontmatter, each MCP server's name. */
  instructions: string;
};

export type ConformanceSubject = {
  /** Prefixes the suites' names. */
  name: string;
  connect(): Promise<Engine>;
  /** The harness and model the suites run sessions on. */
  harness: HarnessId;
  model: ModelId;
  /** A fresh, empty git repository (one initial commit) owned by the caller, one per call. */
  workspace(): Promise<string>;
  scenarios: ConformanceScenarios;
  /** The harness's own name of each built-in tool it can enable; a tool absent here must reject `unsupported`, field `tools`. */
  toolNames: Partial<Record<BuiltinTool, string>>;
  /** An `extras` value the harness applies; left out when the harness takes none: then any `extras` must reject `unsupported`, field `extras`. */
  extras?: Json;
  /** The harness's native session files; needed with `importSessions`. */
  nativeSession?: {
    /** Writes a native session file of the harness for `workspace`, outside the engine's own store, holding one finished exchange; resolves its absolute path. */
    write(workspace: string): Promise<string>;
    /** The native session file the engine continues the imported `session` on. */
    continuedFile(session: SessionId): Promise<string>;
    /**
     * Appends one finished exchange (a user message `user`, then an assistant message `assistant`) to the native session
     * file at `path`, as the harness does when the session is continued outside the engine; needed with `resyncSessions`.
     */
    appendExchange?(path: string, exchange: { user: string; assistant: string }): Promise<void>;
  };
  /** Whether the `extras` of the subject's harness are `PiExtras`; the definitions suite then checks that invalid `agentDirEntries` and `agentDirFiles` keys are refused. */
  readsPiExtras?: boolean;
  /** Whether a completed turn of the harness carries token counts; when false its `usage` must be `null`. */
  reportsTurnUsage: boolean;
  /** Two commands a fresh session of the harness lists, by name without the slash; needed with `commands`. */
  commands?: {
    /** Starts a turn that completes with an assistant message. */
    turnStarting: string;
    /** Runs without an assistant message. */
    turnless: string;
  };
  /** The meters `usage(subject.harness)` must answer, in order; needed with `usage`. */
  usageMeters?: UsageMeter[];
  /** Where the harness's `beforeTool` sees less than every call whole, as the run-hooks contract allows for it; read with `toolHooks`. */
  toolHookLimits?: {
    /** A file write's `name` and `input` are those of its `tool_call` transcript item, which holds its path, not its content. */
    isFileCallSeenAsItem?: boolean;
    /** The built-in read tool never asks: `alsoTools` naming it fails `createSession` with `unsupported` / `toolHooks`. */
    isReadToolUngateable?: boolean;
  };
  /** Makes a browser run for `session`, as its agent would through the tool `browser`; needed with `browser`. */
  openBrowser?(session: SessionId): Promise<void>;
  /**
   * Ends the harness process of the idle `session` as the engine's own idle close does, so that its next turn starts a
   * fresh process. Needed for the `setAgent` suite's check that a new process starts with the new definition; that check
   * is skipped without it.
   */
  closeIdleProcess?(session: SessionId): Promise<void>;
};

/**
 * Connects once before the enclosing `describe`'s tests and closes after them.
 * Call inside a `describe`; read the engine from the returned getter inside tests.
 */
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
 * Reads the capabilities `engine().harnesses()` lists for `subject.harness` once before the enclosing `describe`'s tests.
 * Call inside a `describe`, after `useEngine`; read the set from the returned getter inside tests.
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

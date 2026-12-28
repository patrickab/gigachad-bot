// The Pi service's sessions: what the session methods (`sessionMethods.ts`) answer, and the state every session
// operation group shares inside the service.
// - Summaries come from the catalogue (the session file alone) with the service's facts laid over: `running` while a
//   turn of the session runs here, the marks of `marks.ts`, harness `pi-bare`, `harnessSessionId` = the session id.
//   A file whose last turn failed, or was left without an end, reads `failed`
// - A session's setup (its agent definition) lives in `<stateDir>/setups/<id>.json` (written by rename), never in the
//   session file; a session without one (started in a terminal) launches as a terminal Pi would
// - `createSession` writes a header-only session file plus Pi's own `model_change` (and `thinking_level_change`,
//   `session_info` where given) at Pi's default location (`defaultSessionFile`), then tells the catalogue (`fileAdded`). A `toolGate`
//   (`beforeTool`) and a step hook (`afterStep`) are stored with the setup under the same writer lock, so the session is
//   gated before anyone sees it
// - Writer lock (contract `pi-engine-internals`, "The service"): every write runs inside `withSessionWriter`; a turn
//   holds its session's lock from before its marker until it ended. `send` refuses `conflict` / `running` before it
//   waits for the lock, in the same synchronous step that records the new turn as running (`runTurn`); a turn that
//   cannot start ends failed, so its waiters and the turn-ended listeners always hear of it. A turn cancelled
//   (`cancelTurnStart`) before it reached its Pi process ends `interrupted` there and leaves nothing in the file
// - A run Pi started by itself (an extension's message) is a turn of its own (`takeOwnTurn`), recorded as its marker is
//   read; it takes the writer lock then, which it may have to wait for: Pi is already writing. So it is never refused
//   for a Pi outside the service, but its writes count as the service's own
// - What an idle Pi appends by itself (`recordIdleAppend`) counts as the service's own write too, unless another writer
//   appended to the file since the last look: then the file stays written outside
// - Turn end order, on every path (settled, failed, refused, cancelled, process exit): the turn stops running and the
//   turn-ended listeners are told synchronously, then the session is announced, and only then the turn's result
//   resolves; so every event of a turn, its closing `session.updated` included, is logged before `awaitTurn` answers,
//   also when it is asked after the turn stopped running (`unresolvedResults`). The live session logs `turn.ended` in
//   the same synchronous step, right before the turn stops running: whoever sees it can send at once.
//   A refused start waits for the live session to end the turn in event order before it fails the turn here
// - `createSession` and every turn start hand the lock the session on disk, so a Pi outside the service holding the
//   session refuses them `conflict` / `open_elsewhere` (contract `pi-open-elsewhere`); the refusal reaches `send`'s
//   caller. So does `writeThroughPi`, the way another group writes an idle session through its Pi process.
//   `withWriter` passes the bare id: what runs through it is not checked
// - Start-up entries: a starting Pi may append to the file (a thinking level it lacks) before it reads its first
//   request. So each new process is sent one, and the lock of the turn or `writeThroughPi` that started it is held
//   until Pi answered it or is gone: the entries count as the service's own write. Nothing but the lock waits, so a
//   dialog asked during the start still belongs to the turn and can be answered. Who calls `liveSessionHoldingFile`
//   under a lock of its own (`recordedChange.ts`) has to ask Pi something before it lets that lock go
// - Outside writes: before each turn, a live session whose file holds entries its Pi does not (another writer
//   appended them) is closed, so the turn starts a new Pi process that loads the file. So is one holding a stdio
//   server's key the owner has replaced since. As each turn ends, before
//   `turn.ended` and before it stops running, entries another writer appended while it ran give a `warning` notice
//   (`addNotice`); a look that fails (Pi gone) goes to stderr and never holds the turn's end. Nothing is ever
//   rewritten, so no entry of either writer is lost
// - Performance records (`perf`): each turn sent gives one `prompt_sent`, from `runTurn` until Pi took the prompt or the
//   turn ended without; a process started for it is part of that time
// - A session's `LiveSession` (Pi process, kept conversation, active turn) is held only while its process lives; the
//   transcript and turn results are read from it while a turn runs, from the file otherwise (so another writer's
//   entries show at once), through `sessionFiles`, the cache of parsed files every group reads stored entries from
// - Each Pi process gets its own access to the MCP servers with a sign-in (`connectorRelay.ts`), closed once it is gone
// - Hooks for operation groups: `runTurn` (a turn with a key the group chose), `cancelTurnStart`, `runningTurnOf`,
//   `onTurnStarting` (called synchronously as a turn is handed to its Pi process),
//   `liveSessionOf` (the running Pi process, if any), `liveSessionOfRunningTurn` (the running turn's, waited for while
//   the turn starts it), `liveSessionStarted` (starting one, under the writer lock),
//   `liveSessionHoldingFile` (the same, restarted first when behind the file),
//   `onTurnEnded` (called synchronously as a turn stops running, so a group can start the next one before the session
//   reads idle), `onLiveSessionStarted` (to `observe` a new Pi process's events), `withWriter`, `writeThroughPi`,
//   `announce` / `announceSession`, `sessionFileAdded` (a session file a group wrote), `conversationOf` (live or
//   stored; a stored one is built once per parsed file and shared by its readers, who must not feed it), `setupOf` / `storeSetup` (the stored setup), `sessionOnDisk` (one session's catalogue entry by id,
//   `not_found` when unknown), `sessionsOnDisk` (every session's catalogue entry, after one look for changed files)
// - `addTranscriptItems`: a group's items that are no entries of the session file (status lines, notices), appended
//   after the conversation's items before `transcript` pages, so one cursor pages over both. They are what the group
//   holds in the service's memory now: a service restart forgets them. `addNotice` is such an item kept here
// - `removeSession` (deleting a session, `sessionDeletion.ts`): ends its Pi process, removes its file (told to the
//   catalogue through `sessionFileRemoved`), its setup and launch directory, forgets its notices and tells the
//   `onSessionDeleted` listeners, so each group forgets what it keeps in memory for the session. The file goes
//   first, so a crash midway leaves unused state behind, never a session without its setup
// Idle close and crash recovery of the Pi processes are `lifecycle.ts`'s, built on these hooks.
import { mkdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { dirname, isAbsolute, join } from "node:path";

import {
  EngineError,
  type AgentDefinition,
  type Cursor,
  type ModelId,
  type Page,
  type SessionId,
  type SessionSummary,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
} from "harness-bridge";
import { record, type Outcome } from "perf";

import type { CatalogueEntry, SessionCatalogue } from "../catalogue";
import { piConnectorLogins } from "../connectorLogins";
import { PI_BARE_HARNESS, validatePiDefinition } from "../definition";
import { readFileUnlessMissing, writeFileByRename } from "../files";
import { decodeTurnId, encodeTurnId, newTurnKey } from "../ids";
import { isLaunchedSystemPrompt, sessionLaunchPaths } from "../launch";
import { markNewSession, readMarks } from "../marks";
import type { PiRecord } from "../piProcess";
import { activeBranch, type PiEntry } from "../sessionFile";
import { readConversation, transcriptPage, type Conversation } from "../transcriptItems";
import { TURN_LEFT_WITHOUT_END, type CreateSessionInput, type ListOptions } from "../wire/operations";
import { ConnectorRelay, type ConnectorSession } from "./connectorRelay";
import { isEntryAppend, LiveSession, type TurnListener, type TurnPrompt } from "./liveSession";
import type { ModelList } from "./models";
import type { ServiceApi } from "./server";
import { SessionFileCache } from "./sessionFiles";
import { writeStepHook } from "./stepHooks";
import { writeToolGate } from "./toolHooks";
import { pageOf } from "../../values";

/** The header `version` of the session files Pi 1.11 writes. */
export const SESSION_FORMAT_VERSION = 3;
const ENTRY_ID_LENGTH = 8;
/** What a summary names as model for a session file without any `model_change` (Pi writes one at every start). */
const NO_RECORDED_MODEL = "" as ModelId;
/** How long a Pi may take to tell of outside writes; one that hangs must not keep its session from being deleted. */
const OUTSIDE_WRITE_ANSWER_LIMIT_MS = 5_000;
const TURN_CANCELLED: TurnResult = { status: "interrupted" };

/** A turn running in this service, from its `send` until it ended. */
export type RunningTurn = {
  key: string;
  id: TurnId;
  result: Promise<TurnResult>;
  /** Set by `TurnControl.interrupt` before it stops the turn: from then on it takes no injected context. */
  isInterruptRequested: boolean;
};

type NoticeItem = Extract<TranscriptItem, { type: "notice" }>;

type RunningTurnState = RunningTurn & {
  /** Ends the turn (`endRunningTurn`); later calls answer the first call's promise. */
  end(result: TurnResult): Promise<void>;
  /** Set once the turn is handed to its Pi process; before that a cancel ends it without reaching Pi. */
  hasReachedPi: boolean;
  /** Resolves once the turn's Pi process runs and holds the whole file; stays pending when the turn ends without one. */
  processStarted: ReturnType<typeof Promise.withResolvers<void>>;
  isCancelled: boolean;
  /** Records the way of the prompt to Pi (`prompt_sent`), ended by `outcome`; later calls do nothing. */
  recordPromptSent(outcome: Outcome): void;
};

export class Sessions {
  /** The parsed session files: how every operation group reads a stored session's entries. */
  readonly sessionFiles = new SessionFileCache();
  private readonly runningTurns = new Map<SessionId, RunningTurnState>();
  /** The results `awaitTurn` waits for: of each running turn, and of an ended one until its session is announced. */
  private readonly unresolvedResults = new Map<TurnId, Promise<TurnResult>>();
  private readonly liveSessions = new Map<SessionId, LiveSession>();
  /** Per live session, settles once its Pi is past its start-up: it answered its first request, or is gone. */
  private readonly startUpsDone = new WeakMap<LiveSession, Promise<unknown>>();
  /** Per live session, its Pi process's access to the servers with a sign-in. */
  private readonly connectorSessions = new WeakMap<LiveSession, ConnectorSession>();
  private readonly turnEndedListeners: ((id: SessionId) => void)[] = [];
  private readonly liveSessionListeners: ((live: LiveSession) => void)[] = [];
  private readonly transcriptItemProviders: ((id: SessionId) => readonly TranscriptItem[])[] = [];
  private readonly turnStartingListeners: ((id: SessionId, turn: RunningTurn, live: LiveSession) => void)[] = [];
  private readonly noticesBySession = new Map<SessionId, NoticeItem[]>();
  /** Keyed on the parsed entries the file cache answers, so each lives exactly as long as they do. */
  private readonly storedConversations = new WeakMap<readonly PiEntry[], Conversation>();
  private readonly sessionDeletedListeners: ((id: SessionId) => void)[] = [];
  private readonly connectorRelay: ConnectorRelay;

  constructor(
    private readonly api: ServiceApi,
    private readonly catalogue: SessionCatalogue,
    private readonly models: ModelList,
  ) {
    api.addBusyCheck(() => this.runningTurns.size > 0);
    this.connectorRelay = new ConnectorRelay(piConnectorLogins({ agentDir: api.agentDir }));
    api.onStop(() => this.closeAll());
    // After the Pi processes, which end their MCP sessions through it as they close.
    api.onStop(() => this.connectorRelay.close());
    this.addTranscriptItems((id) => this.noticesBySession.get(id) ?? []);
  }

  async createSession(input: CreateSessionInput): Promise<SessionSummary> {
    if (input.harness !== PI_BARE_HARNESS) {
      throw new EngineError("invalid_input", `The Pi engine has no harness ${input.harness}; it offers ${PI_BARE_HARNESS}`);
    }
    await requireWorkspace(input.workspace);
    await validatePiDefinition(input.agent);
    const model = await this.models.find(input.model);
    if (input.thinking !== undefined && !model.thinkingLevels.includes(input.thinking)) {
      throw new EngineError("invalid_input", `Model ${model.id} has no thinking level ${input.thinking}`);
    }

    const id = crypto.randomUUID() as SessionId;
    const createdAt = new Date().toISOString();
    const file = await defaultSessionFile(this.catalogue.sessionsDirectory, input.workspace, createdAt, id);
    await this.api.withSessionWriter({ id, file, workspace: input.workspace, createdAt }, async () => {
      await writeSetup(this.api.stateDir, id, input.agent);
      if (input.toolGate !== undefined) await writeToolGate(this.api.stateDir, id, input.toolGate);
      if (input.hasStepHook === true) await writeStepHook(this.api.stateDir, id);
      await mkdir(dirname(file), { recursive: true });
      await markNewSession(this.api.stateDir, id, input.visibility);
      await writeFile(file, newSessionFileContent(id, createdAt, input), { flag: "wx" });
    });
    return this.sessionFileAdded(file);
  }

  /** Tells the catalogue of the session file the service just wrote and announces its session; answers its summary. */
  async sessionFileAdded(file: string): Promise<SessionSummary> {
    const entry = await this.catalogue.fileAdded(file);
    if (entry === null) throw new Error(`The catalogue does not take the new session file ${file}`);
    return this.announce(entry);
  }

  async getSession(id: SessionId): Promise<SessionSummary> {
    const entry = await this.catalogue.get(id);
    return this.summaryOf(entry, await readMarks(this.api.stateDir));
  }

  /** Tells the catalogue that the service removed the session file `file`. */
  sessionFileRemoved(file: string): Promise<void> {
    return this.catalogue.fileRemoved(file);
  }

  async list(options: ListOptions = {}): Promise<Page<SessionSummary>> {
    const entries = await this.catalogue.list();
    // After the look: a hidden session is marked before its file exists, so every one the look found is marked by now.
    const marksOf = await readMarks(this.api.stateDir);
    const summaries = entries.map((entry) => this.summaryOf(entry, marksOf));
    const matching = summaries.filter((summary) => isListed(summary, options));
    const newestFirst = matching.sort((left, right) => right.updatedAt.localeCompare(left.updatedAt));
    return pageOf(newestFirst, options);
  }

  async transcript(id: SessionId, options: { cursor?: Cursor; limit?: number }): Promise<Page<TranscriptItem>> {
    const conversation = await this.conversationOf(id);
    const providedItems = this.transcriptItemProviders.flatMap((provider) => provider(id));
    return transcriptPage([...conversation.items, ...providedItems], options);
  }

  /** Starts a turn of `prompt` on the idle session `id`; answers once Pi accepted it. */
  async send(id: SessionId, prompt: TurnPrompt): Promise<TurnId> {
    await this.catalogue.get(id);
    return this.runTurn(id, newTurnKey(), prompt);
  }

  /**
   * Starts the turn `key` of `prompt` on the idle session `id`; answers once Pi accepted it. Refuses `conflict` /
   * `running` in the synchronous step that records the turn as running. A turn that cannot start ends failed.
   * `isStillWanted` is asked under the writer lock, right before the marker: when it answers `false` the turn ends as a
   * cancelled one.
   */
  runTurn(
    id: SessionId,
    key: string,
    prompt: TurnPrompt,
    isStillWanted: () => Promise<boolean> = async () => true,
  ): Promise<TurnId> {
    if (this.runningTurns.has(id)) {
      const refusal = new EngineError("conflict", `Session ${id} is running a turn`, undefined, undefined, "running");
      return Promise.reject(refusal);
    }
    const turn = this.recordRunningTurn(id, key);
    const accepted = Promise.withResolvers<void>();
    this.runTurnInPi(id, turn, prompt, accepted, isStillWanted).catch(async (error: unknown) => {
      const message = error instanceof Error ? error.message : String(error);
      await turn.end({ status: "failed", reason: "error", message });
      accepted.reject(error);
    });
    return accepted.promise.then(
      () => {
        // Without effect when Pi took the prompt: only a turn cancelled or stopped before is still unrecorded
        turn.recordPromptSent("cancelled");
        return turn.id;
      },
      (error: unknown) => {
        const isRefused = error instanceof EngineError && error.code !== "unavailable";
        turn.recordPromptSent(isRefused ? "refused" : "error");
        if (error instanceof EngineError) throw error;
        const reason = error instanceof Error ? error.message : String(error);
        throw new EngineError("unavailable", `The turn of session ${id} could not start: ${reason}`);
      },
    );
  }

  /** Runs `turn` in the session's Pi process under the writer lock; `accepted` settles once Pi took its prompt. */
  private async runTurnInPi(
    id: SessionId,
    turn: RunningTurnState,
    prompt: TurnPrompt,
    accepted: ReturnType<typeof Promise.withResolvers<void>>,
    isStillWanted: () => Promise<boolean>,
  ): Promise<void> {
    await this.writeThroughPi(id, async (live) => {
      turn.processStarted.resolve();
      const isWanted = await isStillWanted();
      if (turn.isCancelled || !isWanted) {
        await turn.end(TURN_CANCELLED);
        accepted.resolve();
        return;
      }
      turn.hasReachedPi = true;
      for (const listener of this.turnStartingListeners) listener(id, turn, live);
      const { result } = await this.startTurnInPi(live, turn, prompt);
      accepted.resolve();
      await result;
    });
  }

  /** Hands `turn` to its Pi process; a start Pi refuses rejects once the live session ended the turn failed. */
  private async startTurnInPi(
    live: LiveSession,
    turn: RunningTurnState,
    prompt: TurnPrompt,
  ): Promise<{ result: Promise<TurnResult> }> {
    try {
      return await live.startTurn(turn.key, prompt, this.listenerOf(live, turn));
    } catch (error) {
      // The live session ends the refused turn in event order; ending it here first would log its end after it.
      await live.inEventOrder(async () => {});
      throw error;
    }
  }

  private listenerOf(live: LiveSession, turn: RunningTurnState): TurnListener {
    return {
      promptTaken: () => turn.recordPromptSent("ok"),
      started: async () => void (await this.announceSession(live.id)),
      // Neither of the two rejects: the live session resolves the turn's end, which frees the writer lock, only after both.
      ending: () =>
        this.noticeOutsideEntries(live, turn.id).catch((error: unknown) => {
          console.error(`Pi session ${live.id}: outside entries after turn ${turn.id} could not be read:`, error);
        }),
      ended: (turnResult) => turn.end(turnResult),
    };
  }

  /** Records the run Pi started by itself as the running turn `key`; `null` while another turn is recorded. */
  private takeOwnTurn(live: LiveSession, key: string): TurnListener | null {
    if (this.runningTurns.has(live.id)) return null;
    const turn = this.recordRunningTurn(live.id, key);
    turn.processStarted.resolve();
    turn.hasReachedPi = true;
    for (const listener of this.turnStartingListeners) listener(live.id, turn, live);
    const runUnderWay = { id: live.id, file: live.file, isUnderWay: true } as const;
    this.api.withSessionWriter(runUnderWay, () => turn.result).catch((error: unknown) => {
      console.error(`Pi session ${live.id}: turn ${turn.id}, started by Pi, is not recorded as an own write:`, error);
    });
    return this.listenerOf(live, turn);
  }

  /** Records as an own write what `live`'s Pi appended outside a turn, told by `event`. */
  private recordIdleAppend(live: LiveSession, event: PiRecord): void {
    if (live.activeTurnKey !== null || !isEntryAppend(event)) return;
    const idleAppend = {
      id: live.id,
      file: live.file,
      isUnderWay: true,
      hasOutsideWrite: () => hasOutsideWrite(live),
    } as const;
    // Not awaited: the lock may be held by a turn start that waits for Pi's next events.
    this.api.withSessionWriter(idleAppend, () => {}).catch((error: unknown) => {
      console.error(`Pi session ${live.id}: what its idle Pi appended is not recorded as an own write:`, error);
    });
  }

  /**
   * The session's live session, restarted first when another writer appended to its file since its Pi loaded it or a
   * stdio server's key was replaced, started when none runs. Call it holding the writer lock with no turn running; `writeThroughPi` takes that lock itself.
   */
  async liveSessionHoldingFile(id: SessionId): Promise<LiveSession> {
    const live = this.liveSessionOf(id);
    if (live !== undefined) {
      await live.takeOutsideEntries();
      const hasReplacedKeys = await this.connectorSessions.get(live)?.hasReplacedKeys();
      if (live.isBehindFile || hasReplacedKeys) await live.close();
    }
    return this.liveSessionStarted(id);
  }

  /** Raises a notice when another writer appended to the file while the turn `turn` ran. */
  private async noticeOutsideEntries(live: LiveSession, turn: TurnId): Promise<void> {
    if (!live.isAlive) return;
    const outsideEntries = await live.takeOutsideEntries();
    if (outsideEntries.length === 0) return;
    const text =
      `Another writer appended ${outsideEntries.length} entries to this session's file while the turn ran; ` +
      "both writers' entries are kept, and the next turn starts from the file";
    this.addNotice(live.id, turn, "warning", text);
  }

  /** Adds a `notice` item of the service to the session: announced now, in `transcript` for the service's life. */
  addNotice(id: SessionId, turn: TurnId, level: NoticeItem["level"], text: string): void {
    const item: NoticeItem = {
      id: `notice:${crypto.randomUUID()}`,
      turn,
      at: new Date().toISOString(),
      type: "notice",
      origin: { kind: "harness" },
      level,
      text,
    };
    this.noticesBySession.set(id, [...(this.noticesBySession.get(id) ?? []), item]);
    this.api.appendEvent({ type: "item.added", session: id, at: item.at, item });
  }

  /** Calls `listener` synchronously as each turn is handed to its Pi process `live`, before its marker is sent. */
  onTurnStarting(listener: (id: SessionId, turn: RunningTurn, live: LiveSession) => void): void {
    this.turnStartingListeners.push(listener);
  }

  /**
   * Cancels the running turn of `id` when it has not reached its Pi process yet: it ends `interrupted` without a
   * marker or prompt. Answers whether it did; `false` means the turn is Pi's to stop.
   */
  cancelTurnStart(id: SessionId): boolean {
    const turn = this.runningTurns.get(id);
    if (turn === undefined || turn.hasReachedPi) return false;
    turn.isCancelled = true;
    return true;
  }

  /** Calls `listener` with the session of every turn that ended, right after it stopped running. */
  onTurnEnded(listener: (id: SessionId) => void): void {
    this.turnEndedListeners.push(listener);
  }

  /** Appends the items `provider` gives for a session after its conversation's items in every `transcript`. */
  addTranscriptItems(provider: (id: SessionId) => readonly TranscriptItem[]): void {
    this.transcriptItemProviders.push(provider);
  }

  /** Calls `listener` with every live session started from now on, before its first turn. */
  onLiveSessionStarted(listener: (live: LiveSession) => void): void {
    this.liveSessionListeners.push(listener);
  }

  async awaitTurn(turnId: TurnId): Promise<TurnResult> {
    const unresolvedResult = this.unresolvedResults.get(turnId);
    if (unresolvedResult !== undefined) return unresolvedResult;
    const { session, key } = decodeTurnId(turnId);
    const turn = (await this.conversationOf(session)).turns().find((candidate) => candidate.key === key);
    if (turn === undefined) throw new EngineError("not_found", `Unknown turn ${turnId}`);
    return turn.result ?? TURN_LEFT_WITHOUT_END;
  }

  /** The turn running in this service for `id`, if any. */
  runningTurnOf(id: SessionId): RunningTurn | undefined {
    return this.runningTurns.get(id);
  }

  /** The session's live Pi process and conversation, while its process runs. */
  liveSessionOf(id: SessionId): LiveSession | undefined {
    const live = this.liveSessions.get(id);
    return live?.isAlive === true ? live : undefined;
  }

  /**
   * The live session a running turn of `id` runs in: while the turn starts, answers once its Pi process holds the whole
   * file, since an older process may be replaced until then. `undefined` once no turn runs; the caller can then take
   * the writer lock.
   */
  async liveSessionOfRunningTurn(id: SessionId): Promise<LiveSession | undefined> {
    for (;;) {
      const turn = this.runningTurns.get(id);
      if (turn === undefined) return undefined;
      await Promise.race([turn.processStarted.promise, turn.result]);
      const live = this.liveSessionOf(id);
      const isStillRunning = this.runningTurns.get(id) === turn;
      if (isStillRunning && live !== undefined) return live;
      // The turn is ending, or its process is gone already: only the turn's end changes anything
      await turn.result;
    }
  }

  /** Runs `write` holding the session's writer lock: the one way an operation writes a session file. */
  withWriter<Result>(id: SessionId, write: () => Result | Promise<Result>): Promise<Result> {
    return this.api.withSessionWriter(id, write);
  }

  /**
   * Runs `write` on the idle session's Pi process as a turn start gets it: under the writer lock of the session on
   * disk (refused `conflict` / `open_elsewhere` while a Pi outside the service holds it, counted as the service's own
   * write after), the process restarted first when another writer appended to the file. The lock is held until a
   * process started here is past its start-up, however `write` ends.
   */
  async writeThroughPi<Result>(id: SessionId, write: (live: LiveSession) => Promise<Result>): Promise<Result> {
    const session = await this.catalogue.get(id);
    return this.api.withSessionWriter(session, async () => {
      const live = await this.liveSessionHoldingFile(id);
      try {
        return await write(live);
      } finally {
        await this.startUpsDone.get(live);
      }
    });
  }

  /** Appends `session.updated` with the session's summary as its file now reads; answers that summary. */
  async announce(entry: CatalogueEntry): Promise<SessionSummary> {
    const summary = this.summaryOf(entry, await readMarks(this.api.stateDir));
    this.api.appendEvent({ type: "session.updated", session: entry.id, at: new Date().toISOString(), summary });
    return summary;
  }

  /** Appends `session.updated` for `id` as its file now reads; answers its summary. */
  announceSession(id: SessionId): Promise<SessionSummary> {
    return this.catalogue.get(id).then((entry) => this.announce(entry));
  }

  /** The session's live session, starting its Pi process when none runs; call it holding the writer lock. */
  async liveSessionStarted(id: SessionId): Promise<LiveSession> {
    const live = this.liveSessionOf(id);
    if (live !== undefined) return live;
    const session = await this.catalogue.get(id);
    const setup = await this.setupOf(id);
    const connectors = this.connectorRelay.openSession();
    const started = await LiveSession.start(
      this.api,
      this.sessionFiles,
      session,
      setup,
      connectors,
      (own, key) => this.takeOwnTurn(own, key),
    ).catch((error: unknown) => {
      connectors.close();
      throw error;
    });
    this.liveSessions.set(id, started);
    this.connectorSessions.set(started, connectors);
    void started.exited.then(() => {
      connectors.close();
      // The next process of the session can be held here by now.
      if (this.liveSessions.get(id) === started) this.liveSessions.delete(id);
    });
    started.observe((event) => this.recordIdleAppend(started, event));
    for (const listener of this.liveSessionListeners) listener(started);
    // A Pi that ends during its start fails the requests of whoever started it, so nothing is reported here.
    this.startUpsDone.set(started, started.request({ type: "get_state" }).catch(() => {}));
    return started;
  }

  /** The session's conversation: its live one while a turn runs in its Pi process, else read from its file. */
  async conversationOf(id: SessionId): Promise<Conversation> {
    const live = this.liveSessionOf(id);
    if (live !== undefined && this.runningTurns.has(id)) return live.conversation;
    const session = await this.catalogue.get(id);
    const { entries } = await this.sessionFiles.read(session.file);
    const known = this.storedConversations.get(entries);
    if (known !== undefined) return known;
    const conversation = readConversation(id, activeBranch(entries));
    this.storedConversations.set(entries, conversation);
    return conversation;
  }

  /** The session's stored setup; `undefined` for a session never given one (started in a terminal). */
  setupOf(id: SessionId): Promise<AgentDefinition | undefined> {
    return readSetup(this.api.stateDir, id);
  }

  /** Stores `agent` as the session's setup, read at its next Pi process start. */
  storeSetup(id: SessionId, agent: AgentDefinition): Promise<void> {
    return writeSetup(this.api.stateDir, id, agent);
  }

  /** Whether the session's Pi process was last launched with `systemPrompt`. */
  isLaunchedSystemPrompt(id: SessionId, systemPrompt: string): Promise<boolean> {
    return isLaunchedSystemPrompt(this.api.stateDir, id, systemPrompt);
  }

  /** The session's facts on disk, as `ServiceApi.withSessionWriter` takes them; `not_found` when there is none. */
  sessionOnDisk(id: SessionId): Promise<CatalogueEntry> {
    return this.catalogue.get(id);
  }

  /**
   * Whether another writer wrote the session's file, as its Pi process tells, also during a turn: `undefined` when
   * none runs to ask, `false` when it does not answer in time.
   */
  async hasOutsideWriteToldByPi(id: SessionId): Promise<boolean | undefined> {
    const live = this.liveSessionOf(id);
    if (live === undefined) return undefined;
    const answer = live.hasOutsideWrite().catch((error: unknown) => {
      if (live.isAlive) throw error;
      return undefined;
    });
    return Promise.race([answer, Bun.sleep(OUTSIDE_WRITE_ANSWER_LIMIT_MS).then(() => false)]);
  }

  /** Every session's facts on disk (its file included), after one look for changed files. */
  sessionsOnDisk(): Promise<CatalogueEntry[]> {
    return this.catalogue.list();
  }

  /** Calls `listener` with every session `removeSession` removed, so a group forgets what it keeps for it. */
  onSessionDeleted(listener: (id: SessionId) => void): void {
    this.sessionDeletedListeners.push(listener);
  }

  /**
   * Removes the session and everything the service keeps for it but its marks and event log: ends its Pi process
   * (its exit taken), removes its file, setup and launch directory, then tells the `onSessionDeleted` listeners.
   * Call it holding the session's writer lock with no turn running.
   */
  async removeSession(session: CatalogueEntry): Promise<void> {
    const live = this.liveSessions.get(session.id);
    this.liveSessions.delete(session.id);
    if (live?.isAlive === true) {
      await live.close();
      await live.inEventOrder(async () => {});
    }
    await rm(session.file, { force: true });
    this.sessionFiles.forget(session.file);
    await this.sessionFileRemoved(session.file);
    await this.removeSetup(session.id);
    this.noticesBySession.delete(session.id);
    for (const listener of this.sessionDeletedListeners) listener(session.id);
  }

  /** Removes the stored setup and the launch directory built from it; a session without a setup has neither. */
  private async removeSetup(id: SessionId): Promise<void> {
    if ((await this.setupOf(id)) === undefined) return;
    const launchDirectory = dirname(sessionLaunchPaths(this.api.stateDir, id).agentDir);
    await rm(launchDirectory, { recursive: true, force: true });
    await rm(setupFile(this.api.stateDir, id), { force: true });
  }

  /** Records the turn `key` of `id` as running, in the step that checked none runs. */
  private recordRunningTurn(id: SessionId, key: string): RunningTurnState {
    const ended = Promise.withResolvers<TurnResult>();
    let ending: Promise<void> | undefined;
    const startedAt = performance.now();
    let isPromptSentRecorded = false;
    const turn: RunningTurnState = {
      key,
      id: encodeTurnId(id, key),
      result: ended.promise,
      isInterruptRequested: false,
      hasReachedPi: false,
      processStarted: Promise.withResolvers<void>(),
      isCancelled: false,
      recordPromptSent: (outcome) => {
        if (isPromptSentRecorded) return;
        isPromptSentRecorded = true;
        const ms = performance.now() - startedAt;
        record({ area: "session", name: "prompt_sent", ms, outcome, detail: { thread: id } });
      },
      end: (result) => (ending ??= this.endRunningTurn(id, turn, () => ended.resolve(result))),
    };
    this.runningTurns.set(id, turn);
    this.unresolvedResults.set(turn.id, turn.result);
    return turn;
  }

  /**
   * Stops `turn` running, telling the turn-ended listeners synchronously, announces the session, then calls
   * `resolveResult`: whoever awaits the turn hears of its end after its last event is logged.
   */
  private async endRunningTurn(id: SessionId, turn: RunningTurnState, resolveResult: () => void): Promise<void> {
    if (this.runningTurns.get(id) === turn) this.runningTurns.delete(id);
    for (const listener of this.turnEndedListeners) listener(id);
    try {
      await this.announceSession(id);
    } catch (error) {
      // The turn's waiters hear of its end all the same; only the summary is missing from the event log.
      console.error(`Pi session ${id}: the session after turn ${turn.id} could not be announced:`, error);
    } finally {
      this.unresolvedResults.delete(turn.id);
      resolveResult();
    }
  }

  private summaryOf(entry: CatalogueEntry, marksOf: Awaited<ReturnType<typeof readMarks>>): SessionSummary {
    const isRunning = this.runningTurns.has(entry.id);
    const hasFailed = entry.lastTurn === "failed" || entry.lastTurn === "unended";
    const parent = entry.parent === undefined ? {} : { parent: entry.parent };
    return {
      id: entry.id,
      harness: PI_BARE_HARNESS,
      model: entry.model ?? NO_RECORDED_MODEL,
      thinking: entry.thinking,
      workspace: entry.workspace,
      isReadOnly: entry.isReadOnly,
      title: entry.title,
      createdAt: entry.createdAt,
      updatedAt: entry.updatedAt,
      status: isRunning ? "running" : hasFailed ? "failed" : "idle",
      ...marksOf(entry.id),
      ...parent,
      harnessSessionId: entry.id,
    };
  }

  private async closeAll(): Promise<void> {
    await Promise.all([...this.liveSessions.values()].map((live) => live.close()));
  }
}

/** Whether another writer appended to the file of `live`'s session; a Pi that is gone cannot tell, so it counts. */
async function hasOutsideWrite(live: LiveSession): Promise<boolean> {
  if (!live.isAlive) return true;
  await live.takeOutsideEntries();
  return live.isBehindFile;
}

function isListed(summary: SessionSummary, options: ListOptions): boolean {
  const isInWorkspace = options.workspace === undefined || summary.workspace === options.workspace;
  const isArchiveMatch = options.archived === undefined || summary.archived === options.archived;
  const isPinMatch = options.pinned === undefined || summary.pinned === options.pinned;
  const isVisibilityMatch = options.visibility === undefined || summary.visibility === options.visibility;
  return isInWorkspace && isArchiveMatch && isPinMatch && isVisibilityMatch;
}

/** Rejects `invalid_input` unless `workspace` is the absolute path of a directory. */
export async function requireWorkspace(workspace: string): Promise<void> {
  const isDirectory = isAbsolute(workspace) && (await stat(workspace).then((stats) => stats.isDirectory(), () => false));
  if (!isDirectory) throw new EngineError("invalid_input", `The workspace ${workspace} is no absolute path of a directory`);
}

/**
 * Pi's default location: `<sessions>/--<folder, / \ : as ->--/<timestamp, : . as ->_<id>.jsonl`. The folder of a git
 * worktree's session is its main checkout, so Pi's own session list there shows it, also once the worktree is gone; Pi
 * still resumes it in the `cwd` of its header.
 */
async function defaultSessionFile(sessionsDirectory: string, workspace: string, createdAt: string, id: SessionId): Promise<string> {
  const folder = await mainCheckoutOf(workspace);
  const workspaceFolder = `--${folder.replace(/^\//, "").replace(/[/\\:]/g, "-")}--`;
  return join(sessionsDirectory, workspaceFolder, sessionFileName(createdAt, id));
}

/** The main checkout of the git worktree `workspace`, read from the `.git` file git writes there; any other folder is its own. */
async function mainCheckoutOf(workspace: string): Promise<string> {
  const gitFile = await readFile(join(workspace, ".git"), "utf8").catch(() => "");
  return /^gitdir: (\/.+)\/\.git\/worktrees\/[^/]+\s*$/.exec(gitFile)?.[1] ?? workspace;
}

/** Pi's name of a session file: `<timestamp, : . as ->_<id>.jsonl`. */
export function sessionFileName(createdAt: string, id: SessionId): string {
  return `${createdAt.replace(/[:.]/g, "-")}_${id}.jsonl`;
}

/** Pi's header and the change entries Pi itself writes when it starts a session, chained by `parentId`. */
function newSessionFileContent(id: SessionId, createdAt: string, input: CreateSessionInput): string {
  const separatorIndex = input.model.indexOf("/");
  const payloads: Record<string, unknown>[] = [
    { type: "model_change", provider: input.model.slice(0, separatorIndex), modelId: input.model.slice(separatorIndex + 1) },
    ...(input.thinking === undefined ? [] : [{ type: "thinking_level_change", thinkingLevel: input.thinking }]),
    ...(input.title === undefined ? [] : [{ type: "session_info", name: input.title }]),
  ];
  const header = { type: "session", version: SESSION_FORMAT_VERSION, id, timestamp: createdAt, cwd: input.workspace };
  const lines = [JSON.stringify(header)];
  let parentId: string | null = null;
  for (const { type, ...fields } of payloads) {
    const entryId = newEntryId();
    lines.push(JSON.stringify({ type, id: entryId, parentId, timestamp: createdAt, ...fields }));
    parentId = entryId;
  }
  return `${lines.join("\n")}\n`;
}

function newEntryId(): string {
  return crypto.randomUUID().replaceAll("-", "").slice(0, ENTRY_ID_LENGTH);
}

function setupFile(stateDir: string, id: SessionId): string {
  return join(stateDir, "setups", `${encodeURIComponent(id)}.json`);
}

/** Writes the setup by rename, so a Pi process start reads the old or the new one whole, never half of one. */
async function writeSetup(stateDir: string, id: SessionId, agent: AgentDefinition): Promise<void> {
  await writeFileByRename(setupFile(stateDir, id), JSON.stringify(agent));
}

/** The session's stored setup; `undefined` for a session never given one. */
async function readSetup(stateDir: string, id: SessionId): Promise<AgentDefinition | undefined> {
  const content = await readFileUnlessMissing(setupFile(stateDir, id));
  return content === undefined ? undefined : (JSON.parse(content) as AgentDefinition);
}

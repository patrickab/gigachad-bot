// The sessions of the Pi service: creates, lists and reads them, runs their turns, and holds the Pi processes that the
// operation groups work with.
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
import { readFileUnlessMissing, writeFileByRename } from "../../files";
import { decodeTurnId, encodeTurnId, newTurnKey } from "../ids";
import { providerAndModelId, sessionLaunchPaths } from "../launch";
import { markNewSession, readMarks } from "../marks";
import { PiRefusal, type PiRecord } from "../piProcess";
import { activeBranch, type PiEntry } from "../sessionFile";
import { readConversation, type Conversation } from "../transcriptItems";
import { TURN_LEFT_WITHOUT_END, type CreateSessionInput, type ListOptions } from "../wire/operations";
import { ConnectorRelay, type ConnectorSession } from "./connectorRelay";
import { isEntryAppend, LiveSession, type TurnListener, type TurnPrompt } from "./liveSession";
import { requireThinkingLevel, type ModelList } from "./models";
import { newEntryId } from "./recordedChange";
import type { ServiceApi } from "./server";
import { SessionFileCache } from "./sessionFiles";
import { writeStepHook } from "./stepHooks";
import { writeToolGate } from "./toolHooks";
import { errorText, pageOf } from "../../values";

/** The `version` Pi writes in a session file's header. */
export const SESSION_FORMAT_VERSION = 3;
/** The model in the summary of a session whose file records none. */
const NO_RECORDED_MODEL = "" as ModelId;
/** How long a Pi may take to tell of outside writes; one that hangs must not keep its session from being deleted. */
const OUTSIDE_WRITE_ANSWER_LIMIT_MS = 5_000;
const TURN_CANCELLED: TurnResult = { status: "interrupted" };

/** A turn running in this service, from its `send` until it ended. */
export type RunningTurn = {
  key: string;
  id: TurnId;
  result: Promise<TurnResult>;
  /** Set before the turn is stopped: from then on it takes no injected context. */
  isInterruptRequested: boolean;
};

type NoticeItem = Extract<TranscriptItem, { type: "notice" }>;

/** `isEndStored` answers once the write of the turn's end event is over; `true` for a turn that has none. */
type TurnEndedListener = (id: SessionId, turn: RunningTurn, isEndStored: Promise<boolean>) => void;

type RunningTurnState = RunningTurn & {
  /** Later calls answer the first call's promise. `isEndStored` is left out for a turn that ends without an end event. */
  end(result: TurnResult, isEndStored?: Promise<boolean>): Promise<void>;
  /** Until then a cancel ends the turn without Pi. */
  hasReachedPi: boolean;
  /** Resolves once the turn's Pi process holds the whole file; stays pending when the turn ends without one. */
  processStarted: ReturnType<typeof Promise.withResolvers<void>>;
  isCancelled: boolean;
  /** Records how long the prompt took to reach Pi; later calls do nothing. */
  recordPromptSent(outcome: Outcome): void;
};

export class Sessions {
  readonly sessionFiles = new SessionFileCache();
  private readonly runningTurns = new Map<SessionId, RunningTurnState>();
  /** Of each running turn, and of an ended one until its session is announced. */
  private readonly unresolvedResults = new Map<TurnId, Promise<TurnResult>>();
  private readonly liveSessions = new Map<SessionId, LiveSession>();
  /** Settles once the process answered its first request or is gone. */
  private readonly startUpsDone = new WeakMap<LiveSession, Promise<unknown>>();
  private readonly connectorSessions = new WeakMap<LiveSession, ConnectorSession>();
  private readonly turnEndedListeners: TurnEndedListener[] = [];
  private readonly liveSessionListeners: ((live: LiveSession) => void)[] = [];
  private readonly transcriptItemProviders: ((id: SessionId) => readonly TranscriptItem[])[] = [];
  private readonly turnStartingListeners: ((turn: RunningTurn, live: LiveSession) => Promise<void>)[] = [];
  private readonly noticesBySession = new Map<SessionId, NoticeItem[]>();
  /** Keyed on the entries `sessionFiles` answers, so each lives exactly as long as they do. */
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
    if (input.thinking !== undefined) requireThinkingLevel(model, input.thinking);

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

  /** Lists and announces the session of a new session file. */
  async sessionFileAdded(file: string): Promise<SessionSummary> {
    const entry = await this.catalogue.fileAdded(file);
    if (entry === null) throw new Error(`The catalogue does not take the new session file ${file}`);
    return this.announce(entry);
  }

  async getSession(id: SessionId): Promise<SessionSummary> {
    const entry = await this.catalogue.get(id);
    return this.summaryOf(entry, await readMarks(this.api.stateDir));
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
    return pageOf([...conversation.items, ...providedItems], options);
  }

  /** Starts a turn on an idle session; resolves once Pi accepted the prompt. */
  async send(id: SessionId, prompt: TurnPrompt): Promise<TurnId> {
    await this.catalogue.get(id);
    return this.runTurn(id, newTurnKey(), prompt);
  }

  /**
   * Starts the turn `key`; resolves once Pi accepted the prompt. Rejects `conflict` / `running` while another turn runs.
   * A turn that cannot start ends failed; one that `isStillWanted` turns down right before it reaches Pi ends interrupted.
   */
  runTurn(
    id: SessionId,
    key: string,
    prompt: TurnPrompt,
    isStillWanted: () => Promise<boolean> = async () => true,
  ): Promise<TurnId> {
    // No await between this check and the record: two sends at once would both pass.
    if (this.runningTurns.has(id)) return Promise.reject(runningTurnRefusal(id));
    const turn = this.recordRunningTurn(id, key);
    const accepted = Promise.withResolvers<void>();
    this.runTurnInPi(id, turn, prompt, accepted, isStillWanted).catch(async (error: unknown) => {
      await turn.end({ status: "failed", reason: "error", message: errorText(error) });
      accepted.reject(error);
    });
    return accepted.promise.then(
      () => {
        // Without effect when Pi took the prompt: only a turn cancelled or stopped before is still unrecorded.
        turn.recordPromptSent("cancelled");
        return turn.id;
      },
      (error: unknown) => {
        const isRefused = error instanceof EngineError && error.code !== "unavailable";
        turn.recordPromptSent(isRefused ? "refused" : "error");
        if (error instanceof EngineError) throw error;
        throw new EngineError("unavailable", `The turn of session ${id} could not start: ${errorText(error)}`);
      },
    );
  }

  /** Resolves once the turn ended; `accepted` resolves once Pi took the prompt or the turn was cancelled. */
  private async runTurnInPi(
    id: SessionId,
    turn: RunningTurnState,
    prompt: TurnPrompt,
    accepted: ReturnType<typeof Promise.withResolvers<void>>,
    isStillWanted: () => Promise<boolean>,
  ): Promise<void> {
    await this.writeThroughPi(id, async (live) => {
      turn.processStarted.resolve();
      // Before the last look for a cancel: one that comes while the listeners work still ends the turn without Pi
      await this.tellTurnStarting(turn, live);
      const isWanted = await isStillWanted();
      if (turn.isCancelled || !isWanted) {
        await turn.end(TURN_CANCELLED);
        accepted.resolve();
        return;
      }
      turn.hasReachedPi = true;
      const { result } = await this.startTurnInPi(live, turn, prompt);
      accepted.resolve();
      await result;
    });
  }

  /** Rejects a start Pi refused only once the turn ended failed. */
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
      if (!(error instanceof PiRefusal)) throw error;
      // Not `unavailable`, which tells a sender that the prompt may have arrived
      throw new EngineError("conflict", `The turn of session ${live.id} could not start: ${error.message}`);
    }
  }

  private listenerOf(live: LiveSession, turn: RunningTurnState): TurnListener {
    return {
      promptTaken: () => turn.recordPromptSent("ok"),
      started: async () => void (await this.announceSession(live.id)),
      // Neither may reject: the writer lock is freed only after both.
      ending: () =>
        this.noticeOutsideEntries(live, turn.id).catch((error: unknown) => {
          console.error(`Pi session ${live.id}: outside entries after turn ${turn.id} could not be read:`, error);
        }),
      ended: (turnResult, isEndStored) => turn.end(turnResult, isEndStored),
    };
  }

  /** Records a run Pi started by itself as the running turn `key`; `null` while another turn runs. */
  private takeOwnTurn(live: LiveSession, key: string): TurnListener | null {
    if (this.runningTurns.has(live.id)) return null;
    const turn = this.recordRunningTurn(live.id, key);
    turn.processStarted.resolve();
    turn.hasReachedPi = true;
    // Not awaited: Pi runs already
    this.tellTurnStarting(turn, live).catch((error: unknown) => {
      console.error(`Pi session ${live.id}: a step before turn ${turn.id}, started by Pi, failed:`, error);
    });
    const runUnderWay = { id: live.id, file: live.file, isUnderWay: true } as const;
    this.api.withSessionWriter(runUnderWay, () => turn.result).catch((error: unknown) => {
      console.error(`Pi session ${live.id}: turn ${turn.id}, started by Pi, is not recorded as an own write:`, error);
    });
    return this.listenerOf(live, turn);
  }

  /** Counts what an idle Pi appended by itself as the service's own write. */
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

  /** Starts the session's Pi process unless one runs that holds the whole file and the current keys of its servers. */
  private async startOrRestartPi(id: SessionId): Promise<LiveSession> {
    const live = this.liveSessionOf(id);
    if (live !== undefined) {
      await live.takeOutsideEntries();
      const hasReplacedKeys = await this.connectorSessions.get(live)?.hasReplacedKeys();
      if (live.isBehindFile || hasReplacedKeys) await live.close();
    }
    return this.startPiUnlessRunning(id);
  }

  private async noticeOutsideEntries(live: LiveSession, turn: TurnId): Promise<void> {
    if (!live.isAlive) return;
    const outsideEntries = await live.takeOutsideEntries();
    if (outsideEntries.length === 0) return;
    const text =
      `Another writer appended ${outsideEntries.length} entries to this session's file while the turn ran; ` +
      "both writers' entries are kept, and the next turn starts from the file";
    this.addNotice(live.id, turn, "warning", text);
  }

  /** Adds a notice to the session's transcript; a restart of the service forgets it. */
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

  /**
   * Calls `listener` before a turn's marker is sent to its Pi process; the turn waits for it, and fails when it rejects.
   * A run Pi started by itself does not wait. The turn can still be cancelled afterwards.
   */
  onTurnStarting(listener: (turn: RunningTurn, live: LiveSession) => Promise<void>): void {
    this.turnStartingListeners.push(listener);
  }

  private async tellTurnStarting(turn: RunningTurn, live: LiveSession): Promise<void> {
    await Promise.all(this.turnStartingListeners.map((listener) => listener(turn, live)));
  }

  /** Cancels the running turn unless it has reached its Pi process; answers whether it did. */
  cancelTurnStart(id: SessionId): boolean {
    const turn = this.runningTurns.get(id);
    if (turn === undefined || turn.hasReachedPi) return false;
    turn.isCancelled = true;
    return true;
  }

  /** Calls `listener` synchronously as a turn stops running, after its end event and before its session is announced. */
  onTurnEnded(listener: TurnEndedListener): void {
    this.turnEndedListeners.push(listener);
  }

  /** Shows the items of `provider` behind the conversation's in every `transcript`. */
  addTranscriptItems(provider: (id: SessionId) => readonly TranscriptItem[]): void {
    this.transcriptItemProviders.push(provider);
  }

  /** Calls `listener` with every Pi process started from now on, before its first turn. */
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

  runningTurnOf(id: SessionId): RunningTurn | undefined {
    return this.runningTurns.get(id);
  }

  /** Rejects `conflict` / `running` while a turn runs. */
  requireIdle(id: SessionId): void {
    if (this.runningTurns.has(id)) throw runningTurnRefusal(id);
  }

  /** `undefined` while no Pi process of the session runs. */
  liveSessionOf(id: SessionId): LiveSession | undefined {
    const live = this.liveSessions.get(id);
    return live?.isAlive === true ? live : undefined;
  }

  /**
   * The live session of the running turn; for a turn still starting, answers once its Pi process holds the whole file.
   * `undefined` once no turn runs.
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

  /**
   * Runs `write` on the idle session's Pi process under the writer lock, starting or restarting the process as needed.
   * Rejects `conflict` / `open_elsewhere` while a Pi outside the service holds the session.
   */
  async writeThroughPi<Result>(id: SessionId, write: (live: LiveSession) => Promise<Result>): Promise<Result> {
    const session = await this.catalogue.get(id);
    return this.api.withSessionWriter(session, () => this.writeThroughPiHoldingLock(id, write));
  }

  /** As `writeThroughPi`, for a caller that already holds the session's writer lock. */
  async writeThroughPiHoldingLock<Result>(id: SessionId, write: (live: LiveSession) => Promise<Result>): Promise<Result> {
    const live = await this.startOrRestartPi(id);
    try {
      return await write(live);
    } finally {
      // A starting Pi may append to the file: only under this lock that counts as the service's own write.
      await this.startUpsDone.get(live);
    }
  }

  /** Appends `session.updated`; answers the summary. */
  async announce(entry: CatalogueEntry): Promise<SessionSummary> {
    const summary = this.summaryOf(entry, await readMarks(this.api.stateDir));
    this.api.appendEvent({ type: "session.updated", session: entry.id, at: new Date().toISOString(), summary });
    return summary;
  }

  /** Appends `session.updated` as the session's file now reads; answers the summary. */
  announceSession(id: SessionId): Promise<SessionSummary> {
    return this.catalogue.get(id).then((entry) => this.announce(entry));
  }

  private async startPiUnlessRunning(id: SessionId): Promise<LiveSession> {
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

  /** The live conversation while a turn runs, else the stored one, which its readers share and must not change. */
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

  /** `undefined` for a session never given a setup, like one started in a terminal. */
  setupOf(id: SessionId): Promise<AgentDefinition | undefined> {
    return readSetup(this.api.stateDir, id);
  }

  /** The setup counts from the session's next Pi process on. */
  storeSetup(id: SessionId, agent: AgentDefinition): Promise<void> {
    return writeSetup(this.api.stateDir, id, agent);
  }

  /** Rejects `not_found` for an unknown session. */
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

  sessionsOnDisk(): Promise<CatalogueEntry[]> {
    return this.catalogue.list();
  }

  onSessionDeleted(listener: (id: SessionId) => void): void {
    this.sessionDeletedListeners.push(listener);
  }

  /**
   * Ends the session's Pi process and removes its file, setup and launch directory; marks and event log stay.
   * Call it holding the session's writer lock with no turn running.
   */
  async removeSession(session: CatalogueEntry): Promise<void> {
    const live = this.liveSessions.get(session.id);
    this.liveSessions.delete(session.id);
    if (live?.isAlive === true) {
      await live.close();
      await live.inEventOrder(async () => {});
    }
    // The file goes first: a crash midway then leaves unused state, never a session without its setup.
    await rm(session.file, { force: true });
    this.sessionFiles.forget(session.file);
    await this.catalogue.fileRemoved(session.file);
    await this.removeSetup(session.id);
    this.noticesBySession.delete(session.id);
    for (const listener of this.sessionDeletedListeners) listener(session.id);
  }

  private async removeSetup(id: SessionId): Promise<void> {
    if ((await this.setupOf(id)) === undefined) return;
    const launchDirectory = dirname(sessionLaunchPaths(this.api.stateDir, id).agentDir);
    await rm(launchDirectory, { recursive: true, force: true });
    await rm(setupFile(this.api.stateDir, id), { force: true });
  }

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
      end: (result, isEndStored = Promise.resolve(true)) =>
        (ending ??= this.endRunningTurn(id, turn, isEndStored, () => ended.resolve(result))),
    };
    this.runningTurns.set(id, turn);
    this.unresolvedResults.set(turn.id, turn.result);
    return turn;
  }

  /** Resolves the turn's result last, so whoever awaits it finds the turn's last event logged. */
  private async endRunningTurn(
    id: SessionId,
    turn: RunningTurnState,
    isEndStored: Promise<boolean>,
    resolveResult: () => void,
  ): Promise<void> {
    if (this.runningTurns.get(id) === turn) this.runningTurns.delete(id);
    for (const listener of this.turnEndedListeners) listener(id, turn, isEndStored);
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
    const closings = [...this.liveSessions.values()].map(async (live) => {
      await live.close();
      // Until the end of a turn cut off by the close is logged
      await live.inEventOrder(async () => {});
    });
    await Promise.all(closings);
  }
}

/** Whether another writer appended to the file; a Pi that is gone cannot tell, so it counts. */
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
 * The path Pi itself would choose. A git worktree's session goes to the folder of its main checkout, so Pi lists it there
 * also once the worktree is gone.
 */
async function defaultSessionFile(sessionsDirectory: string, workspace: string, createdAt: string, id: SessionId): Promise<string> {
  const folder = await mainCheckoutOf(workspace);
  const workspaceFolder = `--${folder.replace(/^\//, "").replace(/[/\\:]/g, "-")}--`;
  return join(sessionsDirectory, workspaceFolder, sessionFileName(createdAt, id));
}

/** The main checkout of the git worktree `workspace`; any other folder is its own. */
async function mainCheckoutOf(workspace: string): Promise<string> {
  const gitFile = await readFile(join(workspace, ".git"), "utf8").catch(() => "");
  return /^gitdir: (\/.+)\/\.git\/worktrees\/[^/]+\s*$/.exec(gitFile)?.[1] ?? workspace;
}

export function sessionFileName(createdAt: string, id: SessionId): string {
  return `${createdAt.replace(/[:.]/g, "-")}_${id}.jsonl`;
}

/** The header and the entries Pi itself writes when it starts a session. */
function newSessionFileContent(id: SessionId, createdAt: string, input: CreateSessionInput): string {
  const payloads: Record<string, unknown>[] = [
    { type: "model_change", ...providerAndModelId(input.model) },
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

function runningTurnRefusal(id: SessionId): EngineError {
  return new EngineError("conflict", `Session ${id} is running a turn`, undefined, undefined, "running");
}

function setupFile(stateDir: string, id: SessionId): string {
  return join(stateDir, "setups", `${encodeURIComponent(id)}.json`);
}

async function writeSetup(stateDir: string, id: SessionId, agent: AgentDefinition): Promise<void> {
  await writeFileByRename(setupFile(stateDir, id), JSON.stringify(agent));
}

async function readSetup(stateDir: string, id: SessionId): Promise<AgentDefinition | undefined> {
  const content = await readFileUnlessMissing(setupFile(stateDir, id));
  return content === undefined ? undefined : (JSON.parse(content) as AgentDefinition);
}

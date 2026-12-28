// A session whose Pi process the service runs: the process, the session's parsed conversation kept while it lives,
// and the turn it is running.
// - Started from the session's file and stored setup through `launch.ts`, with the engine's extensions
//   (`piExtension.ts`, `shellDescriptionExtension.ts`) loaded; its conversation is read from the file's active branch once, then fed live. A rewind
//   record (`REWIND_RECORD_TYPE`) moved Pi's leaf: the conversation is read from the file's active branch anew, so
//   nothing of an abandoned turn stays in it (contract `pi-session-tree`)
// - Trap: Pi restores a file's model and thinking level only when its branch holds a message, else it takes its
//   defaults, so the recorded ones of a branch without one go into the launch
// - A session gated by `beforeTool` (its stored tool gate, `toolHooks.ts`) starts with the tool hook extension too and
//   keeps the gate as `toolGate`; the gate is read at every start, so a gated session's every process is gated
// - A turn: the turn marker command, then the prompt, its images inline as Pi takes them (contract `pi-engine-seams`,
//   "Identity"). Pi's events are taken
//   one after another in stdout order: `entry_appended` and every `message_end` feed the conversation and announce
//   its items, equal to the stored items of the same ids; a custom message is fed as its stored entry (read with
//   `get_entries`), so its `at` is the entry's timestamp
// - A model request is announced (`model.request`) at the assistant message's `message_end`, after its items: its
//   stored entry is read with `get_entries` for the end time, so it equals what the file's reading gives
// - A Pi that is gone before it answers such a `get_entries` (also for a custom message or a compaction) costs
//   nothing: the entry is read from the file. An error of a Pi that still runs is logged. Observers get every event,
//   also one this session could not take
// - A compaction reaches no `entry_appended`: its `compaction_end` with a result feeds the stored `compaction` entry
//   (read with `get_entries`), so context tokens drop as the file's reading gives them
// - Live previews: Pi's RPC wire sends no message so far with `message_update`, only its delta by `contentIndex`
//   (Pi's `toJsonEvent`), so the streaming assistant message is rebuilt from its `message_start` message (whose
//   `timestamp` is the final message's, so previews carry the stored `at`) and each delta: text and thinking grow by
//   `delta`, a tool call starts with its id and name and its arguments grow as far as their JSON reads so far, each `*_end` replaces its block with Pi's
//   final content. Every `message_update` announces the items the rebuilt message gives (`Conversation.previewMessage`,
//   which commits nothing, so its `stopReason` and `usage` never reach the turn): an id's first announcement is
//   `item.added`, every change after it `item.updated`, its `message_end` too. A text or thinking block still empty
//   is not announced yet. Trap: a block a preview showed and the final message lacks (an interrupt may cut one off)
//   stays announced, since no event removes an item
// - Previews are coalesced, since the event log keeps every step of a growing item (one per token would grow it
//   quadratically): a preview with a new item is announced at once, else at most one per `PREVIEW_INTERVAL_MS`, the
//   latest held back and announced when the interval is over; `message_end` drops a held preview and always
//   announces the final items
// - The turn ends at `agent_settled` once `get_state` shows Pi idle with nothing pending (a process gone after it
//   continues nothing), with the result the conversation gives; a process that exits during a turn ends it
//   `TURN_LEFT_WITHOUT_END`. A prompt Pi answers with disposition `handled` (an extension command, or one an
//   extension's input handler took) starts no run and gets no `agent_settled`: the turn-handled record is appended
//   (`TURN_HANDLED_COMMAND`, still under the turn's writer lock), then the turn ends in event order once Pi is idle,
//   `TURN_HANDLED_WITHOUT_RUN` as the stored reading gives it
// - A stop always comes to an end (`stopWithinLimit`): a turn still running `ABORT_SETTLE_LIMIT_MS` after it was asked
//   to stop has its Pi process ended (`isEndedByStop`). The service then appends the turn-interrupted record itself
//   (`TURN_INTERRUPTED_TYPE`), so the file reads the turn as interrupted, and ends it so; the next turn starts a new
//   process from the file
// - Every turn ends in `endTurn`: the owner's `ending`, then `turn.ended` and the owner's `ended` in one synchronous
//   step, so no client sees the end of a turn that still counts as running
// - A run Pi started by itself opens with a marker the engine's extension wrote (`piExtension.ts`): with no turn active,
//   `takeOwnTurn` asks the owner for a listener and the run is a turn like any other
// - With no turn active, an event `isEntryAppend` accepts means Pi appended to the file by itself (an extension's quiet
//   message or entry); `sessions.ts` records it as an own write
// - Operation groups: `observe` hands them every Pi event after this session took it, `inEventOrder` runs a step of
//   theirs between two events (a steer is sent there, so it never races the settle check), `request` sends Pi a
//   command, `activeTurnKey` names the running turn, `abortTurn` stops it (also one whose prompt is still on its way),
//   inside `stopWithinLimit`
// - `send` writes Pi a record it answers with none (a dialog's `extension_ui_response`); `exited` resolves once the
//   process is gone, for whatever reason, once per process: a closed or crashed session's next process is a new
//   `LiveSession`. `onExit` listeners run in event order when the process is gone, before its active turn ends
//   `TURN_LEFT_WITHOUT_END`, so they still read `activeTurnKey`
// - Outside entries (`takeOutsideEntries`): entries appended to the file since the last look that this Pi does not
//   hold (Pi's `get_entries`), so another writer's. Only the bytes appended since are read, up to their last complete
//   line; a file that shrank or had outside entries leaves the session `isBehindFile`: its Pi must be restarted
// - Performance records (`perf`): each model request of a turn, and once per turn the wait from the taken prompt to the
//   first model output (`takeFirstOutput`; `endTurn` for a turn that got none). Pi's events are taken under the trace of the
//   turn they belong to, since the process, whose output they are, was started by some earlier call
// Created and held by `sessions.ts`, which owns the writer lock, the running-turn bookkeeping and `session.updated`;
// `lifecycle.ts` closes idle processes and handles crashes through `onExit`.
import { stat } from "node:fs/promises";
import { isDeepStrictEqual } from "node:util";

// Not from the package's main entry: that loads the whole model library at every service start and client import.
import { parseStreamingJson } from "@earendil-works/pi-ai/utils/json-parse";

import type {
  AgentDefinition,
  ModelId,
  ModelRequest,
  ResourceUsage,
  SessionId,
  ThinkingLevel,
  TranscriptItem,
  TurnId,
  TurnResult,
} from "harness-bridge";
import { currentTrace, record, runWithTrace, type Outcome } from "perf";

import type { CatalogueEntry } from "../catalogue";
import { NEWLINE, readBytes } from "../files";
import { encodeTurnId } from "../ids";
import { buildPiLaunch, engineExtensionPaths } from "../launch";
import { REWIND_RECORD_TYPE, TURN_HANDLED_COMMAND, TURN_MARKER_COMMAND, TURN_REFUSED_COMMAND } from "../piExtension";
import { PiProcess, type PiRecord } from "../piProcess";
import {
  activeBranch,
  parseEntries,
  type PiAssistantMessage,
  type PiEntry,
  type PiImageBlock,
  type PiMessage,
  type PiToolCallBlock,
} from "../sessionFile";
import {
  Conversation,
  messageAt,
  readConversation,
  TURN_HANDLED_WITHOUT_RUN,
  TURN_INTERRUPTED_TYPE,
  TURN_MARKER_TYPE,
} from "../transcriptItems";
import { TURN_LEFT_WITHOUT_END, type ToolGate } from "../wire/operations";
import type { ConnectorSession } from "./connectorRelay";
import { appendToSessionFile } from "./recordedChange";
import type { ServiceApi } from "./server";
import type { SessionFileCache } from "./sessionFiles";
import { readToolGate } from "./toolHooks";

const TURN_SETTLED_WITHOUT_RESULT: TurnResult = {
  status: "failed",
  reason: "error",
  message: "The turn settled without a result",
};

/** What Pi did with a prompt (`data.disposition` of its response): `handled` started no run. */
export type PromptDisposition = "started" | "queued" | "handled";

/** What a user message gives Pi: its text and its images. `messageKey` goes into the turn's marker, never to the model. */
export type TurnPrompt = { text: string; images: PiImageBlock[]; messageKey?: string };

/** Pi's `prompt` command for `prompt`; a prompt without images carries no `images` field. */
export function piPromptCommand(prompt: TurnPrompt): PiRecord {
  const images = prompt.images.length === 0 ? {} : { images: prompt.images };
  return { type: "prompt", message: prompt.text, ...images };
}

/** What the owner of a running turn hears of it. */
export type TurnListener = {
  /** Pi took the turn's prompt; never called for a run Pi started by itself. */
  promptTaken(): void;
  /** The turn's marker is in the file and `turn.started` is announced. */
  started(): Promise<void>;
  /** The turn is over, `turn.ended` not announced yet; called once, and the end waits for it. */
  ending(): Promise<void>;
  /** `turn.ended` is announced; called once, in the same synchronous step, in which the owner stops the turn running. */
  ended(result: TurnResult): Promise<void>;
};

type ActiveTurn = {
  key: string;
  listener: TurnListener;
  ended: ReturnType<typeof Promise.withResolvers<TurnResult>>;
  isPromptAccepted: boolean;
  isAbortRequested: boolean;
  /** The performance trace of the call that started the turn. */
  trace?: string;
  /** Set while the turn waits for its first model output: when Pi took its prompt, by `performance.now()`. */
  awaitsOutputSince?: number;
  /** Set by the first stop: ends the Pi process unless the turn ends before. */
  stopDeadline?: ReturnType<typeof setTimeout>;
  isEndedByStop?: boolean;
};

type PiState = { isStreaming: boolean; isCompacting: boolean; pendingMessageCount: number };

/** How long a turn asked to stop may go on before its Pi process is ended. */
export const ABORT_SETTLE_LIMIT_MS = 30_000;

/** The shortest time between two previews of a streaming message that only change items already announced. */
export const PREVIEW_INTERVAL_MS = 250;

/** The rate at which a tool call's growing arguments are announced whole: the event log keeps every step. */
const ARGUMENT_PREVIEW_CHARS_PER_MS = 40;

type PiAssistantBlock = PiAssistantMessage["content"][number];

/** A `message_update`'s `assistantMessageEvent` as Pi's RPC wire sends it: one content block's change. */
type PiAssistantMessageEvent =
  | { type: "text_start" | "thinking_start"; contentIndex: number }
  | { type: "text_delta" | "thinking_delta" | "toolcall_delta"; contentIndex: number; delta: string }
  | { type: "text_end" | "thinking_end"; contentIndex: number; content: string }
  | { type: "toolcall_start"; contentIndex: number; id: string; toolName: string }
  | { type: "toolcall_end"; contentIndex: number; toolCall: PiToolCallBlock };

/** What an operation group hears of Pi's events; taken in order, the next event waits for it. */
export type PiEventObserver = (event: PiRecord) => void | Promise<void>;

/** A look at the session file for entries Pi does not hold; the last two fields are where the next look starts. */
type FileLook = {
  outsideEntries: PiEntry[];
  hasShrunk: boolean;
  fileBytesTaken: number;
  newestPiEntryId: string | null;
};

/** Whether the event tells of an entry Pi appended to the session file: every way it does so outside a prompt. */
export function isEntryAppend(event: PiRecord): boolean {
  if (event.type === "entry_appended") return true;
  if (event.type === "compaction_end") return event.result !== undefined;
  return event.type === "message_end" && (event.message as PiMessage).role === "custom";
}

export class LiveSession {
  private activeTurn: ActiveTurn | null = null;
  /** Pi's events in stdout order, each taken once the one before is done. */
  private eventsTaken: Promise<void> = Promise.resolve();
  private readonly observers: PiEventObserver[] = [];
  /** The assistant message streaming now, rebuilt from its `message_start` and deltas; `null` between messages. */
  private streamingMessage: PiAssistantMessage | null = null;
  /** The items announced of the message streaming now, by id, as last announced. */
  private readonly streamingItems = new Map<string, TranscriptItem>();
  /** When the streaming message's last preview was announced, in ms since the epoch; 0 before its first. */
  private lastPreviewAt = 0;
  /** The timer that announces the streaming message as it reads then; `null` when nothing is held back. */
  private heldPreview: ReturnType<typeof setTimeout> | null = null;
  /** The JSON so far of each tool call's arguments still streaming, by content index. */
  private readonly streamingArguments = new Map<number, string>();
  private readonly exitListeners: (() => void | Promise<void>)[] = [];
  /** Whether the file holds what this Pi does not: it must be restarted to continue the session. */
  private hasOutsideEntries = false;

  private constructor(
    readonly id: SessionId,
    readonly file: string,
    /** The session's working directory: its header's `cwd`. */
    readonly workspace: string,
    /** `undefined` for a session created without `beforeTool`. */
    readonly toolGate: ToolGate | undefined,
    private readonly api: ServiceApi,
    private readonly sessionFiles: SessionFileCache,
    private readonly piProcess: PiProcess,
    private keptConversation: Conversation,
    /** The newest entry id the service knows of; `get_entries` reads what came after it. */
    private lastEntryId: string | null,
    /** The file's bytes looked at so far: whole lines only. */
    private fileBytesTaken: number,
    /** The newest entry, in Pi's order, that this Pi holds and a look has read from the file; `null` for none. */
    private newestPiEntryId: string | null,
    /** Takes over the turn of a run Pi started by itself; `null` when the session's owner already runs a turn. */
    private readonly takeOwnTurn: (live: LiveSession, key: string) => TurnListener | null,
  ) {
    const underTurnTrace = (take: () => Promise<void>) => runWithTrace(this.activeTurn?.trace, take);
    piProcess.onEvent((event) => this.queueEvent(() => underTurnTrace(() => this.takeEvent(event))));
    void piProcess.exited.then(() => this.queueEvent(() => underTurnTrace(() => this.takeExit())));
  }

  /** Reads the session's conversation and starts its Pi process; rejects what `buildPiLaunch` rejects. */
  static async start(
    api: ServiceApi,
    sessionFiles: SessionFileCache,
    session: CatalogueEntry,
    setup: AgentDefinition | undefined,
    connectors: ConnectorSession,
    takeOwnTurn: (live: LiveSession, key: string) => TurnListener | null,
  ): Promise<LiveSession> {
    const { entries, wholeLineBytes } = await sessionFiles.read(session.file);
    const branch = activeBranch(entries);
    const toolGate = await readToolGate(api.stateDir, session.id);
    const engineExtensions = engineExtensionPaths(api.stateDir);
    const launch = await buildPiLaunch({
      sessionId: session.id,
      sessionFile: session.file,
      workspace: session.workspace,
      isReadOnly: session.isReadOnly,
      setup,
      userAgentDir: api.agentDir,
      stateDir: api.stateDir,
      piCommand: api.piCommand,
      extensions: [engineExtensions.shellDescription, engineExtensions.engine],
      toolGate,
      connectSignedInServer: connectors.connect,
      ...selectionPiWouldDrop(branch),
    });
    const piProcess = PiProcess.start(launch, session.id);
    const conversation = readConversation(session.id, branch);
    const newestEntryId = entries.at(-1)?.id ?? null;
    return new LiveSession(
      session.id,
      session.file,
      session.workspace,
      toolGate,
      api,
      sessionFiles,
      piProcess,
      conversation,
      branch.at(-1)?.id ?? null,
      wholeLineBytes,
      newestEntryId,
      takeOwnTurn,
    );
  }

  /** The conversation of the session's active branch as this Pi holds it. */
  get conversation(): Conversation {
    return this.keptConversation;
  }

  get isAlive(): boolean {
    return this.piProcess.isRunning;
  }

  /** The Pi process's id, the leader of its process group; `undefined` when it could not start. */
  get pid(): number | undefined {
    return this.piProcess.pid;
  }

  /** Whether the file holds entries this Pi does not, as of the last `takeOutsideEntries`. */
  get isBehindFile(): boolean {
    return this.hasOutsideEntries;
  }

  /** Calls `listener` once the process is gone, in event order, before its active turn ends. */
  onExit(listener: () => void | Promise<void>): void {
    this.exitListeners.push(listener);
  }

  /**
   * The entries appended to the file since the last look that this Pi does not hold: another writer's. Call it while
   * the process runs; Pi may append meanwhile.
   */
  async takeOutsideEntries(): Promise<PiEntry[]> {
    const look = await this.lookAtFile();
    this.fileBytesTaken = look.fileBytesTaken;
    this.newestPiEntryId = look.newestPiEntryId;
    if (look.hasShrunk || look.outsideEntries.length > 0) this.hasOutsideEntries = true;
    return look.outsideEntries;
  }

  /** Whether another writer wrote the file since this Pi loaded it; leaves the entries for `takeOutsideEntries`. */
  async hasOutsideWrite(): Promise<boolean> {
    const look = await this.lookAtFile();
    return this.hasOutsideEntries || look.hasShrunk || look.outsideEntries.length > 0;
  }

  /** What was appended to the file since the last taken look, and where the next look starts once this one is taken. */
  private async lookAtFile(): Promise<FileLook> {
    const { fileBytesTaken, newestPiEntryId } = this;
    const { size } = await stat(this.file);
    if (size <= fileBytesTaken) {
      return { outsideEntries: [], hasShrunk: size < fileBytesTaken, fileBytesTaken, newestPiEntryId };
    }
    // The file first, then Pi: every entry of Pi's in the bytes read is in Pi's answer.
    const appended = await readBytes(this.file, fileBytesTaken, size);
    const wholeLineBytes = appended.lastIndexOf(NEWLINE) + 1;
    const since = newestPiEntryId === null ? {} : { since: newestPiEntryId };
    const { entries: piEntries } = await this.request<{ entries: PiEntry[] }>({ type: "get_entries", ...since });
    const appendedEntries = parseEntries(appended.subarray(0, wholeLineBytes));
    // Not past what was read: a later look reads what Pi appended since, and must get those entries from Pi again.
    const appendedIds = new Set(appendedEntries.map((entry) => entry.id));
    const piEntryIds = new Set(piEntries.map((entry) => entry.id));
    return {
      outsideEntries: appendedEntries.filter((entry) => !piEntryIds.has(entry.id)),
      hasShrunk: false,
      fileBytesTaken: fileBytesTaken + wholeLineBytes,
      newestPiEntryId: piEntries.findLast((entry) => appendedIds.has(entry.id))?.id ?? newestPiEntryId,
    };
  }

  /** Resolves once the Pi process is gone. */
  get exited(): Promise<void> {
    return this.piProcess.exited.then(() => undefined);
  }

  /** Writes Pi one record it answers with no response; dropped once the process exited. */
  send(record: PiRecord): void {
    this.piProcess.send(record);
  }

  /** The key of the turn running in this process, `null` once it ended. */
  get activeTurnKey(): string | null {
    return this.activeTurn?.key ?? null;
  }

  /** Hands `observer` every later Pi event, in stdout order, after this session took it. */
  observe(observer: PiEventObserver): void {
    this.observers.push(observer);
  }

  /**
   * Runs `task` between two of Pi's events: no event is taken while it runs, so what it reads of the active turn
   * holds until it is done. A task must not wait for a later event.
   */
  inEventOrder<Result>(task: () => Promise<Result>): Promise<Result> {
    const done = Promise.withResolvers<Result>();
    this.queueEvent(() => task().then(done.resolve, done.reject));
    return done.promise;
  }

  /** Sends Pi one RPC command and answers its response's data. */
  request<Data = unknown>(command: PiRecord): Promise<Data> {
    return this.piProcess.request<Data>(command);
  }

  /**
   * Starts the turn of `key` with `prompt`; resolves once Pi accepted the prompt, with the turn's result to come.
   * A prompt Pi refuses after the marker ends the turn failed and rejects; one Pi handles without a run ends it.
   */
  async startTurn(key: string, prompt: TurnPrompt, listener: TurnListener): Promise<{ result: Promise<TurnResult> }> {
    const turn: ActiveTurn = {
      key,
      listener,
      ended: Promise.withResolvers<TurnResult>(),
      isPromptAccepted: false,
      isAbortRequested: false,
      trace: currentTrace(),
    };
    this.activeTurn = turn;
    try {
      const messageKey = prompt.messageKey === undefined ? "" : ` ${JSON.stringify(prompt.messageKey)}`;
      await this.request({ type: "prompt", message: `/${TURN_MARKER_COMMAND} ${key}${messageKey}` });
      const { disposition } = await this.request<{ disposition: PromptDisposition }>(piPromptCommand(prompt));
      turn.isPromptAccepted = true;
      listener.promptTaken();
      if (disposition !== "handled") turn.awaitsOutputSince = performance.now();
      if (disposition === "handled") await this.endHandledTurn(key);
      else if (turn.isAbortRequested) await this.request({ type: "abort" });
    } catch (error) {
      // A turn whose Pi a stop ended is no refused one: the process's exit ends it interrupted
      if (!turn.isEndedByStop) {
        const message = error instanceof Error ? error.message : String(error);
        // The refusal is the turn's result, also when Pi is gone and cannot take this
        await this.request({ type: "prompt", message: `/${TURN_REFUSED_COMMAND}` }).catch(() => undefined);
        this.queueEvent(() => this.endTurn({ status: "failed", reason: "error", message }));
        throw error;
      }
    }
    return { result: turn.ended.promise };
  }

  /** Records in the file that Pi handled the turn's prompt without a run, then ends the turn in event order. */
  private async endHandledTurn(key: string): Promise<void> {
    await this.request({ type: "prompt", message: `/${TURN_HANDLED_COMMAND} ${key}` });
    this.queueEvent(() => this.settle(TURN_HANDLED_WITHOUT_RUN));
  }

  /**
   * Aborts the active turn; answers once Pi is idle. A turn whose prompt Pi has not accepted yet is aborted right
   * after it does, since an abort before it would reach an idle Pi and the prompt would still run.
   */
  async abortTurn(): Promise<void> {
    const turn = this.activeTurn;
    if (turn === null) return;
    turn.isAbortRequested = true;
    if (turn.isPromptAccepted) await this.request({ type: "abort" });
  }

  /**
   * Runs `requestStop`, the requests that stop the active turn. A Pi that does not end the turn in time is ended,
   * which fails the requests it left unanswered; that failure is not rethrown.
   */
  async stopWithinLimit(requestStop: () => Promise<void>): Promise<void> {
    const turn = this.activeTurn;
    if (turn !== null) turn.stopDeadline ??= setTimeout(() => this.endByStop(turn), ABORT_SETTLE_LIMIT_MS);
    try {
      await requestStop();
    } catch (error) {
      if (!turn?.isEndedByStop) throw error;
    }
  }

  /** Whether the active turn's Pi process was ended because the turn did not stop. */
  get isEndedByStop(): boolean {
    return this.activeTurn?.isEndedByStop === true;
  }

  private endByStop(turn: ActiveTurn): void {
    if (!this.piProcess.isRunning) return;
    turn.isEndedByStop = true;
    console.error(`Pi session ${this.id}: the turn did not stop within ${ABORT_SETTLE_LIMIT_MS} ms; Pi is ended`);
    void this.close();
  }

  /** What the session's Pi process and all it started used; `null` once it exited. */
  resourceUsage(): ResourceUsage | null {
    return this.piProcess.resourceUsage();
  }

  close(): Promise<void> {
    this.dropHeldPreview();
    return this.piProcess.close();
  }

  private queueEvent(take: () => Promise<void>): void {
    this.eventsTaken = this.eventsTaken
      .then(take)
      .catch((error: unknown) => console.error(`Pi session ${this.id}: an event could not be taken:`, error));
  }

  private async takeExit(): Promise<void> {
    for (const listener of this.exitListeners) await listener();
    const turn = this.activeTurn;
    // A turn may have its answer already, e.g. while Pi was pruning after it: the session file reads it so too.
    if (!turn?.isEndedByStop) return this.endTurn(this.resultOf(turn) ?? TURN_LEFT_WITHOUT_END);
    const record = { type: "custom", customType: TURN_INTERRUPTED_TYPE, data: { turn: turn.key } };
    try {
      await appendToSessionFile(this.sessionFiles, this.file, [record]);
    } finally {
      await this.endTurn({ status: "interrupted" });
    }
  }

  private async takeEvent(event: PiRecord): Promise<void> {
    // Observers count what Pi sent, so they get it also when this session could not take it
    try {
      await this.takeOwnEvent(event);
    } finally {
      for (const observer of this.observers) await observer(event);
    }
  }

  private async takeOwnEvent(event: PiRecord): Promise<void> {
    switch (event.type) {
      case "entry_appended":
        return this.takeEntry(event.entry as PiEntry);
      case "message_start":
        return this.startStreamingMessage(event.message as PiMessage);
      case "message_end":
        return this.takeMessage(event.message as PiMessage);
      case "message_update":
        if (hasOutput(event.assistantMessageEvent as PiAssistantMessageEvent)) this.takeFirstOutput("ok");
        return this.takeMessageDelta(event.assistantMessageEvent as PiAssistantMessageEvent);
      case "compaction_end":
        return this.takeCompaction(event.result !== undefined);
      case "agent_settled":
        return this.settle(TURN_SETTLED_WITHOUT_RESULT);
    }
  }

  private async takeEntry(entry: PiEntry): Promise<void> {
    this.lastEntryId = entry.id;
    if (isRewindRecord(entry)) {
      this.keptConversation = await this.conversationOfFile();
      return;
    }
    this.announceItems(this.conversation.addEntry(entry));
    const markedTurn = markedTurnOf(entry);
    if (markedTurn === undefined) return;
    if (this.activeTurn === null) this.openOwnTurn(markedTurn);
    const turn = this.activeTurn;
    if (turn?.key !== markedTurn) return;
    this.appendEvent({ type: "turn.started", turn: encodeTurnId(this.id, turn.key) });
    await turn.listener.started();
  }

  /** Makes the run Pi started by itself behind the marker `key` the active turn, unless the owner refuses it. */
  private openOwnTurn(key: string): void {
    const listener = this.takeOwnTurn(this, key);
    if (listener === null) return;
    const ended = Promise.withResolvers<TurnResult>();
    this.activeTurn = { key, listener, ended, isPromptAccepted: true, isAbortRequested: false };
  }

  /** The conversation of the file's active branch as it reads now. */
  private async conversationOfFile(): Promise<Conversation> {
    const { entries } = await this.sessionFiles.read(this.file);
    return readConversation(this.id, activeBranch(entries));
  }

  private startStreamingMessage(message: PiMessage): void {
    this.streamingMessage = message.role === "assistant" ? { ...message, content: [...message.content] } : null;
    this.streamingArguments.clear();
  }

  /** Records the turn's wait for its first model output, ended by `outcome`; does nothing once it is recorded. */
  private takeFirstOutput(outcome: Outcome): void {
    const turn = this.activeTurn;
    if (turn?.awaitsOutputSince === undefined) return;
    const ms = performance.now() - turn.awaitsOutputSince;
    turn.awaitsOutputSince = undefined;
    record({ area: "model.session", name: "first_output", ms, outcome, trace: turn.trace, detail: { thread: this.id } });
  }

  private async takeMessage(message: PiMessage): Promise<void> {
    this.streamingMessage = null;
    this.dropHeldPreview();
    this.announceItems(await this.feedEndedMessage(message));
    this.streamingItems.clear();
    this.lastPreviewAt = 0;
    if (message.role === "assistant") await this.takeModelRequest(message);
  }

  /** Announces the request behind an assistant message that ended. */
  private async takeModelRequest(message: PiAssistantMessage): Promise<void> {
    const isItsEntry = (entry: PiEntry) =>
      entry.type === "message" && entry.message.role === "assistant" && entry.message.timestamp === message.timestamp;
    const entry = await this.nextStoredEntry(isItsEntry, "assistant message");
    const request = this.conversation.addModelRequest(message, entry.timestamp);
    if (request === undefined) return;
    this.appendEvent({ type: "model.request", request });
    recordModelRequest(request);
  }

  /** Feeds a message that ended to the conversation; answers its items. */
  private async feedEndedMessage(message: PiMessage): Promise<TranscriptItem[]> {
    if (message.role === "custom") {
      const { customType } = message;
      const isThisMessage = (entry: PiEntry) => entry.type === "custom_message" && entry.customType === customType;
      const entry = await this.nextStoredEntry(isThisMessage, `custom message ${customType}`);
      return this.conversation.addEntry(entry);
    }
    if (message.role === "system" || message.role === "bashExecution") return [];
    return this.conversation.addMessage(message, messageAt(message), null);
  }

  /** Applies one delta to the streaming assistant message and previews it. */
  private takeMessageDelta(event: PiAssistantMessageEvent): void {
    const message = this.streamingMessage;
    if (message === null) return;
    if (event.type === "toolcall_delta") return this.takeArgumentsDelta(event.contentIndex, event.delta);
    if (event.type === "toolcall_end") this.streamingArguments.delete(event.contentIndex);
    const block = blockAfter(message.content[event.contentIndex], event);
    if (block !== undefined) message.content[event.contentIndex] = block;
    this.previewMessage(message);
  }

  /** Adds to a tool call's arguments; they are parsed only when a preview is due. */
  private takeArgumentsDelta(contentIndex: number, delta: string): void {
    const json = (this.streamingArguments.get(contentIndex) ?? "") + delta;
    this.streamingArguments.set(contentIndex, json);
    const intervalMs = Math.max(PREVIEW_INTERVAL_MS, json.length / ARGUMENT_PREVIEW_CHARS_PER_MS);
    const sinceLastPreviewMs = Date.now() - this.lastPreviewAt;
    if (sinceLastPreviewMs >= intervalMs) this.announceStreamingMessage();
    else this.holdPreview(intervalMs - sinceLastPreviewMs);
  }

  /** The items of an assistant message still streaming, its tool calls' arguments as far as they read. */
  private previewItems(message: PiAssistantMessage): TranscriptItem[] {
    for (const [contentIndex, json] of this.streamingArguments) {
      const block = message.content[contentIndex];
      if (block?.type === "toolCall") message.content[contentIndex] = { ...block, arguments: parseStreamingJson(json) };
    }
    const preview = this.conversation.previewMessage(message, messageAt(message));
    return preview.filter((item) => !isEmptyTextItem(item));
  }

  /** Announces the items of an assistant message still streaming, at once or when the interval is over. */
  private previewMessage(message: PiAssistantMessage): void {
    const items = this.previewItems(message);
    const hasNewItem = items.some((item) => !this.streamingItems.has(item.id));
    const sinceLastPreviewMs = Date.now() - this.lastPreviewAt;
    if (hasNewItem || sinceLastPreviewMs >= PREVIEW_INTERVAL_MS) return this.announcePreview(items);
    this.holdPreview(PREVIEW_INTERVAL_MS - sinceLastPreviewMs);
  }

  private announcePreview(items: readonly TranscriptItem[]): void {
    this.dropHeldPreview();
    this.lastPreviewAt = Date.now();
    this.announceItems(items);
  }

  /** Announces the streaming message in event order after `delayMs`, unless a preview comes first. */
  private holdPreview(delayMs: number): void {
    this.heldPreview ??= setTimeout(
      () => this.queueEvent(async () => void (this.heldPreview !== null && this.announceStreamingMessage())),
      delayMs,
    );
  }

  private announceStreamingMessage(): void {
    if (this.streamingMessage !== null) this.announcePreview(this.previewItems(this.streamingMessage));
  }

  private dropHeldPreview(): void {
    if (this.heldPreview === null) return;
    clearTimeout(this.heldPreview);
    this.heldPreview = null;
  }

  /** Feeds the entry of a compaction that ended; a failed or aborted one (no result) appended none. */
  private async takeCompaction(hasResult: boolean): Promise<void> {
    if (!hasResult) return;
    const entry = await this.nextStoredEntry((candidate) => candidate.type === "compaction", "compaction");
    this.announceItems(this.conversation.addEntry(entry));
  }

  /** The first entry Pi appended since the last one taken that `isWanted` accepts; it becomes the last taken. */
  private async nextStoredEntry(isWanted: (entry: PiEntry) => boolean, description: string): Promise<PiEntry> {
    const entry = (await this.entriesAfterLastTaken()).find(isWanted);
    if (entry === undefined) throw new Error(`Pi stored no ${description} after entry ${this.lastEntryId}`);
    this.lastEntryId = entry.id;
    return entry;
  }

  /** The entries after the last one taken: Pi's, or the file's once the process is gone. */
  private async entriesAfterLastTaken(): Promise<PiEntry[]> {
    const since = this.lastEntryId === null ? {} : { since: this.lastEntryId };
    try {
      const { entries } = await this.request<{ entries: PiEntry[] }>({ type: "get_entries", ...since });
      return entries;
    } catch (error) {
      if (this.piProcess.isRunning) throw error;
    }
    const { entries } = await this.sessionFiles.read(this.file);
    const lastTakenIndex = entries.findIndex((entry) => entry.id === this.lastEntryId);
    return entries.slice(lastTakenIndex + 1);
  }

  /** Ends the active turn once Pi is idle, with the conversation's result, else `resultWithoutEnd`. */
  private async settle(resultWithoutEnd: TurnResult): Promise<void> {
    const turn = this.activeTurn;
    if (turn === null) return;
    if (!(await this.isPiIdle())) return;
    await this.endTurn(this.resultOf(turn) ?? resultWithoutEnd);
  }

  /** Whether Pi runs and holds nothing; a process that is gone continues nothing, so it counts as idle. */
  private async isPiIdle(): Promise<boolean> {
    if (!this.piProcess.isRunning) return true;
    try {
      const state = await this.request<PiState>({ type: "get_state" });
      return !state.isStreaming && !state.isCompacting && state.pendingMessageCount === 0;
    } catch (error) {
      if (this.piProcess.isRunning) throw error;
      return true;
    }
  }

  /** The turn's result as its messages tell it; `undefined` while they give it no end. */
  private resultOf(turn: ActiveTurn | null): TurnResult | undefined {
    return this.conversation.turns().find((candidate) => candidate.key === turn?.key)?.result;
  }

  private async endTurn(result: TurnResult): Promise<void> {
    const turn = this.activeTurn;
    if (turn === null) return;
    await turn.listener.ending();
    clearTimeout(turn.stopDeadline);
    if (result.status !== "completed") this.takeFirstOutput(result.status === "interrupted" ? "cancelled" : "error");
    this.activeTurn = null;
    // No await from here to `ended`: whoever sees `turn.ended` can send at once.
    this.appendEvent({ type: "turn.ended", turn: encodeTurnId(this.id, turn.key), result });
    await turn.listener.ended(result);
    turn.ended.resolve(result);
  }

  /** Announces each item: `item.added` when its id is new, `item.updated` when it changed since its preview. */
  private announceItems(items: readonly TranscriptItem[]): void {
    for (const item of items) {
      const announced = this.streamingItems.get(item.id);
      if (announced !== undefined && isDeepStrictEqual(announced, item)) continue;
      this.streamingItems.set(item.id, item);
      this.appendEvent({ type: announced === undefined ? "item.added" : "item.updated", item });
    }
  }

  private appendEvent(
    event:
      | { type: "item.added" | "item.updated"; item: TranscriptItem }
      | { type: "turn.started"; turn: TurnId }
      | { type: "turn.ended"; turn: TurnId; result: TurnResult }
      | { type: "model.request"; request: ModelRequest },
  ): void {
    this.api.appendEvent({ ...event, session: this.id, at: new Date().toISOString() });
  }
}

/** The recorded model and thinking level of a branch without messages; `{}` when Pi restores them itself. */
function selectionPiWouldDrop(branch: PiEntry[]): { model?: ModelId; thinking?: ThinkingLevel } {
  // Left to Pi where it can restore: it falls back for a model it no longer offers, `--model` does not.
  const isRestoredByPi = branch.some((entry) => entry.type === "message" || entry.type === "custom_message");
  if (isRestoredByPi) return {};
  const modelChange = branch.findLast((entry) => entry.type === "model_change") as
    | { provider: string; modelId: string }
    | undefined;
  const thinkingChange = branch.findLast((entry) => entry.type === "thinking_level_change") as
    | { thinkingLevel: ThinkingLevel }
    | undefined;
  return {
    model: modelChange && (`${modelChange.provider}/${modelChange.modelId}` as ModelId),
    thinking: thinkingChange?.thinkingLevel,
  };
}

/** The key of the turn that starts behind `entry`; `undefined` for an entry that is no turn marker. */
function markedTurnOf(entry: PiEntry): string | undefined {
  if (entry.type !== "custom" || entry.customType !== TURN_MARKER_TYPE) return undefined;
  const turn = (entry.data as { turn?: unknown } | undefined)?.turn;
  return typeof turn === "string" ? turn : undefined;
}

/** Whether `event` brings model output: a text or thinking block opens empty, and one cut off early also ends so. */
function hasOutput(event: PiAssistantMessageEvent): boolean {
  switch (event.type) {
    case "text_start":
    case "thinking_start":
      return false;
    case "text_end":
    case "thinking_end":
      return event.content !== "";
    default:
      return true;
  }
}

function recordModelRequest({ model, startedAt, endedAt, outcome }: ModelRequest): void {
  const outcomes: Partial<Record<ModelRequest["outcome"], Outcome>> = { failed: "error", interrupted: "cancelled" };
  const at = new Date(endedAt);
  record({ area: "model.request", name: model, ms: at.getTime() - Date.parse(startedAt), outcome: outcomes[outcome], at });
}

function isRewindRecord(entry: PiEntry): boolean {
  return entry.type === "custom" && entry.customType === REWIND_RECORD_TYPE;
}

/** A streaming message's block at `event.contentIndex` after `event`; a tool call's arguments grow in `takeArgumentsDelta`. */
function blockAfter(block: PiAssistantBlock | undefined, event: PiAssistantMessageEvent): PiAssistantBlock | undefined {
  switch (event.type) {
    case "text_start":
      return { type: "text", text: "" };
    case "text_delta":
      return { type: "text", text: (block?.type === "text" ? block.text : "") + event.delta };
    case "text_end":
      return { type: "text", text: event.content };
    case "thinking_start":
      return { type: "thinking", thinking: "" };
    case "thinking_delta":
      return { type: "thinking", thinking: (block?.type === "thinking" ? block.thinking : "") + event.delta };
    case "thinking_end":
      return { type: "thinking", thinking: event.content };
    case "toolcall_start":
      return { type: "toolCall", id: event.id, name: event.toolName, arguments: {} };
    case "toolcall_end":
      return event.toolCall;
    default:
      return block;
  }
}

/** A text or thinking block a streaming message opened before its first delta. */
function isEmptyTextItem(item: TranscriptItem): boolean {
  return (item.type === "assistant" || item.type === "reasoning") && item.text === "";
}

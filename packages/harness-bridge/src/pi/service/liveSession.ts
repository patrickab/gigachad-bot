// One session's Pi process with the conversation it holds: runs turns in it, and announces its items, live previews and
// turn ends.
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
import { NEWLINE, readBytes } from "../../files";
import { encodeTurnId } from "../ids";
import { buildPiLaunch, engineExtensionPaths } from "../launch";
import {
  REWIND_RECORD_TYPE,
  TURN_HANDLED_COMMAND,
  TURN_MARKER_COMMAND,
  TURN_MARKER_TYPE,
  TURN_REFUSED_COMMAND,
} from "../piExtension";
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
  readConversation,
  TURN_HANDLED_WITHOUT_RUN,
  TURN_INTERRUPTED_TYPE,
} from "../transcriptItems";
import { TURN_LEFT_WITHOUT_END, type ToolGate } from "../wire/operations";
import type { ConnectorSession } from "./connectorRelay";
import { appendToSessionFile } from "./recordedChange";
import type { ServiceApi } from "./server";
import type { SessionFileCache } from "./sessionFiles";
import { readToolGate } from "./toolHooks";
import { errorText } from "../../values";

const TURN_SETTLED_WITHOUT_RESULT: TurnResult = {
  status: "failed",
  reason: "error",
  message: "The turn settled without a result",
};

/** What Pi did with a prompt; `handled`: an extension took it, which may have started a run. */
export type PromptDisposition = "started" | "queued" | "handled";

/** `messageKey` goes into the turn's marker, never to the model. */
export type TurnPrompt = { text: string; images: PiImageBlock[]; messageKey?: string };

export function piPromptCommand(prompt: TurnPrompt): PiRecord {
  const images = prompt.images.length === 0 ? {} : { images: prompt.images };
  return { type: "prompt", message: prompt.text, ...images };
}

/** What the owner of a running turn hears of it. */
export type TurnListener = {
  /** Never called for a run Pi started by itself. */
  promptTaken(): void;
  /** The turn's marker is in the file and `turn.started` is announced. */
  started(): Promise<void>;
  /** Called once, before `turn.ended` is announced, which waits for it. */
  ending(): Promise<void>;
  /** Called once, synchronously with the announcement of `turn.ended`; `isEndStored` tells whether that is stored. */
  ended(result: TurnResult, isEndStored: Promise<boolean>): Promise<void>;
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

const DEFAULT_TURN_STOP_LIMIT_MS = 30_000;

/** The shortest time between two previews of a streaming message, unless one shows a new item. */
export const PREVIEW_INTERVAL_MS = 250;

/** Each preview repeats a tool call's arguments whole, so the longer they are, the rarer their previews. */
const ARGUMENT_PREVIEW_CHARS_PER_MS = 40;

/** `text` follows the first `offset` characters of an item's text. */
type TextGrowth = { offset: number; text: string };

type PiAssistantBlock = PiAssistantMessage["content"][number];

/** The change of one content block that a `message_update` carries. */
type PiAssistantMessageEvent =
  | { type: "text_start" | "thinking_start"; contentIndex: number }
  | { type: "text_delta" | "thinking_delta" | "toolcall_delta"; contentIndex: number; delta: string }
  | { type: "text_end" | "thinking_end"; contentIndex: number; content: string }
  | { type: "toolcall_start"; contentIndex: number; id: string; toolName: string }
  | { type: "toolcall_end"; contentIndex: number; toolCall: PiToolCallBlock };

/** Pi's next event waits until the observer is done. */
export type PiEventObserver = (event: PiRecord) => void | Promise<void>;

/** A look at the session file for entries Pi does not hold; the last two fields are where the next look starts. */
type FileLook = {
  outsideEntries: PiEntry[];
  hasShrunk: boolean;
  fileBytesTaken: number;
  newestPiEntryId: string | null;
};

/** Whether `event` tells of an entry Pi appended to the session file outside a prompt. */
export function isEntryAppend(event: PiRecord): boolean {
  if (event.type === "entry_appended") return true;
  if (event.type === "compaction_end") return event.result !== undefined;
  return event.type === "message_end" && (event.message as PiMessage).role === "custom";
}

export class LiveSession {
  private activeTurn: ActiveTurn | null = null;
  /** Settles once every event so far is taken. */
  private eventsTaken: Promise<void> = Promise.resolve();
  private readonly observers: PiEventObserver[] = [];
  /** Rebuilt from its `message_start` and the deltas, since Pi sends no whole message in between. */
  private streamingMessage: PiAssistantMessage | null = null;
  /** The items of the streaming message by id, as last announced. */
  private readonly streamingItems = new Map<string, TranscriptItem>();
  /** Those of the streaming message's items that are owed once more whole at its end, since a text was appended to them. */
  private readonly appendedItemIds = new Set<string>();
  /** In ms since the epoch; 0 before the streaming message's first preview. */
  private lastPreviewAt = 0;
  private heldPreview: ReturnType<typeof setTimeout> | null = null;
  /** The JSON so far of each tool call still streaming, by content index. */
  private readonly streamingArguments = new Map<number, string>();
  private readonly exitListeners: (() => void | Promise<void>)[] = [];
  private readonly turnStopLimitMs: number;
  private hasOutsideEntries = false;

  private constructor(
    readonly id: SessionId,
    readonly file: string,
    readonly workspace: string,
    /** `undefined` for a session created without `beforeTool`. */
    readonly toolGate: ToolGate | undefined,
    private readonly api: ServiceApi,
    private readonly sessionFiles: SessionFileCache,
    private readonly piProcess: PiProcess,
    private keptConversation: Conversation,
    /** The newest entry taken. */
    private lastEntryId: string | null,
    /** The file's bytes looked at for outside entries: whole lines only. */
    private fileBytesTaken: number,
    /** The newest entry, in Pi's order, that this Pi holds and a look has read from the file. */
    private newestPiEntryId: string | null,
    /** Takes over a run Pi started by itself; `null` while the owner runs another turn. */
    private readonly takeOwnTurn: (live: LiveSession, key: string) => TurnListener | null,
  ) {
    this.turnStopLimitMs = api.turnStopLimitMs ?? DEFAULT_TURN_STOP_LIMIT_MS;
    const underTurnTrace = (take: () => Promise<void>) => runWithTrace(this.activeTurn?.trace, take);
    piProcess.onEvent((event) => this.queueEvent(() => underTurnTrace(() => this.takeEvent(event))));
    void piProcess.exited.then(() => this.queueEvent(() => underTurnTrace(() => this.takeExit())));
  }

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
      leadingExtensions: [engineExtensions.shellDescription],
      extensions: [engineExtensions.engine],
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

  /** The session's active branch as this Pi holds it. */
  get conversation(): Conversation {
    return this.keptConversation;
  }

  get isAlive(): boolean {
    return this.piProcess.isRunning;
  }

  /** Also the id of its process group; `undefined` when the process could not start. */
  get pid(): number | undefined {
    return this.piProcess.pid;
  }

  /** Whether the file held entries this Pi does not at the last `takeOutsideEntries`: only a restart loads them. */
  get isBehindFile(): boolean {
    return this.hasOutsideEntries;
  }

  /** Calls `listener` in event order once the process is gone, before its active turn ends. */
  onExit(listener: () => void | Promise<void>): void {
    this.exitListeners.push(listener);
  }

  /** The entries another writer appended to the file since the last call. The process has to be running. */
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

  get exited(): Promise<void> {
    return this.piProcess.exited.then(() => undefined);
  }

  /** Writes Pi a record it answers with no response; dropped once the process exited. */
  send(record: PiRecord): void {
    this.piProcess.send(record);
  }

  get activeTurnKey(): string | null {
    return this.activeTurn?.key ?? null;
  }

  /** Hands `observer` every later Pi event in order, after this session took it. */
  observe(observer: PiEventObserver): void {
    this.observers.push(observer);
  }

  /** Runs `task` between two of Pi's events. No event is taken meanwhile, so `task` must not wait for one. */
  inEventOrder<Result>(task: () => Promise<Result>): Promise<Result> {
    const done = Promise.withResolvers<Result>();
    this.queueEvent(() => task().then(done.resolve, done.reject));
    return done.promise;
  }

  /** Sends Pi a command; answers its response's data. */
  request<Data = unknown>(command: PiRecord): Promise<Data> {
    return this.piProcess.request<Data>(command);
  }

  /**
   * Starts the turn `key`; resolves once Pi accepted the prompt, with the turn's result to come.
   * A prompt Pi refuses ends the turn failed and rejects.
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
      // Before an abort: the aborted run ends the turn, and only this record holds a keyed command's message
      if (disposition === "handled") await this.request({ type: "prompt", message: `/${TURN_HANDLED_COMMAND} ${key}` });
      // Also a handled prompt can have a run to abort: the command that injects a context starts one
      if (turn.isAbortRequested) {
        await this.request({ type: "abort" });
        await this.inEventOrder(async () => {});
      }
      if (disposition === "handled" && this.activeTurn === turn) {
        this.queueEvent(() => this.settle(TURN_HANDLED_WITHOUT_RUN));
      }
    } catch (error) {
      // A turn whose Pi a stop ended is no refused one: the process's exit ends it interrupted.
      if (!turn.isEndedByStop) {
        await this.closeRefusedTurnInPi(key);
        this.queueEvent(() => this.endTurn({ status: "failed", reason: "error", message: errorText(error) }));
        throw error;
      }
    }
    return { result: turn.ended.promise };
  }

  /** Tells Pi's extension that the marked turn starts no run; a failure is logged and never hides the refusal. */
  private async closeRefusedTurnInPi(key: string): Promise<void> {
    try {
      await this.request({ type: "prompt", message: `/${TURN_REFUSED_COMMAND}` });
    } catch (error) {
      if (this.isAlive) console.error(`Pi session ${this.id}: the refused turn ${key} could not be closed in Pi:`, error);
    }
  }

  /** Stops the active turn; resolves once Pi is idle, or at once when Pi has not accepted the prompt yet. */
  async abortTurn(): Promise<void> {
    const turn = this.activeTurn;
    if (turn === null) return;
    turn.isAbortRequested = true;
    // Before that an abort would reach an idle Pi and the prompt would still run: `startTurn` sends it then.
    if (turn.isPromptAccepted) await this.request({ type: "abort" });
  }

  /** Runs `requestStop`, which stops the active turn, and ends a Pi that takes too long; `requestStop` may fail then. */
  async stopWithinLimit(requestStop: () => Promise<void>): Promise<void> {
    const turn = this.activeTurn;
    if (turn !== null) turn.stopDeadline ??= setTimeout(() => this.endByStop(turn), this.turnStopLimitMs);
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
    console.error(`Pi session ${this.id}: the turn did not stop within ${this.turnStopLimitMs} ms; Pi is ended`);
    void this.close();
  }

  /** `null` once the process exited. */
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
    this.endStreamingMessage([]);
    for (const listener of this.exitListeners) await listener();
    const turn = this.activeTurn;
    // A turn may have its answer already, e.g. while Pi was pruning after it.
    if (!turn?.isEndedByStop) return this.endTurn(this.resultOf(turn) ?? TURN_LEFT_WITHOUT_END);
    const record = { type: "custom", customType: TURN_INTERRUPTED_TYPE, data: { turn: turn.key } };
    try {
      await appendToSessionFile(this.sessionFiles, this.file, [record]);
    } finally {
      await this.endTurn({ status: "interrupted" });
    }
  }

  private async takeEvent(event: PiRecord): Promise<void> {
    // Observers count what Pi sent, so they get it also when this session could not take it.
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

  /** Makes a run Pi started by itself the active turn, unless the owner refuses it. */
  private openOwnTurn(key: string): void {
    const listener = this.takeOwnTurn(this, key);
    if (listener === null) return;
    const ended = Promise.withResolvers<TurnResult>();
    this.activeTurn = { key, listener, ended, isPromptAccepted: true, isAbortRequested: false };
  }

  private async conversationOfFile(): Promise<Conversation> {
    const { entries } = await this.sessionFiles.read(this.file);
    return readConversation(this.id, activeBranch(entries));
  }

  private startStreamingMessage(message: PiMessage): void {
    this.streamingMessage = message.role === "assistant" ? { ...message, content: [...message.content] } : null;
    this.streamingArguments.clear();
  }

  /** Records how long the turn waited for its first model output; later calls do nothing. */
  private takeFirstOutput(outcome: Outcome): void {
    const turn = this.activeTurn;
    if (turn?.awaitsOutputSince === undefined) return;
    const ms = performance.now() - turn.awaitsOutputSince;
    turn.awaitsOutputSince = undefined;
    record({ area: "model.session", name: "first_output", ms, outcome, trace: turn.trace, detail: { thread: this.id } });
  }

  private async takeMessage(message: PiMessage): Promise<void> {
    this.endStreamingMessage(await this.feedEndedMessage(message));
    if (message.role === "assistant") await this.takeModelRequest(message);
  }

  /** Announces `finalItems` and whole what the message's end cut away; afterwards no item is unfinished. */
  private endStreamingMessage(finalItems: readonly TranscriptItem[]): void {
    this.streamingMessage = null;
    this.dropHeldPreview();
    const finalIds = new Set(finalItems.map((item) => item.id));
    const cutAwayItems = [...this.streamingItems.values()].filter((item) => !finalIds.has(item.id));
    for (const item of [...finalItems, ...cutAwayItems]) this.announceWhole(item, this.appendedItemIds.has(item.id));
    this.streamingItems.clear();
    this.appendedItemIds.clear();
    this.lastPreviewAt = 0;
    this.api.setUnfinishedItems(this.id, []);
  }

  private async takeModelRequest(message: PiAssistantMessage): Promise<void> {
    const isItsEntry = (entry: PiEntry) =>
      entry.type === "message" && entry.message.role === "assistant" && entry.message.timestamp === message.timestamp;
    const entry = await this.nextStoredEntry(isItsEntry, "assistant message");
    const request = this.conversation.addModelRequest(message, entry.timestamp);
    if (request === undefined) return;
    this.appendEvent({ type: "model.request", request });
    recordModelRequest(request);
  }

  private async feedEndedMessage(message: PiMessage): Promise<TranscriptItem[]> {
    if (message.role === "custom") {
      const { customType } = message;
      const isThisMessage = (entry: PiEntry) => entry.type === "custom_message" && entry.customType === customType;
      const entry = await this.nextStoredEntry(isThisMessage, `custom message ${customType}`);
      return this.conversation.addEntry(entry);
    }
    if (message.role === "system" || message.role === "bashExecution") return [];
    return this.conversation.addMessage(message, null);
  }

  private takeMessageDelta(event: PiAssistantMessageEvent): void {
    const message = this.streamingMessage;
    if (message === null) return;
    if (event.type === "toolcall_delta") return this.takeArgumentsDelta(event.contentIndex, event.delta);
    if (event.type === "toolcall_end") this.streamingArguments.delete(event.contentIndex);
    const block = blockAfter(message.content[event.contentIndex], event);
    if (block !== undefined) message.content[event.contentIndex] = block;
    this.previewMessage(message);
  }

  private takeArgumentsDelta(contentIndex: number, delta: string): void {
    const json = (this.streamingArguments.get(contentIndex) ?? "") + delta;
    this.streamingArguments.set(contentIndex, json);
    const intervalMs = Math.max(PREVIEW_INTERVAL_MS, json.length / ARGUMENT_PREVIEW_CHARS_PER_MS);
    const sinceLastPreviewMs = Date.now() - this.lastPreviewAt;
    if (sinceLastPreviewMs >= intervalMs) this.announceStreamingMessage();
    else this.holdPreview(intervalMs - sinceLastPreviewMs);
  }

  private previewItems(message: PiAssistantMessage): TranscriptItem[] {
    for (const [contentIndex, json] of this.streamingArguments) {
      const block = message.content[contentIndex];
      if (block?.type === "toolCall") message.content[contentIndex] = { ...block, arguments: parseStreamingJson(json) };
    }
    const preview = this.conversation.previewMessage(message);
    return preview.filter((item) => !isEmptyTextItem(item));
  }

  /** Announces the streaming message at once, or when the interval since its last preview is over. */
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
    for (const item of items) this.announceGrowth(item);
    this.api.setUnfinishedItems(this.id, items);
  }

  /** Announces only the added text of an item whose text grew, any other new or changed item whole. */
  private announceGrowth(item: TranscriptItem): void {
    const announced = this.streamingItems.get(item.id);
    const growth = announced === undefined ? null : textGrowth(announced, item);
    if (growth === null) return this.announceWhole(item);
    this.streamingItems.set(item.id, item);
    this.appendedItemIds.add(item.id);
    this.appendEvent({ type: "item.appended", itemId: item.id, ...growth });
  }

  /** Announces the streaming message after `delayMs`, unless a preview comes first. */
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

  private async takeCompaction(hasResult: boolean): Promise<void> {
    // A failed or aborted compaction appended no entry.
    if (!hasResult) return;
    const entry = await this.nextStoredEntry((candidate) => candidate.type === "compaction", "compaction");
    this.announceItems(this.conversation.addEntry(entry));
  }

  /** The first entry after the last one taken that `isWanted` accepts; it becomes the last taken. */
  private async nextStoredEntry(isWanted: (entry: PiEntry) => boolean, description: string): Promise<PiEntry> {
    const entry = (await this.entriesAfterLastTaken()).find(isWanted);
    if (entry === undefined) throw new Error(`Pi stored no ${description} after entry ${this.lastEntryId}`);
    this.lastEntryId = entry.id;
    return entry;
  }

  /** Pi's entries, or the file's once the process is gone. */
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

  /** Ends the active turn once Pi is idle; `resultWithoutEnd` counts when its messages give no result. */
  private async settle(resultWithoutEnd: TurnResult): Promise<void> {
    const turn = this.activeTurn;
    if (turn === null) return;
    if (!(await this.isPiIdle())) return;
    await this.endTurn(this.resultOf(turn) ?? resultWithoutEnd);
  }

  /** A process that is gone counts as idle. */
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

  /** `undefined` while the turn's messages give it no end. */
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
    const isEndStored = this.appendEvent({ type: "turn.ended", turn: encodeTurnId(this.id, turn.key), result });
    await turn.listener.ended(result, isEndStored);
    turn.ended.resolve(result);
  }

  /** Announces each item that is new or changed since its preview. */
  private announceItems(items: readonly TranscriptItem[]): void {
    for (const item of items) this.announceWhole(item);
  }

  /** Skips an item announced as it is, unless `isRepeatDue`. */
  private announceWhole(item: TranscriptItem, isRepeatDue = false): void {
    const announced = this.streamingItems.get(item.id);
    if (!isRepeatDue && isDeepStrictEqual(announced, item)) return;
    this.streamingItems.set(item.id, item);
    this.appendEvent({ type: announced === undefined ? "item.added" : "item.updated", item });
  }

  private appendEvent(
    event:
      | { type: "item.added" | "item.updated"; item: TranscriptItem }
      | ({ type: "item.appended"; itemId: TranscriptItem["id"] } & TextGrowth)
      | { type: "turn.started"; turn: TurnId }
      | { type: "turn.ended"; turn: TurnId; result: TurnResult }
      | { type: "model.request"; request: ModelRequest },
  ): Promise<boolean> {
    return this.api.appendEvent({ ...event, session: this.id, at: new Date().toISOString() });
  }
}

/** The recorded model and thinking level of a branch without messages, where Pi would start with its defaults. */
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

/** `undefined` for an entry that is no turn marker. */
function markedTurnOf(entry: PiEntry): string | undefined {
  if (entry.type !== "custom" || entry.customType !== TURN_MARKER_TYPE) return undefined;
  const turn = (entry.data as { turn?: unknown } | undefined)?.turn;
  return typeof turn === "string" ? turn : undefined;
}

/** Whether `event` brings model output: a text or thinking block opens empty and can end so. */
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

/** The block at `event.contentIndex` after `event`; a tool call's arguments stay as they are until it ends. */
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

type TextItem = Extract<TranscriptItem, { type: "assistant" | "reasoning" }>;

function isTextItem(item: TranscriptItem): item is TextItem {
  return item.type === "assistant" || item.type === "reasoning";
}

function isEmptyTextItem(item: TranscriptItem): boolean {
  return isTextItem(item) && item.text === "";
}

/** `null` unless `item` is `announced` with text added at its end. */
function textGrowth(announced: TranscriptItem, item: TranscriptItem): TextGrowth | null {
  if (!isTextItem(announced) || !isTextItem(item)) return null;
  const offset = announced.text.length;
  const hasGrown = item.text.length > offset && item.text.startsWith(announced.text);
  const isOnlyTextChanged = isDeepStrictEqual({ ...announced, text: item.text }, item);
  return hasGrown && isOnlyTextChanged ? { offset, text: item.text.slice(offset) } : null;
}

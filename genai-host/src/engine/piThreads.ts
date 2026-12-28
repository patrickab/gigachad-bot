/**
 * The Engine genai-host serves (contracts pi-only-engine, threads-store "What genai-host's engine serves from it"):
 * harness-bridge's Pi engine with the moved and frozen threads of the threads store, so every thread the app ever
 * showed keeps its id. Engine in, Engine out: the bridge, the tool server, the backend and the frontend see one
 * `Engine` and gigachad thread ids only.
 *
 * - Consumes: a connected Pi `Engine` (`connectPi`), the threads store (`threadsStore.ts`), written only by `rename`
 * - Provides: `PiThreadsEngine`, the bridge's default connection (`index.ts`)
 *
 * Thread directory, read from the store on first use and kept once it was read whole, so a later change to the store shows
 * after a restart of genai-host (the bridge keeps the engine it connected):
 * - A moved thread is served by its Pi session under its old id everywhere a session id appears, with the stored
 *   title until it is renamed; its summary keeps Pi's `harnessSessionId`, which is the Pi session id (how a caller learns it). The Pi
 *   session is never listed under its own id as well; once Pi no longer has it, calls answer Pi's `not_found`
 * - A frozen thread (one the frozen index lists, whatever its harness: also `pi-bare`) is listed, searched by title and read from the store (summary never running, transcript, images);
 *   live-state reads with an empty value answer it, every other call rejects `unsupported` in plain words. Its harness
 *   is answered after Pi's, with no capabilities and no models
 * - Every other Pi session is served under its own id
 *
 * Failures:
 * - Moved threads unreadable: every call rejects `unavailable` (ids cannot be told apart)
 * - Frozen threads unreadable: `list`, `search` and `harnesses` answer Pi's part; an id Pi does not know rejects the
 *   store's `unavailable`. While the frozen index is missing, every call on a Pi-native thread costs one extra
 *   `getSession` (`requirePiSession`), `send` and `events` included
 * - Either way the next call reads the store again; the same frozen failure is logged once, not per call
 *
 * Invariants:
 * - The store is only read, but for `rename`: it blanks a moved thread's stored title, so Pi's name shows from then on
 * - `list` merges Pi's whole listing with the frozen threads and pages them itself (newest first, ties by id), each
 *   thread once; every page costs a whole listing of Pi, so a call without a limit answers everything in one page
 * - `search` answers each thread once, Pi's matches first; its `sessions` are thread ids and restrict frozen threads too
 *
 * Accepted limit: run hooks reach Pi as given, their callbacks see Pi's session ids (genai-host registers none).
 */
import {
  EngineError,
  type AgentDefinition,
  type AttachedRunHooks,
  type BtwResult,
  type HandoffResult,
  type Capability,
  type Checkpoint,
  type CheckpointId,
  type ContextBreakdown,
  type ContextUsage,
  type Cursor,
  type DialogAnswer,
  type DialogRequest,
  type Engine,
  type EngineEvent,
  type Harness,
  type HarnessCommand,
  type ImageId,
  type InjectedContext,
  type InjectResult,
  type ModelId,
  type ModelRequest,
  type Page,
  type PendingMessage,
  type ResourceUsage,
  type SendOnceResult,
  type SearchMatch,
  type SessionId,
  type SessionSummary,
  type SessionVisibility,
  type ThinkingLevel,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
  type TurnUsage,
  type UserContent,
} from "harness-bridge";
import type { FrozenHarness, FrozenIndex, ThreadsStore } from "./threadsStore.ts";

export type PiThreadsOptions = { pi: Engine; store: ThreadsStore };

type ListOptions = NonNullable<Parameters<Engine["list"]>[0]>;
type SearchOptions = Parameters<Engine["search"]>[1];
type EventScope = Parameters<Engine["events"]>[0];

type ThreadDirectory = {
  piSessionOfThread: ReadonlyMap<string, SessionId>;
  threadOfPiSession: ReadonlyMap<string, SessionId>;
  /** The engine's own titles, shared by every directory it loads. */
  movedTitles: ReadonlyMap<string, string>;
  frozenThreads: ReadonlyMap<string, SessionSummary>;
  frozenHarnesses: FrozenHarness[];
  /** Why the frozen threads could not be read; undefined while they can. */
  frozenFailure: EngineError | undefined;
};

type Route = { engine: "pi"; session: SessionId; directory: ThreadDirectory } | { engine: "frozen"; thread: SessionSummary };

export class PiThreadsEngine implements Engine {
  readonly capabilities: ReadonlySet<Capability>;
  private readonly pi: Engine;
  private readonly store: ThreadsStore;
  /** Kept across directory loads, so a rename also reaches event streams opened with an earlier directory. */
  private readonly movedTitles = new Map<string, string>();
  private directoryLoad: Promise<ThreadDirectory> | undefined;
  private loggedFrozenFailure: string | undefined;

  constructor(options: PiThreadsOptions) {
    this.pi = options.pi;
    this.store = options.store;
    this.capabilities = options.pi.capabilities;
  }

  async harnesses(): Promise<Harness[]> {
    const [directory, piHarnesses] = await Promise.all([this.directory(), this.pi.harnesses()]);
    const piHarnessIds = new Set<string>(piHarnesses.map((harness) => harness.id));
    const frozenHarnesses = directory.frozenHarnesses
      .filter((harness) => !piHarnessIds.has(harness.id))
      .map(({ id, label }) => ({ id, label, capabilities: new Set<Capability>(), models: [] }));
    return [...piHarnesses, ...frozenHarnesses];
  }

  async createSession(input: Parameters<Engine["createSession"]>[0]): Promise<SessionSummary> {
    const directory = await this.directory();
    return threadSummary(directory, await this.pi.createSession(input));
  }

  attachHooks(id: SessionId, hooks: AttachedRunHooks): Promise<void> {
    return this.onPi(id, (session) => this.pi.attachHooks(session, hooks));
  }

  getSession(id: SessionId): Promise<SessionSummary> {
    return this.readable(
      id,
      async (session, directory) => threadSummary(directory, await this.pi.getSession(session)),
      async (thread) => thread,
    );
  }

  async list(opts: ListOptions = {}): Promise<Page<SessionSummary>> {
    const pageSize = pageSizeOf(opts.limit);
    const after = opts.cursor === undefined ? undefined : decodeListCursor(opts.cursor);
    const directory = await this.directory();
    const { workspace, archived, pinned, visibility } = opts;
    const piSessions = await allSessions((cursor) => this.pi.list({ workspace, archived, pinned, visibility, cursor }));
    const frozenThreads = [...directory.frozenThreads.values()].filter((thread) => isListed(thread, opts));
    const threadsById = new Map(piSessions.map((session) => threadSummary(directory, session)).map((thread) => [thread.id, thread]));
    for (const thread of frozenThreads) threadsById.set(thread.id, thread);
    const ordered = [...threadsById.values()].sort(newestFirst);
    const remaining = after === undefined ? ordered : ordered.filter((thread) => newestFirst(thread, after) > 0);
    const items = remaining.slice(0, pageSize);
    const lastItem = items.at(-1);
    const nextCursor = remaining.length > pageSize && lastItem !== undefined ? encodeListCursor(lastItem) : null;
    return { items, nextCursor };
  }

  async search(query: string, opts?: SearchOptions): Promise<SearchMatch[]> {
    const directory = await this.directory();
    const piOptions = opts?.sessions && { ...opts, sessions: opts.sessions.map((id) => piSessionOf(directory, id)) };
    const piMatches = (await this.pi.search(query, piOptions ?? opts)).map((match) => ({ ...match, session: threadOf(directory, match.session) }));
    const frozenMatches = frozenTitleMatches(directory, query, opts);
    const matchesBySession = new Map<string, SearchMatch>();
    for (const match of [...piMatches, ...frozenMatches]) if (!matchesBySession.has(match.session)) matchesBySession.set(match.session, match);
    return [...matchesBySession.values()].slice(0, opts?.limit);
  }

  archive(id: SessionId, archived: boolean): Promise<void> {
    return this.onPi(id, (session) => this.pi.archive(session, archived));
  }

  pin(id: SessionId, pinned: boolean): Promise<void> {
    return this.onPi(id, (session) => this.pi.pin(session, pinned));
  }

  setVisibility(id: SessionId, visibility: SessionVisibility): Promise<void> {
    return this.onPi(id, (session) => this.pi.setVisibility(session, visibility));
  }

  /** A moved thread loses its stored title, which would hide the name Pi records. */
  rename(id: SessionId, title: string): Promise<void> {
    return this.onPi(id, async (session) => {
      const storedTitle = this.movedTitles.get(id);
      if (!storedTitle) return this.pi.rename(session, title);
      // Before Pi renames: the event it sends is mapped with this title
      this.movedTitles.set(id, "");
      try {
        await this.pi.rename(session, title);
        await this.store.recordMovedThread(id, { piSession: session, title: "" });
      } catch (error) {
        // Also when only the store failed: a retry then blanks it again
        this.movedTitles.set(id, storedTitle);
        throw error;
      }
    });
  }

  send(id: SessionId, input: Parameters<Engine["send"]>[1]): Promise<TurnId> {
    return this.onPi(id, (session) => this.pi.send(session, input));
  }

  sendOnce(id: SessionId, input: Parameters<Engine["sendOnce"]>[1]): Promise<SendOnceResult> {
    return this.onPi(id, (session) => this.pi.sendOnce(session, input));
  }

  sentTurn(id: SessionId, key: string): Promise<TurnId | null> {
    return this.readable(id, (session) => this.pi.sentTurn(session, key), async () => null);
  }

  interrupt(id: SessionId): Promise<void> {
    return this.onPi(id, (session) => this.pi.interrupt(session));
  }

  async awaitTurn(turn: TurnId): Promise<TurnResult> {
    await this.directory();
    return this.pi.awaitTurn(turn);
  }

  /** A frozen thread's store holds no usage, so it rejects `unsupported` instead of answering zeros. */
  sessionUsage(id: SessionId): Promise<TurnUsage> {
    return this.onPi(id, (session) => this.pi.sessionUsage(session));
  }

  modelRequests(id: SessionId, opts?: { cursor?: Cursor; limit?: number }): Promise<Page<ModelRequest>> {
    return this.onPi(id, (session) => this.pi.modelRequests(session, opts));
  }

  resourceUsage(id: SessionId): Promise<ResourceUsage | null> {
    return this.onPi(id, (session) => this.pi.resourceUsage(session));
  }

  events(scope: EventScope, from?: Cursor): AsyncIterable<EngineEvent> {
    return deferredEvents(async () => {
      const directory = await this.directory();
      const toThread = (event: EngineEvent) => threadEvent(directory, event);
      if ("all" in scope) return { events: this.pi.events(scope, from), toThread };
      const route = await this.route(scope.session);
      if (route.engine === "frozen") return { events: noEvents(), toThread };
      return { events: this.pi.events({ session: route.session }, from), toThread };
    });
  }

  transcript(id: SessionId, opts?: { cursor?: Cursor; limit?: number }): Promise<Page<TranscriptItem>> {
    return this.readable(
      id,
      async (session, directory) => {
        const page = await this.pi.transcript(session, opts);
        return { ...page, items: page.items.map((item) => threadItem(directory, item)) };
      },
      async (thread) => storedTranscriptPage(await this.store.frozenTranscript(thread.id), opts),
    );
  }

  /** Pi's image, else a frozen thread's; neither having it answers Pi's `not_found`. */
  async image(id: ImageId): Promise<Uint8Array> {
    await this.directory();
    try {
      return await this.pi.image(id);
    } catch (error) {
      if (!hasCode(error, "not_found")) throw error;
      const frozenImage = await this.store.frozenImage(id);
      if (frozenImage === undefined) throw error;
      return frozenImage;
    }
  }

  contextUsage(id: SessionId): Promise<ContextUsage> {
    return this.onPi(id, (session) => this.pi.contextUsage(session));
  }

  checkpoints(id: SessionId): Promise<Checkpoint[]> {
    return this.readable(id, (session) => this.pi.checkpoints(session), async () => []);
  }

  rewind(id: SessionId, checkpoint: CheckpointId, opts?: { restoreFiles?: boolean }): Promise<void> {
    return this.onPi(id, (session) => this.pi.rewind(session, checkpoint, opts));
  }

  fork(id: SessionId, checkpoint?: CheckpointId, opts?: { visibility?: SessionVisibility }): Promise<SessionSummary> {
    return this.onPi(id, async (session, directory) => threadSummary(directory, await this.pi.fork(session, checkpoint, opts)));
  }

  setModel(id: SessionId, input: { model?: ModelId; thinking?: ThinkingLevel }): Promise<SessionSummary> {
    return this.onPi(id, async (session, directory) => threadSummary(directory, await this.pi.setModel(session, input)));
  }

  commands(id: SessionId): Promise<HarnessCommand[]> {
    return this.onPi(id, (session) => this.pi.commands(session));
  }

  runCommand(id: SessionId, input: { name: string; args?: string }): Promise<TurnId | null> {
    return this.onPi(id, (session) => this.pi.runCommand(session, input));
  }

  pendingDialogs(id: SessionId): Promise<DialogRequest[]> {
    return this.readable(
      id,
      async (session, directory) => (await this.pi.pendingDialogs(session)).map((request) => ({ ...request, session: threadOf(directory, request.session) })),
      async () => [],
    );
  }

  async answerDialog(requestId: string, answer: DialogAnswer): Promise<void> {
    await this.directory();
    return this.pi.answerDialog(requestId, answer);
  }

  deleteSession(id: SessionId): Promise<void> {
    return this.onPi(id, (session) => this.pi.deleteSession(session));
  }

  requireDeletable(id: SessionId): Promise<void> {
    return this.onPi(id, (session) => this.pi.requireDeletable(session));
  }

  pendingMessages(id: SessionId): Promise<PendingMessage[]> {
    return this.readable(id, (session) => this.pi.pendingMessages(session), async () => []);
  }

  takeBackPending(id: SessionId, message: string): Promise<UserContent[]> {
    return this.onPi(id, (session) => this.pi.takeBackPending(session, message));
  }

  steerPending(id: SessionId, message: string): Promise<void> {
    return this.onPi(id, (session) => this.pi.steerPending(session, message));
  }

  removeTurn(id: SessionId, turn: TurnId, opts?: { dryRun?: boolean; restoreFiles?: boolean }): Promise<TurnId[]> {
    return this.onPi(id, (session) => this.pi.removeTurn(session, turn, opts));
  }

  contextBreakdown(id: SessionId): Promise<ContextBreakdown> {
    return this.onPi(id, (session) => this.pi.contextBreakdown(session));
  }

  setAgent(id: SessionId, agent: AgentDefinition): Promise<void> {
    return this.onPi(id, (session) => this.pi.setAgent(session, agent));
  }

  moveSession(id: SessionId, workspace: string, opts?: { readOnly?: boolean }): Promise<SessionSummary> {
    return this.onPi(id, async (session, directory) => threadSummary(directory, await this.pi.moveSession(session, workspace, opts)));
  }

  injectContext(id: SessionId, input: InjectedContext): Promise<InjectResult> {
    return this.onPi(id, (session) => this.pi.injectContext(session, input));
  }

  btw(id: SessionId, input: Parameters<Engine["btw"]>[1]): Promise<BtwResult> {
    return this.onPi(id, (session) => this.pi.btw(session, input));
  }

  handoff(id: SessionId, input: Parameters<Engine["handoff"]>[1]): Promise<HandoffResult> {
    return this.onPi(id, (session) => this.pi.handoff(session, input));
  }

  close(): Promise<void> {
    return this.pi.close();
  }

  /** Whether `id` is a frozen thread: one that is never run, so its setup is never refreshed. */
  async isFrozen(id: SessionId): Promise<boolean> {
    return (await this.route(id)).engine === "frozen";
  }

  /** The thread directory, loaded once; one that failed, wholly or for the frozen threads, is loaded again on the next call. */
  private directory(): Promise<ThreadDirectory> {
    if (this.directoryLoad !== undefined) return this.directoryLoad;
    const load = loadDirectory(this.store, this.movedTitles);
    this.directoryLoad = load;
    const forgetLoad = () => {
      this.directoryLoad = undefined;
    };
    load.then(({ frozenFailure }) => {
      if (frozenFailure === undefined) return;
      forgetLoad();
      this.logFrozenFailure(frozenFailure);
    }, forgetLoad);
    return load;
  }

  /** Log why the frozen threads are left out, once per reason: every call reads them again while they fail. */
  private logFrozenFailure({ message }: EngineError): void {
    if (message === this.loggedFrozenFailure) return;
    this.loggedFrozenFailure = message;
    console.warn(`genai-host: serving Pi's threads without the frozen ones: ${message}`);
  }

  /** Where `id` is served; with the frozen threads unreadable, an id Pi does not know rejects their `unavailable`. */
  private async route(id: SessionId): Promise<Route> {
    const directory = await this.directory();
    const piSession = directory.piSessionOfThread.get(id);
    if (piSession !== undefined) return { engine: "pi", session: piSession, directory };
    const frozenThread = directory.frozenThreads.get(id);
    if (frozenThread !== undefined) return { engine: "frozen", thread: frozenThread };
    if (directory.frozenFailure !== undefined) await this.requirePiSession(id, directory.frozenFailure);
    return { engine: "pi", session: id, directory };
  }

  private async requirePiSession(id: SessionId, frozenFailure: EngineError): Promise<void> {
    try {
      await this.pi.getSession(id);
    } catch (error) {
      throw hasCode(error, "not_found") ? frozenFailure : error;
    }
  }

  /** A read: Pi's session of the thread, or `onFrozen` for a frozen thread. */
  private async readable<Result>(
    id: SessionId,
    onPi: (session: SessionId, directory: ThreadDirectory) => Promise<Result>,
    onFrozen: (thread: SessionSummary) => Promise<Result>,
  ): Promise<Result> {
    const route = await this.route(id);
    if (route.engine === "frozen") return onFrozen(route.thread);
    return onPi(route.session, route.directory);
  }

  /** Any other call: Pi's session of the thread; a frozen thread rejects `unsupported`. */
  private async onPi<Result>(id: SessionId, operation: (session: SessionId, directory: ThreadDirectory) => Promise<Result>): Promise<Result> {
    const route = await this.route(id);
    if (route.engine === "frozen") throw readOnlyError(route.thread);
    return operation(route.session, route.directory);
  }
}

/**
 * The directory from the store; the frozen threads failing `unavailable` leaves them out and keeps the reason.
 * Adds the titles `movedTitles` lacks; one it holds stays, as a rename under way is not in the store yet.
 */
async function loadDirectory(store: ThreadsStore, movedTitles: Map<string, string>): Promise<ThreadDirectory> {
  const movedThreads = Object.entries(await store.movedThreads());
  for (const [thread, { title }] of movedThreads) if (!movedTitles.has(thread)) movedTitles.set(thread, title);
  let frozenIndex: FrozenIndex = { harnesses: [], threads: [] };
  let frozenFailure: EngineError | undefined;
  try {
    frozenIndex = await store.frozenIndex();
  } catch (error) {
    if (!(error instanceof EngineError) || error.code !== "unavailable") throw error;
    frozenFailure = error;
  }
  return {
    piSessionOfThread: new Map(movedThreads.map(([thread, moved]) => [thread, moved.piSession])),
    threadOfPiSession: new Map(movedThreads.map(([thread, moved]) => [moved.piSession, thread as SessionId])),
    movedTitles,
    frozenThreads: new Map(frozenIndex.threads.map((thread) => [thread.id, frozenSummary(thread)])),
    frozenHarnesses: frozenIndex.harnesses,
    frozenFailure,
  };
}

/** A frozen thread runs no turn, whatever its stored status said when it was frozen, and was never moved read-only nor hidden. */
function frozenSummary(thread: SessionSummary): SessionSummary {
  return { ...thread, status: thread.status === "running" ? "idle" : thread.status, isReadOnly: false, visibility: "listed" };
}

async function allSessions(listPage: (cursor?: Cursor) => Promise<Page<SessionSummary>>): Promise<SessionSummary[]> {
  const sessions: SessionSummary[] = [];
  let cursor: Cursor | undefined;
  do {
    const page = await listPage(cursor);
    sessions.push(...page.items);
    cursor = page.nextCursor ?? undefined;
  } while (cursor !== undefined);
  return sessions;
}

/** Frozen threads whose title holds the query, case-insensitively, newest first. */
function frozenTitleMatches(directory: ThreadDirectory, query: string, opts: SearchOptions): SearchMatch[] {
  const needle = query.trim().toLowerCase();
  if (needle === "") return [];
  const wantedThreads = opts?.sessions && new Set(opts.sessions);
  const isMatch = (thread: SessionSummary) =>
    (opts?.workspace === undefined || thread.workspace === opts.workspace) &&
    (wantedThreads === undefined || wantedThreads.has(thread.id)) &&
    thread.title.toLowerCase().includes(needle);
  const matching = [...directory.frozenThreads.values()].filter(isMatch).sort(newestFirst);
  return matching.map((thread) => ({ session: thread.id, snippet: thread.title }));
}

/** One page of a stored transcript; a cursor is the offset of the page's first item, no limit pages to the end. */
function storedTranscriptPage(items: TranscriptItem[], opts: { cursor?: Cursor; limit?: number } = {}): Page<TranscriptItem> {
  const start = opts.cursor === undefined ? 0 : decodeOffsetCursor(opts.cursor);
  const end = start + pageSizeOf(opts.limit);
  const nextCursor = end < items.length ? (String(end) as Cursor) : null;
  return { items: items.slice(start, end), nextCursor };
}

function decodeOffsetCursor(cursor: Cursor): number {
  if (!/^\d+$/.test(cursor)) throw new EngineError("invalid_input", `Not a cursor of transcript: ${cursor}`);
  return Number(cursor);
}

function piSessionOf(directory: ThreadDirectory, thread: SessionId): SessionId {
  return directory.piSessionOfThread.get(thread) ?? thread;
}

function threadOf(directory: ThreadDirectory, piSession: SessionId): SessionId {
  return directory.threadOfPiSession.get(piSession) ?? piSession;
}

/** Pi's summary under the thread's id, with the stored title for a moved thread; `harnessSessionId` stays Pi's. */
function threadSummary(directory: ThreadDirectory, summary: SessionSummary): SessionSummary {
  const id = threadOf(directory, summary.id);
  const parent = summary.parent === undefined ? {} : { parent: threadOf(directory, summary.parent) };
  return { ...summary, ...parent, id, title: directory.movedTitles.get(id) || summary.title };
}

function threadItem(directory: ThreadDirectory, item: TranscriptItem): TranscriptItem {
  return item.type === "subagent" ? { ...item, session: threadOf(directory, item.session) } : item;
}

function threadEvent(directory: ThreadDirectory, event: EngineEvent): EngineEvent {
  const session = threadOf(directory, event.session);
  switch (event.type) {
    case "session.updated":
      return { ...event, session, summary: threadSummary(directory, event.summary) };
    case "item.added":
    case "item.updated":
      return { ...event, session, item: threadItem(directory, event.item) };
    case "dialog.requested":
      return { ...event, session, request: { ...event.request, session } };
    default:
      return { ...event, session };
  }
}

/** A frozen thread's stream: silent and open until it is returned, since a session's stream ends only with its deletion. */
function noEvents(): AsyncIterable<EngineEvent> {
  const ended = Promise.withResolvers<IteratorResult<EngineEvent>>();
  return {
    [Symbol.asyncIterator]: () => ({
      next: () => ended.promise,
      async return() {
        const end = { value: undefined, done: true } as const;
        ended.resolve(end);
        return end;
      },
    }),
  };
}

/**
 * Events of a stream `open` picks once iterated, each passed through `toThread`. `return` reaches the opened stream at
 * once, also while a `next` waits, so the bridge's stop ends the subscription.
 */
function deferredEvents(
  open: () => Promise<{ events: AsyncIterable<EngineEvent>; toThread: (event: EngineEvent) => EngineEvent }>,
): AsyncIterable<EngineEvent> {
  return {
    [Symbol.asyncIterator]() {
      let opened: Promise<{ iterator: AsyncIterator<EngineEvent>; toThread: (event: EngineEvent) => EngineEvent }> | undefined;
      const stream = () =>
        (opened ??= open().then(({ events, toThread }) => ({ iterator: events[Symbol.asyncIterator](), toThread })));
      return {
        async next() {
          const { iterator, toThread } = await stream();
          const result = await iterator.next();
          return result.done ? result : { value: toThread(result.value), done: false };
        },
        async return() {
          const { iterator } = await stream();
          await iterator.return?.();
          return { value: undefined, done: true };
        },
      };
    },
  };
}

function readOnlyError(thread: SessionSummary): EngineError {
  return new EngineError(
    "unsupported",
    `"${thread.title || thread.id}" is read-only: it ran on an engine that is no longer available, so it cannot continue here. ` +
      "Start a new thread to continue.",
  );
}

function hasCode(error: unknown, code: EngineError["code"]): boolean {
  return error instanceof EngineError && error.code === code;
}

function isListed(thread: SessionSummary, opts: ListOptions): boolean {
  const isInWorkspace = opts.workspace === undefined || thread.workspace === opts.workspace;
  const isArchiveMatch = opts.archived === undefined || thread.archived === opts.archived;
  const isPinMatch = opts.pinned === undefined || thread.pinned === opts.pinned;
  const isVisibilityMatch = opts.visibility === undefined || thread.visibility === opts.visibility;
  return isInWorkspace && isArchiveMatch && isPinMatch && isVisibilityMatch;
}

type SortKey = { updatedAt: string; id: string };

/** Newest `updatedAt` first, ties by id, so a cursor names one position in the order. */
function newestFirst(first: SortKey, second: SortKey): number {
  const byUpdatedAt = Date.parse(second.updatedAt) - Date.parse(first.updatedAt);
  if (byUpdatedAt !== 0) return byUpdatedAt;
  return second.id < first.id ? -1 : second.id > first.id ? 1 : 0;
}

/** The checked limit; without one a page has no end. */
function pageSizeOf(limit: number | undefined): number {
  if (limit === undefined) return Infinity;
  if (!Number.isInteger(limit) || limit < 1) throw new EngineError("invalid_input", `A limit must be a positive integer, got ${limit}`);
  return limit;
}

function encodeListCursor(thread: SortKey): Cursor {
  return JSON.stringify([thread.updatedAt, thread.id]) as Cursor;
}

function decodeListCursor(cursor: Cursor): SortKey {
  let parts: unknown;
  try {
    parts = JSON.parse(cursor);
  } catch {
    parts = undefined;
  }
  const isSortKey = Array.isArray(parts) && parts.length === 2 && parts.every((part) => typeof part === "string");
  if (!isSortKey) throw new EngineError("invalid_input", `Not a cursor of list: ${cursor}`);
  const [updatedAt, id] = parts as [string, string];
  return { updatedAt, id };
}

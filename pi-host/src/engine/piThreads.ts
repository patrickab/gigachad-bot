/**
 * The Engine pi-host serves on the Pi engine (contract engine-choice, "Ids on pi"): harness-bridge's Pi engine composed
 * with the t3 connection, so every thread the app ever showed keeps its id. Engine in, Engine out: the bridge, the tool
 * server, the backend and the frontend see one `Engine` and gigachad thread ids only.
 *
 * - Consumes: a connected Pi `Engine` (`connectPi`), a lazy t3 connection (`connectEngine`), the mapping file
 *   (`pi-engine-threads.json` in pi-host's tool state dir, written whole, temp file and rename)
 * - Provides: `PiThreadsEngine`, wired by `engineChoice.ts` as the bridge's `connect` when `GIGACHAD_ENGINE=pi`
 *
 * Thread directory, built on first use (and again after the bridge reconnected):
 * - A t3 thread whose `harnessSessionId` is a session Pi lists is served by Pi under the t3 id (an import copy, whose
 *   two ids are equal, wins a Pi session several threads name). Its summary keeps Pi's `harnessSessionId`, takes t3's
 *   title (Pi has no rename) and, when first mapped, Pi's archive and pin marks are set to t3's; Pi keeps them after
 * - A mapping is never dropped: a deleted Pi session leaves its t3 thread `not_found`, not listed again from t3
 * - Every other t3 thread (a harness Pi does not serve, or no Pi session yet, e.g. a Pi thread that never started its
 *   harness process) is listed from the stored t3 listing and read live from t3; every call that would change or run
 *   it rejects `unsupported` in plain words. A harness only t3 serves is answered with no capabilities and no models
 * - Every other Pi session is served under its own id
 * - The file stores t3's listing (summaries with titles and marks) and harnesses at the last start t3 was reachable,
 *   and the mapping; with t3 down the stored one is used, without one every call rejects `unavailable`
 *
 * Invariants:
 * - t3 is only read: the t3 connection is typed to its read methods (`T3Reads`), so switching back finds t3 as left
 * - Ids without a session (turn, image, dialog request) are not rewritten: Pi is asked first and t3 only when Pi
 *   answers `not_found` (each engine encodes its own session in them, so neither decodes the other's); answering a
 *   t3 dialog is a write and rejects as above
 * - `list` merges Pi's whole listing with the stored t3-only threads and pages them itself (newest first, ties by id),
 *   each thread once; `search` answers each thread once, Pi's matches first; t3 being down only drops t3's matches
 *
 * Accepted limits:
 * - The all-threads event stream carries Pi's events only: t3 is never written, so its threads do not change, but a
 *   t3 turn still running at the switch does not report its end there
 * - Run hooks reach Pi as given: their callbacks see Pi's session ids (pi-host registers none)
 */
import { readFile } from "node:fs/promises";
import {
  EngineError,
  type AgentDefinition,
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
  type HarnessId,
  type ImageId,
  type InjectedContext,
  type InjectResult,
  type ModelId,
  type Page,
  type PendingMessage,
  type ResyncResult,
  type RunHooks,
  type SearchMatch,
  type SessionId,
  type SessionSummary,
  type ThinkingLevel,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
  type UsageMeter,
} from "harness-bridge";
import { isRecord } from "../json.ts";
import { writeAtomically } from "./factoryGrants.ts";

export const PI_THREADS_FILE = "pi-engine-threads.json";

/** The t3 methods this engine calls: reads only. */
export type T3Reads = Pick<
  Engine,
  | "harnesses"
  | "list"
  | "getSession"
  | "search"
  | "transcript"
  | "checkpoints"
  | "contextUsage"
  | "contextBreakdown"
  | "pendingMessages"
  | "pendingDialogs"
  | "image"
  | "events"
  | "awaitTurn"
  | "close"
>;

export type PiThreadsOptions = {
  pi: Engine;
  /** Called on first t3 use and again after t3 failed `unavailable`. */
  connectT3: () => Promise<T3Reads>;
  mappingPath: string;
};

type ListOptions = NonNullable<Parameters<Engine["list"]>[0]>;
type SearchOptions = Parameters<Engine["search"]>[1];
type EventScope = Parameters<Engine["events"]>[0];
type HarnessName = { id: HarnessId; label: string };

/** The mapping file's content. */
type StoredThreads = {
  /** t3's listing the last time it was reachable. */
  t3Threads: SessionSummary[];
  t3Harnesses: HarnessName[];
  /** t3 thread id to the Pi session serving it; an entry is never removed. */
  piSessions: Record<string, SessionId>;
};

type ThreadDirectory = {
  piSessionOfThread: ReadonlyMap<string, SessionId>;
  threadOfPiSession: ReadonlyMap<string, SessionId>;
  /** t3's title of each t3 thread Pi serves. */
  t3Titles: ReadonlyMap<string, string>;
  t3OnlyThreads: ReadonlyMap<string, SessionSummary>;
  t3OnlyHarnesses: HarnessName[];
};

type Route = { engine: "pi"; session: SessionId } | { engine: "t3"; thread: SessionSummary };

const T3_LISTING_PAGE_SIZE = 200;
const DEFAULT_PAGE_SIZE = 50;

export class PiThreadsEngine implements Engine {
  readonly capabilities: ReadonlySet<Capability>;
  private readonly pi: Engine;
  private directoryLoad: Promise<ThreadDirectory> | undefined;
  private t3Connection: Promise<T3Reads> | undefined;

  constructor(private readonly options: PiThreadsOptions) {
    this.pi = options.pi;
    this.capabilities = options.pi.capabilities;
  }

  async harnesses(): Promise<Harness[]> {
    const [directory, piHarnesses] = await Promise.all([this.directory(), this.pi.harnesses()]);
    const t3OnlyHarnesses = directory.t3OnlyHarnesses.map((harness) => ({ ...harness, capabilities: new Set<Capability>(), models: [] }));
    return [...piHarnesses, ...t3OnlyHarnesses];
  }

  usage(harness: HarnessId): Promise<UsageMeter[]> {
    return this.pi.usage(harness);
  }

  async createSession(input: Parameters<Engine["createSession"]>[0]): Promise<SessionSummary> {
    const directory = await this.directory();
    if (directory.t3OnlyHarnesses.some((harness) => harness.id === input.harness)) throw t3OnlyHarnessError(input.harness);
    return threadSummary(directory, await this.pi.createSession(input));
  }

  attachHooks(id: SessionId, hooks: RunHooks): Promise<void> {
    return this.onPi(id, (session) => this.pi.attachHooks(session, hooks));
  }

  getSession(id: SessionId): Promise<SessionSummary> {
    return this.readable(
      id,
      async (session, directory) => threadSummary(directory, await this.pi.getSession(session)),
      (t3) => t3.getSession(id),
    );
  }

  async list(opts: ListOptions = {}): Promise<Page<SessionSummary>> {
    const pageSize = pageSizeOf(opts.limit);
    const after = opts.cursor === undefined ? undefined : decodeListCursor(opts.cursor);
    const directory = await this.directory();
    const { workspace, archived, pinned } = opts;
    const piSessions = await allSessions((cursor) => this.pi.list({ workspace, archived, pinned, cursor }));
    const t3OnlyThreads = [...directory.t3OnlyThreads.values()].filter((thread) => isListed(thread, opts));
    const threadsById = new Map(piSessions.map((session) => threadSummary(directory, session)).map((thread) => [thread.id, thread]));
    for (const thread of t3OnlyThreads) threadsById.set(thread.id, thread);
    const ordered = [...threadsById.values()].sort(newestFirst);
    const remaining = after === undefined ? ordered : ordered.filter((thread) => newestFirst(thread, after) > 0);
    const items = remaining.slice(0, pageSize);
    const lastItem = items.at(-1);
    const nextCursor = remaining.length > pageSize && lastItem !== undefined ? encodeListCursor(lastItem) : null;
    return { items, nextCursor };
  }

  async search(query: string, opts?: SearchOptions): Promise<SearchMatch[]> {
    const directory = await this.directory();
    const piMatches = (await this.pi.search(query, opts)).map((match) => ({ ...match, session: threadOf(directory, match.session) }));
    const t3Matches = directory.t3OnlyThreads.size === 0 ? [] : await this.t3OnlyMatches(directory, query, opts);
    const matchesBySession = new Map<string, SearchMatch>();
    for (const match of [...piMatches, ...t3Matches]) if (!matchesBySession.has(match.session)) matchesBySession.set(match.session, match);
    return [...matchesBySession.values()].slice(0, opts?.limit);
  }

  archive(id: SessionId, archived: boolean): Promise<void> {
    return this.onPi(id, (session) => this.pi.archive(session, archived));
  }

  pin(id: SessionId, pinned: boolean): Promise<void> {
    return this.onPi(id, (session) => this.pi.pin(session, pinned));
  }

  importNative(input: Parameters<Engine["importNative"]>[0]): Promise<SessionSummary> {
    return this.pi.importNative(input);
  }

  resyncNative(id: SessionId): Promise<ResyncResult> {
    return this.onPi(id, (session) => this.pi.resyncNative(session));
  }

  send(id: SessionId, input: Parameters<Engine["send"]>[1]): Promise<TurnId> {
    return this.onPi(id, (session) => this.pi.send(session, input));
  }

  interrupt(id: SessionId): Promise<void> {
    return this.onPi(id, (session) => this.pi.interrupt(session));
  }

  awaitTurn(turn: TurnId): Promise<TurnResult> {
    return this.fromIssuer(() => this.pi.awaitTurn(turn), (t3) => t3.awaitTurn(turn));
  }

  events(scope: EventScope, from?: Cursor): AsyncIterable<EngineEvent> {
    return deferredEvents(async () => {
      const directory = await this.directory();
      const toThread = (event: EngineEvent) => threadEvent(directory, event);
      if ("all" in scope) return { events: this.pi.events(scope, from), toThread };
      const route = await this.route(scope.session);
      if (route.engine === "pi") return { events: this.pi.events({ session: route.session }, from), toThread };
      return { events: (await this.t3()).events(scope, from), toThread: (event: EngineEvent) => event };
    });
  }

  transcript(id: SessionId, opts?: { cursor?: Cursor; limit?: number }): Promise<Page<TranscriptItem>> {
    return this.readable(
      id,
      async (session, directory) => {
        const page = await this.pi.transcript(session, opts);
        return { ...page, items: page.items.map((item) => threadItem(directory, item)) };
      },
      (t3) => t3.transcript(id, opts),
    );
  }

  image(id: ImageId): Promise<Uint8Array> {
    return this.fromIssuer(() => this.pi.image(id), (t3) => t3.image(id));
  }

  contextUsage(id: SessionId): Promise<ContextUsage> {
    return this.readable(id, (session) => this.pi.contextUsage(session), (t3) => t3.contextUsage(id));
  }

  checkpoints(id: SessionId): Promise<Checkpoint[]> {
    return this.readable(id, (session) => this.pi.checkpoints(session), (t3) => t3.checkpoints(id));
  }

  rewind(id: SessionId, checkpoint: CheckpointId, opts?: { restoreFiles?: boolean }): Promise<void> {
    return this.onPi(id, (session) => this.pi.rewind(session, checkpoint, opts));
  }

  fork(id: SessionId, checkpoint?: CheckpointId): Promise<SessionSummary> {
    return this.onPi(id, async (session, directory) => threadSummary(directory, await this.pi.fork(session, checkpoint)));
  }

  diff(id: SessionId, range?: Parameters<Engine["diff"]>[1]): ReturnType<Engine["diff"]> {
    return this.onPi(id, (session) => this.pi.diff(session, range));
  }

  browser(id: SessionId): Promise<{ streamUrl: string }> {
    return this.onPi(id, (session) => this.pi.browser(session));
  }

  answerSecret(requestId: string, answer: Parameters<Engine["answerSecret"]>[1]): Promise<void> {
    return this.answerOnPi(requestId, () => this.pi.answerSecret(requestId, answer));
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
      (t3) => t3.pendingDialogs(id),
    );
  }

  answerDialog(requestId: string, answer: DialogAnswer): Promise<void> {
    return this.answerOnPi(requestId, () => this.pi.answerDialog(requestId, answer));
  }

  /** Pi's answer to a request; Pi not knowing it because a t3-only thread asked is the read-only refusal. */
  private async answerOnPi(requestId: string, answer: () => Promise<void>): Promise<void> {
    try {
      await answer();
    } catch (error) {
      if (!hasCode(error, "not_found")) throw error;
      const t3Thread = (await this.directory()).t3OnlyThreads.get(t3DialogThread(requestId) ?? "");
      throw t3Thread === undefined ? error : readOnlyError(t3Thread);
    }
  }

  deleteSession(id: SessionId): Promise<void> {
    return this.onPi(id, (session) => this.pi.deleteSession(session));
  }

  pendingMessages(id: SessionId): Promise<PendingMessage[]> {
    return this.readable(id, (session) => this.pi.pendingMessages(session), (t3) => t3.pendingMessages(id));
  }

  removeTurn(id: SessionId, turn: TurnId, opts?: { dryRun?: boolean; restoreFiles?: boolean }): Promise<TurnId[]> {
    return this.onPi(id, (session) => this.pi.removeTurn(session, turn, opts));
  }

  contextBreakdown(id: SessionId): Promise<ContextBreakdown> {
    return this.readable(id, (session) => this.pi.contextBreakdown(session), (t3) => t3.contextBreakdown(id));
  }

  setAgent(id: SessionId, agent: AgentDefinition): Promise<void> {
    return this.onPi(id, (session) => this.pi.setAgent(session, agent));
  }

  injectContext(id: SessionId, input: InjectedContext): Promise<InjectResult> {
    return this.onPi(id, (session) => this.pi.injectContext(session, input));
  }

  async close(): Promise<void> {
    const t3 = this.t3Connection;
    this.t3Connection = undefined;
    await Promise.all([this.pi.close(), t3?.then((connected) => connected.close(), () => undefined)]);
  }

  /** The thread directory, loaded once; a failed load is tried again on the next call. */
  private directory(): Promise<ThreadDirectory> {
    if (this.directoryLoad !== undefined) return this.directoryLoad;
    const load = loadDirectory(this.pi, () => this.onT3(t3Listing), this.options.mappingPath);
    this.directoryLoad = load;
    load.catch(() => {
      if (this.directoryLoad === load) this.directoryLoad = undefined;
    });
    return load;
  }

  private t3(): Promise<T3Reads> {
    this.t3Connection ??= this.options.connectT3();
    return this.t3Connection;
  }

  /** `read` on the t3 connection; after an `unavailable` the next use connects again. */
  private async onT3<Result>(read: (t3: T3Reads) => Promise<Result>): Promise<Result> {
    const connection = this.t3();
    try {
      return await read(await connection);
    } catch (error) {
      if (hasCode(error, "unavailable") && this.t3Connection === connection) {
        this.t3Connection = undefined;
        void connection.then((stale) => stale.close()).catch(() => undefined);
      }
      throw error;
    }
  }

  private async route(id: SessionId): Promise<Route> {
    const directory = await this.directory();
    const piSession = directory.piSessionOfThread.get(id);
    if (piSession !== undefined) return { engine: "pi", session: piSession };
    const t3Thread = directory.t3OnlyThreads.get(id);
    if (t3Thread !== undefined) return { engine: "t3", thread: t3Thread };
    return { engine: "pi", session: id };
  }

  /** A read: Pi's session of the thread, or t3 for a t3-only thread. */
  private async readable<Result>(
    id: SessionId,
    onPi: (session: SessionId, directory: ThreadDirectory) => Promise<Result>,
    onT3: (t3: T3Reads) => Promise<Result>,
  ): Promise<Result> {
    const route = await this.route(id);
    if (route.engine === "t3") return this.onT3(onT3);
    return onPi(route.session, await this.directory());
  }

  /** A call that changes or runs the thread: Pi's session of it; a t3-only thread rejects `unsupported`. */
  private async onPi<Result>(id: SessionId, operation: (session: SessionId, directory: ThreadDirectory) => Promise<Result>): Promise<Result> {
    const route = await this.route(id);
    if (route.engine === "t3") throw readOnlyError(route.thread);
    return operation(route.session, await this.directory());
  }

  /** An id without a session goes to the engine that issued it: Pi's are found by Pi, the rest are t3's. */
  private async fromIssuer<Result>(onPi: () => Promise<Result>, onT3: (t3: T3Reads) => Promise<Result>): Promise<Result> {
    try {
      return await onPi();
    } catch (error) {
      if (!hasCode(error, "not_found")) throw error;
      return this.onT3(onT3);
    }
  }

  /** t3's matches among the t3-only threads; none while t3 is down, so Pi's threads stay searchable. */
  private async t3OnlyMatches(directory: ThreadDirectory, query: string, opts: SearchOptions): Promise<SearchMatch[]> {
    try {
      const matches = await this.onT3((t3) => t3.search(query, opts));
      return matches.filter((match) => directory.t3OnlyThreads.has(match.session));
    } catch (error) {
      if (!hasCode(error, "unavailable")) throw error;
      console.warn(`pi-host: searching the t3 engine's threads failed, answering Pi's matches only: ${String(error)}`);
      return [];
    }
  }
}

/**
 * The directory from the stored mapping and t3's listing (fresh when t3 is reachable): maps each t3 thread Pi now
 * lists, sets its Pi marks to t3's, and stores the result.
 */
async function loadDirectory(pi: Engine, readT3Listing: () => Promise<T3Listing>, mappingPath: string): Promise<ThreadDirectory> {
  const stored = await readStoredThreads(mappingPath);
  const fresh = await readT3Listing().catch((error: unknown) => {
    if (!hasCode(error, "unavailable")) throw error;
    if (stored === undefined) {
      throw new EngineError("unavailable", `The t3 engine is unreachable and its threads were never mapped (${mappingPath}): ${errorMessage(error)}`);
    }
    return undefined;
  });
  const listing = fresh ?? { threads: stored!.t3Threads, harnesses: stored!.t3Harnesses };
  const [piSessions, piHarnesses] = await Promise.all([allSessions((cursor) => pi.list({ cursor })), pi.harnesses()]);
  const piSessionOfThread = new Map(Object.entries(stored?.piSessions ?? {}));
  const newlyServed = newlyServedThreads(listing.threads, piSessions, piSessionOfThread);
  for (const { thread, piSession } of newlyServed) {
    await seedMarks(pi, thread, piSession);
    piSessionOfThread.set(thread.id, piSession.id);
  }
  if (fresh !== undefined || newlyServed.length > 0) {
    const content: StoredThreads = { t3Threads: listing.threads, t3Harnesses: listing.harnesses, piSessions: Object.fromEntries(piSessionOfThread) };
    await writeAtomically(mappingPath, JSON.stringify(content, null, 2));
  }
  const piHarnessIds = new Set<string>(piHarnesses.map((harness) => harness.id));
  const isServedByPi = (thread: SessionSummary) => piSessionOfThread.has(thread.id);
  return {
    piSessionOfThread,
    threadOfPiSession: new Map([...piSessionOfThread].map(([thread, piSession]) => [piSession, thread as SessionId])),
    t3Titles: new Map(listing.threads.filter(isServedByPi).map((thread) => [thread.id, thread.title])),
    t3OnlyThreads: new Map(listing.threads.filter((thread) => !isServedByPi(thread)).map((thread) => [thread.id, thread])),
    t3OnlyHarnesses: listing.harnesses.filter((harness) => !piHarnessIds.has(harness.id)),
  };
}

type T3Listing = { threads: SessionSummary[]; harnesses: HarnessName[] };

async function t3Listing(t3: T3Reads): Promise<T3Listing> {
  const [threads, harnesses] = await Promise.all([
    allSessions((cursor) => t3.list({ cursor, limit: T3_LISTING_PAGE_SIZE })),
    t3.harnesses(),
  ]);
  return { threads, harnesses: harnesses.map(({ id, label }) => ({ id, label })) };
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

/** The t3 threads not yet mapped whose Pi session Pi lists and no other thread took; import copies first. */
function newlyServedThreads(
  threads: SessionSummary[],
  piSessions: SessionSummary[],
  piSessionOfThread: ReadonlyMap<string, SessionId>,
): { thread: SessionSummary; piSession: SessionSummary }[] {
  const piSessionsById = new Map(piSessions.map((session) => [session.id as string, session]));
  const takenPiSessions = new Set<string>(piSessionOfThread.values());
  const isImportCopy = (thread: SessionSummary) => thread.harnessSessionId === thread.id;
  const importCopiesFirst = [...threads].sort((first, second) => Number(isImportCopy(second)) - Number(isImportCopy(first)));
  const served: { thread: SessionSummary; piSession: SessionSummary }[] = [];
  for (const thread of importCopiesFirst) {
    const piSession = thread.harnessSessionId === undefined ? undefined : piSessionsById.get(thread.harnessSessionId);
    const isFree = piSession !== undefined && !piSessionOfThread.has(thread.id) && !takenPiSessions.has(piSession.id);
    if (!isFree) continue;
    takenPiSessions.add(piSession.id);
    served.push({ thread, piSession });
  }
  return served;
}

/** Pi's archive and pin marks of a newly mapped session start as t3's. */
async function seedMarks(pi: Engine, thread: SessionSummary, piSession: SessionSummary): Promise<void> {
  if (piSession.archived !== thread.archived) await pi.archive(piSession.id, thread.archived);
  if (piSession.pinned !== thread.pinned) await pi.pin(piSession.id, thread.pinned);
}

async function readStoredThreads(path: string): Promise<StoredThreads | undefined> {
  let text: string;
  try {
    text = await readFile(path, "utf8");
  } catch (error) {
    if (isRecord(error) && error.code === "ENOENT") return undefined;
    throw error;
  }
  const stored: unknown = JSON.parse(text);
  const isStoredThreads =
    isRecord(stored) && Array.isArray(stored.t3Threads) && Array.isArray(stored.t3Harnesses) && isRecord(stored.piSessions);
  if (!isStoredThreads) throw new Error(`${path} is no mapping of t3 threads to Pi sessions`);
  return stored as StoredThreads;
}

function threadOf(directory: ThreadDirectory, piSession: SessionId): SessionId {
  return directory.threadOfPiSession.get(piSession) ?? piSession;
}

/** Pi's summary under the thread's id, with t3's title for a t3 thread; `harnessSessionId` stays Pi's. */
function threadSummary(directory: ThreadDirectory, summary: SessionSummary): SessionSummary {
  const id = threadOf(directory, summary.id);
  const parent = summary.parent === undefined ? {} : { parent: threadOf(directory, summary.parent) };
  return { ...summary, ...parent, id, title: directory.t3Titles.get(id) || summary.title };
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
    case "secret.requested":
      return { ...event, session, request: { ...event.request, session } };
    default:
      return { ...event, session };
  }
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
    `"${thread.title || thread.id}" is a thread of the harness ${thread.harness} in the t3 engine, and the app runs on the ` +
      "Pi engine now: it can be read but not continued here. It continues once the engine is switched back to t3.",
  );
}

function t3OnlyHarnessError(harness: HarnessId): EngineError {
  return new EngineError(
    "unsupported",
    `The harness ${harness} runs only in the t3 engine, and the app runs on the Pi engine now: ` +
      "its threads start again once the engine is switched back to t3.",
  );
}

/** The thread a t3 dialog request id names (t3 encodes it as `[threadId, requestId]`). */
function t3DialogThread(requestId: string): string | undefined {
  try {
    const parts: unknown = JSON.parse(requestId);
    return Array.isArray(parts) && typeof parts[0] === "string" ? parts[0] : undefined;
  } catch {
    return undefined;
  }
}

function hasCode(error: unknown, code: EngineError["code"]): boolean {
  return error instanceof EngineError && error.code === code;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function isListed(thread: SessionSummary, opts: ListOptions): boolean {
  const isInWorkspace = opts.workspace === undefined || thread.workspace === opts.workspace;
  const isArchiveMatch = opts.archived === undefined || thread.archived === opts.archived;
  const isPinMatch = opts.pinned === undefined || thread.pinned === opts.pinned;
  return isInWorkspace && isArchiveMatch && isPinMatch;
}

type SortKey = { updatedAt: string; id: string };

/** Newest `updatedAt` first, ties by id, so a cursor names one position in the order. */
function newestFirst(first: SortKey, second: SortKey): number {
  const byUpdatedAt = Date.parse(second.updatedAt) - Date.parse(first.updatedAt);
  if (byUpdatedAt !== 0) return byUpdatedAt;
  return second.id < first.id ? -1 : second.id > first.id ? 1 : 0;
}

function pageSizeOf(limit: number | undefined): number {
  if (limit === undefined) return DEFAULT_PAGE_SIZE;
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

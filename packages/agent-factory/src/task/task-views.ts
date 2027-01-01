/**
 * The task as clients see it (`TaskView` of `answers.ts`), read from the task's session file, and its timeline.
 * - One check per task action (`refusal`): the steps (`task-steps.ts`, `wave/wave-task-steps.ts`) throw it, `TaskView.actions` lists the actions
 *   without one
 * - A task of a wave takes more work only while its wave starts tasks, orchestrating or building (invariant 2); what it
 *   reads of its wave (`TaskWave`) its caller hands in: the wave tier's `taskWave` (`wave/wave-views.ts`) reads it
 * - A session's summary is parsed again only when its file changed; a finished task's, and any session's at rest, is
 *   cached on disk (`cachedSummary`). A session with engine threads grows without its file changing: its summary is
 *   reused, from disk too, while its activity marker (contract thread-activity) stands still, and for at most
 *   `UNCONFIRMED_READ_MS` while it may work, as a killed runner writes no marker. Without a marker only its finished
 *   summary is reused
 * - An agent's silence counts from its `lastActivity`: a thread's work never touches its session's file, and what the
 *   factory writes for it there or sends into its running turn is no sign of life
 * - The timeline of a thread's session merges its task log with its threads' messages. A later read can bring an entry
 *   older than one already read, so the cursor counts both sources apart (`THREAD_CURSOR_UNIT`)
 */
import { AsyncLocalStorage } from "node:async_hooks";
import { TASK_ACTIONS, type GraphSpan, type ReviewData, type RoundData, type State, type StateData, type TaskActionName, type TaskAgents, type TaskView, type TimelineEntry, type TimelineKind, type Usage, type WaveStage } from "../answers.ts";
import { readFile, stat } from "node:fs/promises";
import { basename, join } from "node:path";
import type { FindingAnswer } from "agent-definitions/contracts";
import { HAND_OVER_ASK_TYPE } from "./coder-hand-over.ts";
import { handOverText, leavesSomethingOpen, storedHandOver } from "./hand-over-text.ts";
import { DONE_REFUSAL, liveRunners, MERGING_REFUSAL, refusesDone } from "./launch.ts";
import { agentSessionIds, agentSessions, readAgentRecords, sessionFile, sessionThreads, type AgentCaller } from "../agents/agent-runs.ts";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { agentSessionEntries, readSessionEntries, threadActivityPath } from "../agents/thread-transcript.ts";
import { factoryHome } from "../base/home.ts";
import { answeredReview, readFindings } from "./findings.ts";
import { COMMIT_ASK_TYPE, isFactoryTurn, isFinal, isFactoryPrompt, messageText, rebuild, isResting, SNAPSHOT_VERSION, spentUntil, type RecordedReview, type Snapshot, type Spent } from "./state.ts";
import { indexedTasks, isBeingLaunched, listTasks, tagInGroup, tasksWithIds, type TaskRecord } from "./tasks.ts";
import { addUsage, FactoryError, isRecord, jsonLines, NO_USAGE, readJsonl, short, writeAtomic } from "../base/util.ts";
import { callUsage, taskUsage } from "../agents/metrics.ts";
import { scoutDirs, scoutFacts, type ScoutView } from "../agents/scouts.ts";
import { isWaitingForCores } from "../pool/core-budget.ts";
import { lookPiSlots } from "../pool/pi-slots.ts";

/**
 * What a task's view reads of its wave, read by its caller (the wave tier's `taskWave`): null outside one, `removed`
 * when its wave is gone. `isFinal`: the stage is one the wave rests in for good. `startsTasks`: the wave starts and runs
 * tasks at its stage.
 */
export type TaskWave = { stage: WaveStage; isFinal: boolean; startsTasks: boolean; taskReviews: readonly { taskId: string; usage: Usage | null }[] } | "removed" | null;

/** What a task's session file says (`sessionSummary`): a function of its content only. `usage` unrounded. */
export interface SessionSummary {
  snapshot?: Snapshot;
  /** The session's own model calls (`metrics.ts`). */
  ownUsage: Usage | null;
  /** The usage of the first assistant message carrying one. */
  firstTurnUsage: Usage | null;
  /** The timestamp of the session's first entry, null without entries. */
  started: string | null;
  /** The timestamp of the last entry in which a thread worked or got work to start on (`isThreadActivity`), null without one. */
  threadActivityAt: string | null;
  /** The latest of the coder's last message and its last hand-over as text; the answer to the commit message ask does not count. */
  lastMessage: string | null;
  /** The tokens the session holds now: the input side of its last model request (input + cache read + cache write). */
  context: number | null;
  /** One per `factory-round` entry, oldest first. */
  rounds: RoundData[];
  /** When the coder's turn ended (its last message is a finished assistant message; compaction and custom entries after it do not reopen the turn), null while it is open. */
  turnEnded: string | null;
  /**
   * The coder's hand-over in force as text (contract coder-hand-over), with the answers of earlier ones to findings it
   * does not name. Null without one, and from a question to its partner until the coder hands over again.
   */
  handoff: string | null;
  /** The first hand-over since the last question; a later round's keeps it. Null without one in force. */
  handoffAt: string | null;
  /** Whether `handoff` leaves something open (`leavesSomethingOpen`); true without one. */
  hasOpenPoints: boolean;
  /** Per finding the answer the coder gave last, over all its hand-overs. */
  findingAnswers: FindingAnswer[];
}

/**
 * Whether `entry` shows a thread at work (an answer, a tool call or its result) or starts its work: the task's `running`
 * state, or the message that opens a turn. A message into the turn already open (`openTurn`) shows nothing.
 */
function isThreadActivity(entry: Record<string, unknown>, openTurn: unknown): boolean {
  if (entry.type === "custom" && entry.customType === "factory-state") return (entry.data as StateData).state === "running";
  if (entry.type !== "message" || !isRecord(entry.message)) return false;
  return entry.message.role !== "user" || entry.turn !== openTurn;
}

/**
 * The plugin's reducer (`rebuild`), and what it leaves out: usage, the coder's last message (its answer to the commit
 * message ask does not count) and its hand-overs. Prose is never searched for a hand-over.
 */
export function summarize(entries: Record<string, unknown>[]): SessionSummary {
  let ownUsage: Usage | null = null;
  let firstTurnUsage: Usage | null = null;
  let lastMessage: string | null = null;
  let handoff: string | null = null;
  let handoffAt: string | null = null;
  let hasOpenPoints = true;
  const findingAnswers = new Map<string, FindingAnswer>();
  let context: number | null = null;
  let answeringCommitAsk = false;
  /** The factory's last ask of the coder: a thread's transcript also holds it, as the start of a user message. */
  let lastAsk: string | null = null;
  let threadActivityAt: string | null = null;
  let openTurn: unknown;
  const rounds: SessionSummary["rounds"] = [];
  for (const entry of entries) {
    if (isThreadActivity(entry, openTurn)) threadActivityAt = String(entry.timestamp);
    if (entry.type === "message") openTurn = entry.turn;
    if (entry.type === "custom" && entry.customType === "factory-round") rounds.push(entry.data as RoundData);
    if (entry.type === "custom_message" && entry.customType === COMMIT_ASK_TYPE) answeringCommitAsk = true;
    if (entry.type === "custom_message" && (entry.customType === COMMIT_ASK_TYPE || entry.customType === HAND_OVER_ASK_TYPE)) lastAsk = String(entry.content);
    if (entry.type === "custom" && entry.customType === "factory-round") answeringCommitAsk = false;
    if (entry.type === "custom" && entry.customType === "factory-question") {
      handoff = null;
      handoffAt = null;
      hasOpenPoints = true;
    }
    const handOver = storedHandOver(entry);
    if (handOver !== null) {
      for (const answer of handOver.findings ?? []) findingAnswers.set(answer.finding, answer);
      const inForce = { ...handOver, findings: [...findingAnswers.values()] };
      handoff = handOverText(inForce);
      handoffAt ??= String(entry.timestamp);
      hasOpenPoints = leavesSomethingOpen(inForce);
      // It is logged once the run ended, so it takes the place of the short reply that followed the call.
      lastMessage = handoff;
    }
    const requestUsage = callUsage(entry);
    ownUsage = addUsage(ownUsage, requestUsage);
    if (entry.type !== "message" || !isRecord(entry.message)) continue;
    const message = entry.message;
    const text = messageText(message).trim();
    const isAskItself = lastAsk !== null && text.startsWith(lastAsk);
    if (message.role === "user" && !isFactoryPrompt(text) && !isAskItself) answeringCommitAsk = false;
    if (message.role !== "assistant") continue;
    if (text !== "" && !answeringCommitAsk) lastMessage = text;
    firstTurnUsage ??= requestUsage;
    if (requestUsage !== null) context = requestUsage.input + requestUsage.cacheRead + requestUsage.cacheWrite;
  }
  const lastMessageEntry = entries.findLast((entry) => entry.type === "message");
  const lastMessageRecord = lastMessageEntry?.message as Record<string, unknown> | undefined;
  const isTurnEnded = lastMessageRecord?.role === "assistant" && lastMessageRecord.stopReason !== "toolUse";
  const started = entries.length === 0 ? null : String(entries[0].timestamp);
  return { snapshot: rebuild(entries), ownUsage, firstTurnUsage, started, threadActivityAt, lastMessage, context, rounds, turnEnded: isTurnEnded ? String(lastMessageEntry?.timestamp) : null, handoff, handoffAt, hasOpenPoints, findingAnswers: [...findingAnswers.values()] };
}

/** How long a session's file must be unchanged before its summary is stored: one still being written is not stored on every read. */
const AT_REST_MS = 5 * 60_000;

/** How long a thread session's summary is trusted while its marker stands still but the thread may work on. */
const UNCONFIRMED_READ_MS = 60_000;

/** A session as it was just before its entries were read: news during the read makes the next look read again. */
type SessionStamp = {
  /** Of the session's file and its activity marker; null without one. */
  size: number | null;
  mtimeMs: number | null;
  markedAtMs: number | null;
  threads: string[];
  readAtMs: number;
};

type StampedSummary<Summary extends SessionSummary = SessionSummary> = Summary & SessionStamp;

/**
 * Summaries read in this process, by cache path: a poll reads only sessions that changed. At most `MAX_SUMMARIES`, the
 * least recently stored go first: a long-lived host lists tasks for months.
 */
const summaries = new Map<string, StampedSummary>();
const MAX_SUMMARIES = 500;

function rememberSummary(cachePath: string, summary: StampedSummary): void {
  summaries.delete(cachePath);
  if (summaries.size >= MAX_SUMMARIES) summaries.delete(summaries.keys().next().value as string);
  summaries.set(cachePath, summary);
}

/** Set while `trackSummaryReads` reads, for `cachedSummary` to tell it of a session read in part. */
const summaryReads = new AsyncLocalStorage<{ isComplete: boolean }>();

/**
 * What `read` answers. `isComplete`: false when a session it summarized lacks its threads' messages, the engine being
 * unreachable and no summary of it stored.
 */
export async function trackSummaryReads<T>(read: () => Promise<T>): Promise<{ value: T; isComplete: boolean }> {
  const reads = { isComplete: true };
  const value = await summaryReads.run(reads, read);
  return { value, isComplete: reads.isComplete };
}

/** The summary of the session (none: empty), from `cachedSummary`. */
export async function sessionSummary(session: AgentSession): Promise<SessionSummary> {
  return cachedSummary(session, ".json", summarize);
}

const isFinalSummary = ({ snapshot }: SessionSummary): boolean => snapshot !== undefined && isFinal(snapshot.state);

async function stampSession(session: AgentSession, sessionPath: string | null, threads: string[]): Promise<SessionStamp> {
  const readAtMs = Date.now();
  const file = sessionPath === null ? null : await stat(sessionPath).catch(() => null);
  const marker = await stat(threadActivityPath(session.id)).catch(() => null);
  return { size: file?.size ?? null, mtimeMs: file?.mtimeMs ?? null, markedAtMs: marker?.mtimeMs ?? null, threads, readAtMs };
}

const isSameSession = (a: SessionStamp, b: SessionStamp): boolean =>
  a.size === b.size && a.mtimeMs === b.mtimeMs && a.markedAtMs === b.markedAtMs && a.threads.join() === b.threads.join();

/** Whether the session had been still for `AT_REST_MS` when it was read. */
const wasReadAtRest = ({ mtimeMs, markedAtMs, readAtMs }: SessionStamp): boolean => readAtMs - Math.max(mtimeMs ?? 0, markedAtMs ?? 0) >= AT_REST_MS;

/** Whether `summary` still answers for its session, which reads `now`. */
function isReusable(summary: StampedSummary, now: SessionStamp): boolean {
  if (!isSameSession(summary, now)) return false;
  const isThreadSession = now.threads.length > 0;
  if (!isThreadSession || isFinalSummary(summary)) return true;
  if (now.markedAtMs === null) return false;
  const isWorking = summary.snapshot !== undefined && !isResting(summary.snapshot.state);
  const isKept = !isWorking && wasReadAtRest(summary);
  return isKept || now.readAtMs - summary.readAtMs < UNCONFIRMED_READ_MS;
}

/**
 * What `summarizeEntries` makes of the session's entries (none: of an empty list), run again only when the session
 * changed: its file, its threads or its activity marker; a thread session's also after a while (`isReusable`).
 * - On disk too, so that a new process does not read every session ever run: that of a finished task (`done`,
 *   `cancelled`), of a file at rest and of a thread session with a marker, in
 *   `cache/sessions/<file name, without one the session id><cacheSuffix>`, one suffix per `summarizeEntries`
 * - Never kept when the engine was unreachable: the threads' messages are missing in it
 * - `summarizeEntries`' result must survive JSON; a changed shape raises `SNAPSHOT_VERSION`
 */
export async function cachedSummary<Summary extends SessionSummary>(session: AgentSession, cacheSuffix: string, summarizeEntries: (entries: Record<string, unknown>[]) => Summary): Promise<Summary> {
  const sessionPath = await sessionFile(session);
  const threads = await sessionThreads(session);
  const isThreadSession = threads.length > 0;
  if (sessionPath === null && !isThreadSession) return summarizeEntries([]);
  const stamp = await stampSession(session, sessionPath, threads);
  const cacheName = sessionPath === null ? session.id : basename(sessionPath);
  const cachePath = join(factoryHome(), "cache", "sessions", `${cacheName}${cacheSuffix}`);
  // SAFETY: the suffix in its key names the `summarizeEntries` that made it.
  const known = summaries.get(cachePath) as StampedSummary<Summary> | undefined;
  if (known !== undefined && isReusable(known, stamp)) return known;
  const cached: unknown = await readFile(cachePath, "utf8").then(JSON.parse, () => null).catch(() => null);
  if (isRecord(cached) && cached.version === SNAPSHOT_VERSION) {
    // SAFETY: a cache of this Snapshot version is a summary this module wrote; one written for another Snapshot shape
    // (or none) is read again and rewritten.
    const stored = cached as unknown as StampedSummary<Summary>;
    if (isReusable(stored, stamp)) return stored;
  }
  const { entries, isComplete } = await readSessionEntries(session);
  const summary = summarizeEntries(entries);
  if (!isComplete) {
    const tracked = summaryReads.getStore();
    if (tracked !== undefined) tracked.isComplete = false;
    return summary;
  }
  const stored = { ...summary, ...stamp };
  rememberSummary(cachePath, stored);
  const isWorthStoring = isThreadSession ? stamp.markedAtMs !== null : wasReadAtRest(stamp);
  if (isFinalSummary(summary) || isWorthStoring) {
    // Only a cache: on a failure the next listing reads the session again.
    await writeAtomic(cachePath, JSON.stringify({ ...stored, version: SNAPSHOT_VERSION })).catch(() => undefined);
  }
  return summary;
}

/** A scout's view, its own usage (contract runs: null once it began running without a session file), the tokens its session holds now and its first turn's usage. */
export type ScoutRead = { view: ScoutView; usage: Usage | null; context: number | null; firstTurn: Usage | null; sessionIds: string[] };

/** The scouts started for `caller`, oldest first; their sessions from the caller's agent records. */
export async function readScouts(caller: AgentCaller): Promise<ScoutRead[]> {
  const records = await readAgentRecords(caller);
  const reads = (await scoutDirs(caller)).map(async (dir) => {
    const facts = await scoutFacts(dir);
    const handle = facts.contextHandle;
    const session = agentSessions(records, handle).at(-1);
    const { ownUsage, context, firstTurnUsage, started } = session === undefined ? summarize([]) : await sessionSummary(session);
    const sessionUsage = ownUsage ?? { ...NO_USAGE };
    const hasEntries = started !== null;
    const isUnknown = !hasEntries && facts.runningSince !== null;
    const view: ScoutView = { ...facts, usage: hasEntries ? sessionUsage : null };
    return { view, usage: isUnknown ? null : sessionUsage, context, firstTurn: firstTurnUsage, sessionIds: agentSessionIds(records, handle) };
  });
  return (await Promise.all(reads)).sort((a, b) => a.view.createdAt.localeCompare(b.view.createdAt));
}

/** The end of each scout that ended, by agent handle. */
export function scoutLastFacts(scouts: readonly ScoutRead[]): [string, string][] {
  return scouts.flatMap(({ view }) => (view.endedAt === null ? [] : [[`scout:${view.id}`, view.endedAt] as [string, string]]));
}

/** The last fact its records hold of each run of the task, by agent handle: its coder's last state entry, its scouts' ends. */
export function taskLastFacts({ view, scouts }: TaskLook): Map<string, string> {
  const coder: [string, string][] = view.at === null ? [] : [[view.contextHandles.coder, view.at]];
  return new Map([...coder, ...scoutLastFacts(scouts)]);
}

const SPAN_END_STATES: readonly (State | null)[] = ["done", "cancelled", "blocked"];

/** From its launch to its last state entry while it rests (done, cancelled or blocked, not interrupted), else open. */
export function taskSpan(view: TaskView): GraphSpan {
  const isAtRest = SPAN_END_STATES.includes(view.state) && !view.interrupted;
  return { start: view.createdAt, end: isAtRest ? view.at : null };
}

/** A task's review records (contract review-records): its wave's `task_review` events of it; none outside a wave. */
function taskReviewRecords(taskId: string, wave: TaskWave): { usage: Usage | null }[] {
  if (wave === null || wave === "removed") return [];
  return wave.taskReviews.filter((review) => review.taskId === taskId);
}

/** What `taskLook` answers. */
export type TaskLook = { view: TaskView; ownUsage: Usage | null; firstTurnUsage: Usage | null; spent: Spent<State | "gates">["ms"]; scouts: ScoutRead[] };

/**
 * The task as clients see it, its coder's own usage (no reviews, no scouts; null: unknown, its session file missing
 * while no runner starts it), its wall time by state and its scouts.
 * `wave`: what it reads of its wave (`TaskWave`).
 */
export async function taskLook(record: TaskRecord, wave: TaskWave): Promise<TaskLook> {
  // Liveness before the state: a runner writes its last state before it exits, so a state read after a dead runner is
  // its last one; read the other way round, a runner that wrote `done` and exited in between looks interrupted.
  // The launch before the runner, for the same reason: the lock goes from the launching process to the runner.
  const isLaunching = await isBeingLaunched(record.id);
  const runners = await liveRunners(record);
  const running = isLaunching || runners.length > 0;
  const isQueuedForPiSlot = running && (await lookPiSlots()).waiting.some((owner) => owner.kind === "task" && owner.id === record.id);
  const waitingForSlot = (await isWaitingForCores(runners)) ? "cores" : isQueuedForPiSlot ? "pi-slot" : undefined;
  const session = { dir: record.sessionDir, id: record.sessionId };
  const sessionPath = await sessionFile(session);
  const { snapshot, ownUsage: sessionOwnUsage, firstTurnUsage, lastMessage, context, rounds, turnEnded, threadActivityAt } = await sessionSummary(session);
  const agents = snapshot?.task.agents ?? null;
  const ownUsage = sessionPath === null && !running ? null : (sessionOwnUsage ?? { ...NO_USAGE });
  const scouts = await readScouts({ kind: "task", id: record.id });
  const runs = [{ task: record.id, usage: ownUsage }, ...scouts.map((scout) => ({ task: record.id, usage: scout.usage }))];
  const usage = taskUsage(runs, taskReviewRecords(record.id, wave), record.id);
  // The task has a state once it wrote a `factory-state` entry.
  const last = snapshot?.at ? snapshot : null;
  const isCoderWorking = running && last?.state === "running" && !waitingForSlot && turnEnded === null;
  const silentSince = isCoderWorking ? await lastActivity(session, threadActivityAt) : null;
  const { sessionDir: _dir, contracts: _contracts, contractNotes: _notes, start: _oldStart, ...fields } = record as TaskRecord & { start?: string }; // an old record may still hold `start`
  const view: Omit<TaskView, "actions"> = {
    ...fields,
    role: record.role ?? "coder",
    contextHandles: { coder: `${record.role ?? "coder"}:${record.id}`, reviewer: record.wave === null ? null : `reviewer:${record.wave}` },
    sessionPath,
    state: last?.state ?? null,
    round: last?.round ?? null,
    reason: last?.reason ?? null,
    at: last?.at ?? null,
    question: last?.state === "waiting_answer" ? (last.question ?? null) : null,
    running,
    interrupted: (last === null || !isResting(last.state)) && !running,
    settings: snapshot?.task.settings ?? null,
    agents,
    rounds: agents === null ? [] : rounds.map(({ round, trigger }) => ({ round, trigger, coder: agents.coder })),
    usage,
    lastMessage,
    context,
    failure: last?.state === "blocked" ? last.failure : null,
    review: snapshot?.review ? answeredReview(snapshot.review) : null,
    minors: snapshot?.minors ?? [],
    notes: snapshot?.notes ?? [],
    merged: snapshot?.mergedCommit ?? null,
    mergedFiles: snapshot?.mergedFiles,
    mergedConfig: snapshot?.mergedConfig,
    ...(snapshot?.push ? { push: snapshot.push } : {}),
    flaky: snapshot?.flaky ?? [],
    ...(snapshot?.testSelection ? { testSelection: snapshot.testSelection } : {}),
    ...(waitingForSlot ? { waitingForSlot } : {}),
    silentSince: silentSince === null ? null : new Date(silentSince).toISOString(),
    ...(snapshot?.timeouts ? { timeouts: snapshot.timeouts } : {}),
  };
  const spent = snapshot ? spentUntil(snapshot, view.interrupted, new Date().toISOString()) : {};
  return { view: { ...view, actions: TASK_ACTIONS.filter((action) => refusal(view, action, wave) === null) }, ownUsage, firstTurnUsage, spent, scouts };
}

/**
 * When the session's agent last did something (epoch ms), null before anything: the last write of a Pi session's file; of
 * a session with engine threads, whose work is in their transcripts, `threadActivityAt` (its summary's).
 */
export async function lastActivity(session: AgentSession, threadActivityAt: string | null): Promise<number | null> {
  const isThreadSession = (await sessionThreads(session)).length > 0;
  if (isThreadSession) return threadActivityAt === null ? null : Date.parse(threadActivityAt);
  const path = await sessionFile(session);
  const file = path === null ? null : await stat(path).catch(() => null);
  return file?.mtimeMs ?? null;
}

/**
 * Why the task refuses `action`, null when it takes it: the one check of each task action, which its handler throws and
 * `TaskView.actions` lists. `wave`: what it reads of its wave. A task of a wave that no longer starts tasks takes
 * no more work but the answer to its question (invariant 2): from its review on, the gates and the reviewer have seen the
 * wave's central branch, and a commit of the task would reach it unseen (or, once merged, be lost). A done task its wave still
 * counts on (neither merged, cancelled nor removed) is not removed: removed, it would count as cancelled and strand the
 * tasks waiting for it; `waves.remove` removes it with its wave (`wave` null).
 */
export function refusal(view: Omit<TaskView, "actions">, action: TaskActionName, wave: TaskWave): FactoryError | null {
  const task = `task ${short(view.id)}`;
  const waveStage = wave === null || wave === "removed" ? wave : wave.stage;
  const refused = (why: string) => new FactoryError("refused", `${task} ${why}`);
  const leftBuilding = (what: string) =>
    wave === null || (wave !== "removed" && wave.startsTasks)
      ? null
      : refused(`belongs to wave ${short(view.wave)}, which is ${waveStage}: its tasks take no more work once it left building, ${what} is refused; give the work to the wave with waves.add`);
  // A resting task whose runner has not exited yet.
  const ending = view.running ? new FactoryError("busy", `the runner of ${task} is still ending, try again in a few seconds`) : null;
  switch (action) {
    case "tasks.retry":
      if (!view.interrupted && view.state !== "blocked" && view.state !== "cancelled") return refused(`is ${stateText(view)}, retry needs blocked, cancelled or interrupted`);
      return ending ?? leftBuilding("retry");
    case "tasks.cancel":
      return view.state !== null && isFinal(view.state) ? refused(`is ${view.state} already`) : null;
    case "tasks.remove":
      if (view.running) return refused("is running, cancel it first");
      if (view.state === "waiting_answer") return refused("waits for the answer to its question, answer it with tasks.message or cancel it first");
      if (view.state !== "done" || wave === null || wave === "removed" || wave.isFinal) return null;
      return refused(
        `is done in wave ${short(view.wave)}, which is ${waveStage}: the wave counts on it (removed, the tasks waiting for it could never start); remove it once the wave is merged or cancelled, or with its wave (waves.remove)`,
      );
    case "tasks.message":
      if (view.state === null) return refused("has not started yet, send the message once it runs");
      if (view.state === "merging") return refused(MERGING_REFUSAL);
      if (refusesDone(view.state, view.wave)) return refused(DONE_REFUSAL);
      return view.state === "waiting_answer" ? null : leftBuilding("a message");
  }
}

/**
 * No runner lives and nothing moves the task on by itself: its state is a resting one, or it is interrupted. A task
 * waiting for the factory (`isFactoryTurn`: its wave's reviewer) does not rest.
 */
export function rests(view: TaskView): boolean {
  return !view.running && (view.interrupted || (view.state !== null && isResting(view.state) && !isFactoryTurn(view.state)));
}

/** It rests and waits for someone: every resting state but `done`. */
export function needsAttention(view: TaskView): boolean {
  return rests(view) && view.state !== "done";
}

function stateText(view: Omit<TaskView, "actions">): string {
  if (view.interrupted) return view.state === null ? "interrupted (its runner ended before its first state)" : `interrupted (${view.state} when its runner ended, round ${view.round}, ${view.reason})`;
  if (view.state === null) return "starting";
  return `${view.state} (round ${view.round}, ${view.reason})`;
}

function answeredReviewData(review: RecordedReview): ReviewData {
  return answeredReview({ ...review, findings: readFindings(review.round, review.findings) });
}

function timelineKind(entry: Record<string, unknown>): { kind: TimelineKind; data: object } | undefined {
  const handOver = storedHandOver(entry);
  if (handOver !== null) return { kind: "coder", data: { text: handOverText(handOver) } };
  if (entry.type === "custom" && typeof entry.customType === "string" && isRecord(entry.data)) {
    const kind = CUSTOM_KINDS[entry.customType];
    if (kind === undefined) return undefined;
    return { kind, data: kind === "review" ? answeredReviewData(entry.data as unknown as RecordedReview) : entry.data };
  }
  if (entry.type !== "message" || !isRecord(entry.message)) return undefined;
  const text = messageText(entry.message);
  if (text.trim() === "") return undefined;
  if (entry.message.role === "assistant") return { kind: "coder", data: { text } };
  if (entry.message.role === "user" && !isFactoryPrompt(text)) return { kind: "user", data: { text } };
  return undefined;
}

const CUSTOM_KINDS: Record<string, TimelineKind | undefined> = {
  "factory-task": "task",
  "factory-round": "round",
  "factory-gate": "gate",
  "factory-review": "review",
  "factory-merge": "merge",
  "factory-state": "state",
  "factory-question": "question",
};

function timelineEntries(entries: Iterable<Record<string, unknown>>): TimelineEntry[] {
  const shown: TimelineEntry[] = [];
  for (const entry of entries) {
    const kind = timelineKind(entry);
    // The data of a `factory-*` entry is what `EntryData` of `state.ts` had the factory write for its kind.
    if (kind) shown.push({ at: typeof entry.timestamp === "string" ? entry.timestamp : "", ...kind } as TimelineEntry);
  }
  return shown;
}

/**
 * A thread's message as a Pi session holds it: a thread takes the factory's `custom_message`s (`factoryTexts`) as user
 * text, which Pi keeps apart from it.
 */
function asPiMessage(entry: Record<string, unknown>, factoryTexts: readonly string[]): Record<string, unknown> {
  if (!isRecord(entry.message) || entry.message.role !== "user") return entry;
  let text = messageText(entry.message);
  for (const factoryText of factoryTexts) text = text.replace(factoryText, "");
  return { ...entry, message: { role: "user", content: text.trim() } };
}

/** The timeline entries of the session's threads after the first `since`; `count`: how many are read with them. */
async function threadTimeline(session: AgentSession, since: number): Promise<{ entries: TimelineEntry[]; count: number }> {
  if ((await sessionThreads(session)).length === 0) return { entries: [], count: since };
  const threadEntries = (await agentSessionEntries(session)).filter((entry) => typeof entry.turn === "string");
  // Read after the threads: the factory logs a message before a thread takes it.
  const path = await sessionFile(session);
  const logEntries = path === null ? [] : await readJsonl<Record<string, unknown>>(path);
  const factoryTexts = logEntries.flatMap((entry) => (entry.type === "custom_message" && typeof entry.content === "string" ? [entry.content] : []));
  const shown = timelineEntries(threadEntries.map((entry) => asPiMessage(entry, factoryTexts)));
  // A thread the engine lost must not set the cursor back.
  return { entries: shown.slice(since), count: Math.max(since, shown.length) };
}

/** The entries of the session file's complete lines from byte `since` on; `next` is the end of the last one. */
async function logTimeline(record: TaskRecord, since: number): Promise<{ entries: TimelineEntry[]; next: number }> {
  const path = await sessionFile({ dir: record.sessionDir, id: record.sessionId });
  if (path === null) {
    if (since > 0) throw new FactoryError("invalid", `task ${short(record.id)} has no session file yet, since must be 0`);
    return { entries: [], next: 0 };
  }
  const size = (await stat(path)).size;
  if (since > size) throw new FactoryError("invalid", `since ${since} is past the end of the session file (${size} bytes)`);
  // Only the bytes from `since` on: a poll costs what was appended, not the whole session.
  const bytes = Buffer.from(await Bun.file(path).slice(since, size).arrayBuffer());
  const end = bytes.lastIndexOf(0x0a) + 1;
  if (end === 0) return { entries: [], next: since };
  return { entries: timelineEntries(jsonLines(bytes.subarray(0, end).toString("utf8"))), next: since + end };
}

/** One thread entry in the timeline's cursor; below it, the cursor is the byte offset in the session file. */
const THREAD_CURSOR_UNIT = 2 ** 32;

/** The task's entries after the cursor `since` (0: from the start), oldest first; `next` is the cursor behind them. */
export async function taskTimeline(record: TaskRecord, since: number): Promise<{ entries: TimelineEntry[]; next: number }> {
  const session = { dir: record.sessionDir, id: record.sessionId };
  const thread = await threadTimeline(session, Math.floor(since / THREAD_CURSOR_UNIT));
  const log = await logTimeline(record, since % THREAD_CURSOR_UNIT);
  const entries =
    thread.entries.length === 0 ? log.entries : [...log.entries, ...thread.entries].sort((a, b) => Date.parse(a.at) - Date.parse(b.at));
  return { entries, next: thread.count * THREAD_CURSOR_UNIT + log.next };
}

/** How long a finished task outside waves stays in the default listing, from its last state entry; the Plans tab's window. */
const RECENT_TASKS_MS = 7 * 24 * 60 * 60 * 1000;

/** Those of `records` in the default listing: unfinished, of a wave in `listedWaveIds`, or outside waves and ended within `RECENT_TASKS_MS`. */
export async function currentTasks(records: readonly TaskRecord[], listedWaveIds: ReadonlySet<string>): Promise<TaskRecord[]> {
  const oldestListedAt = Date.now() - RECENT_TASKS_MS;
  const isCurrent = await Promise.all(records.map((record) => isCurrentTask(record, listedWaveIds, oldestListedAt)));
  return records.filter((_record, index) => isCurrent[index]);
}

/** Asks the record first: the session's summary is read only where the record leaves the answer open. */
async function isCurrentTask(record: TaskRecord, listedWaveIds: ReadonlySet<string>, oldestListedAt: number): Promise<boolean> {
  const isInListedWave = record.wave !== null && listedWaveIds.has(record.wave);
  const isRecent = (at: string) => record.wave === null && Date.parse(at) >= oldestListedAt;
  if (isInListedWave || isRecent(record.createdAt)) return true;
  const { snapshot } = await sessionSummary({ dir: record.sessionDir, id: record.sessionId });
  const endedAt = snapshot !== undefined && isFinal(snapshot.state) ? snapshot.at : null;
  return endedAt === null || isRecent(endedAt);
}

/** The tasks of `repo` (every repository's without), only those in the tag group `tag` when given. */
export async function tasksIn(repo: string | undefined, tag: string | undefined): Promise<TaskRecord[]> {
  if (repo === undefined && tag === undefined) return listTasks();
  const chosen = (await indexedTasks()).filter((task) => (repo === undefined || task.repo === repo) && (tag === undefined || tagInGroup(task.tag, tag)));
  const records = await tasksWithIds(chosen.map((task) => task.id));
  return [...records.values()];
}

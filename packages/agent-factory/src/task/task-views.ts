/**
 * The task as clients see it (`TaskView`), read from the task's session file, and its timeline.
 * - One check per task action (`refusal`): the steps (`task-steps.ts`, `wave/wave-task-steps.ts`) throw it, `TaskView.actions` lists the actions
 *   without one
 * - A task of a wave takes more work only while its wave starts tasks, orchestrating or building (invariant 2); what it
 *   reads of its wave (`TaskWave`) its caller hands in: the wave tier's `taskWave` (`wave/wave-views.ts`) reads it
 * - A session's summary is parsed again only when its file changed; a finished task's, and any session's at rest, is
 *   cached on disk (`cachedSummary`). A session with engine threads is read through `agentSessionEntries` (its transcript
 *   grows without its file changing): only its finished summary is reused
 * - An agent's silence counts from its `lastActivity`: a thread's work never touches its session's file, and what the
 *   factory writes for it there or sends into its running turn is no sign of life
 * - The timeline of a thread's session merges its task log with its threads' messages. A later read can bring an entry
 *   older than one already read, so the cursor counts both sources apart (`THREAD_CURSOR_UNIT`)
 */
import type { AgentLaunch, Finding, GraphSpan, MinorFinding, NoteData, Settings, SlotWait, State, TaskRole, Timeout, Usage, WaveStage } from "../answers.ts";
import { readFile, stat } from "node:fs/promises";
import { basename, join } from "node:path";
import { DONE_REFUSAL, liveRunners, MERGING_REFUSAL, refusesDone } from "./launch.ts";
import { agentSessionIds, agentSessions, readAgentRecords, sessionFile, sessionThreads, type AgentCaller } from "../agents/agent-runs.ts";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { agentSessionEntries } from "../agents/thread-transcript.ts";
import { factoryHome } from "../base/settings.ts";
import { COMMIT_ASK_TYPE, isFactoryTurn, isFinal, isFactoryPrompt, messageText, rebuild, isResting, SNAPSHOT_VERSION, spentUntil, type RoundData, type StateData, type TaskAgents, type Trigger, type Snapshot, type Spent } from "./state.ts";
import type { TestSelection } from "./gates.ts";
import { listTasks, tagInGroup, type TaskRecord } from "./tasks.ts";
import { addUsage, FactoryError, isRecord, jsonLines, NO_USAGE, readJsonl, short, writeAtomic } from "../base/util.ts";
import { callUsage, taskUsage } from "../agents/metrics.ts";
import { scoutDirs, scoutFacts, type ScoutView } from "../agents/scouts.ts";
import { isWaitingForCores } from "../pool/core-budget.ts";
import { lookPiSlots } from "../pool/pi-slots.ts";

/** A task as every client sees it. `running`: a live runner holds the task. */
export interface TaskView {
  id: string;
  /** What its agent does: code or documentation. */
  role: TaskRole;
  /** Ids of the brainstorm ideas or decisions the task comes from; absent when none were named. */
  from?: string[];
  repo: string;
  branch: string;
  title: string;
  createdAt: string;
  tag: string;
  plan: string | null;
  /** The wave the task belongs to (`waves.start`, `waves.add`), null outside one. */
  wave: string | null;
  /** `contexts.get` handles of its coder and of its wave's reviewer; reviewer null outside a wave. */
  contextHandles: { coder: string; reviewer: string | null };
  /** The Pi session that started the task (a wave's task: the wave's); null when none did (CLI). */
  origin: string | null;
  sessionId: string;
  sessionPath: string | null;
  state: State | null;
  round: number | null;
  reason: string | null;
  /** The timestamp of the last `factory-state` entry. */
  at: string | null;
  /** The coder's open question (`factory_ask_supervisor`) while the state is `waiting_answer`, else null. */
  question: string | null;
  running: boolean;
  /** No runner lives and the state does not rest: `running` or `merging` (it crashed, the host rebooted), or none yet (its runner died before its first state). */
  interrupted: boolean;
  /** What its runner waits for: cores for a gate, a pi-slot for its coder; absent otherwise. */
  waitingForSlot?: SlotWait;
  /**
   * While a live runner holds it `running`: the last activity (`lastActivity`) of the agent at work, null while none is. The coder works
   * while its turn is open (its session's last entry is no finished assistant message); after the turn the factory's
   * steps run (gates, hooks, merge), which are no silence. A wait for cores or a slot is no silence either.
   */
  silentSince: string | null;
  /** The limits its steps ran into, oldest first; absent before the first. */
  timeouts?: Timeout[];
  /** The settings of the session's `factory-task` entry, null before it. */
  settings: Settings | null;
  /** The task's recorded launches (`factory-task` entry), null before it. */
  agents: TaskAgents | null;
  /** One per `factory-round` entry, oldest first; [] before the first. */
  rounds: TaskRound[];
  /** Its whole usage (`taskUsage`): its coder's calls, its scouts' and its review records; cost in dollars, unrounded. Null: unknown. */
  usage: Usage | null;
  /** The coder's last message (its text), null before one. The answer to the commit message ask does not count. */
  lastMessage: string | null;
  /** The tokens its coder's session holds now (`SessionSummary.context`), null before a model request. */
  context: number | null;
  /**
   * Why the task is blocked, from the round it stopped in: the failed gate (`<argv> (exit N)` and its output tail) or
   * the failed merge's error; null unless the state is `blocked` and one of them says why.
   */
  failure: string | null;
  /** The task's last review (`factory-review`), null before one. */
  review: { round: number; status: string; approved: boolean; findings: Finding[] } | null;
  /** The minor findings of every review (`factory-review`), oldest first: stored, they never start a round. */
  minors: MinorFinding[];
  /** The coder's contract change requests and risks (`factory_note`), oldest first: open points. */
  notes: NoteData[];
  /** The commit the last successful merge landed, null before one. */
  merged: string | null;
  /** The last merge's `MergeData.files` and `MergeData.config`. */
  mergedFiles?: number;
  mergedConfig?: boolean;
  /** What the last landing's push did. */
  push?: string;
  /** The `flaky` names of the task's gate records (steps that failed and then passed on their rerun), in order. */
  flaky: string[];
  /** What the task's latest gate step that printed a selection line said it ran. */
  testSelection?: TestSelection;
  /** The task actions the core would accept now (`remove` maybe only with `force`). */
  actions: TaskActionName[];
}

/** A round of a task and the agents it ran with. */
export interface TaskRound {
  round: number;
  trigger: Trigger;
  coder: AgentLaunch;
}

const TASK_ACTIONS = ["tasks.retry", "tasks.cancel", "tasks.remove", "tasks.message"] as const;
export type TaskActionName = (typeof TASK_ACTIONS)[number];

export type TimelineKind = "task" | "round" | "gate" | "review" | "merge" | "state" | "coder" | "user" | "question";

/** `coder`/`user` data is `{text}`; the others carry the `factory-*` entry's data unchanged. */
export interface TimelineEntry {
  at: string;
  kind: TimelineKind;
  data: object;
}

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
  lastMessage: string | null;
  /** The tokens the session holds now: the input side of its last model request (input + cache read + cache write). */
  context: number | null;
  /** One per `factory-round` entry, oldest first. */
  rounds: RoundData[];
  /** When the coder's turn ended (its last message is a finished assistant message; compaction and custom entries after it do not reopen the turn), null while it is open. */
  turnEnded: string | null;
  /** The handoff of the coder's report (`reportHandoff`), null when its report has none or an empty one. */
  handoff: string | null;
  /** When the coder first reported a handoff; a later round's rewrite keeps it. Null without a handoff. */
  handoffAt: string | null;
}

/** A line that opens a handoff: `Handoff` first, after heading and emphasis marks; the label with its `:` and closing marks. */
const HANDOFF_LABEL = /^[\s#*_]*handoff(?=[\s:*_]|$)[*_]*:?[*_]*/i;

/**
 * The handoff a report holds (contract coder-handoffs): from its last line labelled `Handoff` to its end, the
 * label left out. Null without such a line; "" when only whitespace follows the label.
 */
function reportHandoff(text: string): string | null {
  const lines = text.split("\n");
  const labelIndex = lines.findLastIndex((line) => HANDOFF_LABEL.test(line));
  if (labelIndex === -1) return null;
  const afterLabel = lines[labelIndex].replace(HANDOFF_LABEL, "");
  return [afterLabel, ...lines.slice(labelIndex + 1)].join("\n").trim();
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
 * The plugin's reducer (`rebuild`), and what no custom entry holds: usage, the coder's last message and the handoff of
 * its report, the last message holding a `Handoff` label (neither counts its answer to the commit message ask).
 */
export function summarize(entries: Record<string, unknown>[]): SessionSummary {
  let ownUsage: Usage | null = null;
  let firstTurnUsage: Usage | null = null;
  let lastMessage: string | null = null;
  let handoff: string | null = null;
  let handoffAt: string | null = null;
  let context: number | null = null;
  let answeringCommitAsk = false;
  let threadActivityAt: string | null = null;
  let openTurn: unknown;
  const rounds: SessionSummary["rounds"] = [];
  for (const entry of entries) {
    if (isThreadActivity(entry, openTurn)) threadActivityAt = String(entry.timestamp);
    if (entry.type === "message") openTurn = entry.turn;
    if (entry.type === "custom" && entry.customType === "factory-round") rounds.push(entry.data as RoundData);
    if (entry.type === "custom_message" && entry.customType === COMMIT_ASK_TYPE) answeringCommitAsk = true;
    if (entry.type === "custom" && entry.customType === "factory-round") answeringCommitAsk = false;
    const requestUsage = callUsage(entry);
    ownUsage = addUsage(ownUsage, requestUsage);
    if (entry.type !== "message" || !isRecord(entry.message)) continue;
    const message = entry.message;
    const text = messageText(message).trim();
    if (message.role === "user" && !isFactoryPrompt(text)) answeringCommitAsk = false;
    if (message.role !== "assistant") continue;
    if (text !== "" && !answeringCommitAsk) {
      lastMessage = text;
      const reported = reportHandoff(text);
      if (reported !== null) {
        handoff = reported === "" ? null : reported;
        handoffAt = handoff === null ? null : (handoffAt ?? String(entry.timestamp));
      }
    }
    firstTurnUsage ??= requestUsage;
    if (requestUsage !== null) context = requestUsage.input + requestUsage.cacheRead + requestUsage.cacheWrite;
  }
  const lastMessageEntry = entries.findLast((entry) => entry.type === "message");
  const lastMessageRecord = lastMessageEntry?.message as Record<string, unknown> | undefined;
  const isTurnEnded = lastMessageRecord?.role === "assistant" && lastMessageRecord.stopReason !== "toolUse";
  const started = entries.length === 0 ? null : String(entries[0].timestamp);
  return { snapshot: rebuild(entries), ownUsage, firstTurnUsage, started, threadActivityAt, lastMessage, context, rounds, turnEnded: isTurnEnded ? String(lastMessageEntry?.timestamp) : null, handoff, handoffAt };
}

/** How long a session's file must be unchanged before its summary is stored: one still being written is not stored on every read. */
const AT_REST_MS = 5 * 60_000;

/**
 * Summaries read in this process, by cache path, with the file's size and mtime: a poll parses only what changed. At
 * most `MAX_SUMMARIES`, the least recently stored go first: a long-lived host lists tasks for months.
 */
const summaries = new Map<string, SessionSummary & { size: number; mtimeMs: number }>();
const MAX_SUMMARIES = 500;

/** The summary of the session (none: empty), from `cachedSummary`. */
export async function sessionSummary(session: AgentSession): Promise<SessionSummary> {
  return cachedSummary(session, ".json", summarize);
}

const isFinalSummary = ({ snapshot }: SessionSummary): boolean => snapshot !== undefined && isFinal(snapshot.state);

/**
 * What `summarizeEntries` makes of the session's entries (none: of an empty list), run again only when its file's size or
 * mtime changed. That of a finished task (`done`, `cancelled`) or of a file at rest is kept on disk too, so a new
 * process does not parse every session ever run: `cache/sessions/<file name><cacheSuffix>`, one suffix per
 * `summarizeEntries`. Its result must survive JSON; a changed shape raises `SNAPSHOT_VERSION`.
 */
export async function cachedSummary<Summary extends SessionSummary>(session: AgentSession, cacheSuffix: string, summarizeEntries: (entries: Record<string, unknown>[]) => Summary): Promise<Summary> {
  const sessionPath = await sessionFile(session);
  const isThreadSession = (await sessionThreads(session)).length > 0;
  if (sessionPath === null) return summarizeEntries(isThreadSession ? await agentSessionEntries(session) : []);
  const file = await stat(sessionPath).catch(() => null);
  const cachePath = join(factoryHome(), "cache", "sessions", `${basename(sessionPath)}${cacheSuffix}`);
  const isReusable = (summary: SessionSummary) => !isThreadSession || isFinalSummary(summary);
  if (file !== null) {
    // SAFETY: the suffix in its key names the `summarizeEntries` that made it.
    const known = summaries.get(cachePath) as (Summary & { size: number; mtimeMs: number }) | undefined;
    if (known?.size === file.size && known.mtimeMs === file.mtimeMs && isReusable(known)) return known;
    const cached: unknown = await readFile(cachePath, "utf8").then(JSON.parse, () => null).catch(() => null);
    if (isRecord(cached) && cached.version === SNAPSHOT_VERSION && cached.size === file.size && cached.mtimeMs === file.mtimeMs) {
      // SAFETY: a cache of this Snapshot version and file size and mtime is a summary this module wrote; one written
      // for another Snapshot shape (or none) is read again and rewritten.
      const stored = cached as unknown as Summary;
      if (isReusable(stored)) return stored;
    }
  }
  const summary = summarizeEntries(await agentSessionEntries(session));
  if (file === null) return summary;
  const stored = { ...summary, size: file.size, mtimeMs: file.mtimeMs };
  summaries.delete(cachePath);
  if (summaries.size >= MAX_SUMMARIES) summaries.delete(summaries.keys().next().value as string);
  summaries.set(cachePath, stored);
  const isAtRest = Date.now() - file.mtimeMs >= AT_REST_MS;
  if (isFinalSummary(summary) || (isAtRest && !isThreadSession)) {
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
  const runners = await liveRunners(record);
  const running = runners.length > 0;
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
  const { sessionDir: _dir, contracts: _contracts, contractNotes: _notes, start: _start, ...fields } = record;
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
    review: snapshot?.review ?? null,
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

function timelineKind(entry: Record<string, unknown>): { kind: TimelineKind; data: object } | undefined {
  if (entry.type === "custom" && typeof entry.customType === "string" && isRecord(entry.data)) {
    const kind = CUSTOM_KINDS[entry.customType];
    return kind === undefined ? undefined : { kind, data: entry.data };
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
    if (kind) shown.push({ at: typeof entry.timestamp === "string" ? entry.timestamp : "", ...kind });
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
  const records = await listTasks(repo);
  return tag === undefined ? records : records.filter((record) => tagInGroup(record.tag, tag));
}

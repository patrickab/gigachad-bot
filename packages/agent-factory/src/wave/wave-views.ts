/**
 * The wave as clients see it: its look (`lookWave`), its tasks' views (`taskView`, `waveTaskViews`), its agents' rows
 * (`agentRow`, the one row builder) and the checks of rest and attention the runner, the plugin and the notifier ask.
 * - A look reads the records of its wave's started tasks alone: its cost does not grow with the tasks of other waves
 * - Every agent row comes from `agentRow`; an agent's sessions only from its caller's agent records (`agent-runs.ts`),
 *   every other field from the caller's state
 * - While an orchestrator turn runs the view names no standstill; the look still names its tasks (`standstillKeys`), whose
 *   notices the notifier holds back
 * - A runner that records an interrupted task as the standstill rests on purpose: its wave is not interrupted
 * - A merged wave's map update (`wave-map-update.ts`) can outlive the landing: the wave shows as final and that scout as
 *   done, not as at work
 * - Imports nothing above wave/: the answers joining plans, the brainstorm and the tree live in `src/views/`
 */
import { FINAL_SCOUT_STATES, type AgentRow, type AgentRun, type ListedTask, type MinorFinding, type ScoutRow, type Standstill, type State, type TaskView, type Unknown, type Usage, type WaveDeclaration, type WaveView } from "../answers.ts";
import { notedWaitEnd } from "../agents/rate-limit-wait.ts";
import { lastActivity, readScouts, refusal, scoutLastFacts, sessionSummary, taskLastFacts, taskLook, type ScoutRead, type SessionSummary, type TaskLook, type TaskWave } from "../task/task-views.ts";
import { answeredReview } from "../task/findings.ts";
import { minorFindings, type Spent } from "../task/state.ts";
import { tasksWithIds, type TaskRecord } from "../task/tasks.ts";
import { addUsage, cacheHitRate, FactoryError, NO_USAGE } from "../base/util.ts";
import { awaitsOrchestratorAnswer, openOrchestratorQuestion } from "./wave-questions.ts";
import { awaitsStandstillTurn, waveRests, waveAttention, waveFinal, waveClosed, waveSpentUntil, activeStages, type FoldedWave, type JudgedReview, type WaveEvent, type WaveFile, type WaveFold } from "./wave-record.ts";
import { isWaveId, upstreamsHolding } from "../wave-graph/upstreams.ts";
import { listWaves, readWave, liveWaveRunners, waveLockPath } from "./wave-store.ts";
import { openConflict, readyForReview, stackOf, standstillOf, startsTasks, unreachableKeys, waveTaskState, type StandstillJudgement, type TaskStates } from "./wave-tasks.ts";
import type { LandedCommit } from "../base/landed-commits.ts";
import { lockHeld } from "../base/lock.ts";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { agentSessionIds, agentSessions, readAgentRecords, type AgentRecord } from "../agents/agent-runs.ts";
import { runsUsage, taskCount, unknownRuns, waveTime } from "../agents/metrics.ts";
import { isWaitingForCores } from "../pool/core-budget.ts";
import { lookPiSlots } from "../pool/pi-slots.ts";
import { namedUpstreams, removalBlockers, wavesLinkedTo, waveUpstreams, type WaveUpstream } from "./wave-links.ts";
import { queueStalled, waveWaitDetail } from "./wave-queue.ts";
import { orchestratorHome, readWaveOrchestrator, turnsTime, type WaveOrchestrator } from "./orchestrator-session.ts";

/**
 * What the task's view reads of its wave (`TaskWave`): null outside one, `removed` when its wave is gone. `known`: the
 * fold the caller read already (`waveTaskViews`).
 */
export async function taskWave(record: TaskRecord, known?: WaveFold): Promise<TaskWave> {
  if (record.wave === null) return null;
  let fold = known;
  try {
    fold ??= (await readWave(record.wave)).fold;
  } catch (error) {
    if (error instanceof FactoryError && error.code === "not_found") return "removed";
    throw error;
  }
  return { stage: fold.stage, isFinal: waveFinal(fold.stage), startsTasks: startsTasks(fold.stage), taskReviews: fold.taskReviews };
}

export async function taskView(record: TaskRecord): Promise<TaskView> {
  return (await taskLook(record, await taskWave(record))).view;
}

/** The listed views of `records`, each wave read once however many of its tasks are listed; one of `readWaves`, which the caller read already, not again. */
export async function listedTasks(records: readonly TaskRecord[], readWaves: readonly FoldedWave[] = []): Promise<ListedTask[]> {
  const readFolds = new Map<string | null, WaveFold>(readWaves.map(({ fold }) => [fold.id, fold]));
  const waves = new Map<string | null, Promise<TaskWave>>();
  return Promise.all(records.map(async (record) => {
    const wave = waves.get(record.wave) ?? taskWave(record, readFolds.get(record.wave));
    waves.set(record.wave, wave);
    const { lastMessage: _message, review: _review, minors: _minors, notes: _notes, rounds: _rounds, ...listed } = (await taskLook(record, await wave)).view;
    return listed;
  }));
}

/** A wave's or its task's review as published: without what only its later steps read. */
export function publishedReview<Review extends JudgedReview>({ answers: _answers, earlier: _earlier, ruled: _ruled, ...review }: Review) {
  return answeredReview(review);
}

/** The wave actions whose allowance `WaveView.actions` lists. */
type WaveActionName = "waves.add" | "waves.retry" | "waves.cancel" | "waves.remove";

/**
 * The looks of the wave's started tasks by key (`taskLook`), with their views and wall time by state as maps of their
 * own. A started task whose record is gone (removed) or invalid counts as `cancelled`, it never finishes, and is listed in
 * `missing`: its agent's usage is unknown.
 */
export async function waveTaskViews(
  fold: WaveFold,
): Promise<{ states: TaskStates; looks: Map<string, TaskLook>; views: Map<string, TaskView>; spents: Map<string, Spent<State | "gates">["ms"]>; missing: WaveFold["tasks"] }> {
  const started = fold.tasks.filter((task) => task.started);
  const records = await tasksWithIds(started.map((task) => task.id));
  const states = new Map<string, State | null>();
  const looks = new Map<string, TaskLook>();
  const missing: WaveFold["tasks"] = [];
  await Promise.all(
    started.map(async (task) => {
      const record = records.get(task.id);
      if (record === undefined) {
        states.set(task.key, "cancelled");
        missing.push(task);
        return;
      }
      const look = await taskLook(record, await taskWave(record, fold));
      looks.set(task.key, look);
      states.set(task.key, look.view.state);
    }),
  );
  const ofLooks = <T>(field: (look: TaskLook) => T) => new Map([...looks].map(([key, look]) => [key, field(look)]));
  return { states, looks, views: ofLooks((look) => look.view), spents: ofLooks((look) => look.spent), missing };
}

/** The ids of the upstreams that have a wave; of a removed one that the wave itself names, its id. */
function upstreamIds(upstreams: readonly Pick<WaveUpstream, "link" | "wave">[]): string[] {
  return upstreams.map(({ wave, link }) => wave?.id ?? link.id).filter(isWaveId);
}

/**
 * No runner lives and nothing moves the wave on by itself: its stage is a resting one, it is interrupted, or it is
 * stuck (it stands still and its orchestrator, if any, was told). A queued wave does not rest: it starts once its
 * upstreams let it, also behind a cancelled one, whose goal can get a new wave.
 */
export function waveLookRests({ view }: { view: WaveView }): boolean {
  return view.interrupted || (!view.running && (view.stuck || (view.stage !== "queued" && waveRests(view.stage))));
}

/**
 * It waits for the supervisor (invariant 8): resting `blocked` or interrupted, or stuck (whether or not its runner has
 * rested yet).
 */
export function waveNeedsAttention(look: { view: WaveView }): boolean {
  return look.view.stuck || (waveLookRests(look) && look.view.attention);
}

/**
 * A wave's view and the log it was folded from (a notice keys on it), its agents, when it left the queue and when it
 * reached its final stage. `orchestrator`: its session read once for the look, null before its first turn. `runs`: its
 * agents' runs and the unknown runs of tasks whose record is gone; `unknown`: the runs of unknown usage. `taskLooks`:
 * its started tasks' looks by key. `lastFacts`: the time of the last fact its records hold of each agent's run, by
 * handle (`waveLastFacts`); an agent without one is absent. `standstillKeys`: the tasks that hold a wave that stands
 * still, also while an orchestrator turn runs; empty when it does not.
 */
export type WaveLook = { view: WaveView; events: WaveEvent[]; orchestratorUsage: Usage | null; orchestrator: WaveOrchestrator | null; agents: AgentRow[]; runs: AgentRun[]; unknown: Unknown[]; began: string | null; ended: string | null; taskLooks: ReadonlyMap<string, TaskLook>; lastFacts: ReadonlyMap<string, string>; standstillKeys: string[] };

/** What a row takes from its agent's sessions (or the records of their spending): `usage` its own calls, null: unknown. */
type SessionPart = Pick<AgentRow, "usage" | "context" | "firstTurn" | "sessionIds">;
/** What a row takes from its caller's state, its run's place among it. */
type CallerPart = Omit<AgentRow, "id" | "type" | "usage" | "cacheHit" | "context" | "firstTurn" | "sessionIds">;

/**
 * The one row builder of every agent, its run (`AgentRun`, contract `metrics`) included: `handle` (`<type>:<id>`, the
 * handle of its agent records) names it and its type; `cacheHit` from its usage.
 */
export function agentRow(handle: string, caller: CallerPart, sessions: SessionPart): AgentRow {
  const type = handle.slice(0, handle.indexOf(":")) as AgentRow["type"];
  const { usage, context, firstTurn, sessionIds } = sessions;
  return { id: handle, type, ...caller, usage, cacheHit: cacheHitRate(usage), context, firstTurn, sessionIds };
}

/** What a row takes from a session file it has: its own calls, a session without a call has zero usage. */
export const sessionPart = (summary: SessionSummary): Omit<SessionPart, "sessionIds"> => ({ usage: summary.ownUsage ?? { ...NO_USAGE }, context: summary.context, firstTurn: summary.firstTurnUsage });

/** Where a run belongs (contract wave-metrics-specification-39/runs). */
export type RunPlace = Pick<AgentRun, "origin" | "plan" | "wave" | "task">;

/** The place of the wave's own agents (`task` null) and of its task `task`'s. */
function wavePlace(fold: WaveDeclaration, task: string | null): RunPlace {
  return { origin: fold.origin, plan: fold.plan, wave: fold.id, task };
}

export function byStarted<Row extends AgentRow>(rows: Row[]): Row[] {
  return rows.sort((a, b) => a.started.localeCompare(b.started));
}

/** Why the wave starts no other task now: a conflict's task comes first. Null when none is held back. */
function conflictHoldDetail(fold: WaveFold, states: TaskStates): string | null {
  const conflict = startsTasks(fold.stage) ? openConflict(fold, states) : null;
  if (conflict === null) return null;
  const isHeldBack = fold.tasks.some((task) => task.key !== conflict.key && waveTaskState(task, states) === "pending");
  return isHeldBack ? `its other tasks start once ${conflict.key} resolved the conflict on ${conflict.files.join(", ")}` : null;
}

/** The wave's standstill with the waves that wait for it; null without a judgement. `waves`: every open one. */
async function waveStandstill(fold: WaveFold, judgement: StandstillJudgement | null, waves: readonly FoldedWave[]): Promise<Standstill | null> {
  if (judgement === null) return null;
  const waiting = await wavesLinkedTo(fold, waves);
  return { ...judgement, waiting: waiting.map(({ id, tag }) => ({ id, tag })) };
}

/** Whether the runner recorded the interrupted task of the standstill since `since` and rested on it, rather than dying with the task. */
function isInterruptionRecorded(events: readonly WaveEvent[], since: string): boolean {
  const inForce = events.findLast((event) => event.kind === "stage");
  return inForce?.standstill === "task_interrupted" && inForce.at >= since;
}

/**
 * The wave `id` as clients see it: its fold, its tasks' states and usage, whether its runner lives, its agents and
 * runs. `known`: waves read already, every open one among them (else the open ones are read). Final ones are not needed:
 * they neither wait for this wave nor block its removal, and `waveUpstreams` reads each wave it misses there.
 */
export async function lookWave(id: string, known?: readonly FoldedWave[]): Promise<WaveLook> {
  // Liveness before the log: a runner writes its last stage before it exits, so the log read after a dead runner is its
  // last one. A copy read before, by a runner that wrote `merged` and exited since, would look interrupted.
  const runners = await liveWaveRunners(id);
  // A poke's lock before its runner has it counts too: the wave is starting, not interrupted.
  const held = runners.length > 0 || (await lockHeld(waveLockPath(id)));
  const file = await readWave(id);
  const full = file.fold;
  const { overrides: _overrides, base: _base, contracts: _contracts, isBuilt: _isBuilt, conflicts: _conflicts, taskReviews: _taskReviews, taskPasses: _taskPasses, fixes: _fixes, reviewBegan: _began, gatedCommit: _gated, started: _started, spent: _spent, kept: _kept, ...fold } = full;
  const { states, looks, views, spents, missing } = await waveTaskViews(full);
  const running = runners.length > 0;
  const isWaitingForPiSlot = (await lookPiSlots()).waiting.some((owner) => owner.kind === "wave" && owner.id === id);
  const waitingForSlot = (await isWaitingForCores(runners)) ? "cores" : isWaitingForPiSlot ? "pi-slot" : null;
  const waves = known ?? (await listWaves({ scope: "open" }));
  // A final wave waits for nothing: its upstreams are only listed, without running git for their states.
  const isFinal = waveFinal(fold.stage);
  const upstreams = isFinal ? [] : await waveUpstreams(full, waves);
  const listedUpstreams = isFinal ? await namedUpstreams(full, waves) : upstreams;
  const stackedOn = full.started ? upstreamIds(upstreamsHolding("merge", upstreams)) : [];
  const waveRecords = await readAgentRecords({ kind: "wave", id });
  const orchestrator = await readWaveOrchestrator(full, file.events, waveRecords, views);
  const judgement = standstillOf(full, states, views, openOrchestratorQuestion(file.events) !== null);
  const isTurnRunning = orchestrator !== null && orchestrator.subject !== null;
  const standstill = await waveStandstill(full, isTurnRunning ? null : judgement, waves);
  const stuck = standstill !== null && !awaitsStandstillTurn(file.events, full.goal !== undefined, standstill);
  const isWaitingForAnswer = awaitsOrchestratorAnswer(full, file.events);
  // A crash that ended the wave's runner and a task's leaves work `waves.retry` takes up: no rest, although it stands still.
  const isRestingStuck = stuck && (standstill.cause !== "task_interrupted" || isInterruptionRecorded(file.events, standstill.since));
  const interrupted = (!waveRests(fold.stage) && !held && !isRestingStuck && !isWaitingForAnswer) || (await queueStalled(full, upstreams, running));
  const tasks = fold.tasks.map((task) => {
    const state = waveTaskState(task, states);
    const isStacked = task.started && state !== "done" && state !== "cancelled";
    const taskView = views.get(task.key);
    const time = Object.values(spents.get(task.key) ?? {}).reduce((total, ms) => total + ms, 0);
    return { key: task.key, title: task.title, after: task.after, stackedOn: isStacked ? stackOf(full, task.key, states) : [], model: task.model, role: task.role ?? "coder", taskId: task.started ? task.id : null, sessionId: task.sessionId, state, interrupted: taskView?.interrupted ?? false, usage: taskView?.usage ?? null, context: taskView?.context ?? null, time, id: task.id, merged: taskView?.merged ?? null };
  });
  const reviews = fold.reviews.map(publishedReview);
  const minors: MinorFinding[] = [
    ...fold.tasks.flatMap((task) => (views.get(task.key)?.minors ?? []).map((minor) => ({ ...minor, task: task.key }))),
    ...fold.reviews.flatMap((review) => minorFindings(review.round, review.findings)),
  ];
  const notes = fold.tasks.flatMap((task) => (views.get(task.key)?.notes ?? []).map((note) => ({ ...note, task: task.key })));
  const waveScoutReads = await readScouts({ kind: "wave", id: fold.id });
  const scouts = waveScoutReads.map(scoutRow);
  const scouting = !isFinal && scouts.some((scout) => scout.state === "running");
  const orchestrating = fold.stage === "orchestrating" && orchestrator?.subject === "orchestrating";
  const stages = activeStages({ stage: fold.stage, tasks: tasks.map((task) => task.state), scouting, orchestrating });
  // The predicates of the wave actions' own checks, as one list for clients.
  const allowed: Record<WaveActionName, boolean> = {
    "waves.add": !waveClosed(fold.stage),
    "waves.retry": (fold.stage === "blocked" && fold.reason !== "rejected") || interrupted,
    "waves.cancel": !waveFinal(fold.stage),
    // `tasks.remove` of a task maybe only with force, as for the task itself; its done tasks go with the wave. Not
    // while a wave or a goal still needs it.
    "waves.remove": !running && [...views.values()].every((view) => refusal(view, "tasks.remove", null) === null) && (await removalBlockers(full, waves)).length === 0,
  };
  const actions = (Object.keys(allowed) as WaveActionName[]).filter((name) => allowed[name]);
  const attention = interrupted || stuck || waveAttention(fold.stage);
  const time = waveTime({ stages: waveSpentUntil(full, interrupted, new Date().toISOString()), gates: full.gates, reviews }, [...spents.values()]);
  const reviewerReads = await readReviewerSessions(waveRecords, `reviewer:${fold.id}`);
  const silentSince = running ? await reviewerSilentSince(full, [...views.values()], reviewerReads) : null;
  const isReviewerWorking = running && isReviewerLaunched(full, [...views.values()]);
  const agents = await waveAgents(full, isReviewerWorking, looks, orchestrator, reviewerReads, waveScoutReads, waveRecords);
  const runs = [...agents, ...missing.map((task) => missingTaskRun(full, task))];
  const detail = conflictHoldDetail(full, states) ?? (await waveWaitDetail(full, upstreams, readyForReview(full, states))) ?? fold.detail;
  const view: WaveView = { ...fold, reviews, after: upstreamIds(listedUpstreams), detail, stackedOn, stages, scouts: scouting || fold.stage === "orchestrating" ? scouts : [], minors, notes, running, interrupted, standstill, stuck, unreachable: unreachableKeys(full, states), attention, tasks, counts: taskCount(tasks), usage: runsUsage(runs), time, silentSince, actions, ...(waitingForSlot ? { waitingForSlot } : {}) };
  const began = full.started ? (file.events.find((event) => event.kind === "start")?.at ?? full.createdAt) : null;
  const ended = waveFinal(full.stage) ? full.spent.since : null;
  const lastFacts = waveLastFacts(full, orchestrator, waveScoutReads, looks);
  return { view, events: file.events, orchestratorUsage: orchestrator?.summary.ownUsage ?? null, orchestrator, agents, runs, unknown: unknownRuns(runs), began, ended, taskLooks: looks, lastFacts, standstillKeys: judgement?.tasks ?? [] };
}

/** The last fact of each agent's run: the orchestrator's last write, the reviewer's latest pass, each scout's end, each task's (`taskLastFacts`). */
function waveLastFacts(fold: WaveFold, orchestrator: WaveOrchestrator | null, waveScoutReads: ScoutRead[], looks: Map<string, TaskLook>): Map<string, string> {
  const orchestratorLast = orchestrator?.turns.at(-1)?.last;
  const latestPass = [...fold.taskReviews, ...fold.reviews].map((pass) => pass.at).sort().at(-1);
  const facts = new Map(scoutLastFacts(waveScoutReads));
  if (orchestratorLast !== undefined) facts.set(`orchestrator:${fold.id}`, orchestratorLast);
  if (latestPass !== undefined) facts.set(`reviewer:${fold.id}`, latestPass);
  for (const look of looks.values()) for (const [handle, at] of taskLastFacts(look)) facts.set(handle, at);
  return facts;
}

/** The run of a started task whose record is gone: its usage unknown. */
function missingTaskRun(fold: WaveFold, task: WaveFold["tasks"][number]): AgentRun {
  const role = task.role ?? "coder";
  return { id: `${role}:${task.id}`, type: role, ...wavePlace(fold, task.id), started: fold.createdAt, time: null, usage: null, firstTurn: null, active: false };
}

/** The agents of a wave by `started`: its orchestrator, its reviewer, the agent of each started task, every scout of the wave and its tasks. `isReviewerWorking`: a review is under way. */
async function waveAgents(
  fold: WaveFold,
  isReviewerWorking: boolean,
  looks: Map<string, TaskLook>,
  orchestrator: WaveOrchestrator | null,
  reviewerReads: readonly ReviewerSessionRead[],
  waveScoutReads: ScoutRead[],
  waveRecords: readonly AgentRecord[],
): Promise<AgentRow[]> {
  const rows: AgentRow[] = [];
  if (orchestrator !== null) rows.push(orchestratorRow(fold, orchestrator, agentSessionIds(waveRecords, `orchestrator:${fold.id}`)));
  const reviewerSessions = reviewerSessionPart(reviewerReads, waveRecords, `reviewer:${fold.id}`);
  if (reviewerSessions !== null) rows.push(reviewerRow(fold, isReviewerWorking, looks, reviewerSessions));
  rows.push(...waveScoutReads.map((scout) => waveScoutRow(fold, scout)));
  for (const task of fold.tasks) {
    const look = looks.get(task.key);
    if (look === undefined) continue;
    const place = wavePlace(fold, look.view.id);
    rows.push(coderRow(task.key, look, place, fold.tag));
    rows.push(...look.scouts.map((scout) => scoutAgentRow(scout, place, fold.tag)));
  }
  return byStarted(rows);
}

function orchestratorRow(fold: WaveFold, orchestrator: WaveOrchestrator, sessionIds: string[]): AgentRow {
  const { turns, summary, subject, agent } = orchestrator;
  const idle = waveFinal(fold.stage) ? "done" : "idle";
  const status = subject === null ? idle : typeof subject === "object" ? "answering" : subject;
  const description = subject === null ? "idle" : typeof subject === "object" ? `answering ${subject.task}` : subject;
  const started = turns[0]?.began ?? summary.started ?? fold.createdAt;
  const caller = { ...wavePlace(fold, null), started, time: turnsTime(turns), agent, tag: fold.tag, status, active: subject !== null, name: "orchestrator", description };
  return agentRow(`orchestrator:${fold.id}`, caller, { ...sessionPart(summary), sessionIds });
}

/** Who made the wave's change (contract landed-commits): its orchestrator's session, and the coders of its merged tasks. */
export async function waveAuthors({ fold, events }: WaveFile): Promise<Pick<LandedCommit, "orchestrator" | "coders">> {
  const hadOrchestrator = events.some((event) => event.kind === "orchestrator_launch");
  const { states } = await waveTaskViews(fold);
  const merged = fold.tasks.filter((task) => states.get(task.key) === "done");
  return {
    orchestrator: hadOrchestrator ? orchestratorHome(fold.id).sessionId : null,
    // A task that is done has started, which gave it its session.
    coders: merged.map((task) => ({ task: task.id, session: task.sessionId! })),
  };
}

/** A session of the wave's reviewer and its summary, read once for the look. */
type ReviewerSessionRead = { session: AgentSession; summary: SessionSummary };

/** Every session of the reviewer `handle`, in order of their first launch. */
async function readReviewerSessions(waveRecords: readonly AgentRecord[], handle: string): Promise<ReviewerSessionRead[]> {
  return Promise.all(agentSessions(waveRecords, handle).map(async (session) => ({ session, summary: await sessionSummary(session) })));
}

/**
 * What the reviewer's row takes from all its sessions (one per reviewed task, one for the fit pass), null before its
 * first launch: their usage summed, the earliest start, the first session's first turn, the context of the session
 * launched last.
 */
function reviewerSessionPart(reads: readonly ReviewerSessionRead[], waveRecords: readonly AgentRecord[], handle: string): (SessionPart & { started: string | null }) | null {
  if (reads.length === 0) return null;
  const sessions = reads.map((read) => read.session);
  const summaries = reads.map((read) => read.summary);
  const lastLaunched = waveRecords.findLast((record) => record.handle === handle)!.session;
  const lastIndex = sessions.findIndex((session) => session.dir === lastLaunched.dir && session.id === lastLaunched.id);
  const usage = summaries.reduce((total, summary) => addUsage(total, summary.ownUsage), { ...NO_USAGE });
  const started = summaries.flatMap((summary) => (summary.started === null ? [] : [summary.started])).sort().at(0) ?? null;
  return { usage, context: summaries[lastIndex]!.context, firstTurn: summaries[0]!.firstTurnUsage, sessionIds: sessions.map((session) => session.id), started };
}

/** The wave's reviewer, one agent over all its sessions: its time the `wallMs` of each pass, its launch the latest pass's. */
function reviewerRow(fold: WaveFold, active: boolean, looks: Map<string, TaskLook>, { started, ...sessions }: SessionPart & { started: string | null }): AgentRow {
  const reviewedKeys = fold.tasks.filter((task) => {
    const look = looks.get(task.key);
    return look !== undefined && isAwaitingReviewer(fold, look.view);
  }).map((task) => task.key);
  const description = reviewedKeys.length > 0 ? `reviewing ${reviewedKeys.join(", ")}` : fold.stage === "reviewing" ? "reviewing the wave" : "idle";
  const passes = [...fold.taskReviews, ...fold.reviews];
  const latestPass = passes.toSorted((a, b) => a.at.localeCompare(b.at)).at(-1);
  const status = active ? "reviewing" : waveFinal(fold.stage) ? "done" : "idle";
  const time = passes.reduce((total, pass) => total + pass.wallMs, 0);
  const caller = { ...wavePlace(fold, null), started: started ?? fold.createdAt, time, agent: latestPass?.agent ?? null, tag: fold.tag, status, active, name: "reviewer", description };
  return agentRow(`reviewer:${fold.id}`, caller, sessions);
}

/** A started task's agent (coder or documenter), named by its key: its own usage and its time in state `running`. */
export function coderRow(key: string, { view, ownUsage, firstTurnUsage, spent }: TaskLook, place: RunPlace, tag: string | null): AgentRow {
  const status = view.interrupted ? "interrupted" : (view.state ?? "starting");
  const caller = { ...place, started: view.createdAt, time: spent.running ?? 0, agent: view.agents?.coder ?? null, tag, status, active: view.state === "running" && !view.interrupted, name: key, description: view.title };
  return agentRow(`${view.role}:${view.id}`, caller, { usage: ownUsage, context: view.context, firstTurn: firstTurnUsage, sessionIds: [view.sessionId] });
}

export function scoutAgentRow({ view, usage, context, firstTurn, sessionIds }: ScoutRead, place: RunPlace, tag: string | null): AgentRow {
  const endedAt = view.endedAt ?? new Date().toISOString();
  const time = view.runningSince === null ? 0 : Date.parse(endedAt) - Date.parse(view.runningSince);
  const status = view.interrupted ? "interrupted" : view.state;
  const caller = { ...place, started: view.createdAt, time, agent: view.agent, tag, status, active: view.state === "running" && view.running, name: "scout", description: view.concern };
  return agentRow(`scout:${view.id}`, caller, { usage, context, firstTurn, sessionIds });
}

/** The row of a scout of the wave itself; one that outlives its final wave is done for it. */
function waveScoutRow(fold: WaveFold, scout: ScoutRead): AgentRow {
  const row = scoutAgentRow(scout, wavePlace(fold, null), fold.tag);
  const isOutlivingWave = waveFinal(fold.stage) && !FINAL_SCOUT_STATES.includes(scout.view.state);
  return isOutlivingWave ? { ...row, status: "done", active: false } : row;
}

function scoutRow({ view, usage, context }: ScoutRead): ScoutRow {
  return { id: view.id, concern: view.concern, state: view.interrupted ? "interrupted" : view.state, usage, context };
}

// A recorded verdict (held for a stacked task, or on its way to it) is no reviewer at work.
function isAwaitingReviewer(fold: WaveFold, task: TaskView): boolean {
  const isReviewed = fold.tasks.find((candidate) => candidate.id === task.id)?.review === true;
  return isReviewed && task.state === "reviewing" && !fold.taskReviews.some((review) => review.taskId === task.id && review.round === task.round);
}

/** A review is under way: the wave reviews, or builds with a task awaiting its reviewer. */
function isReviewerLaunched(fold: WaveFold, tasks: TaskView[]): boolean {
  return fold.stage === "reviewing" || (fold.stage === "building" && tasks.some((task) => isAwaitingReviewer(fold, task)));
}

/** `WaveView.silentSince` of a wave whose runner lives: the newest activity in any reviewer session, null while one waits for a rate limit (`notedWaitEnd`); `tasks`: its tasks' views. */
async function reviewerSilentSince(fold: WaveFold, tasks: TaskView[], reviewerReads: readonly ReviewerSessionRead[]): Promise<string | null> {
  const reviewing = tasks.flatMap((task) => (isAwaitingReviewer(fold, task) && task.at !== null ? [Date.parse(task.at)] : []));
  const began = fold.stage === "reviewing" ? Date.parse(fold.spent.since) : fold.stage === "building" && reviewing.length > 0 ? Math.min(...reviewing) : null;
  if (began === null) return null;
  const activities = await Promise.all(reviewerReads.flatMap(({ session, summary }) => [lastActivity(session, summary.threadActivityAt), notedWaitEnd(session)]));
  const newest = Math.max(...activities.filter((activity) => activity !== null));
  const isWaiting = newest > Date.now();
  return newest > began && !isWaiting ? new Date(newest).toISOString() : null;
}

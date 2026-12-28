/**
 * The wave runner's stages orchestrating and building: one loop of looks (`build`) for both. Each look hands over the
 * recorded verdicts that may go out, starts the tasks that may start, and starts in the background (`wave-process.ts`)
 * the orchestrator turn due when none runs and the review of each task due whose review does not run (`reviewJob`):
 * reviews of different tasks run at the same time, a turn or a review never holds up a start or a hand-over, and each
 * pokes the wave when it ends.
 * - The turn picked: a ruling on the disputed findings of a task's review, whose verdict waits for it, a ruling on a blocked task, the orchestrating turn (stage `orchestrating`, not while it awaits the
 *   supervisor's answer or a conflict is open), a relay turn once a pool message wakes it (also during those two waits:
 *   its supervisor may ask back, the conflict's coder may ask) or what is untold needs a decision
 *   (`relayReason`; coders' handoffs: contract coder-hand-over, branch syncs: contract sync-notices); none when
 *   the recorded stage left the look's (a turn that ended during the look blocked the wave)
 * - A building wave that stands still (`standstillOf`) makes one relay turn due that is told why; once a turn was told, the
 *   runner records the cause and rests: the next step is the supervisor's
 * - A turn that throws runs again; one that throws the same error twice in a row blocks the wave (`blockedOnRepeat`)
 * - Pool messages (contract pool-inboxes): each look without a running turn fetches them. A plain one makes no turn due and
 *   goes with the next, but a coder's gets a turn before the wave leaves `building` or rests. While the pools cannot be
 *   reached the wave neither rests nor goes on to its review, and a turn due
 *   by the log does not start: the stage's detail says so until they answer
 * - A building wave blocks (`infra`) once a task rests blocked on a lost engine (`isEngineBlock`), so that
 *   `waves.retry` continues it; other coders go on
 * - Before a task or the first orchestrator turn starts, each look brings in what the branch lacks of the waves this one
 *   comes after (`syncSources`). A conflict there is the wave's first work: until its task ended no other task starts and
 *   the orchestrator plans nothing. One in a protected file blocks the building wave at once, `conflict`
 * - The wave is built once every task is final, no background job runs or ended during the look, and no turn is due: its
 *   orchestrator may still add tasks. A handoff that wakes nobody stays untold and does not hold it back. That is recorded before it waits for the merges of the waves it comes after, so a chain of waves starts early
 *   (the runner's next look pokes them)
 * - A coder's question (contract coder-build, "The orchestrator") is a pool message that wakes the orchestrator, which
 *   answers it with `reply`; the factory sends no answer. A look without a turn due notes each one a turn was given and
 *   left open to the supervisor, once, but not while a question the orchestrator asked since is open
 *   (`questionsLeftOpen`). One asked before the pools is posted into them first
 * The runner entry hands down the index of the waves around this one (views/ lies above wave).
 */
import type { PendingMessage } from "../agents/message-host.ts";
import { parsePost } from "../agents/messages.ts";
import { PoolsUnreachableError, reachPools, relayChanges, ruleOn, ruleOnFindings, runOrchestrator, waitingPoolMessages, writeChangelog, untoldItems, type UntoldItems, type OrchestratingSituation, type TurnDeps, type WakeUp, type WaveTexts } from "./orchestrator.ts";
import { waveTaskViews } from "./wave-views.ts";
import { upstreamsHolding, upstreamText } from "../wave-graph/upstreams.ts";
import { wavesLinkedTo, type WaveUpstream } from "./wave-links.ts";
import { isOnStackCommit } from "./wave-queue.ts";
import { syncSources } from "./wave-sync.ts";
import { proofGate } from "./wave-proof-gate.ts";
import { startWaveTasks } from "./wave-task-start.ts";
import { cancelledConflictDetail, ProtectedConflictError, undoConflictBranch } from "./wave-fixes.ts";
import { dueReviews, handOverVerdicts } from "./review-each.ts";
import type { Standstill, WakeReason, WaveReason, WaveStage } from "../answers.ts";
import { errorText, FactoryError, oneLine, short } from "../base/util.ts";
import { awaitedCoderQuestions, awaitsOrchestratorAnswer, type CoderQuestion, hasRestingQuestion, openOrchestratorQuestion, postOlderQuestions, questionsLeftOpen, untoldAnswerCount, wakesOrchestrator } from "./wave-questions.ts";
import { awaitsRuling, awaitsStandstillTurn, gateProofWaitDetail, givenTaskCount, isPlanComplete, isRoundsBlock, orchestratedGoal, waveFinal, type NewWaveEvent, type WaveEvent, type WaveFinalReview, type WaveFold, type WaveTaskReview } from "./wave-record.ts";
import { findingsToRuleOn, standingFindings } from "./finding-rulings.ts";
import { appendWaveEvents, readWave, listWaves, noteToSupervisor } from "./wave-store.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { cancelTask } from "./wave-task-steps.ts";
import type { TaskView } from "../answers.ts";
import { findingText } from "../task/findings.ts";
import { tasksWithIds } from "../task/tasks.ts";
import { allCancelled, openConflict, readyForReview, stackOf, type StandstillJudgement, standstillOf, strandedKeys, type TaskStates, waveTaskState } from "./wave-tasks.ts";
import { targetConfig, type Next, runner, stopping, stopped, log, type Chooser, choice, moveStage, reviewEachDeps, isJobRunning, reviewJob, runInBackground } from "./wave-process.ts";
import { OUTPUT_LIMIT_REASON } from "../task/output-limits.ts";
import { ENGINE_REASON_PREFIX, isEngineBlock } from "../task/state.ts";

/** Reads the index of the waves around an orchestrated wave (`surroundingsText`, `views/plan-answer.ts`, handed down by the runner entry). */
type SurroundingsOf = (fold: WaveFold & { plan: string }) => Promise<string | null>;

/** An orchestrator turn as a background job; it answers true: its end frees the turn for the next. */
type TurnJob = () => Promise<boolean>;

/**
 * One look at a wave `orchestrating` or `building`. A failed launch blocks a building wave (an orchestrating one leaves
 * it to `building`); a standstill its orchestrator, if any, was told of makes the runner rest; an orchestrating wave that awaits the supervisor's answer rests until it comes.
 * `upstreams`: the wave's (`waveUpstreams`), read for this look.
 */
export async function build(fold: WaveFold, upstreams: readonly WaveUpstream[], surroundingsOf: SurroundingsOf): Promise<Next> {
  const { id, stage } = fold;
  const { states, views } = await waveTaskViews(fold);
  const move = async (to: WaveStage, reason: WaveReason | null, detail: string | null = null) => ((await moveStage(fold, stage, choice(to, reason, detail))) === null ? "again" : "rest");
  if (stage === "building") {
    // An earlier release's conflict task, cancelled or removed, left the branch on the target's tip: back to its own, and blocked.
    const undone = await undoConflictBranch(fold, states);
    if (undone !== null) return move("blocked", "conflict", undone);
    if (allCancelled(fold, states)) {
      await move("cancelled", null, "every task of the wave was cancelled");
      // The next look sees the wave final and runs the plan stage.
      return "again";
    }
    const lostEngine = engineLossDetail(views);
    if (lostEngine !== null) return move("blocked", "infra", lostEngine);
  }
  const env = process.env;
  const reviewDeps = { ...reviewEachDeps, env, log: (text: string) => log(id, text) };
  const handedOver = await handOverVerdicts(fold, states, reviewDeps);
  if (typeof handedOver === "string") return move("blocked", "infra", handedOver);
  const started = await startTasks(fold, upstreams);
  if (typeof started !== "boolean") return move("blocked", started.reason, started.detail);
  // A stopping runner started what it could not stop; it judges nothing more.
  if (stopping) return "wait";
  const isStrandedCancelled = await stopStrandedTasks(fold, states, env);
  // Not while a turn runs or starts, although it may end before this look does: what it left is the next look's.
  let isNoTurnDue = fold.goal === undefined;
  let arePoolsUnreachable = false;
  if (fold.goal !== undefined && !isJobRunning("turn")) {
    const inbox = await lookInbox(id, await awaitedCoderQuestions(views));
    const turn = await dueOrchestratorTurn(fold, states, views, inbox?.messages ?? [], surroundingsOf);
    if (turn !== null) runInBackground(id, "turn", () => blockedOnRepeat(fold, () => turnOncePoolsAnswer(id, turn)));
    else await leaveToSupervisor(id, inbox?.leftOpen ?? []);
    arePoolsUnreachable = inbox === null;
    isNoTurnDue = inbox !== null && turn === null;
  }
  for (const review of await dueReviews(fold, states, reviewDeps)) {
    const job = reviewJob(review.taskId);
    if (!isJobRunning(job)) runInBackground(id, job, review.run);
  }
  if (handedOver || started || isStrandedCancelled) return "again";
  if (arePoolsUnreachable && stage === "building" && readyForReview(fold, states)) await notePoolWait(id);
  if (isJobRunning() || !isNoTurnDue) return "wait";
  // The orchestrator's turn waits for the conflict's task.
  if (stage === "orchestrating") return openConflict(fold, states) === null ? "rest" : "wait";
  if (readyForReview(fold, states)) return reviewWhenUpstreamsMerged(fold, upstreams, states, move);
  // Read again: a task added or a question answered since the look began moves the wave on.
  const { fold: now, events } = await readWave(id);
  const standstill = judgeStandstill(now, states, views, events);
  if (standstill !== null && awaitsStandstillTurn(events, now.goal !== undefined, standstill)) return "wait";
  await recordStandstill(id, standstill);
  if (standstill === null) return "wait";
  log(id, `it stands still, resting: ${standstill.reason}`);
  return "rest";
}

/** Why the wave stands still by its log's `events`, null when it does not. */
function judgeStandstill(fold: WaveFold, states: TaskStates, views: ReadonlyMap<string, TaskView>, events: readonly WaveEvent[]): StandstillJudgement | null {
  return standstillOf(fold, states, views, openOrchestratorQuestion(events) !== null);
}

/** Records on the building wave why it stands still, once per standstill; null: it goes on, so a cause recorded before no longer holds. */
async function recordStandstill(id: string, standstill: StandstillJudgement | null): Promise<void> {
  await appendWaveEvents(id, async ({ stage }, readEvents) => {
    if (stage !== "building") return null;
    const events = await readEvents();
    const inForce = events.findLast((event) => event.kind === "stage");
    const recordedCause = inForce?.standstill;
    if (standstill === null) return recordedCause === undefined ? null : [{ kind: "stage", stage: "building", reason: null }];

    const { cause, reason, next, since } = standstill;
    const detail = `${reason}; ${next}`;
    const isRecorded = inForce !== undefined && recordedCause === cause && inForce.detail === detail && inForce.at >= since;
    return isRecorded ? null : [{ kind: "stage", stage: "building", reason: null, detail, standstill: cause }];
  });
}

/** Which tasks rest blocked on a lost engine and why, null when none does. */
function engineLossDetail(views: ReadonlyMap<string, TaskView>): string | null {
  const lost = [...views].filter(([, task]) => isEngineBlock(task));
  if (lost.length === 0) return null;
  const losses = lost.map(([key, task]) => `task ${key} lost the engine (${task.reason?.slice(ENGINE_REASON_PREFIX.length)})`);
  return `${losses.join(", ")}; waves.retry continues ${lost.length === 1 ? "it" : "them"}`;
}

/** What the detail of a stage ends with while a due turn or the review waits for the message pools. */
const POOL_WAIT_DETAIL = "the wave waits for the message pools, which cannot be reached";

/** What the pools hold for a wave's orchestrator: the messages waiting for it, and the coders' questions its turns left open (`questionsLeftOpen`). */
type Inbox = { messages: PendingMessage[]; leftOpen: CoderQuestion[] };

/**
 * The inbox of the wave's orchestrator, null while the pools cannot be reached; once they answer the stage's detail no
 * longer says so. `questions`: those its coders wait on.
 */
async function lookInbox(id: string, questions: readonly CoderQuestion[]): Promise<Inbox | null> {
  // Read before the pools: an answer that closed the orchestrator's own question in this log is among `messages`, so a
  // turn is due before the coder's question behind it counts as left open.
  const { fold, events } = await readWave(id);
  try {
    await reachPools(() => postOlderQuestions(fold, questions, events));
    const messages = await waitingPoolMessages(id, events);
    const leftOpen = await reachPools(() => questionsLeftOpen(id, questions, events));
    if (fold.detail?.endsWith(POOL_WAIT_DETAIL)) await changeDetail(id, withoutPoolWait);
    return { messages, leftOpen };
  } catch (error) {
    if (!(error instanceof PoolsUnreachableError)) throw error;
    log(id, error.message);
    return null;
  }
}

/** Notes `questions`, which the orchestrator's turns left open, to the wave's supervisor. */
async function leaveToSupervisor(id: string, questions: readonly CoderQuestion[]): Promise<void> {
  for (const { text, taskId } of questions) {
    await noteToSupervisor(id, `The orchestrator gave no answer to: ${text}`, taskId, "orchestrator");
  }
}

/** Runs `turn`; when the message pools alone cannot be reached it did not start, and the stage's detail says so. */
async function turnOncePoolsAnswer(id: string, turn: TurnJob): Promise<boolean> {
  try {
    return await turn();
  } catch (error) {
    if (!(error instanceof PoolsUnreachableError)) throw error;
    log(id, error.message);
    await notePoolWait(id);
    return false;
  }
}

async function notePoolWait(id: string): Promise<void> {
  await changeDetail(id, (detail) => [withoutPoolWait(detail), POOL_WAIT_DETAIL].filter((part) => part !== null).join("; "));
}

/** `detail` as it was before the wait for the pools was added. */
function withoutPoolWait(detail: string | null): string | null {
  if (!detail?.endsWith(POOL_WAIT_DETAIL)) return detail;
  return detail.slice(0, -POOL_WAIT_DETAIL.length).replace(/; $/, "") || null;
}

/** Changes the detail of a wave orchestrating or building, its stage unchanged. */
async function changeDetail(id: string, change: (detail: string | null) => string | null): Promise<void> {
  await appendWaveEvents(id, ({ stage, detail: before }) => {
    const detail = change(before);
    const isAtWork = stage === "orchestrating" || stage === "building";
    if (!isAtWork || detail === before) return null;
    return [{ kind: "stage", stage, reason: null, ...(detail === null ? {} : { detail }) }];
  });
}

/** Records `detail` on the building wave unless it says so already; answers whether it wrote it. */
async function sayWhileBuilding(id: string, detail: string): Promise<boolean> {
  const written = await appendWaveEvents(id, (now) => (now.stage === "building" && withoutPoolWait(now.detail) !== detail ? [{ kind: "stage", stage: "building", reason: null, detail }] : null));
  return written !== null;
}

/**
 * A wave whose tasks are all final is built: it waits while an upstream holds its merge back, then reviews, or blocks for a
 * conflict task that was cancelled. The event of the wait or the review says `built`, but for a wave on a stack commit:
 * its branch copies changes of other waves, so what comes after it waits for its merge.
 */
async function reviewWhenUpstreamsMerged(fold: WaveFold, upstreams: readonly WaveUpstream[], states: TaskStates, move: (to: WaveStage, reason: WaveReason | null, detail?: string) => Promise<Next>): Promise<Next> {
  const built = (await isOnStackCommit(fold)) ? {} : { built: true as const };
  // A task added or a conflict met since the look began: the next look builds it.
  const isUnchanged = (now: WaveFold) => now.stage === "building" && now.tasks.length === fold.tasks.length;
  const holding = upstreamsHolding("merge", upstreams);
  if (holding.length === 0) {
    const cancelledConflict = await cancelledConflictDetail(fold, states, (await readWave(fold.id)).events);
    if (cancelledConflict !== null) return move("blocked", "conflict", cancelledConflict);
    await moveStage(fold, "building", (now) => ({ to: isUnchanged(now) ? "reviewing" : "building", reason: null, detail: null, events: [], ...(isUnchanged(now) ? built : {}) }));
    return "again";
  }
  // A detail left from before would hide the wait, which the wave's view words itself.
  const isNews = (now: WaveFold) => now.detail !== null || (built.built === true && now.mergeHold.since === null);
  const written = await appendWaveEvents(fold.id, (now) => (isUnchanged(now) && isNews(now) ? [{ kind: "stage", stage: "building", reason: null, ...built }] : null));
  if (written === null) return "wait";
  log(fold.id, `its tasks are done; it waits for ${holding.map(upstreamText).join("; ")}`);
  return "again";
}

/**
 * Starts the wave's tasks that may start once its gate proof passed and its sources are merged: whether any started or a
 * conflict with a source became one, else the block of a building wave (a failed proof, a conflict in a protected file, a
 * failed launch); an orchestrating wave leaves these to `building`.
 */
async function startTasks(fold: WaveFold, upstreams: readonly WaveUpstream[]): Promise<boolean | { reason: WaveReason; detail: string }> {
  const { id } = fold;
  const isBuilding = fold.stage === "building";
  const gate = await proofGate(fold);
  if (gate.state === "failed") return isBuilding ? { reason: "gates", detail: gate.detail } : false;
  if (gate.state === "running") {
    const proofDetail = gateProofWaitDetail(short(gate.id), fold.target);
    if (isBuilding && (await sayWhileBuilding(id, proofDetail))) log(id, proofDetail);
    return false;
  }
  try {
    if (await syncSources(fold, upstreams, process.env)) return true;
    const started = await startWaveTasks(id, process.env, stopped.signal);
    if (started.length > 0) log(id, `started ${started.join(", ")}`);
    return started.length > 0;
  } catch (error) {
    if (error instanceof ProtectedConflictError) {
      if (isBuilding) return { reason: "conflict", detail: error.message };
      log(id, error.message);
      return false;
    }
    // A launch that failed: as `tasks.start` would tell its caller, the wave tells the supervisor.
    if (!(error instanceof FactoryError) || (error.code !== "refused" && error.code !== "failed")) throw error;
    if (isBuilding) return { reason: "infra", detail: `${error.message}; waves.retry starts it again` };
    log(id, `starting an orchestrated task: ${errorText(error)}`);
    return false;
  }
}

/** Per wave of this process: what its last orchestrator turn threw, absent after a turn that ended. */
const lastTurnErrors = new Map<string, string>();

/**
 * Runs `turn`. Every turn costs the orchestrator's whole context, so the same error twice in a row blocks the wave with
 * it instead of starting the turn a third time.
 */
async function blockedOnRepeat(fold: WaveFold, turn: TurnJob): Promise<boolean> {
  const { id } = fold;
  try {
    const isChanged = await turn();
    lastTurnErrors.delete(id);
    return isChanged;
  } catch (error) {
    const text = oneLine(errorText(error));
    if (lastTurnErrors.get(id) !== text) {
      lastTurnErrors.set(id, text);
      throw error;
    }
    lastTurnErrors.delete(id);
    await moveStage(fold, fold.stage, choice("blocked", "infra", `the orchestrator's turn failed twice in a row: ${text}; waves.retry runs it again`));
    return true;
  }
}

const turnDeps = (id: string): TurnDeps => ({ cancelled: () => stopping || runner.cancelled, signal: stopped.signal, log: (text: string) => log(id, text) });

// DECISION GATE: Which orchestrator turn runs next (dispute, ruling, orchestrating, relay): factory, from the wave's fold and log
/** The orchestrator turn due on an orchestrated wave, null when none is; `inbox`: the pool messages waiting for it. */
async function dueOrchestratorTurn(fold: WaveFold, states: TaskStates, views: ReadonlyMap<string, TaskView>, inbox: readonly PendingMessage[], surroundingsOf: SurroundingsOf): Promise<TurnJob | null> {
  const { fold: now, events } = await readWave(fold.id);
  // A turn that ended during this look may have moved the wave: the pickers read the fold of now, and no turn on a stale stage.
  if (now.stage !== fold.stage) return null;
  const deps = turnDeps(fold.id);
  const isPlannable = openConflict(now, states) === null;
  return disputeTurn(now, views) ?? rulingTurn(now, views, events) ?? (isPlannable ? orchestratingTurn(now, events, surroundingsOf, deps) : null) ?? (await relayTurn(now, states, views, events, inbox, deps));
}

/** The turn on the disputed findings of the first review that waits for it, its task still at rest for the verdict. */
function disputeTurn(fold: WaveFold, views: ReadonlyMap<string, TaskView>): TurnJob | null {
  const isHeldAtRest = ({ taskId, round }: WaveTaskReview) => [...views.values()].some((task) => task.id === taskId && task.round === round && task.state === "reviewing");
  const review = fold.taskReviews.find((each) => isHeldAtRest(each) && findingsToRuleOn(fold, each).length > 0);
  if (review === undefined) return null;
  return async () => {
    await ruleOnReview(fold, review);
    return true;
  };
}

/** The wave's first task blocked after its rounds that its orchestrator has not ruled on: one ruling turn. */
function rulingTurn(fold: WaveFold, views: ReadonlyMap<string, TaskView>, events: readonly WaveEvent[]): TurnJob | null {
  const blocked = [...views].find(([key, task]) => isRoundsBlock(task) && awaitsRuling(events, key, task.at ?? ""));
  if (blocked === undefined) return null;
  const [key, task] = blocked;
  const lastReview = fold.taskReviews.findLast((review) => review.taskId === task.id);
  const findings = lastReview === undefined ? [] : standingFindings(lastReview).map(findingText);
  const handoff = task.reason === OUTPUT_LIMIT_REASON ? (task.lastMessage ?? "") : "";
  const detail = [task.reason ?? "", task.failure ?? "", handoff, ...findings].filter((line) => line !== "").join("\n");
  return async () => {
    await rule(fold, { id: task.id, key }, detail);
    return true;
  };
}

/** The orchestrating turn of a wave `orchestrating`, unless it waits for the supervisor's answer. */
function orchestratingTurn(fold: WaveFold, events: readonly WaveEvent[], surroundingsOf: SurroundingsOf, deps: TurnDeps): TurnJob | null {
  if (fold.stage !== "orchestrating" || awaitsOrchestratorAnswer(fold, events)) return null;
  return async () => {
    await orchestrate(fold, surroundingsOf, deps);
    return true;
  };
}

/**
 * One turn of the wave's own orchestrator on its goal. A goal changed after a finished turn is told the goal before and
 * the tasks. It builds once the orchestrator called `orchestration_done` with the wave holding a task, stays
 * orchestrating when the goal changed during the turn; else it is blocked (`waves.retry` runs it again).
 * A turn ending with `orchestration_done` and no task leaves the wave waiting on the orchestrator's open question (the
 * factory asks it from the turn's closing when none without a default is open); the runner rests until it is answered.
 */
async function orchestrate(fold: WaveFold, surroundingsOf: SurroundingsOf, deps: TurnDeps): Promise<void> {
  const { id } = fold;
  const planned = { ...fold, plan: fold.plan as string };
  const situation = await orchestratingSituation(fold);
  let surroundings: string | null;
  try {
    surroundings = await surroundingsOf(planned);
  } catch (error) {
    await moveStage(fold, "orchestrating", choice("blocked", "infra", `the waves around it: ${oneLine(errorText(error))}; waves.retry`));
    return;
  }
  if (fold.goal === undefined) throw new Error(`Wave ${id} has no goal to orchestrate`);
  const { goal } = fold;
  const failures: string[] = [];
  const run = await runOrchestrator(planned, surroundings, { ...deps, turnFailed: (error) => failures.push(error) }, situation);
  if (run === null) return;
  const blocked = (why: string) => choice("blocked", "infra", `the orchestrator ${why}; waves.retry runs its turn again`);
  let choose: Chooser;
  if (run.edited.length > 0) choose = blocked("changed its worktree");
  else if (failures.length > 0) choose = blocked(`failed: ${oneLine(failures[0])}`);
  else if (run.closing === null) choose = blocked("ended without orchestration_done");
  else {
    const { closing } = run;
    const orchestrated: NewWaveEvent[] = [{ kind: "orchestrated", ...closing, goal }];
    // Read after the turn: a question the turn asked is in the log by now.
    const hasAsked = hasRestingQuestion((await readWave(id)).events);
    const reason = [closing.summary, ...(closing.deviations ?? [])].join("\n");
    const question: NewWaveEvent[] = hasAsked ? [] : [{ kind: "note", text: reason, taskId: null, by: "orchestrator" }];
    const waiting = choice("orchestrating", null, "the orchestrator added no task: it waits for the supervisor's answer (waves.message)", [...orchestrated, ...question]);
    choose = (now) => {
      if (now.goal !== fold.goal) return choice("orchestrating", null, null, orchestrated)(now);
      const isEmpty = givenTaskCount(now) === 0;
      return isEmpty ? waiting(now) : choice("building", null, null, orchestrated)(now);
    };
  }
  await moveStage(fold, "orchestrating", choose);
}

/** What wakes the orchestrator for an orchestrating turn; `before`: the goal its last finished one was given, null before one. */
function orchestratingReason(fold: WaveFold, events: readonly WaveEvent[], before: string | null): WakeReason {
  if (before !== null && before !== fold.goal) return "goal_changed";
  const hasOrchestrated = events.some((event) => event.kind === "orchestrator_launch" && event.turn === "orchestrating");
  return before === null && !hasOrchestrated ? "started" : "orchestrated_again";
}

/** What woke the orchestrator, the goal its last finished turn was given, the wave's tasks with their states and what runs on its target. */
async function orchestratingSituation(fold: WaveFold): Promise<OrchestratingSituation> {
  const wave = await readWave(fold.id);
  const before = orchestratedGoal(wave);
  const reason = orchestratingReason(fold, wave.events, before);
  const { states } = await waveTaskViews(fold);
  const tasks = fold.tasks.map((task) => ({ key: task.key, title: task.title, state: waveTaskState(task, states) }));
  const openWaves = (await listWaves({ repo: fold.repo, scope: "open" })).filter((wave) => wave.fold.target === fold.target && !waveFinal(wave.fold.stage));
  const running = await Promise.all(
    openWaves.map(async (wave) => {
      const { states: waveStates } = await waveTaskViews(wave.fold);
      const started = wave.fold.tasks.filter((task) => task.started);
      const withStates = started.map((task) => ({ wave: wave.fold.tag, key: task.key, state: waveTaskState(task, waveStates), files: task.files ?? [] }));
      return withStates.filter((task) => task.state !== "done" && task.state !== "cancelled");
    }),
  );
  return { reason, before, tasks, running: running.flat() };
}

/** The longest a handoff waits for a turn: a coder at work may need what it says. */
const HANDOFF_HOLD_MS = 10 * 60_000;

/**
 * The untold `handoffs` that wake the orchestrator (contract coder-hand-over): those that leave something open, and
 * every one while its plan is not complete.
 */
function wakingHandoffs(events: readonly WaveEvent[], { handoffs }: UntoldItems): UntoldItems["handoffs"] {
  return isPlanComplete(events) ? handoffs.filter(({ hasOpenPoints }) => hasOpenPoints) : handoffs;
}

/**
 * Why the orchestrator of a building wave is woken for its `untold` items, null while they stay queued: a turn costs the
 * whole session's context, and one that decides nothing is wasted.
 * - An answer to a question without a pool message, a message in the log or another wave's contract change wakes it at
 *   once: coders at work may build on what it changes
 * - So does a slow test a coder repeats without a pass: the coder goes on spending time until someone steps in
 * - Handoffs that need no decision (`wakingHandoffs`) and syncs without a predicted conflict (contract sync-notices) wake
 *   it neither now nor later: they go with the next turn, at a standstill the one told of it (`relayTurn`)
 * - The other handoffs and syncs wait until a decision nears: every task a pending one waits for has handed off (its gates and
 *   review still run, so the brief can change before it starts), or no coder is at work, so nothing else would wake it
 * - A coder at work whose task waited for such a handoff releases it: a predecessor that passed its review without
 *   reporting a handoff let the task start before any turn
 * - Such a handoff waits `HANDOFF_HOLD_MS` at most, a sync as long as it takes
 */
export function relayReason(fold: WaveFold, states: TaskStates, events: readonly WaveEvent[], untold: UntoldItems, now = Date.now()): WakeUp | null {
  const loggedWord = loggedWordReason(events, untold);
  if (loggedWord !== null) return loggedWord;
  if (untold.isEmpty) return null;
  if (untold.contractChanges.length > 0) return { reason: "contract_changed", because: "a contract the wave lists changed" };
  if (untold.stuckTests.length > 0) return { reason: "test_stuck", because: "a coder runs the same slow test again and again without a pass" };
  const waking = wakingHandoffs(events, untold);
  if (waking.length === 0 && !untold.syncMessages.some(({ hasConflict }) => hasConflict)) return null;
  const told = events.flatMap((event) => (event.kind === "told" ? (event.handoffs ?? []) : []));
  const handedOff = new Set([...told, ...untold.handoffs.map(({ key }) => key)]);
  const working = new Set(fold.tasks.filter((task) => !handedOff.has(task.key) && !["done", "cancelled"].includes(waveTaskState(task, states))).map((task) => task.key));
  const next = fold.tasks.filter((task) => !task.started && working.has(task.key) && !task.after.some((key) => working.has(key)));
  if (next.length > 0) return { reason: "handoffs_before_task", because: `every task that ${next.map((task) => task.key).join(", ")} waits for has handed off` };
  const atWork = fold.tasks.filter((task) => task.started && working.has(task.key));
  if (atWork.length === 0) return { reason: "no_coder_at_work", because: "no coder is at work" };
  const uninformed = atWork.filter((task) => task.after.some((key) => waking.some((handoff) => handoff.key === key)));
  if (uninformed.length > 0) return { reason: "task_started_uninformed", because: `${uninformed.map((task) => task.key).join(", ")} started before you read a handoff it waited for` };
  const isOverdue = waking.some(({ at }) => now - Date.parse(at) >= HANDOFF_HOLD_MS);
  return isOverdue ? { reason: "handoff_overdue", because: "a handoff has waited for you long enough" } : null;
}

/** The reason to wake the orchestrator for what somebody told it through the wave's log, null without any. */
function loggedWordReason(events: readonly WaveEvent[], { messages }: UntoldItems): WakeUp | null {
  if (messages.length > 0) return { reason: "supervisor_message", because: "the supervisor wrote to you" };
  return untoldAnswerCount(events) > 0 ? { reason: "question_answered", because: "your question was answered" } : null;
}

/** Whether the `inbox` holds a word of a coder, not one of the orchestrator's own that came back. */
const hasCoderMessage = (inbox: readonly PendingMessage[]): boolean => inbox.some(({ message }) => message.kind !== "returned" && parsePost(message.from)?.role === "coder");

/** Whether the wave leaves `building` or its runner rests once no turn is due. */
function isAboutToMoveOn(fold: WaveFold, states: TaskStates, events: readonly WaveEvent[], isStandingStill: boolean): boolean {
  return awaitsOrchestratorAnswer(fold, events) || readyForReview(fold, states) || isStandingStill;
}

/** The reason to wake the orchestrator for what waits in its `inbox`, null without any. */
function inboxReason(fold: WaveFold, states: TaskStates, events: readonly WaveEvent[], inbox: readonly PendingMessage[], isStandingStill: boolean): WakeUp | null {
  if (inbox.some(({ message }) => wakesOrchestrator(message, events))) return { reason: "pool_message", because: "a message came for you" };
  const isCoderMessageDue = hasCoderMessage(inbox) && isAboutToMoveOn(fold, states, events, isStandingStill);
  return isCoderMessageDue ? { reason: "coder_message", because: "a coder's message waits for you and no coder is at work" } : null;
}

const STANDSTILL_WAKE_UP: WakeUp = { reason: "standstill", because: "the wave stands still" };

/**
 * The relay turn, on what the orchestrator was not told, of a wave that builds or whose orchestrating turn waits
 * (`dueOrchestratorTurn` asks here only then): once `inboxReason`, a standstill not told yet or `relayReason` wakes it; only
 * somebody's word does while the orchestrating turn waits. Everything queued goes into the one turn, a standstill told
 * before too. A relay that fails blocks the wave.
 */
async function relayTurn(fold: WaveFold, states: TaskStates, views: ReadonlyMap<string, TaskView>, events: readonly WaveEvent[], inbox: readonly PendingMessage[], deps: TurnDeps): Promise<TurnJob | null> {
  const { plan, stage } = fold;
  const isBuilding = stage === "building";
  if (plan === null) return null;
  const untold = await untoldItems(fold, events);
  const standstill = judgeStandstill(fold, states, views, events);
  const isStandstillUntold = standstill !== null && awaitsStandstillTurn(events, true, standstill);
  const logReason = isBuilding ? relayReason(fold, states, events, untold) : loggedWordReason(events, untold);
  const wakeUp = inboxReason(fold, states, events, inbox, standstill !== null) ?? (isStandstillUntold ? STANDSTILL_WAKE_UP : logReason);
  if (wakeUp === null) return null;
  const tasks = fold.tasks.map((task) => ({ key: task.key, title: task.title, state: waveTaskState(task, states) }));
  return async () => {
    const failures: string[] = [];
    const told = standstill === null ? null : { ...standstill, waiting: await openWavesLinkedTo(fold) };
    const relayed = await relayChanges({ ...fold, plan }, tasks, wakeUp, { ...deps, turnFailed: (error) => failures.push(error) }, told);
    const why = failures.length === 0 ? "" : `: ${oneLine(failures[0])}`;
    if (relayed === false) await moveStage(fold, stage, choice("blocked", "infra", `the orchestrator's turn passing on messages, contract changes and handoffs failed${why}; waves.retry runs it again`));
    return true;
  };
}

/** The open waves that have `fold` as an upstream, as a standstill names them. */
async function openWavesLinkedTo(fold: WaveFold): Promise<Standstill["waiting"]> {
  const linked = await wavesLinkedTo(fold, await listWaves({ scope: "open" }));
  return linked.map(({ id, tag }) => ({ id, tag }));
}

/**
 * The started tasks stacked on a cancelled task work on commits that never merge: each is cancelled as `tasks.cancel`
 * would, with one note to the supervisor (a cancelled task raises no notice). Answers whether it cancelled any.
 */
async function stopStrandedTasks(fold: WaveFold, states: TaskStates, env: RunnerEnv): Promise<boolean> {
  const stranded = strandedKeys(fold, states);
  if (stranded.length === 0) return false;
  const byKey = new Map(fold.tasks.map((task) => [task.key, task]));
  const isCancelled = (key: string) => {
    const task = byKey.get(key);
    return task === undefined || waveTaskState(task, states) === "cancelled";
  };
  const records = await tasksWithIds(stranded.map((key) => byKey.get(key)?.id as string));
  let cancelledAny = false;
  for (const key of stranded) {
    const taskId = byKey.get(key)?.id as string;
    const record = records.get(taskId);
    // A task whose record is gone counts as cancelled already.
    if (record === undefined) continue;
    await cancelTask(record, env);
    const cancelledBelow = stackOf(fold, key, states).filter(isCancelled);
    await noteToSupervisor(fold.id, `Task ${key} was cancelled: it was stacked on the reviewed change of the cancelled task ${cancelledBelow.join(", ")}, whose commits never merge.`, taskId, "stranded");
    cancelledAny = true;
  }
  return cancelledAny;
}

/**
 * One ruling turn of the plan's orchestrator on the block of `task` (null: the wave's rejection or failed suites), recorded as a `ruling`
 * once it ended: what it left unruled then reaches the supervisor (`notify.ts`). A turn cut short runs again.
 * - Its `orchestration_done` closing goes in an `orchestrated` event before the `ruling`, so the plan report reads the closing
 *   as it stands after the ruling; a ruling without one leaves the earlier closing standing
 */
export async function rule(fold: WaveFold, task: { id: string; key: string } | null, detail: string): Promise<void> {
  const run = await ruleOn({ ...fold, plan: fold.plan as string }, task, detail, turnDeps(fold.id));
  if (run === null) return;
  const orchestrated: NewWaveEvent[] = run.closing === null ? [] : [{ kind: "orchestrated", ...run.closing, goal: fold.goal as string }];
  await appendWaveEvents(fold.id, [...orchestrated, { kind: "ruling", key: task?.key ?? null }]);
}

/** The orchestrator's turn on the disputed findings of `review`, recorded once it ended, also without a ruling. A turn cut short runs again. */
export async function ruleOnReview(fold: WaveFold, review: WaveTaskReview | WaveFinalReview): Promise<void> {
  const rulings = await ruleOnFindings({ ...fold, plan: fold.plan as string }, review, turnDeps(fold.id));
  if (rulings === null) return;
  const key = "key" in review ? review.key : null;
  await appendWaveEvents(fold.id, [{ kind: "finding_ruling", key, round: review.round, rulings }]);
}

/** Whether a task that changes what the wave does, so not a conflict's, merged into its branch after `at`. */
async function hasChangingTaskMergedSince(fold: WaveFold, at: string): Promise<boolean> {
  const { views } = await waveTaskViews(fold);
  const conflictKeys = new Set(fold.conflicts.map(({ key }) => key));
  return [...views].some(([key, task]) => !conflictKeys.has(key) && task.state === "done" && task.at !== null && Date.parse(task.at) > Date.parse(at));
}

/**
 * Has the orchestrator write the changelog entry of its reviewed wave and its summary for the user, the summary alone where
 * `factory.yaml` keeps no changelog. Asked once, and again after a further task merged into the wave's branch, one that
 * only resolved a conflict aside: the entry describes the wave's own change, and each turn costs the orchestrator's whole context.
 * - A failure is logged and never holds back the merge: the entry is then the one written before, else `waveLanding`'s
 *   fallback; the summary is absent
 * - Nothing for a wave without an orchestrator
 */
export async function recordChangelog(fold: WaveFold, events: readonly WaveEvent[]): Promise<void> {
  const { plan } = fold;
  if (plan === null || fold.goal === undefined) return;
  const earlier = events.findLast((event): event is Extract<WaveEvent, { kind: "changelog" }> => event.kind === "changelog");
  let texts: WaveTexts | null;
  try {
    if (earlier !== undefined && !(await hasChangingTaskMergedSince(fold, earlier.at))) return;
    const { config } = await targetConfig(fold, fold.repo);
    texts = await writeChangelog({ ...fold, plan }, turnDeps(fold.id), config.changelog);
  } catch (error) {
    log(fold.id, `writing the changelog entry and the summary failed: ${errorText(error)}`);
    texts = { entry: "" };
  }
  if (texts === null) return;
  const { entry, summary } = texts;
  const text = entry === "" ? (earlier?.text ?? "") : entry;
  await appendWaveEvents(fold.id, [{ kind: "changelog", text, ...(summary === undefined ? {} : { summary }) }]);
}

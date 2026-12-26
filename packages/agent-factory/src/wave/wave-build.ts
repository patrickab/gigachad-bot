/**
 * The wave runner's stages orchestrating and building: one loop of looks (`build`) for both. Each look hands over the
 * recorded verdicts that may go out, starts the tasks that may start, and starts in the background (`wave-process.ts`)
 * the orchestrator turn due when none runs and the review of each task due whose review does not run (`reviewJob`):
 * reviews of different tasks run at the same time, a turn or a review never holds up a start or a hand-over, and each
 * pokes the wave when it ends.
 * - The turn picked: a coder's open question, a ruling on a blocked task, the orchestrating turn (stage
 *   `orchestrating`, not while it awaits the supervisor's answer), a relay turn once what is untold needs a decision
 *   (`relayReason`; coders' handoffs: contract coder-handoffs, branch syncs with a message: contract target-sync); none when
 *   the recorded stage left the look's (a turn that ended during the look blocked the wave)
 * - A building wave blocks (`infra`) once a task rests blocked on a lost engine (`isEngineBlock`), so that
 *   `waves.retry` continues it; other coders go on
 * - The wave reviews only once no background job runs and nothing is untold: its orchestrator may still add tasks
 * - A coder's question (contract answer-turn): the orchestrator answers it with its own `tasks.message` or passes it on;
 *   the factory sends no answer. After a turn not cut short it reads the task anew: a question still open (as the
 *   picker sees it: `isOpenQuestion`) gets one orchestrator note to the supervisor; one still waiting but passed on gets
 *   none; one it left answered, passed on or not, records the coder's `answer_wait` span (contract run-facts) from its
 *   `waiting_answer` state on. A runner delivering the answer
 *   counts as answered: `messageTask` returns before the state leaves `waiting_answer`
 * The runner entry hands down the plan's document and
 * `orchestration_done`'s effect on a thread's closing (actions/, plan/ and pi/ lie above wave).
 */
import { answerQuestion, relayChanges, ruleOn, runOrchestrator, writeChangelog, untoldItems, type UntoldItems, type OrchestratingSituation, type RecordClosing, type TurnDeps } from "./orchestrator.ts";
import { waveTaskViews } from "./wave-views.ts";
import { afterLook } from "./wave-queue.ts";
import { proofGate } from "./wave-proof-gate.ts";
import { startWaveTasks } from "./wave-task-start.ts";
import { undoConflictBranch } from "./wave-fixes.ts";
import { dueReviews, handOverVerdicts } from "./review-each.ts";
import type { Finding, WaveReason, WaveStage } from "../answers.ts";
import { errorText, FactoryError, oneLine, short } from "../base/util.ts";
import { awaitsOrchestratorAnswer, awaitsRuling, isRoundsBlock, openOrchestratorQuestionIndex, orchestratedGoal, passedOnNoteIndex, waveFinal, type NewWaveEvent, type WaveEvent, type WaveFold } from "./wave-record.ts";
import { appendWaveEvents, readWave, listWaves, noteToSupervisor } from "./wave-store.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { cancelTask } from "./wave-task-steps.ts";
import type { TaskView } from "../answers.ts";
import { tasksWithIds } from "../task/tasks.ts";
import { allCancelled, readyForReview, stackOf, strandedKeys, stuckKeys, type TaskStates, waveTaskState } from "./wave-tasks.ts";
import { targetConfig, type Next, runner, stopping, stopped, log, type Chooser, choice, moveStage, reviewEachDeps, isJobRunning, reviewJob, runInBackground } from "./wave-process.ts";
import { OUTPUT_LIMIT_REASON } from "../task/output-limits.ts";
import { ENGINE_REASON_PREFIX, isEngineBlock } from "../task/thread-task.ts";
import { recordRunFact } from "../base/run-facts.ts";

/** Reads the plan's document of an orchestrated wave (`plan-stage.ts`, handed down by the runner entry). */
type PlanDocumentOf = (fold: WaveFold) => Promise<string | null>;

/** An orchestrator turn as a background job; it answers true: its end frees the turn for the next. */
type TurnJob = () => Promise<boolean>;

/**
 * One look at a wave `orchestrating` or `building`. A failed launch blocks a building wave (an orchestrating one leaves
 * it to `building`); tasks that can never start while nothing else runs make the runner rest (the stage's detail names
 * them, once); an orchestrating wave that awaits the supervisor's answer rests until `waves.message` answers it.
 */
export async function build(fold: WaveFold, planDocumentOf: PlanDocumentOf, recordClosing: RecordClosing): Promise<Next> {
  const { id, stage } = fold;
  const { states, views } = await waveTaskViews(fold);
  const move = async (to: WaveStage, reason: WaveReason | null, detail: string | null = null) => ((await moveStage(fold, stage, choice(to, reason, detail))) === null ? "again" : "rest");
  if (stage === "building") {
    // A cancelled or removed conflict task left the branch on the target's tip: back to its own, and blocked.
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
  const started = await startTasks(fold);
  if (typeof started !== "boolean") return move("blocked", started.reason, started.detail);
  // A stopping runner started what it could not stop; it judges nothing more.
  if (stopping) return "wait";
  const isStrandedCancelled = await stopStrandedTasks(fold, states, env);
  if (!isJobRunning("turn")) {
    const turn = await dueOrchestratorTurn(fold, states, views, planDocumentOf, recordClosing);
    if (turn !== null) runInBackground(id, "turn", turn);
  }
  for (const review of await dueReviews(fold, states, reviewDeps)) {
    const job = reviewJob(review.taskId);
    if (!isJobRunning(job)) runInBackground(id, job, review.run);
  }
  if (handedOver || started || isStrandedCancelled) return "again";
  if (isJobRunning()) return "wait";
  if (stage === "orchestrating") return "rest";
  if (readyForReview(fold, states)) return reviewWhenStackMerged(fold, move);
  const stuck = stuckKeys(fold, states);
  if (stuck.length === 0) return "wait";
  const detail = `${stuck.length === 1 ? "task" : "tasks"} ${stuck.join(", ")} can never start (a task waited for was cancelled or removed) and no task runs: waves.add (which drops them) or waves.cancel`;
  const isWritten = await sayWhileBuilding(id, detail);
  log(id, `${detail}${isWritten ? " (recorded)" : ""}; resting`);
  return "rest";
}

/** Which tasks rest blocked on a lost engine and why, null when none does. */
function engineLossDetail(views: ReadonlyMap<string, TaskView>): string | null {
  const lost = [...views].filter(([, task]) => isEngineBlock(task));
  if (lost.length === 0) return null;
  const losses = lost.map(([key, task]) => `task ${key} lost the engine (${task.reason?.slice(ENGINE_REASON_PREFIX.length)})`);
  return `${losses.join(", ")}; waves.retry continues ${lost.length === 1 ? "it" : "them"}`;
}

/** Records `detail` on the building wave unless it says so already; answers whether it wrote it. */
async function sayWhileBuilding(id: string, detail: string): Promise<boolean> {
  const written = await appendWaveEvents(id, (now) => (now.stage === "building" && now.detail !== detail ? [{ kind: "stage", stage: "building", reason: null, detail }] : null));
  return written !== null;
}

/** A wave whose tasks are all final: it reviews, or waits while a wave it is stacked on has not merged. */
async function reviewWhenStackMerged(fold: WaveFold, move: (to: WaveStage, reason: WaveReason | null) => Promise<Next>): Promise<Next> {
  const { stackedOn } = await afterLook(fold);
  if (stackedOn.length === 0) {
    await move("reviewing", null);
    return "again";
  }
  const holdDetail = `its tasks are done; it reviews once the waves it comes after merged: ${stackedOn.map(short).join(", ")}`;
  if (await sayWhileBuilding(fold.id, holdDetail)) log(fold.id, holdDetail);
  return "wait";
}

/**
 * Starts the wave's tasks that may start once its gate proof passed: whether any started, else the block of a
 * building wave (a failed proof, a failed launch); an orchestrating wave leaves both to `building`.
 */
async function startTasks(fold: WaveFold): Promise<boolean | { reason: WaveReason; detail: string }> {
  const { id } = fold;
  const isBuilding = fold.stage === "building";
  const gate = await proofGate(fold);
  if (gate.state === "failed") return isBuilding ? { reason: "gates", detail: gate.detail } : false;
  if (gate.state === "running") {
    const proofDetail = `its tasks start once the gate proof ${short(gate.id)} of ${fold.target} passed`;
    if (isBuilding && (await sayWhileBuilding(id, proofDetail))) log(id, proofDetail);
    return false;
  }
  try {
    const started = await startWaveTasks(id, process.env, stopped.signal);
    if (started.length > 0) log(id, `started ${started.join(", ")}`);
    return started.length > 0;
  } catch (error) {
    // A launch that failed: as `tasks.start` would tell its caller, the wave tells the supervisor.
    if (!(error instanceof FactoryError) || (error.code !== "refused" && error.code !== "failed")) throw error;
    if (isBuilding) return { reason: "infra", detail: `${error.message}; waves.retry starts it again` };
    log(id, `starting an orchestrated task: ${errorText(error)}`);
    return false;
  }
}

const turnDeps = (id: string, recordClosing: RecordClosing): TurnDeps => ({ cancelled: () => stopping || runner.cancelled, signal: stopped.signal, log: (text: string) => log(id, text), recordClosing });

// DECISION GATE: Which orchestrator turn runs next (question, ruling, orchestrating, relay): factory, from the wave's fold and log
/** The orchestrator turn due on an orchestrated wave, null when none is. */
async function dueOrchestratorTurn(fold: WaveFold, states: TaskStates, views: ReadonlyMap<string, TaskView>, planDocumentOf: PlanDocumentOf, recordClosing: RecordClosing): Promise<TurnJob | null> {
  if (fold.goal === undefined) return null;
  const { fold: now, events } = await readWave(fold.id);
  // A turn that ended during this look may have moved the wave: the pickers read the fold of now, and no turn on a stale stage.
  if (now.stage !== fold.stage) return null;
  const deps = turnDeps(fold.id, recordClosing);
  return questionTurn(now, views, events, deps) ?? rulingTurn(now, views, events, recordClosing) ?? orchestratingTurn(now, events, planDocumentOf, deps) ?? (await relayTurn(now, states, events, deps));
}

/** Whether the orchestrator passed on the question `task` asked at its state entry. */
function isPassedOn(task: TaskView, events: readonly WaveEvent[]): boolean {
  return passedOnNoteIndex(task, events) !== -1;
}

/** Whether `task`'s coder waits on its question with no runner delivering an answer. */
function isWaitingOnQuestion(task: TaskView): boolean {
  return task.state === "waiting_answer" && !task.running && task.question !== null;
}

/** Whether `task`'s coder waits on a question nobody answers: no runner delivers an answer and it was not passed on. */
function isOpenQuestion(task: TaskView, events: readonly WaveEvent[]): boolean {
  return isWaitingOnQuestion(task) && !isPassedOn(task, events);
}

/**
 * A coder's open question: one turn, in which the orchestrator answers with its own `tasks.message` or passes it on.
 * Afterwards the task read anew decides: the same question still waiting gets an orchestrator note to the supervisor
 * unless passed on; one left answered (also after passing it on) records the coder's `answer_wait` span; a turn cut
 * short does neither.
 */
function questionTurn(fold: WaveFold, views: ReadonlyMap<string, TaskView>, events: readonly WaveEvent[], deps: TurnDeps): TurnJob | null {
  const { plan } = fold;
  if (plan === null) return null;
  const asked = [...views].find(([, task]) => isOpenQuestion(task, events));
  if (asked === undefined) return null;
  const [key, task] = asked;
  const question = { id: task.id, key, question: task.question as string };
  // SAFETY: a task waiting for an answer has a state, so the time of its state entry.
  const askedAt = task.at as string;
  return async () => {
    if (!(await answerQuestion({ ...fold, plan }, question, deps))) return true;
    const { fold: now, events: eventsNow } = await readWave(fold.id);
    const taskNow = (await waveTaskViews(now)).views.get(key);
    const isSameQuestion = taskNow !== undefined && taskNow.id === task.id && taskNow.at === askedAt;
    const isStillWaiting = isSameQuestion && isWaitingOnQuestion(taskNow);
    if (isStillWaiting && isPassedOn(taskNow, eventsNow)) return true;
    if (isStillWaiting) await noteToSupervisor(fold.id, `The orchestrator gave no answer to: ${question.question}`, task.id, "orchestrator");
    else await recordRunFact({ fact: "span", wave: fold.id, kind: "answer_wait", agent: task.contextHandles.coder, startedAt: askedAt, endedAt: new Date().toISOString() });
    return true;
  };
}

/** The wave's first task blocked after its rounds that its orchestrator has not ruled on: one ruling turn. */
function rulingTurn(fold: WaveFold, views: ReadonlyMap<string, TaskView>, events: readonly WaveEvent[], recordClosing: RecordClosing): TurnJob | null {
  const blocked = [...views].find(([key, task]) => isRoundsBlock(task) && awaitsRuling(events, key, task.at ?? ""));
  if (blocked === undefined) return null;
  const [key, task] = blocked;
  const findings = (task.review?.findings ?? []).map(findingLine);
  const handoff = task.reason === OUTPUT_LIMIT_REASON ? (task.lastMessage ?? "") : "";
  const detail = [task.reason ?? "", task.failure ?? "", handoff, ...findings].filter((line) => line !== "").join("\n");
  return async () => {
    await rule(fold, { id: task.id, key }, detail, recordClosing);
    return true;
  };
}

/** The orchestrating turn of a wave `orchestrating`, unless it waits for the supervisor's answer. */
function orchestratingTurn(fold: WaveFold, events: readonly WaveEvent[], planDocumentOf: PlanDocumentOf, deps: TurnDeps): TurnJob | null {
  if (fold.stage !== "orchestrating" || awaitsOrchestratorAnswer(fold, events)) return null;
  return async () => {
    await orchestrate(fold, planDocumentOf, deps);
    return true;
  };
}

/**
 * One turn of the wave's own orchestrator on its goal. A goal changed after a finished turn is told the goal before and
 * the tasks. It builds once the orchestrator called `orchestration_done` with the wave holding a task, stays
 * orchestrating when the goal changed during the turn; else it is blocked (`waves.retry` runs it again).
 * A turn ending with `orchestration_done` and no task leaves the wave waiting on the orchestrator's open question (the
 * factory asks it from the turn's closing when the turn asked none); the runner rests until `waves.message` answers it.
 */
async function orchestrate(fold: WaveFold, planDocumentOf: PlanDocumentOf, deps: TurnDeps): Promise<void> {
  const { id } = fold;
  const situation = await orchestratingSituation(fold);
  let planDocument: string | null;
  try {
    planDocument = await planDocumentOf(fold);
  } catch (error) {
    await moveStage(fold, "orchestrating", choice("blocked", "infra", `the plan's document: ${oneLine(errorText(error))}; waves.retry`));
    return;
  }
  if (fold.goal === undefined) throw new Error(`Wave ${id} has no goal to orchestrate`);
  const { goal } = fold;
  const failures: string[] = [];
  const run = await runOrchestrator({ ...fold, plan: fold.plan as string }, planDocument, { ...deps, turnFailed: (error) => failures.push(error) }, situation);
  if (run === null) return;
  const blocked = (why: string) => choice("blocked", "infra", `the orchestrator ${why}; waves.retry runs its turn again`);
  let choose: Chooser;
  if (run.edited.length > 0) choose = blocked("changed its worktree");
  else if (failures.length > 0) choose = blocked(`failed: ${oneLine(failures[0])}`);
  else if (run.closing === null) choose = blocked("ended without orchestration_done");
  else {
    const { closing } = run;
    const orchestrated: NewWaveEvent[] = [{ kind: "orchestrated", ...closing, goal }];
    // Read after the turn: an `ask_supervisor` of the turn is in the log by now.
    const hasAsked = openOrchestratorQuestionIndex((await readWave(id)).events) !== -1;
    const reason = [closing.summary, ...(closing.deviations ?? [])].join("\n");
    const question: NewWaveEvent[] = hasAsked ? [] : [{ kind: "note", text: reason, taskId: null, by: "orchestrator" }];
    const waiting = choice("orchestrating", null, "the orchestrator added no task: it waits for the supervisor's answer (waves.message)", [...orchestrated, ...question]);
    choose = (now) => {
      if (now.goal !== fold.goal) return choice("orchestrating", null, null, orchestrated)(now);
      const isEmpty = now.tasks.length === 0;
      return isEmpty ? waiting(now) : choice("building", null, null, orchestrated)(now);
    };
  }
  await moveStage(fold, "orchestrating", choose);
}

/** The goal the orchestrator's last finished turn was given, the wave's tasks with their states and what runs on its target. */
async function orchestratingSituation(fold: WaveFold): Promise<OrchestratingSituation> {
  const before = orchestratedGoal(await readWave(fold.id));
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
  return { before, tasks, running: running.flat() };
}

/** The longest a handoff waits for a turn: a coder at work may need what it says. */
const HANDOFF_HOLD_MS = 10 * 60_000;

/**
 * Why the orchestrator of a building wave is woken for its `untold` items, null while they stay queued: a turn costs the
 * whole session's context, and one that decides nothing is wasted.
 * - A message or another wave's contract change wakes it at once: coders at work may build on what it changes
 * - So does a slow test a coder repeats without a pass: the coder goes on spending time until someone steps in
 * - Handoffs and syncs wait until a decision nears: every task a pending one waits for has handed off (its gates and
 *   review still run, so the brief can change before it starts), or no coder is at work, so nothing else would wake it
 * - A coder at work whose task waited for a queued handoff releases it: a predecessor that passed its review without
 *   reporting a handoff let the task start before any turn
 * - A handoff waits `HANDOFF_HOLD_MS` at most, a sync as long as it takes
 */
export function relayReason(fold: Pick<WaveFold, "tasks">, states: TaskStates, events: readonly WaveEvent[], untold: UntoldItems, now = Date.now()): string | null {
  if (untold.isEmpty) return null;
  if (untold.messages.length > 0) return "the supervisor wrote to you";
  if (untold.contractChanges.length > 0) return "a contract the wave lists changed";
  if (untold.stuckTests.length > 0) return "a coder runs the same slow test again and again without a pass";
  const told = events.flatMap((event) => (event.kind === "told" ? (event.handoffs ?? []) : []));
  const handedOff = new Set([...told, ...untold.handoffs.map(({ key }) => key)]);
  const working = new Set(fold.tasks.filter((task) => !handedOff.has(task.key) && !["done", "cancelled"].includes(waveTaskState(task, states))).map((task) => task.key));
  const next = fold.tasks.filter((task) => !task.started && working.has(task.key) && !task.after.some((key) => working.has(key)));
  if (next.length > 0) return `every task that ${next.map((task) => task.key).join(", ")} waits for has handed off`;
  const atWork = fold.tasks.filter((task) => task.started && working.has(task.key));
  if (atWork.length === 0) return "no coder is at work";
  const uninformed = atWork.filter((task) => task.after.some((key) => untold.handoffs.some((handoff) => handoff.key === key)));
  if (uninformed.length > 0) return `${uninformed.map((task) => task.key).join(", ")} started before you read a handoff it waited for`;
  const isOverdue = untold.handoffs.some(({ at }) => now - Date.parse(at) >= HANDOFF_HOLD_MS);
  return isOverdue ? "a handoff has waited for you long enough" : null;
}

/**
 * A building wave's relay turn on what its orchestrator was not told, once `relayReason` wakes it; everything queued goes
 * into the one turn. A relay that fails blocks the wave.
 */
async function relayTurn(fold: WaveFold, states: TaskStates, events: readonly WaveEvent[], deps: TurnDeps): Promise<TurnJob | null> {
  const { plan } = fold;
  if (plan === null || fold.stage !== "building") return null;
  const reason = relayReason(fold, states, events, await untoldItems(fold, events));
  if (reason === null) return null;
  const tasks = fold.tasks.map((task) => ({ key: task.key, title: task.title, state: waveTaskState(task, states) }));
  return async () => {
    const failures: string[] = [];
    const relayed = await relayChanges({ ...fold, plan }, tasks, reason, { ...deps, turnFailed: (error) => failures.push(error) });
    const why = failures.length === 0 ? "" : `: ${oneLine(failures[0])}`;
    if (relayed === false) await moveStage(fold, "building", choice("blocked", "infra", `the orchestrator's turn passing on messages, contract changes and handoffs failed${why}; waves.retry runs it again`));
    return true;
  };
}

export const findingLine = (finding: Finding) => `- ${finding.severity} ${finding.file}${finding.line === null ? "" : `:${finding.line}`}: ${finding.text}`;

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
  // The session applies `/factory cancel` after the command returns: a task already noted is on its way out.
  const { events } = await readWave(fold.id);
  const isNoted = (taskId: string) => events.some((event) => event.kind === "note" && event.by === "stranded" && event.taskId === taskId);
  const records = await tasksWithIds(stranded.map((key) => byKey.get(key)?.id as string));
  let cancelledAny = false;
  for (const key of stranded) {
    const taskId = byKey.get(key)?.id as string;
    const record = records.get(taskId);
    // A task whose record is gone counts as cancelled already.
    if (record === undefined || isNoted(taskId)) continue;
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
export async function rule(fold: WaveFold, task: { id: string; key: string } | null, detail: string, recordClosing: RecordClosing): Promise<void> {
  const run = await ruleOn({ ...fold, plan: fold.plan as string }, task, detail, turnDeps(fold.id, recordClosing));
  if (run === null) return;
  const orchestrated: NewWaveEvent[] = run.closing === null ? [] : [{ kind: "orchestrated", ...run.closing, goal: fold.goal as string }];
  await appendWaveEvents(fold.id, [...orchestrated, { kind: "ruling", key: task?.key ?? null }]);
}

/**
 * Has the orchestrator write the changelog entry of its reviewed wave, once: a failure is logged and leaves the entry to
 * `waveLanding`'s fallback, it never holds back the merge. Nothing for a wave without an orchestrator, nor where
 * `factory.yaml` keeps no changelog.
 */
export async function recordChangelog(fold: WaveFold, events: readonly WaveEvent[], recordClosing: RecordClosing): Promise<void> {
  const { plan } = fold;
  if (plan === null || fold.goal === undefined || events.some((event) => event.kind === "changelog")) return;
  let text: string | null;
  try {
    if (!(await targetConfig(fold, fold.repo)).config.changelog) return;
    text = await writeChangelog({ ...fold, plan }, turnDeps(fold.id, recordClosing));
  } catch (error) {
    log(fold.id, `writing the changelog entry failed: ${errorText(error)}`);
    text = "";
  }
  if (text !== null) await appendWaveEvents(fold.id, [{ kind: "changelog", text }]);
}

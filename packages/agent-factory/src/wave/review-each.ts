/**
 * The reviews of a wave: of each task that asks for one (`review: true`), and the final one of the whole wave. The
 * wave's runner has the wave's reviewer judge each such task resting `reviewing` (`dueReviews`, one background review
 * per task, reviews of different tasks at the same time), and hands each recorded verdict to its task (`/factory
 * reviewed`, `handOverVerdicts`, at every look of the runner, independent of reviews still running).
 * - A task without a review of its own rests `reviewing` only until its `task_pass` event is recorded and handed over
 *   the same way: tasks stack on it and it merges in order. The final review judges its change in full
 * - The `task_review` event is recorded before the hand-over, so a runner that died after it hands it over again; the
 *   task applies a verdict only while it rests `reviewing` in that round, so a second hand-over changes nothing
 * - An approval or pass is held until every task it is stacked on merged: a stacked task's merge rebases its own commits
 *   without its stack commit, so it must never land before them
 * - On Pi one reviewer session per task (session id = the task's id, in the wave's reviews dir; the fit pass's id is
 *   the wave's): model, prompt and tools stay the same at every resume, so the cached prefix holds; earlier tool
 *   results reach it as stubs and it calls the verdict tool. All of them are the one agent `reviewer:<wave id>`
 * - A verdict is handed over with the session file of the review that gave it (`sessionId` of its `task_review`)
 * - On the engine each review is a fresh thread (revoked after its run), so no earlier diff stays in its context:
 *   the prompt carries earlier verdicts and findings as text (`earlierVerdictLines`) and the contracts in full, and
 *   the thread answers with its handoff (`verdictEnding`)
 * - A review the runner's stop cut short records nothing
 * - A review that failed is recorded but judged nothing (`judgedReviews`): the next one reads the change since the last
 *   verdict, the whole change without one, and no later prompt names the failed one
 * - Each run is in a reading folder at the reviewed commit (detached) with the wave's `.deps` links, released
 *   after the run
 * - A task review starts no preview and records no UI checks; the final review (the fit pass) of a wave whose change
 *   touches the reviewed commit's `review_preview.user_visible` runs in its own folder between the start and stop of
 *   the preview, which runs in a borrowed one (`review-preview.ts`), checks the `ui` tests of all the wave's
 *   tasks and records them (`uiChecks`)
 * - The final review's session holds no task review: on Pi as on the engine its prompt carries the earlier verdicts
 *   as text
 * - A due review records its round's `review_wait` span (contract run-facts): from the task's `reviewing` state entry
 *   to the review's start, before the reviewer waits for its folder (that wait is the reviewer's own `slot_wait`)
 */
import { join } from "node:path";
import { compose, type ContextInputs } from "../agents/context-launcher.ts";
import { deliveredUses, taskMap } from "../agents/context-map.ts";
import { recordMapUse } from "../agents/map-use.ts";
import { loadTaskFiles } from "../base/config.ts";
import { readFile } from "node:fs/promises";
import { contractsByStability, readContract, stampOf, type ContractFacts } from "./contracts.ts";
import { proofView } from "../central/central.ts";
import { waveTaskViews } from "./wave-views.ts";
import { changeId, git, taskBase, treeDiff, type TaskDiff } from "../base/git.ts";
import { liveRunners, messageTask, type RunnerEnv } from "../task/launch.ts";
import { agentWay, composedPrompt, withRoleSlot, type ComposedPrompt } from "../agents/role-child.ts";
import { gatesSection, runReviewer, STUB_PREFIX, verdictEnding, type ReviewerRun } from "../task/reviewer.ts";
import type { Exec } from "../base/run.ts";
import { sessionEntries, sessionFile } from "../agents/agent-runs.ts";
import { recordRunFact } from "../base/run-facts.ts";
import type { Finding, UiCheck } from "../answers.ts";
import { approvedFrom, type Task, followUpMessages, rejectingLines } from "../task/state.ts";
import type { GateData, ReviewData, ReviewStatus, StateData } from "../answers.ts";
import { tasksWithIds, taskLogPath, type TaskRecord } from "../task/tasks.ts";
import { errorText, isBusy, NO_USAGE, oneLine } from "../base/util.ts";
import { taskMarkdown } from "../task/task-shape.ts";
import { resolveSettings, roleTier } from "../base/settings.ts";
import type { NewWaveEvent, WaveFold, WaveTaskPass, WaveTaskReview } from "./wave-record.ts";
import { waveReviewsDir, appendWaveEvents, declaredWay, readWave, waveSlotDependencies } from "./wave-store.ts";
import { stackOf, type TaskStates } from "./wave-tasks.ts";
import type { PiSlot } from "../pool/pi-slots.ts";
import { previewInstruction, recordedUiChecks, withWavePreview, type PreviewState, type WavePreviewRequest } from "./review-preview.ts";

/** How often one runner process hands one verdict to its task before the wave blocks (`waves.retry` starts a new process). */
const DELIVERIES = 3;
const BUSY_WAIT_MS = 200;

export interface ReviewEachDeps {
  exec: Exec;
  /** Runs what must also happen after a cancel: it neither prevents nor kills these commands. */
  cleanup: Exec;
  /** True once the runner stops or the step is cancelled: a review cut short records nothing. */
  cancelled: () => boolean;
  env?: RunnerEnv;
  log: (text: string) => void;
  /** The hand-overs of this process that did not end in `busy`, `<task id>:<round>` -> how often and why the last one failed. */
  delivered: Map<string, { tries: number; why: string | null }>;
}

/** The tests the gate proof of the wave's base found flaky: their failures are no finding against the wave. */
async function proofFlakySection(fold: WaveFold): Promise<string[]> {
  const flaky = fold.proof === undefined ? [] : (await proofView(fold.proof)).flaky;
  if (flaky.length === 0) return [];
  return ["", `## Flaky on ${fold.target} before the wave (its gate proof)`, "", ...flaky.map((name) => `- ${name}`)];
}

/**
 * The wave's contracts as prompt lines (none without contracts; a pointer when their hash is `sessionHash`, the one
 * the session's previous review got: its text is above) and the hash of their text (null: none).
 */
async function contractsSection(fold: WaveFold, sessionHash: string | null): Promise<{ lines: string[]; hash: string | null }> {
  const names = fold.contracts ?? [];
  if (fold.plan === null || names.length === 0) return { lines: [], hash: null };
  const all: ContractFacts = new Map();
  const blocks: string[] = [];
  for (const name of contractsByStability(names)) {
    const facts = await readContract(fold.plan, name);
    for (const [path, text] of [...facts.entries()].sort(([a], [b]) => a.localeCompare(b))) {
      all.set(path, text);
      blocks.push(`### ${path}\n\n${text}\n`);
    }
  }
  const hash = stampOf(all).hash;
  if (sessionHash === hash) return { lines: ["", "## The wave's contracts", "", "Unchanged since your last review: they are above."], hash };
  return { lines: ["", "## The wave's contracts (they win over the request)", "", blocks.join("\n")], hash };
}

/** The reviews that ended with a verdict: a later review builds on these only. */
function judgedReviews<Review extends { verdict: string }>(reviews: readonly Review[]): Review[] {
  return reviews.filter((review) => review.verdict !== "failed");
}

type EarlierVerdict = { label: string; verdict: string; findings: readonly Finding[] };

/**
 * A fresh reviewer thread's view of earlier reviews, as text: each one's verdict and findings, never a diff (a
 * reviewer's context holds no diff of an earlier round).
 */
function earlierVerdictLines(reviews: readonly EarlierVerdict[]): string[] {
  if (reviews.length === 0) return [];
  return ["", "## Your earlier verdicts", "", ...reviews.flatMap(({ label, verdict, findings }) => [
    `### ${label}: ${verdict}`,
    ...findings.map((finding) => `- [${finding.severity}] ${finding.file}${finding.line === null ? "" : `:${finding.line}`}: ${finding.text}`),
    "",
  ])];
}

/** The fit pass's earlier verdicts: each started task's last one, then those of the wave's earlier fit rounds. */
function fitHistory(fold: WaveFold): EarlierVerdict[] {
  const lastPerTask = fold.tasks.filter((task) => task.started).flatMap((task) => {
    const last = judgedReviews(fold.taskReviews).findLast((review) => review.key === task.key);
    return last === undefined ? [] : [{ label: `Task ${task.key}, round ${last.round}`, ...last }];
  });
  const fitRounds = judgedReviews(fold.reviews).map((review) => ({ label: `Wave review round ${review.round}`, ...review }));
  return [...lastPerTask, ...fitRounds];
}

/** A run of one of the wave reviewer's sessions with its verdict: only a blocker or major finding rejects. */
export type WaveReviewerRun = ReviewerRun & { verdict: "approved" | "rejected" | "failed" };

/** A final review's preview: the commit's declaration and this review's browser session and screenshot directory. */
type ReviewPreviewInput = Pick<WavePreviewRequest, "declaration" | "waveId" | "session" | "screenshots">;

/** Whether the reviewer of the wave's review session `sessionId` runs as a thread: what its prompt is worded for. */
async function isReviewThread(waveId: string, sessionId: string): Promise<boolean> {
  return (await agentWay({ dir: waveReviewsDir(waveId), id: sessionId }, await declaredWay(waveId))) === "thread";
}

/**
 * Resumes the reviewer session of `taskId` (the task under review, its change from `base` on; null: the wave's fit
 * pass, in the session of the wave's id), in a reading folder at `commit`, on the prompt `prompt` builds for
 * that folder, with `diff` behind `read_diff`: the same directory, model and tools at every resume. `preview` runs around
 * the final review (`withWavePreview`). Null when cut short.
 */
async function runWaveReviewer(fold: WaveFold, prompt: (folder: string, preview: PreviewState | null) => Promise<ComposedPrompt>, review: { diff: TaskDiff; changed: readonly string[]; diffName: string; commit: string; base: string }, taskId: string | null, deps: ReviewEachDeps, preview?: ReviewPreviewInput): Promise<(WaveReviewerRun & { preview: PreviewState | null }) | null> {
  const dir = waveReviewsDir(fold.id);
  const sessionId = taskId ?? fold.id;
  // The wave's base: the same role prompt at every resume of the session.
  const { prompts } = await loadTaskFiles(deps.exec, fold.repo, fold.base);
  const values: Record<string, string> = { FACTORY_REVIEW_WAVE: fold.id };
  if (taskId !== null) values.FACTORY_REVIEW_TASK = taskId;
  if (fold.plan !== null) values.FACTORY_REVIEW_PLAN = fold.plan;
  // DECISION GATE: Wave reviewer tier and model: factory, the `reviewer` role tier of the settings stored with the wave; no thinking level (Pi default)
  const settings = resolveSettings([fold.overrides]);
  const tier = roleTier(settings, "reviewer");
  const agent = { tier, model: settings.models[tier], thinking: null };
  const { diff, changed, diffName, base } = review;
  const reviewed = { repo: fold.repo, commit: review.commit, dependencies: waveSlotDependencies(fold) };
  const slotRequest = { ...reviewed, owner: { kind: "wave" as const, id: fold.id }, child: false, session: { dir, id: sessionId }, cancelled: deps.cancelled };
  const reviewIn = async (slot: PiSlot, folder: string, previewState: PreviewState | null) => {
    const composed = await prompt(folder, previewState);
    const previewValues = previewState?.isReady ? previewState.values : {};
    const run = await runReviewer({ slot, dir, sessionId, waveWay: await declaredWay(fold.id), agentRole: "reviewer", handle: `reviewer:${fold.id}`, caller: { kind: "wave", id: fold.id }, agent, rolePrompt: prompts.reviewer, prompt: composed.text, promptParts: composed.parts, diff, changed, diffName, base, values: { ...values, ...previewValues }, cancelled: deps.cancelled, log: deps.log });
    return { ...run, preview: previewState };
  };
  const run = await withRoleSlot(slotRequest, (slot, folder) =>
    preview === undefined ? reviewIn(slot, folder, null) : withWavePreview({ ...preview, ...reviewed, changed }, deps, (previewState) => reviewIn(slot, folder, previewState)),
  );
  if (run === null || run.status === "aborted") return null;
  return { ...run, verdict: run.status !== "ok" ? "failed" : approvedFrom(run.status, run.findings) ? "approved" : "rejected" };
}

/**
 * The wave reviewer's first message in `folder` (the reviewed tree): the map of the `reviewed` paths before `inputs`;
 * its delivered overviews are recorded in the wave's plan.
 */
async function reviewerPrompt(role: "reviewer" | "reviewer-fit", fold: WaveFold, folder: string, reviewed: readonly string[], inputs: Omit<ContextInputs, "root">): Promise<ComposedPrompt> {
  const map = await taskMap(folder, reviewed);
  const context = await compose(role, { root: folder, ...map.inputs, ...inputs });
  await recordMapUse(fold.plan, deliveredUses(map.delivered, "reviewer", fold.id));
  return composedPrompt(context);
}

/** The task's session entries and its change: `tree` of its branch's `commit`, on `base`. */
async function taskChange(fold: WaveFold, record: TaskRecord, exec: Exec) {
  const entries = (await sessionEntries(await sessionFile({ dir: record.sessionDir, id: record.sessionId }))) as { type: string; customType?: string; data?: GateData }[];
  const taskEntry = entries.find((entry) => entry.customType === "factory-task")?.data as Pick<Task, "baseSha"> | undefined;
  const commit = await git(exec, fold.repo, ["rev-parse", `refs/heads/${record.branch}`]);
  const base = await taskBase(exec, fold.repo, { mainBranch: fold.branch, baseSha: taskEntry?.baseSha ?? "" }, commit);
  const tree = await git(exec, fold.repo, ["rev-parse", `${commit}^{tree}`]);
  return { entries, commit, base, tree };
}

/**
 * Runs the reviewer on the task `key` in its `round` and answers the `task_review` event; null when cut short. A task
 * without a review of its own answers its `task_pass` event, no reviewer runs. A
 * change an earlier round's review approved (same patch id, e.g. only rebased) is approved again without a reviewer.
 */
async function reviewTask(fold: WaveFold, key: string, record: TaskRecord, round: number, deps: ReviewEachDeps): Promise<NewWaveEvent | null> {
  const spec = fold.tasks.find((task) => task.key === key);
  if (spec === undefined) return null;
  const { exec } = deps;
  const { entries, commit, base, tree } = await taskChange(fold, record, exec);
  if (!spec.review) return { kind: "task_pass", key, taskId: record.id, round, tree, base };
  const change = await changeId(exec, fold.repo, base, tree);
  const reviews = judgedReviews(fold.taskReviews).filter((review) => review.taskId === record.id && review.round < round);
  const approved = reviews.find((review) => review.verdict === "approved" && review.change === change);
  if (approved !== undefined) {
    deps.log(`task ${key} round ${round}: its change is the one approved in round ${approved.round}`);
    const { contracts, sessionId, agent, status, findings } = approved;
    return { kind: "task_review", key, taskId: record.id, round, tree, base, change, contracts, sessionId, agent, verdict: "approved", status, findings, usage: NO_USAGE, wallMs: 0 };
  }
  const previous = reviews.at(-1);
  const since = previous !== undefined && previous.base === base ? previous : null;
  const diff = await treeDiff(exec, fold.repo, since?.tree ?? base, tree);
  // A finding's `unchanged` claim is checked against the task's whole change, not the incremental diff.
  const changed = since === null ? diff.paths : (await git(exec, fold.repo, ["diff", "--name-only", base, tree])).split("\n").filter((path) => path !== "");
  const isThread = await isReviewThread(fold.id, record.id);
  // A fresh thread holds no earlier review; a Pi session holds only this task's earlier rounds.
  const sessionReviews = isThread ? [] : reviews.filter((review) => review.sessionId === record.id);
  const contracts = await contractsSection(fold, sessionReviews.at(-1)?.contracts ?? null);
  const followUps = followUpMessages(entries);
  // The gates of the task's last gated round: the state under review passed them.
  const gates = entries.filter((entry) => entry.customType === "factory-gate").map((entry) => entry.data!);
  const lastGates = gates.filter((gate) => gate.round === gates.at(-1)?.round);
  const text = (lines: string[]): string => lines.join("\n").trim();
  const earlier = isThread
    ? ["This review starts afresh: judge this task from read_diff and its files.", ...earlierVerdictLines(reviews.map((review) => ({ label: `Round ${review.round}`, ...review })))]
    : [`Earlier tool results in this session are stubs starting with ${STUB_PREFIX}: judge this task from read_diff and its files. Your own verdicts on its earlier rounds stay above.`];
  const prompt = async (folder: string) => reviewerPrompt("reviewer", fold, folder, changed, {
    contracts: text(contracts.lines),
    request: taskMarkdown(spec),
    followUps: followUps.map((message, index) => `### Message ${index + 1}\n\n${message}`).join("\n\n"),
    gates: text(gatesSection(lastGates)),
    flaky: text(await proofFlakySection(fold)),
    instruction: text([
      `Review task ${key} "${spec.title}", round ${round}, of the wave "${fold.title}" (it merges into ${fold.branch}).`,
      `Its worktree is ${folder}: read its files there by absolute path. read_diff shows ${since === null ? "its whole change against its base" : `what changed since the tree you judged in its round ${since.round}`}; it is the only diff you get.`,
      ...earlier,
      `Only blocker and major findings send the task back to its coder; minor ones are kept and never start a round. Finish with ${verdictEnding(isThread)}.`,
    ]),
  });
  deps.log(`review of task ${key}, round ${round}`);
  const run = await runWaveReviewer(fold, prompt, { diff, changed, diffName: `${key}-round-${round}`, commit, base }, record.id, deps);
  if (run === null) return null;
  const { sessionId, agent, verdict, status, findings, usage, wallMs, error } = run;
  return { kind: "task_review", key, taskId: record.id, round, tree, base, change, contracts: contracts.hash, sessionId, agent, verdict, status, findings, usage, wallMs, ...(error === undefined ? {} : { error }) };
}

/** The UI checks of `tasks`: each `ui` test, named with its task key and file. */
function waveUiChecks(tasks: WaveFold["tasks"]): string[] {
  return tasks.flatMap((task) => {
    const tests = "tests" in task ? task.tests : [];
    return tests.filter((test) => test.kind === "ui").map((test) => `task ${task.key}, ${test.file}: ${test.proves}`);
  });
}

/** A final review's run: `uiChecks` are the ones its `review` event records (absent: no UI review ran). */
export type FinalReviewRun = Omit<WaveReviewerRun, "uiChecks"> & { uiChecks: UiCheck[] | undefined };

/**
 * The wave's final review: one pass of the wave's reviewer on the tasks that had no review of their own, in full, and
 * on how all tasks fit together, the wave's whole change at `commit`
 * (`diff`, against the target) behind `read_diff`; with the preview of the wave's central branch and the wave's UI checks when
 * its change is user-visible. Null when cut short.
 */
export async function reviewFit(fold: WaveFold, input: { commit: string; round: number; diff: TaskDiff }, deps: ReviewEachDeps): Promise<FinalReviewRun | null> {
  const isThread = await isReviewThread(fold.id, fold.id);
  // Its session holds no task review: the contracts in full.
  const contracts = await contractsSection(fold, null);
  const text = (lines: string[]): string => lines.join("\n").trim();
  // A cancelled task's request is not part of the wave any more: nobody may demand it.
  const { states } = await waveTaskViews(fold);
  const done = fold.tasks.filter((task) => states.get(task.key) === "done");
  const uiChecks = waveUiChecks(done);
  const isEveryTaskReviewed = done.every((task) => task.review);
  const history = earlierVerdictLines(fitHistory(fold));
  const earlier = history.length === 0 ? [] : ["The last verdicts on the tasks that had a review of their own and the earlier wave review rounds follow.", ...history];
  const judged = isEveryTaskReviewed
    ? ["Every task had a review of its own. Judge now only what lies between the tasks: interfaces that do not match, the same thing built twice, one task undoing another, a piece of the goal or request no task covered."]
    : [
        "The tasks marked `not reviewed` had no review: this is the only one their change gets before it lands. Judge it in full, against the task's text below and your standing rules.",
        "Judge also what lies between all tasks: interfaces that do not match, the same thing built twice, one task undoing another, a piece of the goal or request no task covered.",
      ];
  const prompt = async (folder: string, preview: PreviewState | null) => reviewerPrompt("reviewer-fit", fold, folder, input.diff.paths, {
    contracts: text(contracts.lines),
    goal: fold.goal,
    request: fold.request,
    tasks: done.map((task) => (task.review ? `### ${task.key}: ${task.title} (reviewed)` : `### ${task.key}: ${task.title} (not reviewed)\n\n${taskMarkdown(task)}`)).join("\n\n"),
    gates: "",
    flaky: text(await proofFlakySection(fold)),
    instruction: text([
      `Review the wave "${fold.title}" (wave review round ${input.round}): every task is done and merged into ${fold.branch}, the wave is rebased onto ${fold.target}. Each task passed its own tests; the full suite runs once you approve, so do not run it.`,
      `Its review folder is ${folder}: read its files there by absolute path. read_diff shows the wave's whole change against ${fold.target}; it is the only diff you get.`,
      ...earlier,
      ...judged,
      ...previewInstruction(preview, uiChecks),
      `Only blocker and major findings count; the factory turns them into one fix: task of the wave. Finish with ${verdictEnding(isThread)}.`,
    ]),
  });
  deps.log(`fit pass, wave review round ${input.round}`);
  const reviewName = `wave-round-${input.round}`;
  const { config } = await loadTaskFiles(deps.exec, fold.repo, input.commit);
  const preview = { declaration: config.review_preview, waveId: fold.id, session: `review-${fold.id}-${input.round}`, screenshots: join(waveReviewsDir(fold.id), "screenshots", reviewName) };
  const run = await runWaveReviewer(fold, prompt, { diff: input.diff, changed: input.diff.paths, diffName: reviewName, commit: input.commit, base: input.diff.base }, null, deps, preview);
  if (run === null) return null;
  return { ...run, uiChecks: recordedUiChecks(run.preview, uiChecks, run.uiChecks) };
}

/** The `fix:` task of a fit pass's blocker and major findings. */
export function fitFix(round: number, findings: readonly Finding[]): { title: string; request: string } {
  return {
    title: `fix: findings of the wave's review round ${round}`,
    request: ["The wave's final review found:", "", rejectingLines(findings), "", "Fix them on the wave's central branch; the wave is reviewed again afterwards."].join("\n"),
  };
}

/** The `/factory reviewed` command of a recorded review, or of a pass without one. */
export function reviewedCommand(review: WaveTaskReview | WaveTaskPass, sessionFilePath: string | null): string {
  if (!("verdict" in review)) return `/factory reviewed ${JSON.stringify({ round: review.round, review: null })}`;
  const data: ReviewData = {
    round: review.round,
    status: review.status as ReviewStatus,
    approved: review.verdict === "approved",
    findings: review.findings,
    uiChecks: review.uiChecks,
    error: review.error,
    model: review.agent.model,
    sessionFile: sessionFilePath,
    usage: review.usage,
    wallMs: review.wallMs,
  };
  return `/factory reviewed ${JSON.stringify({ round: review.round, review: data })}`;
}

/** A started task resting `reviewing` in `round`, its runner ended; `since`: when it was handed to review. */
type RestingTask = { key: string; record: TaskRecord; round: number; since: string };

/** The started tasks resting `reviewing`, in declaration order; one whose runner still ends pokes the wave once it rests. */
async function restingTasks(fold: WaveFold, states: TaskStates): Promise<RestingTask[]> {
  const waiting = fold.tasks.filter((task) => task.started && states.get(task.key) === "reviewing");
  if (waiting.length === 0) return [];
  const records = await tasksWithIds(waiting.map((task) => task.id));
  const resting: RestingTask[] = [];
  for (const task of waiting) {
    const record = records.get(task.id);
    if (record === undefined) continue;
    const states = await sessionEntries(await sessionFile({ dir: record.sessionDir, id: record.sessionId }), "factory-state");
    const last = states.at(-1);
    const state = last?.data as StateData | undefined;
    if (state?.state !== "reviewing") continue;
    if ((await liveRunners(record)).length > 0) continue;
    resting.push({ key: task.key, record, round: state.round, since: String(last?.timestamp) });
  }
  return resting;
}

/** The verdict on the task's round, or its pass without a review. */
const recordedReview = (fold: Pick<WaveFold, "taskReviews" | "taskPasses">, { record, round }: RestingTask): WaveTaskReview | WaveTaskPass | undefined =>
  [...fold.taskReviews, ...fold.taskPasses].find((review) => review.taskId === record.id && review.round === round);

/** A task's review waiting to run: `run` records its verdict and answers true, false when cut short. */
export type DueReview = { taskId: string; run: () => Promise<boolean> };

/** The reviews of the tasks resting `reviewing` whose round has no recorded verdict, in declaration order. */
export async function dueReviews(fold: WaveFold, states: TaskStates, deps: ReviewEachDeps): Promise<DueReview[]> {
  const due = (await restingTasks(fold, states)).filter((task) => recordedReview(fold, task) === undefined);
  return due.map((task) => ({ taskId: task.record.id, run: () => runDueReview(fold, task, deps) }));
}

/** Reviews `due` after recording its `review_wait` span (none without a review of its own); records the verdict or pass unless one was recorded meanwhile. */
async function runDueReview(fold: WaveFold, due: RestingTask, deps: ReviewEachDeps): Promise<boolean> {
  // The look that found it due read the wave earlier: a review that ended meanwhile judged this round already.
  if (recordedReview((await readWave(fold.id)).fold, due) !== undefined) return true;
  const coder = `${due.record.role ?? "coder"}:${due.record.id}`;
  const isReviewed = fold.tasks.find((task) => task.key === due.key)?.review === true;
  if (isReviewed) {
    await recordRunFact({ fact: "span", wave: fold.id, kind: "review_wait", agent: coder, startedAt: due.since, endedAt: new Date().toISOString() });
  }
  const event = await reviewTask(fold, due.key, due.record, due.round, deps);
  if (event === null) return false;
  await appendWaveEvents(fold.id, (now) => (recordedReview(now, due) === undefined ? [event] : null));
  return true;
}

/**
 * Hands each task resting `reviewing` its recorded verdict when it may receive it: a rejection at once, an approval
 * once every task it is stacked on merged. True when it handed one over (or found its task's lock busy: look again),
 * else the detail that blocks the wave: a verdict whose hand-overs ran out of tries.
 */
export async function handOverVerdicts(fold: WaveFold, states: TaskStates, deps: ReviewEachDeps): Promise<boolean | string> {
  let isHandedOver = false;
  for (const task of await restingTasks(fold, states)) {
    const review = recordedReview(fold, task);
    if (review === undefined) continue;
    const blocked = await handOver(fold, states, task, review, deps);
    if (typeof blocked === "string") return blocked;
    isHandedOver ||= blocked;
  }
  return isHandedOver;
}

/** One hand-over of `review` to its task, unless held for its stack: whether it tried, or the detail that blocks the wave. */
async function handOver(fold: WaveFold, states: TaskStates, { key, record, round }: RestingTask, review: WaveTaskReview | WaveTaskPass, deps: ReviewEachDeps): Promise<boolean | string> {
  const verdict = "verdict" in review ? review.verdict : "passed";
  const stack = verdict === "approved" || verdict === "passed" ? stackOf(fold, key, states) : [];
  if (stack.length > 0) {
    deps.log(`task ${key} round ${round}: ${verdict}, held until ${stack.join(", ")} merged`);
    return false;
  }
  const handled = `${record.id}:${round}`;
  const sent = deps.delivered.get(handled) ?? { tries: 0, why: null };
  if (sent.tries >= DELIVERIES) {
    const why = sent.why ?? (await readFile(taskLogPath(record.id), "utf8").catch(() => "")).trim().split("\n").at(-1) ?? "";
    return `the verdict for task ${key} (round ${round}) could not be handed over after ${DELIVERIES} tries (${oneLine(why) || "no reason"}); waves.retry tries again`;
  }
  const file = !("verdict" in review) || review.sessionId === null ? null : await sessionFile({ dir: waveReviewsDir(fold.id), id: review.sessionId });
  // `busy`: the task's last runner has not released its lock yet; no try used up. A runner that started and ended
  // with the task still reviewing is one, found at the next look.
  let why: string | null = null;
  let busy = false;
  await messageTask(record, reviewedCommand(review, file), deps.env).catch((error: unknown) => {
    busy = isBusy(error);
    why = oneLine(errorText(error));
    deps.log(`handing task ${key} its verdict: ${why}`);
  });
  if (busy) await Bun.sleep(BUSY_WAIT_MS);
  else deps.delivered.set(handled, { tries: sent.tries + 1, why });
  deps.log(`task ${key} round ${round}: ${verdict}`);
  return true;
}

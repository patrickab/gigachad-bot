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
 * - One reviewer session per task (session id = the task's id, in the wave's reviews dir; the fit pass's id is the
 *   wave's). All of them are the one agent `reviewer:<wave id>`
 * - Each review is a fresh thread (revoked after its run), so no earlier diff stays in its context: the prompt carries
 *   earlier verdicts and findings as text (`earlierReviewLines`) and the contracts in full, and the thread hands
 *   over its verdict with a tool (`VERDICT_ENDING`)
 * - A review is given the rejecting findings of the last verdict on the same subject with the answers of whoever fixed
 *   them, a final one the answers of all the wave's done tasks, and settles each by its id. What it was told and what
 *   it said is recorded with it (`settlementRecord`), and whoever fixes reads why a finding stays open
 * - A rejection with a disputed finding is held until the wave's orchestrator had its turn on it (`finding-rulings.ts`).
 *   A finding it waived is closed: every later review is told so, the final one also of those of the tasks' reviews
 * - A review the runner's stop cut short records nothing
 * - A review that failed is recorded but judged nothing (`judgedReviews`): the next one reads the change since the last
 *   verdict, the whole change without one, and no later prompt names the failed one
 * - Whoever judges a task's change in full gets its coder's handoff, with the figures an improvement is judged by: the
 *   task's own review, else the final one
 * - Every review records its `scope`: what diff the reviewer got (`ReviewScope`)
 * - The tree a reviewer judges is kept in git before it starts (`keepReviewedTree`) and recorded with the review
 * - A final review after an approved one gets the wave's own change since then alone (`SinceApproval`, decided by
 *   `wave-review.ts`), yet a finding's `unchanged` claim is checked against the wave's whole change
 * - Each run is in a reading folder at the reviewed commit (detached) with the wave's `.deps` links, released
 *   after the run
 * - A task review starts no preview and records no UI checks; the final review (the fit pass) of a wave whose change,
 *   after an approval its change since then, touches the reviewed commit's `review_preview.user_visible` runs in its own folder between the start and stop of
 *   the preview, which runs in a borrowed one (`review-preview.ts`), checks the `ui` tests of all the wave's
 *   tasks and records them (`uiChecks`)
 * - The final review alone is asked for a `report` on what was fixed and stays open, in the user's story format
 * - A due review records its round's `review_wait` span (contract run-facts): from the task's `reviewing` state entry
 *   to the review's start, before the reviewer waits for its folder (that wait is the reviewer's own `slot_wait`)
 */
import { join } from "node:path";
import { withChangedExports } from "../agents/changed-exports.ts";
import { compose, storyFormat, type ContextInputs } from "../agents/context-launcher.ts";
import { deliveredUses, taskMap } from "../agents/context-map.ts";
import { recordMapUse } from "../agents/map-use.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { loadTaskFiles } from "../base/config.ts";
import { readFile } from "node:fs/promises";
import { CONTRACT_DIR, contractsByStability, readContract, stampOf, waveContractName, type ContractFacts } from "./contracts.ts";
import { proofView } from "../central-worktree/central.ts";
import { waveTaskViews } from "./wave-views.ts";
import { changeId, git, taskBase, treeDiff, type TaskDiff } from "../base/git.ts";
import { liveRunners, messageTask, type RunnerEnv } from "../task/launch.ts";
import { composedPrompt, withRoleSlot, type ComposedPrompt } from "../agents/role-child.ts";
import { earlierFindingsSection, findingText, rejectingText } from "../task/findings.ts";
import { gatesSection, keepReviewedTree, runReviewer, VERDICT_ENDING, type ReviewerRun } from "../task/reviewer.ts";
import type { Exec } from "../base/run.ts";
import { sessionEntries, sessionFile } from "../agents/agent-runs.ts";
import { recordRunFact } from "../base/run-facts.ts";
import { isRejecting, type EarlierFinding, type Finding, type FindingAnswer, type FindingRuling, type FindingToSettle } from "agent-definitions/contracts";
import type { ReviewScope, UiCheck } from "../answers.ts";
import { ANSWER_FINDINGS_ORDER, reviewVerdictFrom, type RecordedReview, type Task, followUpMessages } from "../task/state.ts";
import type { GateData, ReviewStatus, StateData } from "../answers.ts";
import { tasksWithIds, taskLogPath, type TaskRecord } from "../task/tasks.ts";
import { sessionSummary } from "../task/task-views.ts";
import { errorText, isBusy, NO_USAGE, oneLine } from "../base/util.ts";
import { taskMarkdown } from "../task/task-shape.ts";
import { resolveSettings, roleTier } from "../base/settings.ts";
import { findingsToRuleOn, isApproved, rulingsOnStanding, standingFindings, waivedFindings } from "./finding-rulings.ts";
import type { JudgedReview, NewWaveEvent, WaveFinalReview, WaveFold, WaveTaskPass, WaveTaskReview } from "./wave-record.ts";
import { waveReviewsDir, appendWaveEvents, readWave, waveSlotDependencies } from "./wave-store.ts";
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
 * The wave's contracts as prompt lines (none without contracts) and the hash of their text (null: none).
 * `hashWithoutDecisions` leaves out the wave's own fact `decisions`, which every closing of its orchestrator rewrites.
 */
type ContractsSection = { lines: string[]; hash: string | null; hashWithoutDecisions: string | null };

export async function contractsSection(fold: WaveFold): Promise<ContractsSection> {
  const names = fold.contracts ?? [];
  if (fold.plan === null || names.length === 0) return { lines: [], hash: null, hashWithoutDecisions: null };
  const all: ContractFacts = new Map();
  const blocks: string[] = [];
  for (const name of contractsByStability(names)) {
    const facts = await readContract(fold.plan, name);
    for (const [path, text] of [...facts.entries()].sort(([a], [b]) => a.localeCompare(b))) {
      all.set(path, text);
      blocks.push(`### ${path}\n\n${text}\n`);
    }
  }
  const { hash } = stampOf(all);
  const lasting: ContractFacts = new Map(all);
  lasting.delete(`${CONTRACT_DIR}/${waveContractName(fold.tag)}/decisions`);
  // The first closing adds the wave's own contract, often with its decisions alone: that is no contract more.
  const hashWithoutDecisions = lasting.size === 0 ? null : stampOf(lasting).hash;
  return { lines: ["", "## The wave's contracts (they win over the request)", "", blocks.join("\n")], hash, hashWithoutDecisions };
}

/** The reviews that ended with a verdict: a later review builds on these only. */
export function judgedReviews<Review extends { verdict: string }>(reviews: readonly Review[]): Review[] {
  return reviews.filter((review) => review.verdict !== "failed");
}

type EarlierVerdict = { label: string } & Pick<JudgedReview, "at" | "verdict" | "findings" | "ruled">;

/** The verdict as the reviewer gave it, and that a ruling made an approval of a rejection. */
function verdictText(review: EarlierVerdict): string {
  const isApprovedByRuling = review.verdict === "rejected" && isApproved(review);
  return isApprovedByRuling ? "rejected, approved by the orchestrator's ruling" : review.verdict;
}

/**
 * A fresh reviewer thread's view of earlier reviews, as text: each one's verdict and what it found, never a diff (a
 * reviewer's context holds no diff of an earlier round), then the findings `toSettle`. Each finding stands there once.
 */
function earlierReviewLines(reviews: readonly EarlierVerdict[], toSettle: readonly FindingToSettle[]): string[] {
  if (reviews.length === 0) return [];
  const listedIds = new Set(toSettle.map(({ finding }) => finding.id));
  const verdictLines = reviews.flatMap((review) => {
    const unlisted = review.findings.filter(({ id }) => !listedIds.has(id));
    for (const { id } of unlisted) listedIds.add(id);
    return [`### ${review.label}: ${verdictText(review)}`, ...unlisted.map(findingText), ""];
  });
  return ["", "## Your earlier verdicts", "", ...verdictLines, ...earlierFindingsSection(toSettle), ""];
}

/** The rejecting findings the last judged review left open; none after an approval or without a review. */
function openFindings(lastJudged: JudgedReview | undefined): Finding[] {
  return lastJudged === undefined ? [] : standingFindings(lastJudged).filter(({ severity }) => isRejecting(severity));
}

/** The open `findings` with their answers and the `rulings` that upheld them. */
function withAnswers(findings: readonly Finding[], answers: readonly FindingAnswer[], rulings: readonly FindingRuling[]): FindingToSettle[] {
  return findings.map((finding) => {
    const given = answers.find((answer) => answer.finding === finding.id);
    const ruled = rulings.find((ruling) => ruling.finding === finding.id);
    const ruling = ruled === undefined ? null : { must_fix: ruled.must_fix, reason: ruled.reason };
    return { finding, answer: given?.answer ?? null, reason: given?.reason ?? null, ruling };
  });
}

/** What a review's event records of the earlier findings it was given (`JudgedReview`). */
export function settlementRecord({ answers, earlier }: Pick<WaveReviewerRun, "answers" | "earlier">): Pick<WaveFinalReview, "answers" | "earlier"> {
  return answers === undefined ? {} : { answers, earlier };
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

/** A run of one of the wave reviewer's sessions with its verdict, which follows from its findings (`reviewVerdictFrom`). */
export type WaveReviewerRun = ReviewerRun & {
  verdict: "approved" | "rejected" | "failed";
  /** The git tree it judged. */
  tree: string;
  /** The answers to the earlier findings its reviewer was told; absent when it was given no finding. */
  answers?: FindingAnswer[];
};

/** A final review's preview: the commit's declaration, the paths that make it due, this review's browser session and screenshot directory. */
type ReviewPreviewInput = Pick<WavePreviewRequest, "declaration" | "changed" | "waveId" | "session" | "screenshots">;

/** The session that reviews the task `taskId`, or with null the wave as a whole. */
const reviewerSession = (fold: WaveFold, taskId: string | null): string => taskId ?? fold.id;

/**
 * Runs the reviewer in the session of `taskId` (the task under review, its change from `base` on; null: the wave's fit
 * pass, in the session of the wave's id), in a reading folder at `commit`, on the prompt `prompt` builds for
 * that folder, with `diff` behind `read_diff` and the findings `earlier` to settle. `preview` runs around the final review (`withWavePreview`). Null when cut
 * short.
 */
async function runWaveReviewer(fold: WaveFold, prompt: (folder: string, preview: PreviewState | null) => Promise<ComposedPrompt>, review: { diff: TaskDiff; changed: readonly string[]; earlier: readonly FindingToSettle[]; diffName: string; commit: string; base: string }, taskId: string | null, deps: ReviewEachDeps, preview?: ReviewPreviewInput): Promise<(WaveReviewerRun & { preview: PreviewState | null }) | null> {
  const dir = waveReviewsDir(fold.id);
  const sessionId = reviewerSession(fold, taskId);
  // The wave's base: the same role prompt at every review of the session.
  const { prompts } = await loadTaskFiles(deps.exec, fold.repo, fold.base);
  const values: Record<string, string> = { [AGENT_VALUE.reviewWave]: fold.id };
  if (taskId !== null) values[AGENT_VALUE.reviewTask] = taskId;
  if (fold.plan !== null) values[AGENT_VALUE.reviewPlan] = fold.plan;
  // DECISION GATE: Wave reviewer tier and model: factory, the `reviewer` role tier of the settings stored with the wave; no thinking level (Pi default)
  const settings = resolveSettings([fold.overrides]);
  const tier = roleTier(settings, "reviewer");
  const agent = { tier, model: settings.models[tier], thinking: null };
  const { diff, changed, earlier, diffName, base } = review;
  const reviewed = { repo: fold.repo, commit: review.commit, dependencies: waveSlotDependencies(fold) };
  const tree = await keepReviewedTree(deps.exec, fold.repo, review.commit);
  const slotRequest = { ...reviewed, owner: { kind: "wave" as const, id: fold.id }, child: false, session: { dir, id: sessionId }, cancelled: deps.cancelled };
  const reviewIn = async (slot: PiSlot, folder: string, previewState: PreviewState | null) => {
    const composed = await prompt(folder, previewState);
    const previewValues = previewState?.isReady ? previewState.values : {};
    const run = await runReviewer({ slot, dir, sessionId, agentRole: "reviewer", handle: `reviewer:${fold.id}`, caller: { kind: "wave", id: fold.id }, agent, rolePrompt: prompts.reviewer, prompt: composed.text, promptParts: composed.parts, diff, changed, earlier, diffName, base, values: { ...values, ...previewValues }, cancelled: deps.cancelled, log: deps.log });
    return { ...run, preview: previewState };
  };
  const run = await withRoleSlot(slotRequest, (slot, folder) =>
    preview === undefined ? reviewIn(slot, folder, null) : withWavePreview({ ...preview, ...reviewed }, deps, (previewState) => reviewIn(slot, folder, previewState)),
  );
  if (run === null || run.status === "aborted") return null;
  const answers = earlier.flatMap(({ finding, answer, reason }) => (answer === null || reason === null ? [] : [{ finding: finding.id, answer, reason }]));
  const verdict = reviewVerdictFrom(run.status, run.findings);
  return { ...run, tree, verdict, ...(earlier.length === 0 ? {} : { answers }) };
}

/**
 * The wave reviewer's first message in `folder` (the reviewed tree): the map of the `reviewed` paths and who uses the
 * exports `diff`, the one behind `read_diff`, changed, before `inputs`;
 * its delivered views are recorded for the reviewer's session: `taskId`'s, or with null the wave's.
 */
async function reviewerPrompt(role: "reviewer" | "reviewer-fit", fold: WaveFold, taskId: string | null, folder: string, reviewed: readonly string[], diff: TaskDiff, inputs: Omit<ContextInputs, "root">): Promise<ComposedPrompt> {
  const map = await withChangedExports(await taskMap(folder, reviewed), folder, diff);
  const context = await compose(role, { root: folder, ...map.inputs, ...inputs });
  await recordMapUse(fold.plan, deliveredUses(map.delivered, { role: "reviewer", session: reviewerSession(fold, taskId), run: fold.id }));
  return composedPrompt(context);
}

/** What the task's coder reported: `handoff` its hand-over in force as text, else its last message, "" without one; its last answer per finding. */
async function coderReport(record: TaskRecord): Promise<{ handoff: string; findingAnswers: FindingAnswer[] }> {
  const { handoff, lastMessage, findingAnswers } = await sessionSummary({ dir: record.sessionDir, id: record.sessionId });
  return { handoff: handoff ?? lastMessage ?? "", findingAnswers };
}

/** The task's session entries and its change: `tree` of its branch's `commit`, on `base`. */
async function taskChange(fold: WaveFold, record: TaskRecord, exec: Exec) {
  const entries = (await sessionEntries(await sessionFile({ dir: record.sessionDir, id: record.sessionId }))) as { type: string; customType?: string; data?: GateData }[];
  const taskEntry = entries.find((entry) => entry.customType === "factory-task")?.data as Pick<Task, "baseSha" | "mergesIn"> | undefined;
  const commit = await git(exec, fold.repo, ["rev-parse", `refs/heads/${record.branch}`]);
  const base = await taskBase(exec, fold.repo, { mainBranch: fold.branch, baseSha: taskEntry?.baseSha ?? "", mergesIn: taskEntry?.mergesIn }, commit);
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
  const approved = reviews.find((review) => isApproved(review) && review.change === change);
  if (approved !== undefined) {
    deps.log(`task ${key} round ${round}: its change is the one approved in round ${approved.round}`);
    const { contracts, sessionId, agent, status } = approved;
    return { kind: "task_review", key, taskId: record.id, round, scope: "unchanged", tree, base, change, contracts, sessionId, agent, verdict: "approved", status, findings: standingFindings(approved), usage: NO_USAGE, wallMs: 0 };
  }
  const previous = reviews.at(-1);
  const since = previous !== undefined && previous.base === base ? previous : null;
  const scope: ReviewScope = since === null ? "whole" : isApproved(since) ? "since_approval" : "since_rejection";
  const diff = await treeDiff(exec, fold.repo, since?.tree ?? base, tree);
  // A finding's `unchanged` claim is checked against the task's whole change, not the incremental diff.
  const changed = since === null ? diff.paths : (await git(exec, fold.repo, ["diff", "--name-only", base, tree])).split("\n").filter((path) => path !== "");
  const contracts = await contractsSection(fold);
  const followUps = followUpMessages(entries);
  const { handoff, findingAnswers } = await coderReport(record);
  // The gates of the task's last gated round: the state under review passed them.
  const gates = entries.filter((entry) => entry.customType === "factory-gate").map((entry) => entry.data!);
  const lastGates = gates.filter((gate) => gate.round === gates.at(-1)?.round);
  const text = (lines: string[]): string => lines.join("\n").trim();
  const rulings = previous === undefined ? [] : rulingsOnStanding(fold, previous);
  const toSettle = [...withAnswers(openFindings(previous), findingAnswers, rulings), ...waivedFindings(reviews)];
  const history = reviews.map((review) => ({ label: `Round ${review.round}`, ...review }));
  const prompt = async (folder: string) => reviewerPrompt("reviewer", fold, record.id, folder, changed, diff, {
    contracts: text(contracts.lines),
    request: taskMarkdown(spec),
    followUps: followUps.map((message, index) => `### Message ${index + 1}\n\n${message}`).join("\n\n"),
    handoff,
    gates: text(gatesSection(lastGates)),
    flaky: text(await proofFlakySection(fold)),
    instruction: text([
      `Review task ${key} "${spec.title}", round ${round}, of the wave "${fold.title}" (it merges into ${fold.branch}).`,
      `Its worktree is ${folder}: read its files there by absolute path. read_diff shows ${since === null ? "its whole change against its base" : `what changed since the tree you judged in its round ${since.round}`}; it is the only diff you get.`,
      "This review starts afresh: judge this task from read_diff and its files.",
      ...earlierReviewLines(history, toSettle),
      VERDICT_ENDING,
    ]),
  });
  deps.log(`review of task ${key}, round ${round}`);
  const run = await runWaveReviewer(fold, prompt, { diff, changed, earlier: toSettle, diffName: `${key}-round-${round}`, commit, base }, record.id, deps);
  if (run === null) return null;
  const { sessionId, agent, verdict, status, findings, usage, wallMs, error } = run;
  return { kind: "task_review", key, taskId: record.id, round, scope, tree, base, change, contracts: contracts.hash, sessionId, agent, verdict, status, findings, ...settlementRecord(run), usage, wallMs, ...(error === undefined ? {} : { error }) };
}

/** The UI checks of `tasks`: each `ui` test, named with its task key and file. */
function waveUiChecks(tasks: WaveFold["tasks"]): string[] {
  return tasks.flatMap((task) => {
    const tests = "tests" in task ? task.tests : [];
    return tests.filter((test) => test.kind === "ui").map((test) => `task ${task.key}, ${test.file}: ${test.proves}`);
  });
}

/** How the final review's prompt asks for the report on what its reviews led to; `format`: the user's story format. */
function reportInstruction(format: string | null): string[] {
  const request = "Give a `report` for the user in your verdict: what was fixed since the first wave review round (the fix and conflict tasks) and what stays open. Leave it out when nothing was fixed and nothing is open.";
  return format === null ? [request] : [request, "Write it in this story format:", format.trim()];
}

/** A final review's run: `uiChecks` are the ones its `review` event records (absent: no UI review ran). */
export type FinalReviewRun = Omit<WaveReviewerRun, "uiChecks"> & { uiChecks: UiCheck[] | undefined };

/**
 * The answers of the wave's `tasks` to `findings`. One that several of them answered gets the answer of the task added
 * last, `left_open` only when none answered otherwise, its reason naming what each of them answered.
 */
async function waveAnswers(findings: readonly Finding[], tasks: WaveFold["tasks"], records: ReadonlyMap<string, TaskRecord>): Promise<FindingAnswer[]> {
  if (findings.length === 0) return [];
  const answersOf = async ({ key, id }: WaveFold["tasks"][number]) => {
    const record = records.get(id);
    if (record === undefined) return [];
    const { findingAnswers } = await coderReport(record);
    return findingAnswers.map((given) => ({ ...given, task: key }));
  };
  const answers = (await Promise.all(tasks.map(answersOf))).flat();
  return findings.flatMap(({ id }) => {
    const given = answers.filter(({ finding }) => finding === id);
    const deciding = given.findLast(({ answer }) => answer !== "left_open") ?? given.at(-1);
    if (deciding === undefined) return [];
    const reason = given.length === 1 ? deciding.reason : given.map((each) => `task ${each.task}: ${each.answer}: ${each.reason}`).join("\n");
    return [{ finding: id, answer: deciding.answer, reason }];
  });
}

/** The wave's last final review, which approved `commit`, and the wave's own change since that commit. */
export type SinceApproval = { approval: WaveFinalReview & { commit: string }; diff: TaskDiff };

/** What a final review judges: `diff` is the wave's whole own change at `commit`; `since`: only what an approval left open. */
export type FinalReviewInput = { commit: string; round: number; diff: TaskDiff; contracts: ContractsSection; since: SinceApproval | null };

/** Whether the task's change reached the wave's central branch only after `approval`: its own review or pass came later. */
function isDoneSince(fold: WaveFold, key: string, approval: WaveFinalReview): boolean {
  return [...fold.taskReviews, ...fold.taskPasses].some((pass) => pass.key === key && pass.at > approval.at);
}

/** The final reviewer's instructions on what `read_diff` holds and what to judge. */
function fitScopeLines(fold: WaveFold, since: SinceApproval | null, isEveryTaskReviewed: boolean): { diff: string; judged: string[] } {
  const broughtIn = `what came in from ${fold.target} or the waves it comes after`;
  if (since !== null) {
    const { round, commit } = since.approval;
    return {
      diff: `Wave review round ${round} approved the wave at commit ${commit}: everything before that commit is judged. read_diff shows only the wave's own change since then, without ${broughtIn}; you may read any file, and the rest of the change through git (\`git diff $FACTORY_BASE HEAD\`).`,
      judged: ["Judge what read_diff shows in full, against your standing rules and the text of the tasks done since the approval, and whether it still fits the rest of the wave. The tasks marked `approved` are covered by that approval; a task marked `not reviewed` had no review: this is the only one its change gets before it lands."],
    };
  }
  const diff = `read_diff shows the wave's whole own change, without ${broughtIn}; it is the only diff you get.`;
  if (isEveryTaskReviewed) {
    return { diff, judged: ["Every task had a review of its own. Judge now only what lies between the tasks: interfaces that do not match, the same thing built twice, one task undoing another, a piece of the goal or request no task covered."] };
  }
  return {
    diff,
    judged: [
      "The tasks marked `not reviewed` had no review: this is the only one their change gets before it lands. Judge it in full, against the task's text below and your standing rules.",
      "Judge also what lies between all tasks: interfaces that do not match, the same thing built twice, one task undoing another, a piece of the goal or request no task covered.",
    ],
  };
}

/**
 * The wave's final review: one pass of the wave's reviewer on the tasks that had no review of their own, in full, and
 * on how all tasks fit together, the wave's whole change at `commit` (without what its target and the waves it comes
 * after brought) behind `read_diff`, or its change `since` an approval; with the preview of the wave's central branch and
 * the wave's UI checks when that change is user-visible. It is asked for a `report`. Null when cut short.
 */
export async function reviewFit(fold: WaveFold, input: FinalReviewInput, deps: ReviewEachDeps): Promise<FinalReviewRun | null> {
  const { contracts, since } = input;
  const shownDiff = since?.diff ?? input.diff;
  const text = (lines: string[]): string => lines.join("\n").trim();
  // A cancelled task's request is not part of the wave any more: nobody may demand it.
  const { states } = await waveTaskViews(fold);
  const done = fold.tasks.filter((task) => states.get(task.key) === "done");
  const uiChecks = waveUiChecks(done);
  const isEveryTaskReviewed = done.every((task) => task.review);
  const scope = fitScopeLines(fold, since, isEveryTaskReviewed);
  const records = await tasksWithIds(done.map((task) => task.id));
  const previous = judgedReviews(fold.reviews).at(-1);
  const open = openFindings(previous);
  const rulings = previous === undefined ? [] : rulingsOnStanding(fold, previous);
  const doneTaskReviews = fold.taskReviews.filter(({ key }) => states.get(key) === "done");
  const waived = waivedFindings([...doneTaskReviews, ...fold.reviews]);
  const toSettle = [...withAnswers(open, await waveAnswers(open, done, records), rulings), ...waived];
  const history = earlierReviewLines(fitHistory(fold), toSettle);
  const earlier = history.length === 0 ? [] : ["The last verdicts on the tasks that had a review of their own and the earlier wave review rounds follow.", ...history];
  const taskSection = async (task: WaveFold["tasks"][number]): Promise<string> => {
    const heading = `### ${task.key}: ${task.title}`;
    const isApproved = since !== null && !isDoneSince(fold, task.key, since.approval);
    if (isApproved) return `${heading} (approved)`;
    if (task.review) return `${heading} (reviewed)`;
    const record = records.get(task.id);
    const handoff = record === undefined ? "" : (await coderReport(record)).handoff;
    const handoffLines = handoff === "" ? [] : [`#### The coder's handoff of ${task.key} (its claims: check them against the diff)`, handoff];
    return [`${heading} (not reviewed)`, taskMarkdown(task), ...handoffLines].join("\n\n");
  };
  const report = reportInstruction(await storyFormat());
  const prompt = async (folder: string, preview: PreviewState | null) => reviewerPrompt("reviewer-fit", fold, null, folder, shownDiff.paths, shownDiff, {
    contracts: text(contracts.lines),
    goal: fold.goal,
    request: fold.request,
    tasks: (await Promise.all(done.map(taskSection))).join("\n\n"),
    gates: "",
    flaky: text(await proofFlakySection(fold)),
    instruction: text([
      `Review the wave "${fold.title}" (wave review round ${input.round}): every task is done and merged into ${fold.branch}, which holds the tip of ${fold.target}. Each task passed its own tests; the full suite runs once you approve.`,
      `Its review folder is ${folder}: read its files there by absolute path. ${scope.diff}`,
      ...earlier,
      ...scope.judged,
      ...previewInstruction(preview, uiChecks),
      VERDICT_ENDING,
      ...report,
    ]),
  });
  deps.log(`fit pass, wave review round ${input.round}`);
  const reviewName = `wave-round-${input.round}`;
  const { config } = await loadTaskFiles(deps.exec, fold.repo, input.commit);
  const preview = { declaration: config.review_preview, changed: shownDiff.paths, waveId: fold.id, session: `review-${fold.id}-${input.round}`, screenshots: join(waveReviewsDir(fold.id), "screenshots", reviewName) };
  const run = await runWaveReviewer(fold, prompt, { diff: shownDiff, changed: input.diff.paths, earlier: toSettle, diffName: reviewName, commit: input.commit, base: input.diff.base }, null, deps, preview);
  if (run === null) return null;
  return { ...run, uiChecks: recordedUiChecks(run.preview, uiChecks, run.uiChecks) };
}

/** The `fix:` task of the rejecting findings a fit pass leaves open, each whole and, when carried over or upheld by one of `rulings`, with why. */
export function fitFix(review: Pick<WaveFinalReview, "round" | "findings" | "earlier" | "ruled">, rulings: readonly FindingRuling[]): { title: string; request: string } {
  const { round, earlier } = review;
  return {
    title: `fix: findings of the wave's review round ${round}`,
    request: ["The wave's final review found:", "", rejectingText(standingFindings(review), earlier, rulings), "", `On the wave's central branch, ${ANSWER_FINDINGS_ORDER}. The wave is reviewed again afterwards.`].join("\n"),
  };
}

/** The `/factory reviewed` command of a recorded review, as the orchestrator's rulings leave it, or of a pass without one. */
export function reviewedCommand(fold: Pick<WaveFold, "reviews" | "taskReviews">, review: WaveTaskReview | WaveTaskPass): string {
  if (!("verdict" in review)) return `/factory reviewed ${JSON.stringify({ round: review.round, review: null })}`;
  const rulings = rulingsOnStanding(fold, review);
  const data: RecordedReview = {
    round: review.round,
    status: review.status as ReviewStatus,
    approved: isApproved(review),
    findings: standingFindings(review),
    earlier: review.earlier,
    ...(rulings.length === 0 ? {} : { rulings }),
    uiChecks: review.uiChecks,
    error: review.error,
    model: review.agent.model,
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
 * once every task it is stacked on merged; one with a disputed finding only after the orchestrator's turn on it. True when it handed one over (or found its task's lock busy: look again),
 * else the detail that blocks the wave: a verdict whose hand-overs ran out of tries.
 */
export async function handOverVerdicts(fold: WaveFold, states: TaskStates, deps: ReviewEachDeps): Promise<boolean | string> {
  let isHandedOver = false;
  for (const task of await restingTasks(fold, states)) {
    const review = recordedReview(fold, task);
    const isHeldForRuling = review !== undefined && "verdict" in review && findingsToRuleOn(fold, review).length > 0;
    if (review === undefined || isHeldForRuling) continue;
    const blocked = await handOver(fold, states, task, review, deps);
    if (typeof blocked === "string") return blocked;
    isHandedOver ||= blocked;
  }
  return isHandedOver;
}

/** One hand-over of `review` to its task, unless held for its stack: whether it tried, or the detail that blocks the wave. */
async function handOver(fold: WaveFold, states: TaskStates, { key, record, round }: RestingTask, review: WaveTaskReview | WaveTaskPass, deps: ReviewEachDeps): Promise<boolean | string> {
  const givenVerdict = "verdict" in review ? review.verdict : "passed";
  const verdict = "verdict" in review && isApproved(review) ? "approved" : givenVerdict;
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
  // `busy`: the task's last runner has not released its lock yet; no try used up. A runner that started and ended
  // with the task still reviewing is one, found at the next look.
  let why: string | null = null;
  let busy = false;
  await messageTask(record, reviewedCommand(fold, review), deps.env).catch((error: unknown) => {
    busy = isBusy(error);
    why = oneLine(errorText(error));
    deps.log(`handing task ${key} its verdict: ${why}`);
  });
  if (busy) await Bun.sleep(BUSY_WAIT_MS);
  else deps.delivered.set(handled, { tries: sent.tries + 1, why });
  deps.log(`task ${key} round ${round}: ${verdict}`);
  return true;
}

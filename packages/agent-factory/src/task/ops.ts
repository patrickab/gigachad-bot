/**
 * The operations of a factory task (start, retry, cancel, init) and the run bookkeeping they share with the
 * event handlers in `index.ts`, over an explicit `OpsDeps`. An operation reports an expected failure (no task, wrong
 * state, invalid payload, not a worktree) as `{ ok: false }` and never throws for it; showing it is the caller's job.
 * - A task's merge goes through `mergeTask` (`merge.ts`). Outside a wave it then tells the target's dependents
 *   (`targetMoved` of `central-worktree/`)
 * - A task outside a wave whose merge landed (also found landed on resume) is published through `publishLanding` of
 *   `central-worktree/` (push, then `hooks.after_land`), and the push's line is recorded as `factory-push`; a wave's task is not.
 *   A hook that does not start leaves the task `done`, its reason says why. So does an unreadable task record: the
 *   landing is still published, naming no session
 * - Such a landing is also recorded in the record of landed commits (`base/landed-commits.ts`); a failed write leaves the
 *   task `done`, its reason says why
 * - Its merge renders the module map into the landing commit (`MergeInput.renderFailed`); a failed render lands without it, the reason says why
 * - The start records the main checkout's `git status`: a round without a change compares against it, so work a coder
 *   left in the main checkout blocks the task instead of ending it done
 * - The start adds the role part and first message to the session's launch: in its context record and as a
 *   `launch_parts` run fact (the runner recorded the `launch` before the agent started)
 * - `/factory cancel` ends the task's scouts itself (`cancelTask`): no `tasks.cancel` does it for a task Pi holds
 * - What a message to the task does is `routeMessage`'s alone: both hosts apply its answer, neither tests the state for it
 * - Both coder paths run on these: the factory Pi extension (`pi/task-session.ts`) and an engine thread steered by the task
 *   runner (`thread-task.ts`); a run's end is `endRound`, then `settleRun`
 */
import { existsSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { repoStoreName } from "memory-store/repo-map";
import { changelogText, commitMessageFallback, isConventionalTitle, type CommitMessage } from "./commitmsg.ts";
import { recordLandedCommits } from "../base/landed-commits.ts";
import { loadTaskFiles, type FactoryConfig, type TaskFiles } from "../base/config.ts";
import { initDraft } from "../base/draft.ts";
import { coderFirstMessage, refusesDone, storedStartPayload } from "./launch.ts";
import { contextPart, recordContext } from "../agents/agent-contexts.ts";
import { deliveredUses } from "../agents/context-map.ts";
import { factParts } from "../agents/context-launcher.ts";
import { logFailedWrite, recordRunFact } from "../base/run-facts.ts";
import { recordMapUse, type MapUseTarget } from "../agents/map-use.ts";
import { cancelScouts } from "../agents/scouts.ts";
import {
  abortLeftoverRebase,
  git,
  isAncestor,
  nulList,
  primaryCheckout,
  rebaseInProgress,
  snapshotCommit,
  snapshotTree,
  stackBase,
  taskBase,
  taskGit,
  type TaskGit,
  treeDiff,
} from "../base/git.ts";
import { publishLanding, targetMoved } from "../central-worktree/central.ts";
import { refreshTarget } from "./upstream.ts";
import { confirmCarriedNotes, confirmCarriedOverviews, headerlessFiles } from "./map-gaps.ts";
import { needsAfterMerge } from "./after-merge.ts";
import type { GateRecord } from "./gates.ts";
import { mergeTask, type GateRequirement } from "./merge.ts";
import { prepareTaskBranch, rebaseWorktree } from "./prepare-branch.ts";
import { commitAnswerDrafts, messageRoundDrafts, reviewedDrafts, runMerge, runRound, type PipelineSteps, type RoundResult } from "./pipeline.ts";
import { CommandRunner, runCommand, type Exec } from "../base/run.ts";
import type { DecisionAsk, MergeData, State } from "../answers.ts";
import { applyEntry, conflictFeedback, customDraft, FEEDBACK_TYPE, isFinal, isResting, mergeFailedPrompt, parseStartPayload, RETRY_PROMPT, stateDraft, type CustomEntry, type Draft, type EntryData, type EntryType, type FeedbackDraft, type MergeIntentData, type Snapshot, type StartPayload, type Task, type Trigger } from "./state.ts";
import type { ReviewData } from "../answers.ts";
import type { TaskRecord } from "./tasks.ts";
import { attemptUndo, errorText, outputTail } from "../base/util.ts";

/** Shows what the pipeline does: set while a round, a review or a merge runs. */
export const STATUS_KEY = "factory";
/** genai-host keeps a session with this status from idle eviction. A merge sets it: it runs without an agent run. */
export const LIVENESS_KEY = "session-liveness";

export type OpResult = { ok: true; message?: string } | { ok: false; error: string };

/** What a run opens with: `conflict`, the feedback of a rebase that conflicts (the run opens with a `conflict` round), or `failed`, why none opens. */
export type RunOpening = { conflict?: string; failed?: string };

/** A feedback message to the coder, as `pi.sendMessage` and `before_agent_start` take it. */
export type CoderMessage = Omit<FeedbackDraft, "type">;

/** The task state of one session, shared by the operations and the event handlers. */
export interface TaskSession {
  snapshot: Snapshot | undefined;
  /** `factory.yaml` and the role prompts the current run is held to, read once per run. */
  files: Promise<TaskFiles> | undefined;
  starting: boolean;
  /** Set on `session_shutdown`: Pi is stale from then on and a merge still in flight must not write through it. */
  disposed: boolean;
  /** The merge `applyReviewed` started, which no run end waits for; it never rejects. */
  merge: Promise<void> | undefined;
  /** Runs every command of the task; `cancel` kills them. */
  readonly runner: CommandRunner;
}

/** The session state and the Pi capabilities the operations use. */
export interface OpsDeps {
  session: TaskSession;
  cwd: string;
  /** Appends the entry to the task's log and signals the task's change once it can be read there (`signalTaskChanged`). */
  appendEntry<K extends EntryType>(customType: K, data: EntryData[K]): void;
  sendUserMessage(text: string): void;
  sendMessage(message: CoderMessage, options: { triggerTurn: boolean }): void;
  setStatus(key: string, text: string | undefined): void;
  isIdle(): boolean;
  abort(): void;
  /** Switches the coder to `provider/id`; false when that model is not available. */
  setModel(model: string): Promise<boolean>;
  hasPendingMessages(): boolean;
  sessionId(): string;
  /** The session the task's context record belongs to: the session file's dir and the session id. */
  contextSession(): { dir: string; id: string };
  /** The task's record as it is now; undefined when the session holds a task the factory has no record of. */
  taskRecord(): Promise<TaskRecord | undefined>;
  /**
   * The wave this task belongs to, null outside a wave, and why the task's merge must not land now (its wave's review
   * began: invariant 2), null when it may. A wave's task merges into the wave's central branch with `gates` and `task_gates`
   * (`task_gates` only when `gates_at_task_merge` is false; env `FACTORY_BASE` and `FACTORY_CHANGED`, contract
   * task-gate-env), not `merge_gates`: the wave runs those. `pointIds`: the ids of the points the task was given to fix.
   * `rejectedFindingIds`: the ids of the rejecting findings of the wave's last final review, while it stands rejected.
   */
  wave(): Promise<{ id: string; mergeRefusal: string | null; testFiles: string[]; key: string | null; plan: string | null; pointIds: string[]; rejectedFindingIds: string[] } | null>;
  /** Sets the task's title: its record and, for a wave's task, the wave's. */
  retitle(title: string): Promise<void>;
}

/** What recording a task's entries takes of its host: all there is for a task no process works. */
export type RecordingDeps = Pick<OpsDeps, "session" | "cwd" | "appendEntry" | "taskRecord" | "wave"> & {
  /** The ref that holds the task's work; absent: `HEAD` of `cwd`, its worktree. */
  workRef?: string;
};

/** The commit message ask of a passed round awaiting the coder's answer: the state it passed into, the tree that passed. */
export type CommitAsk = { passedInto: State; tree: string };

/** The task worktree section of the coder's context: where its work goes. */
export async function worktreeSection(cwd: string): Promise<string> {
  const { primary } = await primaryCheckout(runCommand, cwd);
  return `Your worktree is ${cwd}: change files only there, with paths relative to it. ${primary} is this repository's main checkout, not yours: a path into it, also in your task, means the same relative path in your worktree.`;
}

export function newTaskSession(): TaskSession {
  return { snapshot: undefined, files: undefined, starting: false, disposed: false, merge: undefined, runner: new CommandRunner() };
}

/** The feedback message of a `conflict` round that opens a run. */
export function conflictMessage(round: number, content: string): CoderMessage {
  return { customType: FEEDBACK_TYPE, content, display: true, details: { round, trigger: "conflict" } };
}

/** Appends an entry and keeps the snapshot in step with it. */
export function record<K extends EntryType>(deps: RecordingDeps, customType: K, data: EntryData[K]): void {
  deps.appendEntry(customType, data);
  deps.session.snapshot = applyEntry(deps.session.snapshot, customType, data);
}

export function endState(deps: RecordingDeps, current: Snapshot, state: State, reason: string): void {
  record(deps, "factory-state", { state, round: current.round, reason });
}

export function recordDrafts(deps: RecordingDeps, drafts: Draft[]): void {
  for (const draft of drafts) if (draft.type === "custom") record(deps, draft.customType, draft.data);
}

export function startRun(deps: OpsDeps, current: Snapshot, trigger: Trigger, { conflict }: RunOpening): void {
  deps.session.runner.reset();
  deps.session.files = undefined;
  const opens = conflict === undefined ? trigger : "conflict";
  record(deps, "factory-round", { round: current.round + 1, trigger: opens });
  record(deps, "factory-state", { state: "running", round: current.round + 1, reason: opens });
}

/**
 * The coder's question to its partner: the task rests in `waiting_answer` until it is answered. `message`: its id in the
 * coder's pool, absent for a task the factory has no record of, whose coder has no pool.
 */
export function askSupervisor(deps: OpsDeps, current: Snapshot, text: string, ask?: DecisionAsk, message?: string): void {
  record(deps, "factory-question", { text, ...(ask && { ask }), ...(message !== undefined && { message }) });
  endState(deps, current, "waiting_answer", "question");
}

/**
 * The message that answers the open question: the coder continues the same round. Unlike `startRun` it opens no round
 * (the run's budget stays spent) and `openRun` does not come first, so the worktree is neither squashed nor rebased.
 */
export function resumeAnswered(deps: OpsDeps, current: Snapshot): void {
  deps.session.runner.reset();
  record(deps, "factory-state", { state: "running", round: current.round, reason: "answer" });
}

/** The rules of the current run, read once per run from the task's base. */
export function taskFiles(deps: RecordingDeps, task: Task): Promise<TaskFiles> {
  const { session, cwd, workRef } = deps;
  const exec = session.runner.cleanup;
  return (session.files ??= (async () => loadTaskFiles(exec, cwd, await taskBase(exec, cwd, task, workRef)))());
}

/**
 * The checks before a run opens on a task at rest: a rebase in progress (the coder's) is left as it is and gets a
 * `conflict` round, else the worktree is committed and rebased onto the target branch, a conflicting rebase aborted
 * into a `conflict` round, any other failure of it returned as `failed`.
 */
export async function openRun(deps: OpsDeps, current: Snapshot): Promise<RunOpening> {
  const { task } = current;
  const { runner } = deps.session;
  const open = await rebaseInProgress(runner.cleanup, deps.cwd);
  if (open) return { conflict: conflictFeedback(current.round, task.mainBranch, open, true) };
  let protectedGlobs: string[];
  try {
    protectedGlobs = (await taskFiles(deps, task)).config.protected;
  } catch (error) {
    return { failed: `infra: ${errorText(error)}` };
  }
  try {
    await prepareTaskBranch(runner.cleanup, deps.cwd, task, protectedGlobs);
    // Only its merge takes a task off its stack commit, which starts once the stack merged.
    if ((await stackBase(runner.cleanup, deps.cwd, task)) !== null) return {};
    const conflicts = await rebaseWorktree(runner.cleanup, runner.cleanup, deps.cwd, task.mainBranch);
    return conflicts ? { conflict: conflictFeedback(current.round, task.mainBranch, conflicts, false) } : {};
  } catch (error) {
    return { failed: `rebase_failed: ${errorText(error)}` };
  }
}

/**
 * What a message to the task does, by its state; the host applies it in its own way:
 * - `merging`, `done`: refused (a done task of a wave, `refusesDone`)
 * - `answer`: the answer to the open question, `resumeAnswered` continues its round
 * - `into_round`: the task is not resting, the message goes into its running round
 * - `opens`: a resting task, `startRun` opens a run with `opening`
 * - `blocked`: the opening failed, the task already ended `blocked` with `reason`
 */
export type MessageRoute =
  | { kind: "merging" }
  | { kind: "done" }
  | { kind: "answer" }
  | { kind: "into_round" }
  | { kind: "opens"; opening: RunOpening }
  | { kind: "blocked"; reason: string };

/**
 * Routes a message to the task `current`; the one place that decides it for both coder hosts. `waveId` is asked only
 * for a resting task. A resting task's run is checked (`openRun`) here, which throws what `openRun` throws.
 */
export async function routeMessage(deps: OpsDeps, current: Snapshot, waveId: () => Promise<string | null>): Promise<MessageRoute> {
  const { state } = current;
  if (state === "merging") return { kind: "merging" };
  // The answer continues its round: no rebase, so the worktree stays as the coder left it.
  if (state === "waiting_answer") return { kind: "answer" };
  if (!isResting(state)) return { kind: "into_round" };
  if (refusesDone(state, await waveId())) return { kind: "done" };
  const opening = await openRun(deps, current);
  if (opening.failed === undefined) return { kind: "opens", opening };
  endState(deps, current, "blocked", opening.failed);
  return { kind: "blocked", reason: opening.failed };
}

const STATUS_MAX_CHARS = 1_000_000;

/** The `git status --porcelain` entries (`XY path`) of the main checkout of the repository `cwd` belongs to. */
async function mainCheckoutStatus(exec: Exec, cwd: string): Promise<string[]> {
  const { primary } = await primaryCheckout(exec, cwd);
  // Not `git()`: its trim would cut the leading space of an entry like ` M path`.
  const result = await exec(
    ["git", "--no-optional-locks", "status", "--porcelain", "--no-renames", "-z"],
    { cwd: primary, maxStdoutChars: STATUS_MAX_CHARS },
  );
  if (result.exitCode !== 0 || result.killed || result.stdoutTruncated) throw new Error(`git status in ${primary}: ${outputTail(result.output)}`);
  return nulList(result.stdout);
}

/**
 * The gates of a task's merge, and of the push after a lone task's. Every task merges on `task_gates`, the tests its change
 * reaches; a wave's only on the test files it changed (`ownTests`), as the wave runs the suites once, after its review.
 * - `gates` (the type check) too, unless `gates_at_task_merge: false` drops them for a wave's task: its rounds ran them and
 *   the wave's `merge_gates` catch what integration breaks. A task outside a wave lands on its target, so it keeps them
 * - A fast-lane task's rounds ran no gates, so none of them is skipped
 */
export function taskMergeGates(config: FactoryConfig, { lane }: Pick<Task["settings"], "lane">, isOfWave: boolean): GateRequirement {
  const isGatesAtMerge = !isOfWave || config.gates_at_task_merge;
  const list = isGatesAtMerge ? [...config.gates, ...config.task_gates] : config.task_gates;
  return { kind: "change", list, ownTests: isOfWave, roundGates: lane === "fast" ? [] : config.gates };
}

/** `renderFailed`: told why the module map was not rendered into the landing of a task outside a wave; without it none is rendered. */
export function pipelineSteps(deps: OpsDeps, task: Task, taskFilesNow: TaskFiles, liveness: boolean, renderFailed?: (reason: string) => void): PipelineSteps {
  const { session, cwd: root } = deps;
  const { runner } = session;
  const status = (text: string) => {
    deps.setStatus(STATUS_KEY, text);
    if (liveness) deps.setStatus(LIVENESS_KEY, text);
  };
  /** Whose this task's gate runs and merge are in the run facts: a wave's task by its key, any other by its id. */
  const scope = async (): Promise<Omit<GateRecord, "kind">> => {
    const [wave, record] = await Promise.all([deps.wave(), deps.taskRecord()]);
    return { wave: wave?.id ?? null, plan: wave?.plan ?? null, task: wave?.key ?? record?.id ?? null };
  };
  return {
    status,
    cancelled: () => runner.cancelled,
    pendingMessages: () => deps.hasPendingMessages(),
    config: () => taskFilesNow.config,
    checkout: { root, exec: runner.run, cleanup: runner.cleanup, base: () => taskBase(runner.run, root, task) },
    scope,
    diff: async () => treeDiff(runner.run, root, await taskBase(runner.run, root, task), await snapshotTree(runner.run, root)),
    merge: async (config) => {
      const round = session.snapshot?.round ?? 0;
      // Asked right before the merge, whatever started it: a task of a wave under review adds nothing to its branch.
      const wave = await deps.wave();
      const refusal = wave?.mergeRefusal ?? null;
      if (refusal !== null) return { gates: [], result: { kind: "failed", merge: { ok: false, commit: null, error: refusal, depsSynced: false } } };
      const mergeStatus = (text: string) => status(`round ${round}: merge, ${text}`);
      const intent = (data: MergeIntentData) => {
        if (!session.disposed) record(deps, "factory-merge-intent", data);
      };
      const message = session.snapshot?.commitMessage ?? commitMessageFallback(task.title);
      const gates = taskMergeGates(config, task.settings, wave !== null);
      const recordAs: GateRecord = { ...(await scope()), kind: "merge" };
      const changelog = [{ title: message.title, text: changelogText(message), origin: "Factory task" }];
      const render = wave === null && renderFailed ? { renderFailed, changelog, refreshTarget: refreshTarget(root, task.mainBranch, config) } : {};
      const outcome = await mergeTask({ recordAs, exec: runner.run, cleanup: runner.cleanup, root, round, task, config, lands: { kind: "committed-worktree", message }, gates, intent, status: mergeStatus, stop: () => runner.cancelled, ...render });
      // No worktree but the wave's own lands on a wave's central branch.
      if (wave === null && outcome.result.kind === "merged") await targetMoved(root, task.mainBranch);
      return outcome;
    },
    mainCheckoutChanges: async () => {
      const atStart = new Set(task.mainCheckoutStatus);
      const now = await mainCheckoutStatus(runner.run, root);
      return now.filter((entry) => !atStart.has(entry)).map((entry) => entry.slice("XY ".length));
    },
    openRebase: () => rebaseInProgress(runner.run, root),
    // A task that lands by itself is asked for its changelog entry where the repository keeps one, whatever its title. A follow-up run on a done task is
    // a commit of its own: the task title already named the first one.
    askCommitMessage: (inWave) => (!inWave && taskFilesNow.config.changelog) || !isConventionalTitle(task.title) || session.snapshot?.mergedCommit != null,
    inWave: async () => (await deps.wave()) !== null,
    testFiles: async () => (await deps.wave())?.testFiles ?? [],
    headerlessFiles: async (paths) => {
      // A snapshot, as the working tree does not show an uncommitted rename as one.
      const commit = await snapshotCommit(runner.run, root, "factory: map gaps");
      const record = await deps.taskRecord();
      if (record !== undefined) {
        const author = { role: record.role ?? "coder", id: record.id };
        const user = { role: author.role, session: deps.sessionId(), author: author.id };
        const store = await repoStoreName(root);
        // Never blocks the task: what is left carried is confirmed after a later turn, a failed log write is only reported.
        const reportUnconfirmed = (what: string) => (error: unknown) => {
          console.error(`factory: the ${what} were not confirmed: ${errorText(error)}`);
          return [];
        };
        const notes = await confirmCarriedNotes(root, paths, { store, author }).catch(reportUnconfirmed("notes of moved files"));
        const overviews = await confirmCarriedOverviews(root, paths, { store, author, commit }).catch(reportUnconfirmed("overviews of renamed folders"));
        await recordMapUse(record.plan, [
          ...notes.map((path) => ({ kind: "note" as const, ...user, path, outcome: "confirm" as const })),
          ...overviews.map((directory) => ({ kind: "write" as const, ...user, directory, outcome: "confirm" as const })),
        ]);
      }
      return session.snapshot?.mapReturned ? [] : headerlessFiles(root, paths, { commit });
    },
  };
}

/** Whether the coder changed files since the ask: a message for what passed is then none for its change. */
export async function hasChangedSince(deps: OpsDeps, asked: CommitAsk): Promise<boolean> {
  return (await snapshotTree(deps.session.runner.run, deps.cwd)) !== asked.tree;
}

/**
 * The steps of the round a coder run ended, not aborted: `stopReason` blocks it as it is (an agent error, the output
 * limit); else `commitMessage`, what the coder handed over for the open commit message ask `asked` (null: nothing accepted),
 * unless the coder changed files with it, else the round's pipeline. Answers its entries and, for a passed round, its commit message ask.
 */
export async function endRound(deps: OpsDeps, current: Snapshot, run: { stopReason: string | null; commitMessage: CommitMessage | null }, asked: CommitAsk | undefined): Promise<{ result: RoundResult; commitAsk?: CommitAsk }> {
  const { round, task } = current;
  const stopped = (reason: string): RoundResult => {
    const entries: Draft[] = [stateDraft("blocked", round, reason)];
    // A message queued meanwhile runs right after this run: it gets its round.
    return deps.hasPendingMessages() ? { entries: [...entries, ...messageRoundDrafts(round)], continue: true } : { entries, continue: false };
  };
  if (run.stopReason !== null) return { result: stopped(run.stopReason) };
  try {
    const { runner } = deps.session;
    if (asked !== undefined && !(await hasChangedSince(deps, asked))) {
      // The coder's subject becomes the title of a task dropped in plain words; a follow-up run keeps the first title.
      const subject = run.commitMessage?.title;
      // A title that cannot be written leaves the old one: the commit still lands.
      if (subject !== undefined && !isConventionalTitle(task.title) && current.mergedCommit == null) {
        await deps.retitle(subject).catch((error: unknown) => console.error(`factory: the commit subject did not become the task's title: ${errorText(error)}`));
      }
      return { result: commitAnswerDrafts(current, run.commitMessage, asked.passedInto, deps.hasPendingMessages()) };
    }
    const result = await runRound(current, pipelineSteps(deps, task, await taskFiles(deps, task), false));
    if (!result.commitAsk) return { result };
    return { result, commitAsk: { passedInto: result.commitAsk, tree: await snapshotTree(runner.run, deps.cwd) } };
  } catch (error) {
    return { result: stopped(`pipeline_error: ${errorText(error)}`) };
  }
}

/**
 * Rests the task after its coder run ended for good: `ended` is the state the run's round steps left (undefined: none
 * ran or a later entry moved it), `aborted` whether the run was aborted. True when the round passed and its merge is
 * due: the caller starts `finishMerge`.
 */
export function settleRun(deps: OpsDeps, current: Snapshot, ended: State | undefined, aborted: boolean): boolean {
  // `running`: no step ended the run. `merging`: the round passed and its merge is due. An aborted run keeps neither,
  // and no wave review either: the abort may have come while the round's steps ran, which they cannot see.
  const open = current.state === "running" || ended === "merging" || (ended === "reviewing" && aborted);
  if (open && deps.session.runner.cancelled) endState(deps, current, "cancelled", "cancelled");
  else if (open && aborted) endState(deps, current, "blocked", "stopped");
  else if (ended === "merging") return true;
  else if (current.state === "running") endState(deps, current, "blocked", "interrupted");
  deps.setStatus(STATUS_KEY, undefined);
  deps.session.runner.reset();
  return false;
}

/** A `/factory` task verb (`args` without `/factory`): start, init, retry, cancel, reviewed. */
export async function runTaskVerb(deps: OpsDeps, args: string): Promise<OpResult> {
  const text = args.trim();
  const verb = text.split(/\s+/, 1)[0];
  const rest = text.slice(verb.length).trim();
  if (verb === "start") return startTask(deps, rest);
  if (verb === "init") return initConfig(deps);
  const current = deps.session.snapshot;
  if (!current) return { ok: false, error: "this session holds no task" };
  if (verb === "retry") return retryTask(deps, current);
  if (verb === "cancel") return cancelTask(deps, current);
  if (verb === "reviewed") return applyReviewed(deps, current, rest);
  return { ok: false, error: `unknown command "${verb}"` };
}

/**
 * The merge of a task in `merging`, with the entries it ends in. Started without being awaited, from `agent_settled`
 * after a passed `auto` round and from `applyReviewed`. A rebase that conflicts, or a merge gate that fails on the
 * rebased branch, sends its feedback, which starts the coder's round unless the run's rounds are used up.
 */
export async function finishMerge(deps: OpsDeps, current: Snapshot): Promise<void> {
  const { session } = deps;
  let drafts: Draft[];
  try {
    let renderFailure: string | null = null;
    const mergeSteps = pipelineSteps(deps, current.task, await taskFiles(deps, current.task), true, (reason) => {
      renderFailure = reason;
    });
    const merged = await runMerge(current, mergeSteps.config(), mergeSteps);
    drafts = await withLandHook(deps, current, merged, renderFailure);
  } catch (error) {
    drafts = [session.runner.cancelled ? stateDraft("cancelled", current.round, "cancelled") : stateDraft("blocked", current.round, `${isConfigError(error) ? "infra" : "pipeline_error"}: ${errorText(error)}`)];
  }
  // The task then stays `merging` in the file and is reconciled on `session_start`.
  if (session.disposed) return;
  recordDrafts(deps, drafts);
  deps.setStatus(STATUS_KEY, undefined);
  deps.setStatus(LIVENESS_KEY, undefined);
  session.runner.reset();
  sendFeedback(deps, drafts, session.snapshot?.state === "running");
}

/** Sends the feedback among `drafts` to the coder, if there is one. */
function sendFeedback(deps: OpsDeps, drafts: Draft[], triggerTurn: boolean): void {
  const feedback = drafts.find((draft): draft is FeedbackDraft => draft.type === "custom_message" && draft.customType === FEEDBACK_TYPE);
  if (feedback === undefined) return;
  const { type: _type, ...message } = feedback;
  deps.sendMessage(message, { triggerTurn });
}

/** The merge entries of a task found `merging` on resume whose merge landed after its intent was written, else undefined. */
async function landedMerge(deps: RecordingDeps, current: Snapshot): Promise<Draft[] | undefined> {
  const intent = current.mergeIntent;
  if (!intent) return undefined;
  const exec = deps.session.runner.cleanup;
  const { primary } = await primaryCheckout(exec, deps.cwd);
  const target = `refs/heads/${current.task.mainBranch}`;
  if (!(await isAncestor(exec, primary, intent.commit, target))) return undefined;
  const changed = nulList(await git(exec, primary, ["diff", "--no-renames", "--name-only", "-z", intent.before, intent.commit]));
  const error = needsAfterMerge(changed) ? "after_merge did not run: the session ended during the merge" : null;
  const merge: MergeData = { ok: true, commit: intent.commit, error, depsSynced: false };
  return [customDraft("factory-merge", merge), stateDraft("done", current.round, error ? "merged, after_merge failed" : "merged")];
}

/** The commit the merge entries `drafts` landed on the target, null when they landed none. */
const isMergeDraft = (draft: Draft): draft is CustomEntry<"factory-merge"> => draft.type === "custom" && draft.customType === "factory-merge";

function landedCommit(drafts: Draft[]): string | null {
  const merge = drafts.find(isMergeDraft);
  return merge?.data.ok ? merge.data.commit : null;
}

/**
 * Publishes the landing once the merge entries `drafts` of a task outside a wave landed it on its target
 * (contract after-land-hook); the push's outcome follows the merge entry (`factory-push`). A failed
 * render of the module map (`renderFailure`) or a hook that does not start never undoes the merge: the task ends
 * `done` all the same, its reason naming the cause.
 */
async function withLandHook(deps: RecordingDeps, current: Snapshot, drafts: Draft[], renderFailure: string | null): Promise<Draft[]> {
  const commit = landedCommit(drafts);
  if (commit === null) return drafts;
  let landedDrafts = drafts;
  try {
    if ((await deps.wave()) !== null) return drafts;
    const { primary } = await primaryCheckout(deps.session.runner.cleanup, deps.cwd);
    const branch = current.task.mainBranch;
    if (renderFailure !== null) landedDrafts = withDoneFailure(landedDrafts, renderFailure);
    // An unreadable record costs the hook its session, never the push.
    const record = await deps.taskRecord().catch((error) => {
      landedDrafts = withDoneFailure(landedDrafts, `the landing names no session, the task's record cannot be read: ${errorText(error)}`);
      return undefined;
    });
    try {
      // Before the hook starts, so that it finds the record.
      await recordTaskLanding(primary, branch, commit, record);
    } catch (error) {
      landedDrafts = withDoneFailure(landedDrafts, `who made the landed commit ${commit} is not recorded: ${errorText(error)}`);
    }
    const { config } = await taskFiles(deps, current.task);
    const origin = record?.origin ?? null;
    const gates = taskMergeGates(config, current.task.settings, false);
    const { push, hookError } = await publishLanding(primary, branch, commit, { config, env: process.env, origin, gates });
    if (push !== null) landedDrafts = landedDrafts.flatMap((draft): Draft[] => (isMergeDraft(draft) ? [draft, customDraft("factory-push", { line: push.line })] : [draft]));
    if (hookError !== null) throw new Error(hookError);
    return landedDrafts;
  } catch (error) {
    return withDoneFailure(landedDrafts, `hooks.after_land did not start for the landed commit ${commit}: ${errorText(error)}`);
  }
}

/** Records who made the `commit` that a task outside a wave landed on `target`. */
function recordTaskLanding(repo: string, target: string, commit: string, task: TaskRecord | undefined): Promise<void> {
  const coders = task === undefined ? [] : [{ task: task.id, session: task.sessionId }];
  return recordLandedCommits([{ commit, repo, target, kind: "task", plan: null, waves: [], goals: [], orchestrator: null, coders, originals: [] }]);
}

/** `drafts` with `failure` appended to the reason of their `done` state. */
function withDoneFailure(drafts: Draft[], failure: string): Draft[] {
  const isDoneState = (draft: Draft): draft is CustomEntry<"factory-state"> => draft.type === "custom" && draft.customType === "factory-state" && draft.data.state === "done";
  return drafts.map((draft) => (isDoneState(draft) ? stateDraft("done", draft.data.round, `${draft.data.reason}; ${failure}`) : draft));
}

function isConfigError(error: unknown): boolean {
  return error instanceof Error && error.message.startsWith("factory.yaml:");
}

/**
 * A task the session went down under: a merge that landed is recorded, anything else ends `blocked`/`interrupted`. A
 * rebase a dead merge leaves in progress is aborted; one that cannot be is named in the reason. When whether the merge landed cannot be told (git or factory.yaml
 * fails), the task ends `blocked` with an `infra:` reason instead: reading it as not landed would retry a landed merge.
 */
export async function resumeTask(deps: OpsDeps, current: Snapshot): Promise<void> {
  if (current.state === "merging") {
    let landed: Draft[] | undefined;
    try {
      landed = await landedMerge(deps, current);
    } catch (error) {
      return endState(deps, current, "blocked", `infra: ${errorText(error)}`);
    }
    // A render failure of the session that went down is not known: the landed commit is what it is.
    if (landed) return recordDrafts(deps, await withLandHook(deps, current, landed, null));
  }
  const leftovers: string[] = [];
  if (current.state === "merging") {
    await attemptUndo(leftovers, `a rebase still open in ${deps.cwd}`, () => abortLeftoverRebase(deps.session.runner.cleanup, deps.cwd));
  }
  endState(deps, current, "blocked", ["interrupted", ...leftovers].join("; left over: "));
}

/**
 * Cancels a task no process works, from its log and repository alone: a merge that landed is recorded as `resumeTask`
 * does, any other open state ends `cancelled`, a final one stays. Throws when whether the merge landed cannot be told.
 */
export async function cancelLeftTask(deps: RecordingDeps, taskRecord: TaskRecord): Promise<void> {
  // Its runner ended before the task was recorded: a later retry needs the task in the log.
  if (deps.session.snapshot === undefined) record(deps, "factory-task", await unstartedTask(deps, taskRecord));
  const current = deps.session.snapshot!;
  if (isFinal(current.state)) return;
  const landed = current.state === "merging" ? await landedMerge(deps, current) : undefined;
  if (landed) return recordDrafts(deps, await withLandHook(deps, current, landed, null));
  endState(deps, current, "cancelled", "cancelled");
}

/** The task as its start would have recorded it. */
async function unstartedTask({ session, cwd }: RecordingDeps, { id, branch }: TaskRecord): Promise<Task> {
  const payload = await storedStartPayload({ id });
  const baseSha = await git(session.runner.cleanup, cwd, ["rev-parse", "--verify", `refs/heads/${branch}^{commit}`]);
  return startedTask(payload, { branch, mainBranch: payload.settings.branch, baseSha });
}

function startedTask({ title, request, settings, agents, mergesIn }: StartPayload, taskGitFacts: TaskGit): Task {
  return { title, request, settings, agents, ...taskGitFacts, ...(mergesIn === undefined ? {} : { mergesIn }) };
}

async function guarded(body: () => Promise<OpResult>): Promise<OpResult> {
  try {
    return await body();
  } catch (error) {
    return { ok: false, error: errorText(error) };
  }
}

/** Logs the views of the coder's first message under its task; without a readable task record that is reported instead. */
async function recordCoderDelivery(deps: OpsDeps, payload: StartPayload, delivered: readonly MapUseTarget[]): Promise<void> {
  if (delivered.length === 0) return;
  try {
    const task = await deps.taskRecord();
    // An empty run is the supervisor's: never record a coder's delivery under it.
    if (task === undefined) throw new Error(`no task record for session ${deps.sessionId()}`);
    const coderInRun = { role: payload.role ?? "coder", session: deps.sessionId(), run: task.id };
    await recordMapUse(payload.plan ?? null, deliveredUses(delivered, coderInRun));
  } catch (error) {
    await logFailedWrite("map-use", "delivered", error);
  }
}

/** Records the task of a `{"request", "title", "settings"}` payload and starts the coder. */
export function startTask(deps: OpsDeps, json: string): Promise<OpResult> {
  const { session } = deps;
  if (session.snapshot || session.starting) return Promise.resolve({ ok: false, error: "this session already holds a task" });
  if (!deps.isIdle()) return Promise.resolve({ ok: false, error: "the session is busy" });
  session.starting = true;
  return guarded(async () => {
    try {
      session.runner.reset();
      const payload = parseStartPayload(json);
      const taskGitFacts = await taskGit(session.runner.run, deps.cwd, payload.settings.branch);
      const started = startedTask(payload, taskGitFacts);
      const loaded = await loadTaskFiles(session.runner.run, deps.cwd, started.baseSha);
      const mainCheckout = await mainCheckoutStatus(session.runner.run, deps.cwd);
      const coder = payload.agents.coder.model;
      if (!(await deps.setModel(coder))) return { ok: false, error: `model ${coder} is not available` };
      const task: Task = { ...started, mainCheckoutStatus: mainCheckout };
      session.files = Promise.resolve(loaded);
      record(deps, "factory-task", task);
      record(deps, "factory-round", { round: 1, trigger: "start" });
      record(deps, "factory-state", { state: "running", round: 1, reason: "start" });
      // Everything that can fail from here on runs after this prompt: entries reach the file only once a message exists.
      // A wave task's contracts and the map go before the request in this first message only; the task records the request without them.
      const firstMessage = await coderFirstMessage(payload, deps.cwd);
      const rolePart = loaded.prompts.coder ? [contextPart("factory_role", ".factory/agents/coder.md", true, loaded.prompts.coder)] : [];
      const addedParts = [...rolePart, ...firstMessage.parts];
      await recordContext(deps.contextSession(), { type: "parts", parts: addedParts });
      await recordRunFact({ fact: "launch_parts", session: deps.sessionId(), at: new Date().toISOString(), parts: factParts(addedParts) });
      await recordCoderDelivery(deps, payload, firstMessage.delivered);
      deps.sendUserMessage(firstMessage.text);
      return { ok: true };
    } finally {
      session.starting = false;
    }
  });
}

/**
 * The wave reviewer's verdict on this task (`/factory reviewed {round, review}`, `review-each.ts`): applied only while
 * the task rests `reviewing` in that round, so a verdict delivered twice changes nothing. Approved: the merge starts
 * (`task_gates`, commit, merge into the wave's central branch); a critical or high finding: the next round, its feedback
 * starts the coder; out of rounds or no verdict: `blocked` (`reviewedDrafts`). `review` null: the task gets no review
 * and merges.
 */
export async function applyReviewed(deps: OpsDeps, current: Snapshot, json: string): Promise<OpResult> {
  let payload: { round?: unknown; review?: unknown };
  try {
    payload = JSON.parse(json) as typeof payload;
  } catch (error) {
    return { ok: false, error: `reviewed: ${errorText(error)}` };
  }
  const review = payload.review as ReviewData | null | undefined;
  if (typeof payload.round !== "number" || typeof review !== "object" || (review !== null && !Array.isArray(review.findings))) return { ok: false, error: "reviewed needs {round, review}" };
  if (current.state !== "reviewing" || current.round !== payload.round) return { ok: false, error: `the task is not reviewing round ${payload.round}` };
  if (!deps.isIdle()) return { ok: false, error: "the session is busy" };
  return guarded(async () => {
    deps.session.runner.reset();
    const result = reviewedDrafts(current, review);
    recordDrafts(deps, result.entries);
    const now = deps.session.snapshot ?? current;
    if (now.state === "merging") {
      deps.session.merge = finishMerge(deps, now).catch(() => undefined);
      return { ok: true };
    }
    if (result.continue) sendFeedback(deps, result.entries, true);
    return { ok: true };
  });
}

/** Another coder turn on a blocked or cancelled task. */
export async function retryTask(deps: OpsDeps, current: Snapshot): Promise<OpResult> {
  if (current.state !== "blocked" && current.state !== "cancelled") return { ok: false, error: "retry needs a blocked or cancelled task" };
  if (!deps.isIdle()) return { ok: false, error: "the session is busy" };
  return guarded(async () => {
    const opening = await openRun(deps, current);
    if (opening.failed !== undefined) {
      endState(deps, current, "blocked", opening.failed);
      return { ok: false, error: opening.failed };
    }
    startRun(deps, current, "retry", opening);
    // A failed merge is in no message the coder sees.
    const failed = current.reason === "merge_failed" && current.failure;
    if (opening.conflict !== undefined) deps.sendMessage(conflictMessage(current.round, opening.conflict), { triggerTurn: true });
    else deps.sendUserMessage(failed ? mergeFailedPrompt(failed) : RETRY_PROMPT);
    return { ok: true };
  });
}

/** Kills the running command group and the task's scouts. A merge or a round in flight ends itself `cancelled`, an idle task is cancelled here. */
export async function cancelTask(deps: OpsDeps, current: Snapshot): Promise<OpResult> {
  const { state } = current;
  if (isFinal(state)) return { ok: false, error: "the task is not active" };
  return guarded(async () => {
    const { runner } = deps.session;
    runner.cancel();
    if (state !== "merging") {
      if (deps.isIdle()) {
        endState(deps, current, "cancelled", "cancelled");
        runner.reset();
      } else deps.abort();
    }
    // Last: a run that settles during an await must find the cancel already applied.
    const record = await deps.taskRecord();
    if (record !== undefined) await cancelScouts({ kind: "task", id: record.id });
    return { ok: true };
  });
}

/** The draft `factory.yaml` into the repo's main checkout, uncommitted. Needs no task, never overwrites. */
export function initConfig(deps: OpsDeps): Promise<OpResult> {
  return guarded(async () => {
    const { primary } = await primaryCheckout(deps.session.runner.cleanup, deps.cwd);
    const path = join(primary, "factory.yaml");
    if (existsSync(path)) return { ok: false, error: `${path} exists already, init does not overwrite it` };
    const draft = initDraft(primary);
    writeFileSync(path, draft.text, { flag: "wx" });
    const found = draft.source ? `gates detected from ${draft.source}` : "nothing detected, fill the gates in";
    return { ok: true, message: `wrote ${path} (${found}). Review it, then commit it.` };
  });
}

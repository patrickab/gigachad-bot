/**
 * `workspaces.land`: lands a workspace's work on its target as a detached job (`landJob`, runner
 * `workspace-land-runner.ts`; contract `workspaces`, section Land of `workspace-internals`).
 * - It starts only while no agent's turn runs in the worktree, else `busy`; from then on none begins until the folder is
 *   freed or the landing failed (`workspace-turns.ts`). The question to the thread below is no turn
 * - The repository's `gates` run on the uncommitted worktree first, so what they repair lands with the change; what they
 *   cannot repair refuses nothing. The empty and marker checks run before them and again on the tree they leave
 * - The merge is `mergeTask` on the blocking gates (`blockingGates`) with the task-gate env, the module map rendered,
 *   then the push and `hooks.after_land`; stale map notes never refuse it (no map tools outside)
 * - `skipsGates` lands at once: no gate runs and the merge takes no turn in the merge queue. The conflict and marker checks,
 *   the protected paths check, the push and `hooks.after_land` stay. The record keeps the choice, so a resumed job lands the same way
 * - The message is the record's `commitMessage` as it is, a refusal keeps it for the next land; without one the
 *   record's `thread` is asked outside its conversation (harness-bridge `btw`) while its context is still cached; else
 *   the committer writes it from the diff in a reading folder at a snapshot commit. The cost goes to `costs`
 * - A landing on the repository's default branch gets a changelog entry: the record's `changelog` (the workspace's agent wrote
 *   it), without one whoever is asked for the message writes it, for `changelog: true` even when the message was agreed
 * - Uncommitted changes to protected paths refuse the landing by name (`failed`): the merge's commit would leave them out.
 *   Committed ones land. What is edited while it lands stays on the branch, named in `lastLand.detail` (`releaseLanded`)
 * - A refusal leaves the work's files as they were but for the gates' repairs (committed onto the branch) and
 *   the state `open` (`conflict` while the sync's markers stay: the sync's own marker check, before anything is
 *   committed); `lastLand` names the reason, its `detail` the way out
 * - At most once: the merge's intent (`<id>.intent.json` under `workspace-lands/`) is written before the target moves;
 *   a resumed job whose target holds that commit finishes the landing and merges nothing
 * - The record stays `landing` until push and hook started, so a runner that dies before is resumed and finishes them;
 *   an error after the target holds the intent's commit is no refusal: the record stays `landing` for that resume
 */
import { mkdir, readFile, rm } from "node:fs/promises";
import { join } from "node:path";
import type { SessionId } from "harness-bridge";
import type { WorkspaceView } from "../answers.ts";
import { withRoleSlot } from "../agents/role-child.ts";
import { loadTaskFiles, protectedPaths, type FactoryConfig } from "../base/config.ts";
import { connectEngine } from "../base/engine.ts";
import { conflictMarkerFiles, git, isAncestor, snapshotCommit, snapshotTree, treeDiff, type TaskDiff } from "../base/git.ts";
import { readJob, startJob, type JobKind } from "../base/job.ts";
import { isSandboxCall, runCommand } from "../base/run.ts";
import { factoryHome, loadSettings, resolveSettings } from "../base/settings.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { errorText, FactoryError, ifMissing, isBusy, short, writeAtomic } from "../base/util.ts";
import { writeCommitMessage } from "../task/commit-writer.ts";
import { agreedCommitMessage, changelogText, COMMIT_MESSAGE_FORMAT, commitMessageFallback, parseCommitMessage, type CommitMessage } from "../task/commitmsg.ts";
import { pushLanded, startLandHook } from "../task/land-hook.ts";
import { runGates } from "../task/gates.ts";
import { mergeTask, type MergedTask, type MergeResult } from "../task/merge.ts";
import type { MergeIntentData } from "../task/state.ts";
import { resumeReview } from "./workspace-review.ts";
import { isPublishedTarget, findWorkspace, listWorkspaces, releaseLanded, requireNoTurn, requireTargetBranch, restingState, updateWorkspace, withWorkspace, type WorkspaceRecord } from "./workspaces.ts";

type LandOutcome = NonNullable<WorkspaceView["lastLand"]>;
type Refusal = Extract<LandOutcome, { ok: false }>;

const LANDABLE_STATES: readonly WorkspaceRecord["state"][] = ["open", "conflict"];

/** How long after its last turn a thread is asked: as long as the engine keeps an idle session's process and Pi its cache. */
const CACHED_CONTEXT_MS = 30 * 60_000;
const PROMPT_MAX_PATHS = 100;

const landsDir = (): string => join(factoryHome(), "workspace-lands");
const intentPath = (id: string): string => join(landsDir(), `${id}.intent.json`);
const workspaceCaller = (id: string) => ({ kind: "workspace", id }) as const;

export const landJob: JobKind<WorkspaceRecord> = {
  name: "workspace land",
  runner: join(import.meta.dirname, "workspace-land-runner.ts"),
  files: (id) => ({ lock: join(landsDir(), `${id}.lock`), log: join(landsDir(), `${id}.log`) }),
  ids: async () => (await listWorkspaces()).map((record) => record.id),
  read: findWorkspace,
  ended: (record) => record.state !== "landing",
  origin: () => null,
};

/** Puts the workspace in state `landing` at once and starts its land job; `busy` while an agent's turn runs in it. */
export async function startLand(id: string, env: RunnerEnv, { skipsGates = false } = {}): Promise<WorkspaceRecord> {
  const found = await findWorkspace(id);
  const { id: exactId, repo } = found;
  // Check and change share one hold of the record's lock: a turn begins before it or not at all.
  const claimLanding = () =>
    withWorkspace(exactId, async (record, save) => {
      if (!LANDABLE_STATES.includes(record.state)) throw new FactoryError("refused", `workspace ${short(record.id)} is ${record.state}: only an open workspace lands`);
      await requireNoTurn(record.id);
      return save({ ...record, state: "landing", skipsGates });
    });
  // Written under the job's lock, so a reader never sees `landing` without its runner and resumes it twice.
  let landing = null as WorkspaceRecord | null;
  await mkdir(landsDir(), { recursive: true });
  await startJob(landJob, exactId, {
    env,
    cwd: repo,
    declare: async () => {
      if (LANDABLE_STATES.includes(found.state)) await requireTargetBranch(found);
      landing = await claimLanding();
    },
    discard: async () => {
      await updateWorkspace(exactId, (record) => ({ ...record, state: restingState(record.conflict) }));
    },
  });
  if (landing === null) throw new Error(`workspace ${short(exactId)}: its land job started without its declaration`);
  return landing;
}

/** Starts an interrupted land of a `landing` workspace again; nothing while its job runs. */
async function resumeLand(record: WorkspaceRecord, env: RunnerEnv): Promise<void> {
  if (record.state !== "landing") return;
  if ((await readJob(landJob, record.id)).state !== "interrupted") return;
  await mkdir(landsDir(), { recursive: true });
  // Another reader resumed it first.
  await startJob(landJob, record.id, { env, cwd: record.repo }).catch((error: unknown) => {
    if (!isBusy(error)) throw error;
  });
}

/** Starts the interrupted job of a `landing` or `reviewing` record again; nothing for any other, nor for a sandbox. */
export async function resumeWorkspaceJob(record: WorkspaceRecord, env: RunnerEnv): Promise<void> {
  if (isSandboxCall()) return;
  if (record.state === "landing") await resumeLand(record, env);
  if (record.state === "reviewing") await resumeReview(record, env);
}

/** Records the intent of the land's merge right before the target moves; the resume reads it. */
export async function recordLandIntent(id: string, intent: MergeIntentData): Promise<void> {
  await mkdir(landsDir(), { recursive: true });
  await writeAtomic(intentPath(id), JSON.stringify(intent));
}

/** The land job's work (its runner calls it): lands the `landing` workspace `id` or records why not. */
export async function landWorkspace(id: string, env: RunnerEnv): Promise<void> {
  const record = await findWorkspace(id);
  if (record.state !== "landing") return;
  try {
    const landed = await landedIntent(record);
    if (landed !== null) {
      const { config } = await loadTaskFiles(runCommand, record.repo, landed.before);
      await finishLanding(record, landed.commit, config, env);
    } else {
      await rm(intentPath(id), { force: true });
      await land(record, env);
    }
  } catch (error) {
    // A release that failed after the landing leaves the record `landed`: the runner's log keeps why.
    if ((await findWorkspace(id)).state !== "landing") throw error;
    // The commit is on the target: a refusal would make the next land `empty` and never release the workspace.
    if ((await landedIntent(record)) !== null) throw error;
    await endRefused(id, refusal("failed", `${errorText(error)}; land again once that is fixed`), { markersChecked: false });
  }
  await rm(intentPath(id), { force: true });
}

/** The intent of an earlier run of this land whose commit the target holds: that run landed it. */
async function landedIntent(record: WorkspaceRecord): Promise<MergeIntentData | null> {
  const text = await ifMissing(readFile(intentPath(record.id), "utf8"), null);
  if (text === null) return null;
  const intent = JSON.parse(text) as MergeIntentData;
  const isLanded = await isAncestor(runCommand, record.repo, intent.commit, `refs/heads/${record.target}`);
  return isLanded ? intent : null;
}

async function land(record: WorkspaceRecord, env: RunnerEnv): Promise<void> {
  const root = worktreeOf(record);
  const base = await git(runCommand, root, ["merge-base", "HEAD", `refs/heads/${record.target}`]);
  const { config } = await loadTaskFiles(runCommand, root, base);
  const submitted = await landableChange(record, root, base, config);
  if ("reason" in submitted) return endRefused(record.id, submitted);
  const skipsGates = record.skipsGates === true;
  if (!skipsGates) await repairWithGates(root, base, config);
  const repaired = await landableChange(record, root, base, config);
  if ("reason" in repaired) return endRefused(record.id, repaired);
  const isPublished = await isPublishedTarget(record);
  const agreed = record.commitMessage === undefined ? null : agreedCommitMessage(record.commitMessage);
  const isEntryMissing = isPublished && config.changelog && record.changelog === undefined;
  const written = agreed === null || isEntryMissing ? ((await askedCommitMessage(record, repaired)) ?? (await writtenCommitMessage(record, root, repaired))) : null;
  const message = agreed ?? (written as CommitMessage);
  const entry = { title: message.title, text: record.changelog ?? changelogText({ ...message, changelog: written?.changelog }), origin: "Interactive session" };
  const task: MergedTask = { title: record.title, request: "", settings: { branch: record.target, maxRounds: 1 }, branch: record.branch, mainBranch: record.target, baseSha: base };
  const log = (text: string) => console.error(`workspace ${short(record.id)}: ${text}`);
  const { result } = await mergeTask({
    recordAs: { kind: "merge", wave: null, plan: null, task: null, taskId: null },
    exec: runCommand,
    cleanup: runCommand,
    root,
    round: 0,
    task,
    config,
    intent: (intent) => recordLandIntent(record.id, intent),
    status: log,
    message,
    gates: skipsGates ? [] : blockingGates(config),
    skipsQueue: skipsGates,
    // None counts as passed: the repairing run's verdict is ignored.
    roundGates: [],
    baseEnv: true,
    ignoreStaleNotes: true,
    renderFailed: log,
    changelog: [entry],
  });
  if (result.kind !== "merged") return endRefused(record.id, refusalOf(result, record));
  if (result.merge.error !== null) log(result.merge.error);
  // `merged` always carries the landed commit; `MergeData` types it for every outcome.
  await finishLanding(record, result.merge.commit as string, config, env);
}

/** The worktree's change against `base` as it is now, or why it cannot land. */
async function landableChange(record: WorkspaceRecord, root: string, base: string, config: FactoryConfig): Promise<TaskDiff | Refusal> {
  const tree = await snapshotTree(runCommand, root);
  const diff = await treeDiff(runCommand, root, base, tree);
  if (diff.paths.length === 0) return refusal("empty", `the worktree holds no change against ${record.target}: nothing to land`);
  // The sync's check of its markers: refused before the committer runs and before they are committed.
  const marked = await conflictMarkerFiles(runCommand, root, "HEAD", tree);
  if (marked.length > 0) return refusal("conflict", `conflict markers are left in ${marked.join(", ")}: resolve them, then land again`);
  const uncommitted = await treeDiff(runCommand, root, "HEAD", tree);
  const leftOut = protectedPaths(uncommitted.paths, config.protected);
  if (leftOut.length > 0) return refusal("failed", `uncommitted changes to protected paths would not land: ${leftOut.join(", ")}. Commit or restore them, then land again`);
  return diff;
}

/** Runs `gates` on the uncommitted worktree for the repairs they make, as after a coder's turn; their verdict is only logged. */
async function repairWithGates(root: string, base: string, config: FactoryConfig): Promise<void> {
  const { failing } = await runGates(config.gates, {
    recordAs: { kind: "task", wave: null, plan: null, task: null },
    root,
    exec: runCommand,
    cleanup: runCommand,
    base: async () => base,
    gatesQueue: config.gates,
    stop: () => false,
  });
  if (failing !== null) console.error(`the gate ${failing.argv.join(" ")} failed before the commit, the landing goes on:\n${failing.outputTail}`);
}

/** The gates that refuse a landing: `task_gates` alone where the repository keeps `gates` out of a task's merge and has any. */
function blockingGates(config: FactoryConfig): string[][] {
  const isTaskGatesAlone = !config.gates_at_task_merge && config.task_gates.length > 0;
  return isTaskGatesAlone ? config.task_gates : [...config.gates, ...config.task_gates];
}

/**
 * The message of the thread that did the work, asked outside its conversation; null when it has none to give or ran
 * too long ago: its whole context would then be paid in full, the committer reads only the diff.
 */
async function askedCommitMessage(record: WorkspaceRecord, diff: TaskDiff): Promise<CommitMessage | null> {
  if (record.thread === undefined) return null;
  const log = (text: string) => console.error(`workspace ${short(record.id)}: ${text}`);
  const engine = await connectEngine(log);
  if (engine === null) return null;
  const thread = record.thread as SessionId;
  try {
    const { updatedAt } = await engine.getSession(thread);
    if (Date.now() - Date.parse(updatedAt) > CACHED_CONTEXT_MS) return null;
    const result = await engine.btw(thread, { message: [{ type: "text", text: landingPrompt(record, diff) }] });
    const usd = result.usage?.costUsd ?? 0;
    if (usd > 0) await updateWorkspace(record.id, (current) => ({ ...current, costs: [...current.costs, { role: "committer", usd, at: new Date().toISOString() }] }));
    const message = result.status === "completed" ? parseCommitMessage(result.text) : null;
    if (message === null) log(`the thread ${thread} gave no commit message${result.status === "failed" ? `: ${result.message}` : ""}`);
    return message;
  } catch (error) {
    log(`the thread ${thread} could not be asked for the commit message: ${errorText(error)}`);
    return null;
  }
}

const landingPrompt = (record: WorkspaceRecord, { paths }: TaskDiff): string =>
  `Your work in this worktree is being merged into ${record.target} as one commit. It changes these files:\n${paths.slice(0, PROMPT_MAX_PATHS).join("\n")}\n\n` +
  `Write the commit message of that change, not of work merged before, as your whole answer, and call no tool:\n${COMMIT_MESSAGE_FORMAT}`;

/** The committer's message for `diff`, run at a snapshot commit of the worktree; the title's fallback when it gives none. */
async function writtenCommitMessage(record: WorkspaceRecord, root: string, diff: TaskDiff): Promise<CommitMessage> {
  const snapshot = await snapshotCommit(runCommand, root, "factory: the workspace's change for its commit message");
  const caller = workspaceCaller(record.id);
  const settings = resolveSettings([await loadSettings(record.repo)]);
  const slotRequest = { repo: record.repo, commit: snapshot, owner: caller, child: true, cancelled: () => false };
  const run = await withRoleSlot(slotRequest, (slot) =>
    writeCommitMessage({ slot, dir: join(landsDir(), record.id, "committer"), caller, diff, settings, log: (text) => console.error(text), cancelled: () => false }),
  );
  if (run === null) return commitMessageFallback(record.title);
  const cost = { role: "committer" as const, usd: run.usage.cost, at: new Date().toISOString() };
  await updateWorkspace(record.id, (current) => ({ ...current, costs: [...current.costs, cost] }));
  return run.message ?? commitMessageFallback(record.title);
}

/** Push and `hooks.after_land` as a landing of a task outside a wave starts them, only for the default branch; then `landed` and the release. */
async function finishLanding(record: WorkspaceRecord, commit: string, config: FactoryConfig, env: RunnerEnv): Promise<void> {
  const { repo, target } = record;
  // Neither undoes the landing: a failure is only logged.
  try {
    if (await isPublishedTarget(record)) {
      const push = await pushLanded(repo, target, commit, config);
      if (push !== null) console.error(push.line);
      await startLandHook({ repo, branch: target, commit, plan: null, origin: null, commands: config.hooks.after_land, pushError: push?.error ?? null }, env);
    }
  } catch (error) {
    console.error(`workspace ${short(record.id)}: hooks.after_land did not start for the landed commit ${commit}: ${errorText(error)}`);
  }
  await releaseLanded(record.id, commit);
}

/** Back to `open` (or `conflict`) with `outcome`; a refusal that checked the markers for other reasons than a conflict found none left. */
async function endRefused(id: string, outcome: Refusal, { markersChecked = true } = {}): Promise<void> {
  await updateWorkspace(id, (current) => {
    const conflict = outcome.reason === "conflict" || !markersChecked ? current.conflict : null;
    return { ...current, state: restingState(conflict), conflict, lastLand: outcome };
  });
}

function refusalOf(result: Exclude<MergeResult, { kind: "merged" }>, record: WorkspaceRecord): Refusal {
  const { target, repo } = record;
  const landAgain = "then land again";
  switch (result.kind) {
    case "conflict":
      return refusal("conflict", `the change conflicts with ${target} on ${result.files.join(", ")}: workspaces.sync brings ${target} in with conflict markers, resolve them, ${landAgain}`);
    case "conflict_markers":
      return refusal("conflict", `conflict markers are left in ${result.files.join(", ")}: resolve them, ${landAgain}`);
    case "gate_failed": {
      const { argv, outputTail } = result.run.failing;
      return refusal("gates", `the gate ${argv.join(" ")} failed: fix the worktree, ${landAgain}\n${outputTail}`);
    }
    case "failed": {
      const error = result.merge.error ?? "the merge failed";
      if (result.movedEveryAttempt) return refusal("moved", `${target} moved during each attempt of the land: land again`);
      if (result.checkoutCollides) return refusal("failed", `${error}: commit or stash ${result.checkoutCollides.join(", ")} in the primary checkout ${repo}, ${landAgain}`);
      return refusal("failed", `${error}; ${landAgain} once that is fixed`);
    }
    // Neither occurs for a workspace: its branch is committed by the merge and stale notes are ignored.
    case "dirty":
    case "stale_notes":
      return refusal("failed", `the merge ended ${result.kind}; ${landAgain}`);
  }
}

const refusal = (reason: Refusal["reason"], detail: string): Refusal => ({ ok: false, reason, detail });

function worktreeOf(record: WorkspaceRecord): string {
  if (record.path === null) throw new Error(`workspace ${short(record.id)} holds no worktree`);
  return record.path;
}

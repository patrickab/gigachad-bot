/**
 * `workspaces.land`: lands a workspace's work on its target as a detached job (`landJob`, runner
 * `workspace-land-runner.ts`; contract `workspaces`, section Land of `workspace-internals`).
 * - It starts only while no agent's turn runs in the worktree, else `busy`; from then on none begins until the folder is
 *   freed or the landing failed (`workspace-turns.ts`). The question to the thread below is no turn
 * - The repository's `gates` run on the uncommitted worktree first, so what they repair lands with the change; what they
 *   cannot repair refuses nothing. The empty and marker checks run before them and again on the tree they leave
 * - The merge is `landCentral` under the rules of a chat's central branch (`central-worktree/central.ts`), then `followLanding`: the
 *   push and `hooks.after_land`, their end a notice to the session of the record's `thread`; without one nobody is told
 * - The runner leaves that thread a delivery record (`recordDelivery`) unless a living process holds one, so the tool
 *   server delivers the notice once the recording process is gone
 * - `skipsGates` lands at once: no gate runs and the merge takes no turn in the merge queue. The conflict and marker checks,
 *   the protected paths check, the push and `hooks.after_land` stay. The record keeps the choice, so a resumed job lands the same way
 * - The message is the record's `commitMessage` as it is, a refusal keeps it for the next land; without one the
 *   record's `thread` is asked outside its conversation with the `commit_message` schema while its context is still
 *   cached; without a valid answer the committer writes it from the diff in a reading folder at a snapshot commit. The
 *   cost goes to `costs`
 * - A landing on the repository's default branch gets a changelog entry: the record's `changelog` (the workspace's agent wrote
 *   it), without one whoever is asked for the message writes it, for `changelog: true` even when the message was agreed
 * - Uncommitted changes to protected paths refuse the landing by name (`failed`): the merge's commit would leave them out.
 *   Committed ones land. What is edited while it lands stays on the branch
 * - A landed `lastLand.detail` names a branch that stays and what failed after the landing (record, push, hook): it stands
 * - A landed commit goes into the record of landed commits (`base/landed-commits.ts`) with the `thread` as its coder
 * - A refusal leaves the work's files as they were but for the gates' repairs (committed onto the branch) and
 *   the state `open` (`conflict` while the sync's markers stay: the sync's own marker check, before anything is
 *   committed); `lastLand` names the reason, its `detail` the way out
 * - At most once: the merge's intent (`<id>.intent.json` under `workspace-lands/`) is written before the target moves;
 *   a resumed job whose target holds that commit finishes the landing and merges nothing
 * - The record stays `landing` until push and hook started, so a runner that dies before is resumed and finishes them;
 *   an error after the target holds the intent's commit is no refusal: the record stays `landing` for that resume
 * - Consumes: `landCentral` (commit, queue, merge) and `followLanding` (publishing) of `central-worktree/`, the change's gates
 *   of `task/gates.ts`, the commit message of `task/commitmsg.ts` and `task/commit-writer.ts`
 * - Provides: the land job (`landJob`) behind `workspaces.land`, its outcome in the record's `lastLand`; the read of a
 *   workspace for a caller (`readWorkspace`), here because it resumes this job and the review's
 */
import { mkdir, readFile, rm } from "node:fs/promises";
import { dirname, join } from "node:path";
import { COMMIT_MESSAGE, readStored } from "agent-definitions/contracts";
import type { JsonSchema, SessionId } from "harness-bridge";
import type { WorkspaceView } from "../answers.ts";
import { withRoleSlot } from "../agents/role-child.ts";
import { readDeliveryRecord, recordDelivery } from "../agents/tool-server.ts";
import { loadTaskFiles, protectedPaths, type FactoryConfig, loadSettings } from "../base/config.ts";
import { connectEngine } from "../base/engine.ts";
import { conflictMarkerFiles, git, isAncestor, snapshotCommit, snapshotTree, treeDiff, type TaskDiff } from "../base/git.ts";
import { readJob, startJob, type JobKind } from "../base/job.ts";
import { procAlive } from "../base/lock.ts";
import { isSandboxCall, runCommand } from "../base/run.ts";
import { factoryHome } from "../base/home.ts";
import { recordLandedCommits } from "../base/landed-commits.ts";
import { resolveSettings } from "../base/settings.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { errorText, ifMissing, isBusy, short, writeAtomic } from "../base/util.ts";
import { followLanding, isPublished, landCentral } from "../central-worktree/central.ts";
import { writeCommitMessage } from "../task/commit-writer.ts";
import { agreedCommitMessage, changelogText, commitMessageFallback, handedOverMessage, requireCommitMessage, type CommitMessage } from "../task/commitmsg.ts";
import { trackGates, type GateTracker } from "../task/gate-progress.ts";
import { runGates, workspaceLandingGates, type GateTree } from "../task/gates.ts";
import type { MergeResult } from "../task/merge.ts";
import type { MergeIntentData } from "../task/state.ts";
import { reviewJob } from "./workspace-review.ts";
import {
  findWorkspace,
  listWorkspaces,
  readRecord,
  releaseLanded,
  requireNoTurn,
  requireTargetBranch,
  requireWorkspaceAction,
  restingState,
  updateWorkspace,
  withWorkspace,
  workspaceCentral,
  workspaceRefusal,
  workspaceView,
  type WorkspaceRecord,
} from "./workspaces.ts";

type LandOutcome = NonNullable<WorkspaceView["lastLand"]>;
type Refusal = Extract<LandOutcome, { ok: false }>;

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
      requireWorkspaceAction(record, "workspaces.land");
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
      if (workspaceRefusal(found, "workspaces.land") === null) await requireTargetBranch(found);
      landing = await claimLanding();
    },
    discard: async () => {
      await updateWorkspace(exactId, (record) => ({ ...record, state: restingState(record.conflict) }));
    },
  });
  if (landing === null) throw new Error(`workspace ${short(exactId)}: its land job started without its declaration`);
  return landing;
}

/** Starts the interrupted job of a `landing` or `reviewing` record again; nothing for any other, nor for a sandbox. */
async function resumeWorkspaceJob(record: WorkspaceRecord, env: RunnerEnv): Promise<void> {
  if (isSandboxCall()) return;
  if (record.state !== "landing" && record.state !== "reviewing") return;
  const job = record.state === "landing" ? landJob : reviewJob;
  if ((await readJob(job, record.id)).state !== "interrupted") return;
  await mkdir(dirname(job.files(record.id).lock), { recursive: true });
  // Another reader resumed it first.
  await startJob(job, record.id, { env, cwd: record.repo }).catch((error: unknown) => {
    if (!isBusy(error)) throw error;
  });
}

/** The view of the workspace `id` (or a unique prefix) for a caller; its interrupted land or review starts again first. */
export async function readWorkspace(id: string, env: RunnerEnv): Promise<WorkspaceView> {
  const record = await findWorkspace(id);
  await resumeWorkspaceJob(record, env);
  return workspaceView(await readRecord(record.id));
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
  const tracker = await trackGates(record.id, record.skipsGates === true ? [] : [...config.gates, ...workspaceLandingGates(config)]);
  try {
    await landTracked(record, env, { root, base, config, tracker });
  } finally {
    await tracker.end();
  }
}

async function landTracked(record: WorkspaceRecord, env: RunnerEnv, { root, base, config, tracker }: { root: string; base: string; config: FactoryConfig; tracker: GateTracker }): Promise<void> {
  const skipsGates = record.skipsGates === true;
  if (!skipsGates) await repairWithGates(root, base, config, tracker.from(0));
  // A failed gate ends that run early, which holds up nothing: what is left of the landing starts behind it.
  const onMergeProgress = tracker.from(skipsGates ? 0 : config.gates.length);
  onMergeProgress({ finished: 0, startedAt: null, tests: null });
  const repaired = await landableChange(record, root, base, config);
  if ("reason" in repaired) return endRefused(record.id, repaired);
  const isLandingPublished = await isPublished(workspaceCentral(record));
  const agreed = record.commitMessage === undefined ? null : agreedCommitMessage(record.commitMessage);
  const isEntryMissing = isLandingPublished && config.changelog && record.changelog === undefined;
  tracker.status("commit message");
  const written = agreed === null || isEntryMissing ? ((await askedCommitMessage(record, repaired)) ?? (await writtenCommitMessage(record, root, repaired))) : null;
  const message = agreed ?? (written as CommitMessage);
  const entry = { title: message.title, text: record.changelog ?? changelogText({ ...message, changelog: written?.changelog }), origin: "Interactive session" };
  const log = (text: string) => console.error(`workspace ${short(record.id)}: ${text}`);
  const { result } = await landCentral(workspaceCentral(record), {
    recordAs: { kind: "merge", wave: null, plan: null, task: null },
    base,
    config,
    message,
    skipsGates,
    beforeMove: (move) => recordLandIntent(record.id, move),
    status: (text) => {
      log(text);
      tracker.status(text);
    },
    onProgress: onMergeProgress,
    renderFailed: log,
    changelog: [entry],
  });
  if (result.kind !== "merged") return endRefused(record.id, refusalOf(result, record));
  if (result.merge.error !== null) log(result.merge.error);
  await finishLanding(record, result.merge.commit, config, env);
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
async function repairWithGates(root: string, base: string, config: FactoryConfig, onProgress: GateTree["onProgress"]): Promise<void> {
  const { failing } = await runGates(config.gates, {
    recordAs: { kind: "task", wave: null, plan: null, task: null },
    root,
    exec: runCommand,
    cleanup: runCommand,
    base: async () => base,
    gatesQueue: config.gates,
    onProgress,
    stop: () => false,
  });
  if (failing !== null) console.error(`the gate ${failing.argv.join(" ")} failed before the commit, the landing goes on:\n${failing.outputTail}`);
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
    const result = await engine.handoff(thread, { schema: COMMIT_MESSAGE.schema as JsonSchema, message: [{ type: "text", text: landingPrompt(record, diff) }] });
    const usd = result.usage?.costUsd ?? 0;
    if (usd > 0) await updateWorkspace(record.id, (current) => ({ ...current, costs: [...current.costs, { role: "committer", usd, at: new Date().toISOString() }] }));
    if (result.status === "failed") {
      log(`the thread ${thread} gave no commit message: ${result.message}`);
      return null;
    }
    const message = readStored(COMMIT_MESSAGE, result.output);
    requireCommitMessage(message);
    return handedOverMessage(message);
  } catch (error) {
    log(`the thread ${thread} gave no commit message: ${errorText(error)}`);
    return null;
  }
}

const landingPrompt = (record: WorkspaceRecord, { paths }: TaskDiff): string =>
  `Your work in this worktree is being merged into ${record.target} as one commit. It changes these files:\n${paths.slice(0, PROMPT_MAX_PATHS).join("\n")}\n\n` +
  "Give the commit message of that change, not of work merged before, with its changelog entry, and call no tool.";

/** The committer's message for `diff`, run at a snapshot commit of the worktree; the workspace's title when it gives no valid one. */
async function writtenCommitMessage(record: WorkspaceRecord, root: string, diff: TaskDiff): Promise<CommitMessage> {
  const snapshot = await snapshotCommit(runCommand, root, "factory: the workspace's change for its commit message");
  const caller = workspaceCaller(record.id);
  const settings = resolveSettings([await loadSettings(record.repo)]);
  const slotRequest = { repo: record.repo, commit: snapshot, owner: caller, child: true, cancelled: () => false };
  const run = await withRoleSlot(slotRequest, (slot) =>
    writeCommitMessage({ slot, dir: join(landsDir(), record.id, "committer"), caller, diff, fallbackTitle: record.title, settings, log: (text) => console.error(text), cancelled: () => false }),
  );
  if (run === null) return commitMessageFallback(record.title);
  const cost = { role: "committer" as const, usd: run.usage.cost, at: new Date().toISOString() };
  await updateWorkspace(record.id, (current) => ({ ...current, costs: [...current.costs, cost] }));
  return run.message ?? commitMessageFallback(record.title);
}

/** What follows the landing (`followLanding`), then `landed` and the release. */
async function finishLanding(record: WorkspaceRecord, commit: string, config: FactoryConfig, env: RunnerEnv): Promise<void> {
  const failures = [await recordFailure(record, commit), await followUpFailure(record, commit, config, env)].filter((failure) => failure !== null);
  // After the hook is declared: a look of the thread's Pi from now on counts it as open work and keeps a record.
  if (record.thread !== undefined) {
    await leaveDeliveryRecord(record.thread).catch((error: unknown) => {
      console.error(`workspace ${short(record.id)}: no delivery record for the thread ${record.thread}: ${errorText(error)}`);
    });
  }
  await releaseLanded(record.id, commit, failures.length === 0 ? null : failures.join("; "));
}

/** Records who made the landed `commit`; why that failed, else null. It does not throw: the landing stands. */
async function recordFailure({ id, repo, target, thread }: WorkspaceRecord, commit: string): Promise<string | null> {
  const coders = thread === undefined ? [] : [{ task: null, session: thread }];
  try {
    await recordLandedCommits([{ commit, repo, target, kind: "workspace", plan: null, waves: [], goals: [], orchestrator: null, coders, originals: [] }]);
    return null;
  } catch (error) {
    const failure = `who made the landed commit ${commit} is not recorded: ${errorText(error)}`;
    console.error(`workspace ${short(id)}: ${failure}`);
    return failure;
  }
}

/** Runs what follows the landing; what of it failed, else null. It does not throw: the landing stands. */
async function followUpFailure(record: WorkspaceRecord, commit: string, config: FactoryConfig, env: RunnerEnv): Promise<string | null> {
  try {
    const push = await followLanding(workspaceCentral(record), commit, { config, env, origin: record.thread ?? null, skipsGates: record.skipsGates === true });
    if (push === null) return null;
    console.error(push.line);
    return push.error === null ? null : push.line;
  } catch (error) {
    console.error(`workspace ${short(record.id)}: after its landing at ${commit}: ${errorText(error)}`);
    return `what follows the landing failed: ${errorText(error)}`;
  }
}

/** Records this runner as the thread's deliverer unless a living process is: the tool server takes over once it is gone. */
async function leaveDeliveryRecord(thread: string): Promise<void> {
  const recorded = await readDeliveryRecord(thread);
  if (recorded !== null && (await procAlive(recorded.pid, recorded.start))) return;
  await recordDelivery(thread);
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
    // Does not occur for a workspace: its landing commits the worktree.
    case "dirty":
      return refusal("failed", `the merge ended ${result.kind}; ${landAgain}`);
  }
}

const refusal = (reason: Refusal["reason"], detail: string): Refusal => ({ ok: false, reason, detail });

function worktreeOf(record: WorkspaceRecord): string {
  if (record.path === null) throw new Error(`workspace ${short(record.id)} holds no worktree`);
  return record.path;
}

/**
 * Hands the landing of a task or a central branch to the queue (`merge` of the package `merge-queue`) with callbacks
 * that say what each step does to the branch, and answers how it ended (`mergeTask`, which never throws).
 * - Consumes `prepare-branch.ts` (the branch), `landing-commit.ts` (what lands), `after-merge.ts` (the install)
 * - What lands is the gated commit, or its render or squash; `intent` is called right before the move, for a resume
 * - Stale notes (contract map-notes) and added conflict markers are checked after each rebase, before the merge gates
 * - A landed task (`recordAs.taskId`) records one merge fact (contract run-facts)
 */
import { defaultBranch } from "harness-bridge";
import { recordLandings } from "memory-store/changelog";
import { isRenderedPath, repoStoreName } from "memory-store/repo-map";
import { merge, MERGE_ATTEMPTS, type Candidate, type CheckSubject, type Landed, type Sharing } from "merge-queue";
import { commitText, type CommitMessage } from "./commitmsg.ts";
import type { FactoryConfig } from "../base/config.ts";
import { runGates, type GateRecord, type GateRun } from "./gates.ts";
import { recordRunFact, type MergeFact } from "../base/run-facts.ts";
import { staleNotes } from "./map-gaps.ts";
import { linkedDependencies } from "../base/dependency-checkouts.ts";
import {
  assertCheckoutReady,
  CHANGELOG_FILE,
  conflictMarkerFiles,
  git,
  mergeCommit,
  nulList,
  primaryCheckout,
  targetMoved,
  stackBase,
  taskBase,
  worktreeChanges,
} from "../base/git.ts";
import { withBorrowedFolder } from "../pool/borrowed-folder.ts";
import type { SlotOwner } from "../pool/pi-slots.ts";
import { timedOut, type Exec } from "../base/run.ts";
import type { MergeData } from "../answers.ts";
<<<<<<< a78f869bfc1300f391ea0ab0c6d1d15a2562f6d5
import { sessionEntries, sessionFile } from "../agents/agent-runs.ts";
import { passed, rebuild, type MergeIntentData, type Task } from "./state.ts";
import type { GateData } from "../answers.ts";
import { readTask } from "./tasks.ts";
import { ERROR_TAIL_CHARS, errorText, FactoryError, outputTail } from "../base/util.ts";

/** A task as `mergeTask` takes it, also a wave or a plan landing: its agents play no part in a merge. */
export type MergedTask = Omit<Task, "agents">;

/** How long a merge waits for the merge lock, polling once a second. */
const LOCK_WAIT_MS = 60_000;
/** `flock -n -E` exit code of a lock someone else holds. */
const LOCK_BUSY_EXIT = 75;
/** How often a queued merge looks whether it is its turn, or the target moved. */
const QUEUE_POLL_MS = 2_000;
/** The merge queues' directory under the git common dir; `targets` keeps them apart from the one queue older releases have in it. */
const MERGE_QUEUES_DIR = join("factory-merge-pool", "targets");
/** Held in the git common dir while a branch moves. */
const MERGE_LOCK = "factory-merge.lock";
/** Held in the git common dir while the `after_merge` hooks run in the primary checkout. */
const AFTER_MERGE_LOCK = "factory-after-merge.pid";
/** There from the start of `hooks.after_merge` until all of them passed: the primary checkout's packages may lag behind its lockfiles. */
const AFTER_MERGE_OWED = "factory-after-merge.owed";
/** A merge queue's one slot. */
const MERGE_SLOT = 1;
/** Exit code of `move-target.sh` when the branch moved past the base of the commit it was to move to: read again and retry. */
export const TARGET_MOVED_EXIT = 4;
/** Exit code of `move-target.sh` when the checkout's uncommitted changes did not apply back: it was reset, nothing moved. */
export const CHECKOUT_RESET_EXIT = 5;
/** How often a merge brings the main branch in and runs its gates, again when that or the merged branch moved meanwhile. */
export const MERGE_ATTEMPTS = 3;
/** The shell program that moves the main branch (arguments and exit codes in its header); a release holds it beside this file. */
const MOVE_TARGET_SCRIPT = join(import.meta.dirname, "move-target.sh");
/**
 * Replaces HEAD's commit $1 by $2 as `git reset --keep` does, but only while HEAD is still at $1: a commit that arrived
 * since is not thrown away. Uncommitted changes in the way refuse it, HEAD back at $1.
 */
const REPLACE_HEAD_SCRIPT = `
git update-ref -m "factory: render" HEAD "$2" "$1" || exit
git read-tree -m -u "$1" "$2" && exit
git update-ref HEAD "$1" "$2"
exit 1`;
=======
import { needsAfterMerge, runAfterMerge } from "./after-merge.ts";
import { followRender, renderInto, squashCommit, type ChangelogEntry, type SquashLanding } from "./landing-commit.ts";
import { deleteAcceptanceTests, integrateTarget, prepareTaskBranch, saveDeadTaskWork, squashOntoBase, type MergedTask } from "./prepare-branch.ts";
import type { GateData, MergeIntentData } from "./state.ts";
import { ERROR_TAIL_CHARS, errorText } from "../base/util.ts";
>>>>>>> 27d2c682e3d861ae23020f5e07f8787354e93dd8

/** Whose merge it is: its gate runs' record, and the task's id for its merge fact (null: no merge fact, a wave or plan landing). */
export type MergeRecord = GateRecord & { taskId: string | null };

/**
 * What a merge puts on the target, as `CentralRules.landsAs` names it. `committed-worktree` commits the worktree as one
 * commit (a task, a workspace); the other two merge the branch's commits as they are, from a clean worktree.
 */
export type WhatLands =
  /** Only a task's merge is refused for stale notes (`central/land.ts` says why). */
  | { kind: "committed-worktree"; message: CommitMessage; refusesStaleNotes: boolean }
  /** A wave: `squash.ref` is set to the gated tip first, `squash.message` gets its commits' subjects in order (two or more only). */
  | { kind: "squashed-branch"; squash: SquashLanding }
  /** A plan: a moved target is merged in, never rebased, so every commit of the branch stays reachable from the target. */
  | { kind: "kept-commits" };

/** The gates a merge passes in the queue. */
export type GateRequirement =
  /** `config.merge_gates`; skipped on `provenCommit` (a wave's review passed them there) when that is what lands. */
  | { kind: "full-suite"; provenCommit?: string | null }
  /**
   * A change's own gates, run as task gates (contract task-gate-env): `FACTORY_BASE`, `FACTORY_CHANGED`, and with
   * `ownTests` the change's own tests only. Skipped when `roundGates`, which its rounds ran, equal them on an unmoved base.
   */
  | { kind: "change"; list: string[][]; ownTests: boolean; roundGates: string[][] }
  /** None, and no turn in the queue: the target moves at once. */
  | { kind: "none" };

export interface MergeInput {
  recordAs: MergeRecord;
  exec: Exec;
  /** Runs what a cancel must not stop or prevent. */
  cleanup: Exec;
  root: string;
  round: number;
  /** What a merge reads of a task: its agents play no part. */
  task: MergedTask;
  config: FactoryConfig;
  lands: WhatLands;
  gates: GateRequirement;
  /** Called with the intent right before the merge's irreversible step, which waits for it. */
  intent: (data: MergeIntentData) => void | Promise<void>;
  /** Brings in what other hosts landed on the target (`upstream.ts`), for a landing that is pushed. A failure is its own to report. */
  refreshTarget?: () => Promise<void>;
  /** Called with what the merge does next. */
  status?: (text: string) => void;
  /** Removed in a commit of their own before the merge gates, those of them the branch added: a wave's acceptance tests. */
  acceptanceTests?: readonly string[];
  /** Ends a gate's wait for cores (a cancel, a stopping runner). */
  stop?: () => boolean;
  /**
   * Set for a landing on the repository's target: the module map is rendered into the landing commit (`render_map`).
   * Called with why a render failed; that attempt lands without it.
   */
  renderFailed?: (reason: string) => void;
  /** Set for a landing on the repository's target: its changelog entries, oldest first. Dropped unless that is its default branch. */
  changelog?: readonly ChangelogEntry[];
}

/** The gate run of a failed merge gate: its `failing` step is set. */
export type FailedGateRun = GateRun & { failing: NonNullable<GateRun["failing"]> };

/**
 * How a merge ended. `merged`: the main branch is at the task's commit (`merge.ok`). `failed`: nothing was merged, the
 * `factory-merge` data says why. `conflict`: bringing the main branch in (`integrateTarget`) conflicted on `files` and was aborted.
 * `gate_failed`: a merge gate failed on the rebased branch. `stale_notes`: files of the rebased change whose note is
 * stale (`staleNotes`), only where `refusesStaleNotes`. `dirty`: the worktree of a branch landed as it is held more than
 * HEAD's tree before its merge, or its tracked files differ from HEAD after its merge gates, which then passed on a tree the
 * target would not get. Nothing was merged after any of these. A `failed` move that collided with the target checkout's
 * uncommitted changes names their files (`checkoutCollides`); that checkout is as it was. One whose target moved on each
 * attempt is marked `movedEveryAttempt`. `conflict_markers`: the
 * change's added lines hold a merge's conflict markers in `files`.
 */
export type MergeResult =
  | { kind: "merged"; merge: MergeData }
  | { kind: "failed"; merge: MergeData; checkoutCollides?: string[]; movedEveryAttempt?: true }
  | { kind: "conflict"; files: string[]; stack: string | null }
  | { kind: "gate_failed"; run: FailedGateRun }
  | { kind: "dirty" }
  | { kind: "stale_notes"; files: string[] }
  | { kind: "conflict_markers"; files: string[] };

export interface MergeOutcome {
  gates: GateData[];
  result: MergeResult;
}

/** The files `onto..head` changed whose note is stale at `head`: a rebase can change a file's content. */
async function staleNotesOfChange(exec: Exec, root: string, onto: string, head: string): Promise<string[]> {
  const changed = nulList(await git(exec, root, ["diff", "--no-renames", "--name-only", "-z", onto, head]));
  return staleNotes(root, changed, { store: await repoStoreName(root), commit: head });
}

async function mergeWorktree(input: MergeInput, gates: GateData[]): Promise<MergeResult> {
  const { exec, cleanup, root, round, task, config, intent, lands, gates: required } = input;
  /** The message of the one commit the worktree becomes; null for a branch that is merged as it is. */
  const commitMessage = lands.kind === "committed-worktree" ? commitText(lands.message) : null;
  const asIs = commitMessage === null;
  const keepCommits = lands.kind === "kept-commits";
  const refusesStaleNotes = lands.kind === "committed-worktree" && lands.refusesStaleNotes;
  const status = input.status ?? (() => undefined);
  type Failed = Extract<MergeResult, { kind: "failed" }>;
  const fail = (error: string, checkoutCollides?: string[]): Failed => ({ kind: "failed", merge: { ok: false, commit: null, error, depsSynced: false }, ...(checkoutCollides && { checkoutCollides }) });
  const { primary, gitDir } = await primaryCheckout(exec, root);
  // A rebase in progress may hold the coder's resolution: it fails the merge here, it is never aborted.
  await assertCheckoutReady(exec, root, task.branch);

  // A branch merged as it is gets its commits and nothing else: what lies uncommitted stays so. Its review left the
  // worktree clean, so anything in it now (since the review) is somebody's work, which the merge gates must not
  // see and their cleanup must not delete.
  if (commitMessage === null) {
    if (await worktreeChanges(exec, root, true)) return { kind: "dirty" };
  } else {
    status("commit");
    await prepareTaskBranch(exec, root, task, config.protected, commitMessage);
  }
  const treeOf = (commit: string): Promise<string> => git(exec, root, ["rev-parse", `${commit}^{tree}`]);
  /** The base and the tree the round's or the last attempt's gates passed on. */
  let gatedOn = { onto: await taskBase(exec, root, task), tree: await treeOf("HEAD") };
  const mergeGates = required.kind === "full-suite" ? config.merge_gates : required.kind === "change" ? required.list : [];
  const roundGates = required.kind === "change" ? required.roundGates : config.gates;
  const sameGates = JSON.stringify(mergeGates) === JSON.stringify(roundGates);
  const provenCommit = required.kind === "full-suite" ? required.provenCommit : null;
  const isTaskGates = required.kind === "change";
  const isOwnTestsOnly = required.kind === "change" && required.ownTests;

  /** Brings the target in; the conflict that ends the merge, else null. */
  const bringTargetIn = async (): Promise<Extract<MergeResult, { kind: "conflict" }> | null> => {
    const stack = await stackBase(exec, root, task);
    const files = await integrateTarget(exec, cleanup, root, task, keepCommits);
    return files && { kind: "conflict", files, stack };
  };
  // Brought in before it queues: a conflict goes to the coder at once, without a place in the queue.
  status(`bring ${task.mainBranch} in`);
  const conflict = await bringTargetIn();
  if (conflict) return conflict;

  // A landing on any other branch is recorded once that branch lands on the default one.
  const isOnDefaultBranch = input.changelog !== undefined && (await defaultBranch(root))?.branch === task.mainBranch;
  const changelog = isOnDefaultBranch ? (input.changelog ?? []) : [];
  const renderFailed = input.renderFailed ?? status;
  const withRender = async (head: string): Promise<string> => {
    const render = { map: config.render_map && input.renderFailed !== undefined, changelog: config.changelog ? changelog : [] };
    try {
      const { commit, failures } = await renderInto(exec, root, head, render, keepCommits);
      if (failures.length > 0) renderFailed(failures.join("; "));
      return commit;
    } catch (error) {
      renderFailed(`rendering the landing failed: ${errorText(error)}`);
      return head;
    }
  };

  /** The last sealed head with its render, the head itself where nothing was rendered. */
  let rendered = "";
  const stopped = (stop: MergeResult) => ({ kind: "stopped" as const, stop });

  /** One attempt's preparation: target brought in, the branch judged, the commit to run the gates on. */
  const prepare = async (attempt: number) => {
    // One commit again, when others arrived on the branch.
    if (commitMessage !== null) await squashOntoBase(exec, root, task, commitMessage);
    await input.refreshTarget?.();
    // The first attempt brings the target in only when it moved since that before the queue.
    if (attempt > 1 || (await targetMoved(exec, root, task))) {
      status(attempt === 1 ? `bring ${task.mainBranch} in` : `bring ${task.mainBranch} in again, a branch moved (attempt ${attempt})`);
      const conflict = await bringTargetIn();
      if (conflict) return stopped(conflict);
    }
    // The rebase brings the target's .gitignore: a file it stopped ignoring is somebody's work, not merge gate output.
    if (asIs && (await worktreeChanges(exec, root, true))) return stopped({ kind: "dirty" });
    const onto = await taskBase(exec, root, task);
    const unpruned = await git(exec, root, ["rev-parse", "HEAD"]);
    if (refusesStaleNotes) {
      const stale = await staleNotesOfChange(exec, root, onto, unpruned);
      if (stale.length > 0) return stopped({ kind: "stale_notes", files: stale });
    }
    const marked = await conflictMarkerFiles(exec, root, onto, unpruned);
    if (marked.length > 0) return stopped({ kind: "conflict_markers", files: marked });
    // Removed before the gates so the gated tree is the landed one; a retry's rebase keeps the removal commit and finds
    // nothing left to remove.
    const head = input.acceptanceTests ? await deleteAcceptanceTests(exec, root, onto, input.acceptanceTests) : unpruned;
    // Merge gates that are the round's gates, on the base and the tree the round passed them on, would only repeat that run.
    const isRoundTree = onto === gatedOn.onto && (await treeOf(head)) === gatedOn.tree && sameGates;
    const isProven = isRoundTree || head === provenCommit;
    return { kind: "ready" as const, candidate: { head, base: onto, isProven } };
  };

  const runMergeGates = (folder: string, onto: string, merges?: number): Promise<GateRun> =>
    runGates(mergeGates, {
      root: folder,
      exec,
      cleanup,
      ...(isTaskGates ? { base: async () => onto, ownTests: isOwnTestsOnly } : {}),
      recordAs: { kind: input.recordAs.kind, wave: input.recordAs.wave, plan: input.recordAs.plan, task: input.recordAs.task, merges },
      // A type check of `gates` must not queue behind test runs: it books its cores as a check, which goes first.
      gatesQueue: config.gates,
      // Checked clean above: what lies untracked after the gates is their output, which a retry must not see.
      clean: asIs,
      stop: input.stop ?? (() => false),
    });

  const runChecks = (subject: CheckSubject): Promise<GateRun> => {
    if (subject.kind === "alone") return runMergeGates(root, subject.candidate.base);
    // In a borrowed folder: this merge's own may be a workspace somebody works in, and a crash must not leave it on the stack.
    const owner: SlotOwner = { kind: "wave", id: `merge-batch-${crypto.randomUUID()}` };
    return withBorrowedFolder({ repo: primary, commit: subject.commit, owner, saveDeadHolderWork: saveDeadTaskWork }, (folder) =>
      runMergeGates(folder, subject.candidate.base, subject.merges),
    );
  };

  /** A merge commit of `branch` onto `onto`, in no worktree; null when they conflict. */
  const stackOnto = async (onto: string, branch: string): Promise<string | null> => {
    const tip = await git(exec, root, ["rev-parse", "--verify", `refs/heads/${branch}`]);
    return (await mergeCommit(exec, root, onto, tip, `factory: test ${branch} in a batch`)).commit;
  };

  // Linked checkouts of other repositories are this merge's own: a shared run would test the others against them.
  const sharesGates = (await linkedDependencies(root)) === undefined;
  const sharing: Sharing | null = sharesGates
    ? {
        key: JSON.stringify([mergeGates, isTaskGates, isOwnTestsOnly]),
        size: config.merge_batch,
        drops: input.acceptanceTests ?? [],
        isUnchecked: (path) => isRenderedPath(path) || path === CHANGELOG_FILE,
        stack: stackOnto,
      }
    : null;

  const seal = async ({ head, base }: Candidate) => {
    gatedOn = { onto: base, tree: await treeOf(head) };
    // What lands is HEAD's tree: the working tree of a branch merged as it is must be what was gated.
    if (asIs && (await worktreeChanges(exec, root, false))) return stopped({ kind: "dirty" });
    // After the gates: the render adds only rendered pages and the changelog, which no gate judges.
    rendered = head === base ? head : await withRender(head);
    const commit = lands.kind === "squashed-branch" ? await squashCommit(exec, root, rendered, base, lands.squash) : rendered;
    return { kind: "sealed" as const, commit };
  };

  /** What follows the move, in the merge's turn; the merge's result. */
  const finishLanding = async ({ candidate, commit, before, checkedOutIn }: Landed): Promise<MergeResult> => {
    if (rendered !== candidate.head) await followRender(cleanup, root, candidate.head, rendered);
    if (before !== commit) {
      const entries = changelog.map((entry) => ({ ...entry, commit: entry.commit ?? commit }));
      const logged = repoStoreName(root).then((store) => recordLandings(store, entries));
      await logged.catch((error: unknown) => renderFailed(`logging the changelog entry failed: ${errorText(error)}`));
    }
    const files = numstat(await git(cleanup, primary, ["diff", "--numstat", "--no-renames", "-z", before, commit]));
    const changed = files.map((file) => file.path);
    const { taskId, task: taskKey, wave, plan } = input.recordAs;
    if (taskId !== null && taskKey !== null) await recordRunFact({ fact: "merge", at: new Date().toISOString(), wave, plan, task: taskKey, taskId, commit, files });
    const merged = (commit: string, error: string | null, depsSynced: boolean): MergeResult => ({
      kind: "merged",
      merge: { ok: true, commit, error, depsSynced, files: changed.length, config: changed.includes("factory.yaml") },
    });

    // Hooks install into the primary only: another worktree, or a target checked out nowhere, gets none.
    if (checkedOutIn !== "primary") return merged(commit, null, false);
    if (!needsAfterMerge(changed)) return merged(commit, null, false);
    const { steps, failure } = await runAfterMerge(exec, { primary, gitDir }, config, status);
    gates.push(...steps.map((step): GateData => ({ ...step, round, phase: "after_merge" })));
    if (failure !== null) return merged(commit, failure, false);
    return merged(commit, null, true);
  };

  let landedResult: MergeResult | undefined;
  const result = await merge<MergeResult, GateRun>({
    exec,
    cleanup,
    timedOut,
    cwd: root,
    branch: task.branch,
    target: task.mainBranch,
    stop: input.stop ?? (() => false),
    status,
    // A merge ahead landed: bring it in now, a conflict leaves the queue and goes to the coder.
    whileWaiting: async () => {
      if (!(await targetMoved(exec, root, task))) return null;
      status(`bring ${task.mainBranch} in, a merge ahead landed`);
      return bringTargetIn();
    },
    prepare,
    checked: (run) => gates.push(...run.steps.map((step): GateData => ({ ...step, round, phase: "merge_gates" }))),
    seal,
    refreshTarget: input.refreshTarget,
    beforeMove: async (move) => {
      await assertCheckoutReady(exec, root, task.branch);
      await intent(move);
    },
    landed: async (landing) => {
      landedResult = await finishLanding(landing);
    },
    ...(required.kind === "none" ? { checks: null, skipsQueue: true } : { checks: mergeGates.length === 0 ? null : { run: runChecks, sharing } }),
  });

  // Unlike `outputTail`, no "killed" for an empty output: these commands ran to their exit code.
  const refused = (output: string) => `update of ${task.mainBranch} refused: ${output.trim().slice(-ERROR_TAIL_CHARS)}`;
  switch (result.kind) {
    case "landed":
      return landedResult!;
    case "stopped":
      return result.stop;
    case "checks_failed":
      return { kind: "gate_failed", run: result.run as FailedGateRun };
    case "cancelled":
      return fail("cancelled while queued for merge");
    case "branch_moved":
      return fail(`${task.branch} moved during the merge gates of each of the ${MERGE_ATTEMPTS} attempts, the last time off ${result.head}`);
    case "target_moved":
      return { ...fail(refused(result.output)), movedEveryAttempt: true };
    case "checkout_collides":
      return fail(refused(result.output), result.files);
    case "refused":
      return fail(refused(result.output));
  }
}

/** `git diff --numstat --no-renames -z` as a merge fact's files: a binary file's `-` counts are null. */
function numstat(output: string): MergeFact["files"] {
  return nulList(output).map((record) => {
    const [added, removed, ...pathParts] = record.split("\t");
    const count = (text: string) => (text === "-" ? null : Number(text));
    return { path: pathParts.join("\t"), added: count(added), removed: count(removed) };
  });
}

export async function mergeTask(input: MergeInput): Promise<MergeOutcome> {
  const gates: GateData[] = [];
  try {
    return { gates, result: await mergeWorktree(input, gates) };
  } catch (error) {
    return { gates, result: { kind: "failed", merge: { ok: false, commit: null, error: errorText(error), depsSynced: false } } };
  }
}

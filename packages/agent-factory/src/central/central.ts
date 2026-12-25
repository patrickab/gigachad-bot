/**
 * Central branches (contract central-branch): the one home of the concept, its terms and the rules its kinds differ in.
 *
 *   target                the branch a central branch was forked from and lands on
 *     └ central branch    collects work, is kept up with its target and lands on it as a whole
 *         └ task worktree one coder's own copy, merged into the central branch
 *
 * - target: the repository's target branch or another central branch, so the chain may hold several central branches
 *   (repository target -> plan -> wave -> task worktree)
 * - central branch, of three kinds:
 *   - `plan`: collects the plan's waves
 *   - `wave`: collects the wave's tasks; its target is a plan's central branch or the repository's target
 *   - `chat`: belongs to a chat's workspace, whose agents work on it directly
 * - central worktree: the checkout of a central branch, when it has one
 * - task worktree: the checkout of a task's branch. It is no central branch: its rounds and its merge stay in `task/`
 *
 * What the kinds share lives in this directory, what one kind alone knows (its records, events, messages) in `plan/`,
 * `wave/` and `workspace/`, which import this directory and are never imported by it.
 * - Shared code never branches on `kind`: a difference is a field of `CentralRules`, read from `central.rules`
 * - A `CentralBranch` is derived from the kind's own record on each use and never stored
 * - Code outside this directory imports from this file alone. The files behind it take only types from it, else their
 *   re-export at its end would close an import cycle
 */

export type CentralKind = "plan" | "wave" | "chat";

/** One central branch, whatever its kind. */
export interface CentralBranch {
  kind: CentralKind;
  /** The kind's own id: plan store, wave id, workspace id. */
  id: string;
  /** Primary checkout of the repository. */
  repo: string;
  branch: string;
  target: string;
  /** The central worktree's path; null when the branch has no checkout. */
  worktree: string | null;
  rules: CentralRules;
}

/** Every point in which the shared code treats the kinds differently. */
export interface CentralRules {
  /**
   * The central worktree a fork gets.
   * - `own-worktree` (plan): a worktree outside the pool; its landing runs there. Why not a pi-slot: no reason recorded
   * - `none` (wave): only its review and landing need a folder, and lease a pi-slot for that time
   * - `pinned-slot` (chat): a pi-slot, prepared as a lone task's is, and pinned, since it must outlive every process
   *   working in it until the release
   */
  checkout: "own-worktree" | "none" | "pinned-slot";
  /**
   * What a clean-up does with uncommitted changes in the central worktree.
   * - `refuse` (plan): the clean-up fails naming the worktree and leaves everything as it is, because the worktree's
   *   folder is deleted with it. Files git ignores do not count
   * - `none` (wave): it has no central worktree
   * - `commit` (chat): onto the branch first, so a release loses nothing; not after a landing, which took the work
   */
  openWorkAtCleanUp: "refuse" | "none" | "commit";
  /**
   * When a clean-up may delete the branch; any other branch stays, as it may hold work nobody merged.
   * - `held-by-target` (plan, chat): the target has every commit of it
   * - `held-by-target-or-landed` (wave): also once it landed, because the target gets its commits squashed into one; the
   *   commits themselves stay under the wave's ref
   */
  branchDeletableWhen: "held-by-target" | "held-by-target-or-landed";
  /**
   * Which source commits a sync may merge only with a passed proof (`targetGate`).
   * - `repository-target` (plan, wave): those of the branch a sync run starts at, mostly the repository's target. A
   *   central branch below it moves only by the factory's own merges, so its tip comes in without a proof
   * - `every-source` (chat): also those of another central branch it was opened on. No reason recorded. A run asks for
   *   the proof of its start branch alone, so it reaches such a branch only when it starts at the branch's own target: a
   *   workspace on a plan's central branch does not follow a run started at the plan's target
   */
  provenSources: "repository-target" | "every-source";
  /**
   * Where a sync merges the source, and so what a conflict leaves behind.
   * - `branch` (plan, wave): built without a worktree, then a guarded move of the branch, a fast-forward when it has no
   *   commits of its own: a wave has no worktree, and a plan's only follows the move. A conflict merges nothing and
   *   leaves no trace: the landing meets it again and has it resolved
   * - `worktree` (chat): a merge commit placed in the central worktree together with its uncommitted changes, because
   *   agents work there. A conflict with uncommitted changes leaves markers for the agent, and no further commit is
   *   merged while any remain; a conflict with the branch's own commits merges nothing
   */
  syncMergesIn: "branch" | "worktree";
  /**
   * What of the branch the target gets.
   * - `kept-commits` (plan): every commit, a moved target merged in: other repositories pin them, and each wave's commit
   *   stays one of the target's
   * - `squashed-branch` (wave): one commit for the branch's, which stay under the wave's ref: a wave is judged as a whole
   * - `committed-worktree` (chat): one commit of the central worktree with its uncommitted changes, which its agents need
   *   not commit
   *
   * A plan or wave with uncommitted changes in the landing's folder does not land: they are somebody else's.
   */
  landsAs: "kept-commits" | "squashed-branch" | "committed-worktree";
  /**
   * Which gates a landing passes in the merge queue, and so when the landed commit counts as green.
   * - `merge-gates` (plan, wave): the full suite, not again on the commit it passed on before. The landed commit is green
   *   at once, and what lands on the target is told of it
   * - `blocking-gates` (chat): those a lone task's merge must pass, since a user waits for the landing; the caller may skip
   *   them. The full run after the landing proves the commit and tells what lands on the target
   */
  landingGates: "merge-gates" | "blocking-gates";
  /** Whether the landing commit gets the module map rendered into it. Not a wave's, on any target: no reason recorded. */
  rendersMap: boolean;
  /**
   * On which targets a landing is followed by the push and `hooks.after_land`.
   * - `every-target` (plan): a plan lands on a repository's target, whichever branch that is
   * - `default-branch` (chat): its target may be another central branch or a side branch, which nobody deploys from
   * - `none` (wave): a plan's wave reaches a repository's target with its plan; for a wave of its own no reason recorded
   */
  publishesOn: "every-target" | "default-branch" | "none";
}

export const RULES: Record<CentralKind, CentralRules> = {
  plan: {
    checkout: "own-worktree",
    openWorkAtCleanUp: "refuse",
    branchDeletableWhen: "held-by-target",
    provenSources: "repository-target",
    syncMergesIn: "branch",
    landsAs: "kept-commits",
    landingGates: "merge-gates",
    rendersMap: true,
    publishesOn: "every-target",
  },
  wave: {
    checkout: "none",
    openWorkAtCleanUp: "none",
    branchDeletableWhen: "held-by-target-or-landed",
    provenSources: "repository-target",
    syncMergesIn: "branch",
    landsAs: "squashed-branch",
    landingGates: "merge-gates",
    rendersMap: false,
    publishesOn: "none",
  },
  chat: {
    checkout: "pinned-slot",
    openWorkAtCleanUp: "commit",
    branchDeletableWhen: "held-by-target",
    provenSources: "every-source",
    syncMergesIn: "worktree",
    landsAs: "committed-worktree",
    landingGates: "blocking-gates",
    rendersMap: true,
    publishesOn: "default-branch",
  },
};

export interface CentralSync {
  /** The central branch's tip after the sync; unchanged when nothing merged. */
  tip: string;
  /** Commits of the source that came in; 0 when up to date, not mergeable yet, conflicting or deferred. */
  merged: number;
  /** Paths the source conflicts on; empty when none. */
  conflicts: string[];
  /** Why nothing merged although the source is ahead; null otherwise. */
  deferred: "unproven" | "busy" | "checkout-reset" | null;
  /** Only with `checkout-reset`: the files of the checkout's uncommitted changes the move conflicts on, and its output. */
  refusedMove?: { files: string[]; output: string };
}

export { cleanUpCentral, detachOrphanedBranch, forkCentral, isHeldByTarget, removeLeftover } from "./fork.ts";
export { followLanding, landCentral } from "./land.ts";
export {
  failingLogPath,
  failingProof,
  findProof,
  proofKind,
  proofNeedsAttention,
  proofRests,
  proofsDir,
  proofsOf,
  proofsOfCommit,
  proofView,
  proveBranch,
  proveCentral,
  redProof,
  runProof,
  targetGate,
  type LandedCommits,
  type ProofState,
  type ProofView,
} from "./proof.ts";
export {
  affectedFiles,
  changedFiles,
  commitConflicts,
  markedFiles,
  syncCentral,
  syncDependents,
  syncMessage,
  syncMoveError,
  syncWorktree,
  targetMoved,
  tipOf,
  touchedFiles,
  type SyncHooks,
  type SyncRecords,
  type SyncRun,
} from "./sync.ts";

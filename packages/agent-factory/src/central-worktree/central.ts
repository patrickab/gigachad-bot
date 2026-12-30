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
 *   - `wave`: collects the wave's tasks; its target is its plan's central branch, without a plan the repository's target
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
  /** Beside the target. Empty for plans and chats. */
  sources: readonly CentralSource[];
}

/** Another branch whose code a central branch builds on. */
export interface CentralSource {
  /** The caller's id of it (a wave id); comes back in results. */
  id: string;
  /** What messages and merge commits call it. */
  label: string;
  /** A full git ref that resolves for as long as the source is listed. */
  ref: string;
}

export type SyncConflict = {
  /** The target, or the id of a source. */
  from: { kind: "target" } | { kind: "source"; id: string };
  /** The commit that did not merge. */
  commit: string;
  /** Sorted, never empty. */
  files: string[];
};

/** The targets a step of a landing is done on: every one, or only the repository's default branch. */
export type LandingTargets = "every-target" | "default-branch";

/**
 * Every point in which the shared code treats the kinds differently, each with its reason. What they share is tested once
 * per kind in `kinds.test.ts`.
 */
export interface CentralRules {
  /**
   * The central worktree a fork gets.
   * - `own-worktree` (plan): a worktree outside the pool; its landing runs there. No agent writes it. Not a pi-slot only
   *   because changing it gains nothing a user notices
   * - `none` (wave): only its tasks' worktrees are written, the branch moves by merges. Its review and landing lease a
   *   pi-slot for their time
   * - `pinned-slot` (chat): its agent writes there and needs installed packages, so a pi-slot prepared as a lone task's
   *   is, pinned since it must outlive every process working in it until the release
   */
  checkout: "own-worktree" | "none" | "pinned-slot";
  /**
   * What a clean-up does with uncommitted changes in the central worktree; follows from who writes there (`checkout`).
   * - `refuse` (plan): the clean-up fails naming the worktree and leaves everything as it is: nothing should write
   *   there, so unknown work is neither dropped with the folder nor committed. Files git ignores do not count
   * - `none` (wave): it has no central worktree
   * - `commit` (chat): onto the branch first, as it is its agent's work and must not be lost; after a landing that is
   *   what was edited while it ran
   */
  openWorkAtCleanUp: "refuse" | "none" | "commit";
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
   * - `clean-history` (plan, wave without a plan): one commit per goal and above them a merge commit of the target's former
   *   tip and the last of them, or that one commit alone without goals, as a wave has none (`cleanLandingCommits`). So the
   *   target's history shows no work in between. The factory's git takes the branch's own commits for merged all the same
   * - `merge-commit` (wave of a plan): a merge commit of the target's former tip and the branch's last commit, since the
   *   plan's branch is worked on by its real commits until it lands itself
   *
   *   Either is made also when no file differs, so the target's first-parent history shows one entry per landing. Agents,
   *   waves that build on the branch and other repositories hold its commits, so none is rewritten: a moved target is
   *   merged in, and who holds them merges the target without a conflict on them
   * - `committed-worktree` (chat): one commit of the central worktree with its uncommitted changes, which its agents need
   *   not commit
   *
   * A plan or wave with uncommitted changes in the landing's folder does not land: they are somebody else's.
   */
  landsAs: "clean-history" | "merge-commit" | "committed-worktree";
  /**
   * Which gates a landing passes in the merge queue and, merged with another host's landing, before its push, and so when the landed commit counts as green.
   * - `merge-gates` (plan, wave): the full suite, not again on the commit it passed on before. The landed commit is green
   *   at once, and what lands on the target is told of it
   * - `blocking-gates` (chat): `workspaceLandingGates`, without the full suite, since a user waits for the landing; the
   *   caller may skip them. The full run after the landing proves the commit and tells what lands on the target
   */
  landingGates: "merge-gates" | "blocking-gates";
  /**
   * On which targets the landing commit gets the module map rendered into it.
   * - `every-target` (plan): its target is always a repository branch its owner named
   * - `default-branch` (wave, chat): the target may be a plan's central branch, whose own landing renders once; pages
   *   rendered there would conflict with the target's at every sync
   */
  rendersMap: LandingTargets;
  /**
   * On which targets a landing is followed by the push and `hooks.after_land`.
   * - `every-target` (plan): its target is always a repository branch its owner named
   * - `default-branch` (wave, chat): the target may be a plan's central branch, which must never be pushed or deployed
   */
  publishesOn: LandingTargets;
}

/** The rules by kind; a wave of a plan has `PLAN_WAVE_RULES` instead. */
export const RULES: Record<CentralKind, CentralRules> = {
  plan: {
    checkout: "own-worktree",
    openWorkAtCleanUp: "refuse",
    syncMergesIn: "branch",
    landsAs: "clean-history",
    landingGates: "merge-gates",
    rendersMap: "every-target",
    publishesOn: "every-target",
  },
  wave: {
    checkout: "none",
    openWorkAtCleanUp: "none",
    syncMergesIn: "branch",
    landsAs: "clean-history",
    landingGates: "merge-gates",
    rendersMap: "default-branch",
    publishesOn: "default-branch",
  },
  chat: {
    checkout: "pinned-slot",
    openWorkAtCleanUp: "commit",
    syncMergesIn: "worktree",
    landsAs: "committed-worktree",
    landingGates: "blocking-gates",
    rendersMap: "default-branch",
    publishesOn: "default-branch",
  },
};

export const PLAN_WAVE_RULES: CentralRules = { ...RULES.wave, landsAs: "merge-commit" };

export interface CentralSync {
  /** The central branch's tip after the sync; unchanged when nothing merged. */
  tip: string;
  /** Commits of the source that came in; 0 when up to date, not mergeable yet, conflicting or deferred. */
  merged: number;
  /** One entry per target or source that did not merge; empty when none. */
  conflicts: SyncConflict[];
  /** Why nothing merged although the source is ahead; null otherwise. */
  deferred: "unproven" | "busy" | "checkout-reset" | null;
  /** Only with `checkout-reset`: the files of the checkout's uncommitted changes the move conflicts on, and its output. */
  refusedMove?: { files: string[]; output: string };
}

export { cleanUpCentral, detachOrphanedBranch, forkCentral, isHeldByTarget, removeLeftover } from "./fork.ts";
export { followLanding, isPublished, landCentral, publishLanding } from "./land.ts";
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
  recordedTargetGate,
  targetGate,
  type EndedProof,
  type LandedCommits,
  type ProofState,
  type ProofView,
} from "./proof.ts";
export {
  affectedFiles,
  changedFiles,
  commitConflicts,
  markedFiles,
  ownChangeBase,
  ownChangeBaseSince,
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

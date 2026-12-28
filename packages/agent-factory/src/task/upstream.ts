/**
 * A target branch and its upstream, which other hosts land on too: first come, first served.
 * - `bringUpstreamIn` moves the local branch to what the upstream holds. A merge does it before its gates and once more
 *   before it moves the target (`MergeInput.refreshTarget`), so a landing is tested on what other hosts landed
 * - Local commits the upstream lacks (a landing made offline, a commit by hand) are kept: both sides are merged. The
 *   branch moves to that merge only once the gates passed on it; a conflict or a failing gate needs a person
 * - A merge's `refreshTarget` never makes such a merge: its landing would wait for gates twice. The push after it does
 * - Lockfiles it brought in run `hooks.after_merge`, as a merge's own do; one that failed runs again at the next call
 * - A merge whose gates failed is not tested again until either side changes (`REFUSED_MERGE`): a host looks every few minutes
 * - A host that catches up does it through `upstream-runner.ts`. Whoever moved the target tells its dependents
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { moveBranch } from "merge-queue";
import { hookTimeoutMs, type FactoryConfig } from "../base/config.ts";
import { git, isAncestor, mergeCommit, nulList, primaryCheckout } from "../base/git.ts";
import { runCommand, timedOut } from "../base/run.ts";
import { ifMissing, short, writeAtomic } from "../base/util.ts";
import { withBorrowedFolder } from "../pool/borrowed-folder.ts";
import { runGates } from "./gates.ts";
import { isAfterMergeOwed, needsAfterMerge, runAfterMerge } from "./after-merge.ts";
import { requiredGates, type GateRequirement } from "./merge.ts";
import { saveDeadTaskWork } from "./prepare-branch.ts";

/** In the git common dir, the last merge whose gates failed: its files, the gates and what they said. */
const REFUSED_MERGE = "factory-upstream-refused.json";

export interface Upstream {
  remote: string;
  /** The branch's ref on the remote. */
  ref: string;
  /** The local ref that follows it, moved by a push too; empty when the remote's fetch settings map none. */
  trackingRef: string;
}

/** The upstream of `branch` in `repo`, null when it tracks none. */
export async function upstreamOf(repo: string, branch: string): Promise<Upstream | null> {
  const format = "--format=%(upstream:remotename)%00%(upstream:remoteref)%00%(upstream)";
  const [remote, ref, trackingRef] = (await git(runCommand, repo, ["for-each-ref", format, `refs/heads/${branch}`])).split("\0");
  return remote && ref ? { remote, ref, trackingRef } : null;
}

/** Where the local branch stands afterwards. */
export interface BroughtIn {
  tip: string;
  isMoved: boolean;
  /** `tip` holds what the upstream holds, also when the packages it needs did not install (`problem`). */
  holdsUpstream: boolean;
  problem: string | null;
}

/** Judges `commit`, the merge of a branch with its upstream's `theirs`: why the branch must not move to it, else null. */
export type MergeCheck = (commit: string, theirs: string) => Promise<string | null>;

/**
 * The check that runs the gates of `required` on the merge, in a borrowed folder: a change's measured against the upstream's
 * side, a full suite without a base. The merge they refused last is refused again without a run.
 */
export function gatesOnMerge(repo: string, config: FactoryConfig, required: GateRequirement): MergeCheck {
  const gates = requiredGates(required, config);
  const isFullSuite = required.kind === "full-suite";
  return async (commit, theirs) => {
    if (gates.length === 0) return null;
    // By its files: the same merge made again is another commit.
    const merge = JSON.stringify([await git(runCommand, repo, ["rev-parse", `${commit}^{tree}`]), required.kind, gates]);
    const refusedFile = join((await primaryCheckout(runCommand, repo)).gitDir, REFUSED_MERGE);
    const refused = JSON.parse(await ifMissing(readFile(refusedFile, "utf8"), "null")) as { merge: string; reason: string } | null;
    if (refused?.merge === merge) return `${refused.reason}\n(not tested again until either side changes; delete ${refusedFile} to test it again)`;
    const owner = { kind: "wave" as const, id: `merge-upstream-${short(commit)}` };
    const { failing, verdict } = await withBorrowedFolder({ repo, commit, owner, saveDeadHolderWork: saveDeadTaskWork }, (root) =>
      runGates(gates, {
        root,
        recordAs: { kind: isFullSuite ? "landing" : "task", wave: null, plan: null, task: null },
        exec: runCommand,
        cleanup: runCommand,
        ...(isFullSuite ? {} : { base: async () => theirs }),
        gatesQueue: config.gates,
        stop: () => false,
      }),
    );
    if (failing === null) return null;
    const reason = `another host landed first, and ${failing.argv.join(" ")} fails on both landings together: ${failing.outputTail}`;
    // A broken environment or a cut-off run says nothing about the merge.
    if (verdict === "failed" && !failing.killed && failing.exitCode !== null) await writeAtomic(refusedFile, JSON.stringify({ merge, reason }));
    return reason;
  };
}

/** Moves the tracking ref to what the remote holds; why the remote cannot be reached, else null. */
export async function fetchUpstream(repo: string, { remote, ref, trackingRef }: Upstream): Promise<string | null> {
  const fetched = await runCommand(["git", "fetch", "--quiet", remote, `+${ref}:${trackingRef}`], { cwd: repo, env: { GIT_TERMINAL_PROMPT: "0" }, timeoutMs: hookTimeoutMs() });
  return fetched.exitCode === 0 ? null : `${remote} cannot be reached: ${fetched.output.trim().split("\n").at(-1) ?? ""}`;
}

/**
 * Fetches the upstream of `branch` and brings it into the local branch. Without an upstream or with `push: false` it does nothing.
 * `check` judges a merge of both sides before the branch moves to it: the problem it answers leaves the branch as it was.
 */
export async function bringUpstreamIn(repo: string, branch: string, config: FactoryConfig, check: MergeCheck): Promise<BroughtIn> {
  const before = await git(runCommand, repo, ["rev-parse", `refs/heads/${branch}`]);
  const upstream = config.push ? await upstreamOf(repo, branch) : null;
  if (upstream === null || upstream.trackingRef === "") return { tip: before, isMoved: false, holdsUpstream: true, problem: null };
  const unmoved = (problem: string): BroughtIn => ({ tip: before, isMoved: false, holdsUpstream: false, problem });
  const unreachable = await fetchUpstream(repo, upstream);
  if (unreachable !== null) return unmoved(unreachable);

  const theirs = await git(runCommand, repo, ["rev-parse", upstream.trackingRef]);
  if (await isAncestor(runCommand, repo, theirs, before)) return { tip: before, isMoved: false, holdsUpstream: true, problem: await finishInstall(repo, config, false) };
  let commit: string | null = theirs;
  if (!(await isAncestor(runCommand, repo, before, theirs))) {
    const merged = await mergeCommit(runCommand, repo, before, theirs, `Merge ${upstream.remote}/${branch}`);
    if (merged.commit === null) return unmoved(`${branch} and ${upstream.remote}/${branch} conflict in ${merged.conflicts.join(", ")}: merge them by hand`);
    commit = merged.commit;
    const refusal = await check(commit, theirs);
    if (refusal !== null) return unmoved(refusal);
  }
  const moved = await moveBranch({ exec: runCommand, cleanup: runCommand, timedOut, cwd: repo, branch, commit, before, name: `${upstream.remote}/${branch}` });
  if (moved.kind !== "moved") return unmoved(`${branch} was not moved to ${upstream.remote}/${branch}: ${moved.output.trim()}`);

  if (moved.checkedOutIn === "primary") {
    const changed = nulList(await git(runCommand, repo, ["diff", "--name-only", "-z", before, commit]));
    return { tip: commit, isMoved: true, holdsUpstream: true, problem: await finishInstall(repo, config, needsAfterMerge(changed)) };
  }
  return { tip: commit, isMoved: true, holdsUpstream: true, problem: null };
}

/** Runs `hooks.after_merge` in the primary checkout when `isNeeded` or an earlier run did not finish; why it failed, else null. */
async function finishInstall(repo: string, config: FactoryConfig, isNeeded: boolean): Promise<string | null> {
  const checkout = await primaryCheckout(runCommand, repo);
  if (!isNeeded && !isAfterMergeOwed(checkout.gitDir)) return null;
  return (await runAfterMerge(runCommand, checkout, config)).failure;
}

/**
 * `MergeInput.refreshTarget` for a landing on `branch`: only fast-forwards it. A problem is logged only, the landing goes on
 * with the local branch.
 */
export function refreshTarget(repo: string, branch: string, config: FactoryConfig, log: (text: string) => void = console.error): () => Promise<void> {
  return async () => {
    const { problem } = await bringUpstreamIn(repo, branch, config, async () => `${branch} has commits its upstream lacks: the push merges both`);
    if (problem !== null) log(problem);
  };
}

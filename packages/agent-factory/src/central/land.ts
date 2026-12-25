/**
 * Lands a central branch on its target (contract central-branch), and does what follows a landing: tells what lands on
 * the target, pushes it and starts `hooks.after_land`.
 * - Consumes `mergeTask` of `task/merge.ts` (the merge), `task/land-hook.ts` (push, hook), `sync.ts` (the telling)
 * - Provides `landCentral` and `followLanding` to the plan, wave and workspace landings, `isPublished`
 * - `publishLanding` is that push and hook for every landing, a lone task's too (`task/ops.ts`)
 * - How a kind lands is read from its rules (`landsAs`, `landingGates`, `rendersMap`, `publishesOn`); what only the kind
 *   knows (its commit message, its changelog entries, whom it records the gates for) comes with the call
 * - A conflict, a failing gate and a refused move are answered as values, the target unmoved
 * - A published landing brings in what other hosts landed on the target (`refreshTarget`), so its gates see that too
 * - A kind records its landing between the two steps: the dependents may only hear of a commit that is recorded as landed
 * - Map notes are never checked here: a wave's tasks were at their own merges, a chat's agent has no map tools to
 *   refresh them
 */
import { defaultBranch } from "harness-bridge";
import type { MergeData } from "../answers.ts";
import type { FactoryConfig } from "../base/config.ts";
import { runCommand, type Exec } from "../base/run.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { errorText, FactoryError } from "../base/util.ts";
import type { CommitMessage } from "../task/commitmsg.ts";
import { blockingGates, type GateRecord } from "../task/gates.ts";
import { pushLanded, startLandHook, type PushOutcome } from "../task/land-hook.ts";
import type { ChangelogEntry, SquashLanding } from "../task/landing-commit.ts";
import { mergeTask, type GateRequirement, type MergeOutcome, type MergeResult, type WhatLands } from "../task/merge.ts";
import type { MergeIntentData } from "../task/state.ts";
import { refreshTarget } from "../task/upstream.ts";
import type { CentralBranch, LandingTargets } from "./central.ts";
import { targetMoved } from "./sync.ts";

/** What a kind supplies for one landing. */
export interface CentralLanding {
  /** The folder the landing runs in, the central branch checked out. Default: the central worktree. */
  root?: string;
  /** The commit the central branch was forked from, or its merge base with the target. */
  base: string;
  config: FactoryConfig;
  /** Whom the landing's gate runs are recorded for. */
  recordAs: GateRecord;
  /** The landing commit's message; required by `committed-worktree`. */
  message?: CommitMessage;
  /** The landing commit's message and the ref that keeps the squashed commits; required by `squashed-branch`. */
  squash?: SquashLanding;
  /** Changelog entries, oldest first; dropped unless the target is the repository's default branch. */
  changelog?: readonly ChangelogEntry[];
  /** Test files that prove the branch but do not stay: removed before the gates. */
  acceptanceTests?: readonly string[];
  /** The commit the merge gates passed on already: they do not run again on it. */
  provenCommit?: string | null;
  /** Lands at once, without gates or a turn in the merge queue; refused for `merge-gates`. */
  skipsGates?: boolean;
  /** Called right before each try to move the target, which waits for it: a resume can then tell whether it happened. */
  beforeMove?: (move: MergeIntentData) => void | Promise<void>;
  /** Called with why the map or changelog was not rendered or logged; the landing goes on. Default: logged. */
  renderFailed?: (reason: string) => void;
  /** Called with what the landing does next. */
  status?: (text: string) => void;
  /** Runs the commands a cancel may stop. */
  exec?: Exec;
  /** Runs the commands a cancel must not stop. */
  cleanup?: Exec;
  /** Ends the waits for the merge queue and for cores. */
  stop?: () => boolean;
}

/** How a landing ended: as a merge does (`MergeResult`), `merged` with the commit the target moved to. */
export interface LandingOutcome {
  gates: MergeOutcome["gates"];
  result: { kind: "merged"; merge: MergeData & { commit: string } } | Exclude<MergeResult, { kind: "merged" }>;
}

/** Lands `central` on its target. */
export async function landCentral(central: CentralBranch, landing: CentralLanding): Promise<LandingOutcome> {
  const { repo, branch, target, rules } = central;
  const root = landing.root ?? central.worktree;
  if (root === null) throw new Error(`${branch} has no central worktree: its landing needs a folder`);
  const { base, config, recordAs, changelog, acceptanceTests, beforeMove, status, stop } = landing;
  const renderFailed = landing.renderFailed ?? ((reason: string) => console.error(`${branch}: ${reason}`));
  const isMapRendered = await isAmong(rules.rendersMap, central);
  const outcome = await mergeTask({
    recordAs: { ...recordAs, taskId: null },
    exec: landing.exec ?? runCommand,
    cleanup: landing.cleanup ?? runCommand,
    root,
    round: 0,
    task: { title: `merge ${branch}`, request: "", settings: { branch: target, maxRounds: 1 }, branch, mainBranch: target, baseSha: base },
    config,
    lands: commitOptions(central, landing),
    gates: gateOptions(central, landing),
    intent: beforeMove ?? (() => undefined),
    status,
    stop,
    changelog,
    acceptanceTests,
    ...(isMapRendered ? { renderFailed } : {}),
    ...((await isPublished(central)) ? { refreshTarget: refreshTarget(repo, target, config, status) } : {}),
  });
  // `merged` always carries the landed commit; `MergeData` types it for every outcome.
  return outcome as LandingOutcome;
}

function commitOptions({ branch, rules }: CentralBranch, { message, squash }: CentralLanding): WhatLands {
  switch (rules.landsAs) {
    case "kept-commits":
      return { kind: "kept-commits" };
    case "squashed-branch":
      if (squash === undefined) throw new Error(`${branch} lands squashed: its landing needs \`squash\``);
      return { kind: "squashed-branch", squash };
    case "committed-worktree":
      if (message === undefined) throw new Error(`${branch} lands as one new commit: its landing needs \`message\``);
      return { kind: "committed-worktree", message, refusesStaleNotes: false };
  }
}

function gateOptions({ branch, rules }: CentralBranch, { config, provenCommit, skipsGates = false }: CentralLanding): GateRequirement {
  if (rules.landingGates === "merge-gates") {
    if (skipsGates) throw new Error(`${branch} never lands without its merge gates: no later run would prove the commit`);
    return { kind: "full-suite", provenCommit };
  }
  if (skipsGates) return { kind: "none" };
  // No earlier run of these gates counts.
  return { kind: "change", list: blockingGates(config), ownTests: false, roundGates: [] };
}

/** Whom the landing belongs to, for `hooks.after_land` and the notice of its end. */
export interface LandingFollowUp {
  config: FactoryConfig;
  env: RunnerEnv;
  /** The plan's store for a plan's landing. */
  plan?: string | null;
  /** The declaring session, told of the hook's end and of a refused push. */
  origin?: string | null;
  /** The landing ran no gates: neither does its merge with what another host landed meanwhile. */
  skipsGates?: boolean;
}

export interface Publication {
  /** What the push did; null when nothing was to be pushed. */
  push: PushOutcome | null;
  /** Why `hooks.after_land` did not start; null when it did or had nothing to do. */
  hookError: string | null;
}

/**
 * Pushes `commit`, landed on `target`, tells the target's dependents when the push brought another host's landing in,
 * and starts `hooks.after_land`. A hook that does not start is answered, not thrown: the push happened.
 */
export async function publishLanding(repo: string, target: string, commit: string, { config, env, plan = null, origin = null, skipsGates = false }: LandingFollowUp): Promise<Publication> {
  const push = await pushLanded(repo, target, commit, config, skipsGates ? [] : undefined);
  if (push?.isTargetMoved) await targetMoved(repo, target, env);
  try {
    await startLandHook({ repo, branch: target, commit, plan, origin, commands: config.hooks.after_land, pushError: push?.error ?? null }, env);
  } catch (error) {
    return { push, hookError: errorText(error) };
  }
  return { push, hookError: null };
}

/**
 * What follows the landing of `central` at `commit`, once the kind recorded it. Answers what the push did; null when
 * nothing was to be pushed. Throws when the hook does not start; the landing stands.
 */
export async function followLanding(central: CentralBranch, commit: string, followUp: LandingFollowUp): Promise<PushOutcome | null> {
  const { repo, branch, target, rules } = central;
  const { env } = followUp;
  if (rules.landingGates === "merge-gates") await targetMoved(repo, target, env);
  if (!(await isPublished(central))) return null;
  const { push, hookError } = await publishLanding(repo, target, commit, followUp);
  if (hookError !== null) {
    throw new FactoryError("failed", `${branch} landed on ${target} at ${commit} (${push?.line ?? "push: false"}), but hooks.after_land did not start: ${hookError}`);
  }
  return push;
}

/** Whether a landing of the central branch is followed by the push and `hooks.after_land` (`rules.publishesOn`). */
export async function isPublished(central: CentralBranch): Promise<boolean> {
  return isAmong(central.rules.publishesOn, central);
}

/** Whether the target of the central branch is one of `targets`. */
async function isAmong(targets: LandingTargets, { repo, target }: Pick<CentralBranch, "repo" | "target">): Promise<boolean> {
  return targets === "every-target" || (await defaultBranch(repo))?.branch === target;
}

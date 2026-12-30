/**
 * The rules every central branch follows, whatever its kind, each run against a plan, a wave and a chat in real git
 * repositories: fork, sync of one branch, the run of a moved target, landing, clean-up.
 * - A rule all kinds share is tested here and nowhere else; what one rule value or one kind's records add is tested in
 *   `fork.test.ts`, `sync.test.ts` and `land.test.ts`
 * - A rule in which the kinds differ per target or outcome is a table here, so its rows show the whole difference
 */
import { describe, expect, test } from "bun:test";
import { existsSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../actions/namespaces.ts";
import { lockFile, unlockFile } from "../base/lock.ts";
import { ifMissing } from "../base/util.ts";
import { landedCommits } from "../plan/sync-facts.ts";
import { expectError, factoryGit, git, until } from "../base/base-test-kit.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { landHooksDir } from "../task/land-hook.ts";
import { readWaveSyncs } from "../wave/wave-store.ts";
import { commit } from "../wave/wave-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { syncMovedTarget } from "../workspace/target-moved-runner.ts";
import { announceSession, workspaceOfRoot } from "../workspace/workspace-turns.ts";
import {
  branchExists,
  commitOnCentral,
  expectNothingLeft,
  FORK_BRANCH,
  forkOf,
  heldSlots,
  KINDS,
  landingOf,
  makeCentral,
  makeCentralWithWork,
  makeWaveOfPlan,
  makeWaveOfPlanWithWork,
  recordAsWaveMerge,
  recordedFork,
} from "./central-test-kit.ts";
import type { CentralBranch, CentralKind } from "./central.ts";
import { cleanUpCentral, forkCentral } from "./fork.ts";
import { followLanding, landCentral } from "./land.ts";
import { proofsOfCommit } from "./proof.ts";
import { syncCentral, syncDependents, type SyncHooks } from "./sync.ts";

const runners = useInProcessRunners();
useCoreFixture();

const tipOf = (repo: string, branch: string): string => git(repo, "rev-parse", branch);

describe("fork", () => {
  test.each(KINDS)("%s: the branch at the base, checked out in the worktree its rules give it", async (kind) => {
    const repo = makeRepo();

    const { worktree } = await recordedFork(forkOf(kind, repo));

    expect(tipOf(repo, FORK_BRANCH)).toBe(tipOf(repo, "main"));
    expect(worktree === null).toBe(kind === "wave");
    if (worktree !== null) expect(git(worktree, "branch", "--show-current")).toBe(FORK_BRANCH);
  });

  test.each(KINDS)("%s: a record that cannot be written leaves neither branch nor worktree", async (kind) => {
    const repo = makeRepo();
    let forked: CentralBranch | undefined;

    const failed = forkCentral(forkOf(kind, repo), async (central) => {
      forked = central;
      // The undo of a fork made in the same call is not held back by open files.
      if (central.worktree !== null) writeFileSync(join(central.worktree, "open.txt"), "open\n");
      throw new Error("the disk is full");
    });

    await expect(failed).rejects.toThrow("the disk is full");
    await expectNothingLeft(repo);
    if (kind === "plan") expect(existsSync(forked!.worktree!)).toBe(false);
  });

  test.each(KINDS)("%s: an existing branch is refused and stays, an unknown base is not found", async (kind) => {
    const repo = makeRepo();
    await expectError(recordedFork(forkOf(kind, repo, "missing")), "not_found");
    expect(branchExists(repo)).toBe(false);
    git(repo, "branch", FORK_BRANCH);

    await expectError(recordedFork(forkOf(kind, repo)), "refused");

    expect(branchExists(repo)).toBe(true);
  });
});

describe("sync of one branch", () => {
  test.each(KINDS)("a %s takes in its target's commit beside its own", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentral(kind, repo);
    const own = commitOnCentral(central, "own.txt", "own\n");
    const targetTip = commit(repo, "b.txt", "b\n", "feat: b");

    const sync = await syncCentral(central);

    const tip = tipOf(repo, central.branch);
    expect(sync).toEqual({ tip, merged: 1, conflicts: [], deferred: null });
    for (const held of [own, targetTip]) expect(git(repo, "merge-base", held, tip)).toBe(held);
  });

  test.each(KINDS)("a %s conflicting with its target answers the files, its own commits untouched", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentral(kind, repo);
    const own = commitOnCentral(central, "a.txt", "own\n");
    commit(repo, "a.txt", "target\n", "feat: a");

    const sync = await syncCentral(central);

    expect(sync).toEqual({ tip: own, merged: 0, conflicts: [{ from: { kind: "target" }, commit: tipOf(repo, "main"), files: ["a.txt"] }], deferred: null });
    expect(tipOf(repo, central.branch)).toBe(own);
  });
});

describe("the run of a moved target", () => {
  type OfEveryKind<Value> = Record<CentralKind, Value>;

  const EVERY_KIND: OfEveryKind<boolean> = { plan: true, wave: true, chat: true };
  const NO_KIND: OfEveryKind<boolean> = { plan: false, wave: false, chat: false };

  /** A new central branch a run finds: the plan is named by a wave, the chat's agent announces its turns and rests. */
  async function makeFollower(kind: CentralKind, repo: string, target: string): Promise<CentralBranch> {
    const central = await makeCentral(kind, repo, target);
    if (kind === "plan") await makeWaveOfPlan(central);
    if (kind === "chat") await announceSession((await workspaceOfRoot(central.worktree!))!);
    return central;
  }

  async function makeFollowers(repo: string, target = "main"): Promise<OfEveryKind<CentralBranch>> {
    return {
      plan: await makeFollower("plan", repo, target),
      wave: await makeFollower("wave", repo, target),
      chat: await makeFollower("chat", repo, target),
    };
  }

  const holdsCommit = ({ repo, branch }: CentralBranch, commitId: string): boolean =>
    Bun.spawnSync(["git", "merge-base", "--is-ancestor", commitId, `refs/heads/${branch}`], { cwd: repo }).exitCode === 0;

  /** Which of the followers hold `commitId`. */
  const reachedBy = ({ plan, wave, chat }: OfEveryKind<CentralBranch>, commitId: string): OfEveryKind<boolean> => ({
    plan: holdsCommit(plan, commitId),
    wave: holdsCommit(wave, commitId),
    chat: holdsCommit(chat, commitId),
  });

  test("reaches every kind on the moved branch and none on another", async () => {
    const repo = makeRepo();
    git(repo, "branch", "side");
    const onSide = await makeFollowers(repo, "side");
    const onMain = await makeFollowers(repo);
    git(repo, "checkout", "--quiet", "side");
    const moved = commit(repo, "b.txt", "b\n", "feat: b");

    await syncMovedTarget(repo, "side");

    expect(reachedBy(onSide, moved)).toEqual(EVERY_KIND);
    expect(reachedBy(onMain, moved)).toEqual(NO_KIND);
  }, 60_000);

  test("reaches every kind below a plan's branch too, with that branch's unproven tip", async () => {
    const repo = makeRepo();
    commit(repo, "factory.yaml", 'gates: []\nmerge_gates: [["false"]]\n', "chore: a gate that fails");
    const plan = await makeFollower("plan", repo, "main");
    const onPlan = await makeFollowers(repo, plan.branch);
    const planCommit = commitOnCentral(plan, "plan.txt", "plan\n");
    const landed = commit(repo, "b.txt", "b\n", "feat: b");
    await recordAsWaveMerge(repo, landed);

    await syncMovedTarget(repo, "main");

    expect(reachedBy(onPlan, landed)).toEqual(EVERY_KIND);
    expect(reachedBy(onPlan, planCommit)).toEqual(EVERY_KIND);
    expect(await proofsOfCommit(repo, tipOf(repo, plan.branch))).toEqual([]);
  }, 60_000);

  describe.each(["main", "a plan's branch"])("started at %s", (start) => {
    /** The branch the run starts at and a folder that has it checked out. */
    async function startBranch(repo: string): Promise<{ target: string; folder: string }> {
      if (start === "main") return { target: "main", folder: repo };
      const { branch, worktree } = await makeFollower("plan", repo, "main");
      return { target: branch, folder: worktree! };
    }

    test("a tip that is not green reaches no kind, neither while its proof runs nor once it failed", async () => {
      const repo = makeRepo();
      const { target, folder } = await startBranch(repo);
      const followers = await makeFollowers(repo, target);
      const red = commit(folder, "factory.yaml", 'gates: []\nmerge_gates: [["false"]]\n', "chore: a gate that fails");

      await syncMovedTarget(repo, target);
      expect(reachedBy(followers, red)).toEqual(NO_KIND);
      await until(async () => (await proofsOfCommit(repo, red))[0]?.state === "failing", 60_000);
      await syncMovedTarget(repo, target);

      expect(reachedBy(followers, red)).toEqual(NO_KIND);
      expect(await readWaveSyncs(followers.wave.id)).toEqual([]);
    }, 90_000);

    test("the passing proof of a tip brings it to every kind by itself", async () => {
      const repo = makeRepo();
      const { target, folder } = await startBranch(repo);
      const followers = await makeFollowers(repo, target);
      const green = commit(folder, "factory.yaml", 'gates: []\nmerge_gates: [["true"]]\n', "chore: a gate that passes");

      await syncMovedTarget(repo, target);

      await until(() => Bun.deepEquals(reachedBy(followers, green), EVERY_KIND), 60_000);
    }, 90_000);
  });

  test.each(KINDS)("a %s whose branch is gone holds back no other", async (kind) => {
    const repo = makeRepo();
    const broken = await makeFollower(kind, repo, "main");
    const others = await makeFollowers(repo);
    git(repo, "update-ref", "-d", `refs/heads/${broken.branch}`);
    const moved = commit(repo, "b.txt", "b\n", "feat: b");

    await syncMovedTarget(repo, "main");

    expect(reachedBy(others, moved)).toEqual(EVERY_KIND);
  }, 60_000);

  test("a move reported while another run holds the lock reaches every kind once that run ended, without a further move", async () => {
    const repo = makeRepo();
    const followers = await makeFollowers(repo);
    const moved = commit(repo, "b.txt", "b\n", "feat: b");
    const lock = join(repo, ".git", "factory-sync-main.lock");
    await lockFile(lock, "a sync of main runs");
    try {
      await callAction("workspaces.targetMoved", { repo, target: "main" });
      // A run that gave up at the held lock would end within this time.
      await Promise.race([runners.ended(), Bun.sleep(500)]);
      expect(reachedBy(followers, moved)).toEqual(NO_KIND);
    } finally {
      await unlockFile(lock);
    }
    await runners.ended();
    expect(reachedBy(followers, moved)).toEqual(EVERY_KIND);
  }, 60_000);

  test("a run that cannot list a kind's branches throws and leaves the lock free for the next one", async () => {
    const repo = makeRepo();
    const followers = await makeFollowers(repo);
    const moved = commit(repo, "b.txt", "b\n", "feat: b");
    const unlisted: SyncHooks = { openBranches: () => Promise.reject(new Error("no wave listed")) };
    await expect(syncDependents(repo, "main", process.env, { kinds: [unlisted], landed: landedCommits })).rejects.toThrow("no wave listed");

    await syncMovedTarget(repo, "main");

    expect(reachedBy(followers, moved)).toEqual(EVERY_KIND);
  }, 60_000);
});

describe("landing", () => {
  const AFTER_LAND_CONFIG = 'gates: []\nhooks:\n  after_land: [["true"]]\n';

  const landHookFiles = (): Promise<string[]> => ifMissing(Promise.resolve().then(() => readdirSync(landHooksDir())), []);
  const isMapRenderedOn = (repo: string, branch: string): boolean => git(repo, "ls-tree", "-r", "--name-only", branch).includes(".docs/");

  test.each(KINDS)("a %s conflicting with its target answers the files, the target unmoved", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentralWithWork(kind, repo);
    const landing = await landingOf(central);
    const targetTip = commit(repo, "b.txt", "main's b\n", "feat: b");

    const { result } = await landCentral(central, landing);

    expect(result).toMatchObject({ kind: "conflict", files: ["b.txt"] });
    expect(tipOf(repo, "main")).toBe(targetTip);
  });

  test.each(KINDS)("a %s whose gate fails answers the gate, the target unmoved", async (kind) => {
    const repo = makeRepo();
    const targetTip = commit(repo, "factory.yaml", 'gates: []\ntask_gates: [["false"]]\nmerge_gates: [["false"]]\n', "chore: gates that fail");
    const central = await makeCentralWithWork(kind, repo);

    const { result } = await landCentral(central, await landingOf(central));

    expect(result).toMatchObject({ kind: "gate_failed", run: { failing: { argv: ["false"] } } });
    expect(tipOf(repo, "main")).toBe(targetTip);
  });

  const waveOfPlan = async (repo: string): Promise<CentralBranch> => makeWaveOfPlanWithWork(await makeCentral("plan", repo));
  type LandingForm = { make: (repo: string) => Promise<CentralBranch>; isBranchShown: boolean; isBranchKnownToFactory: boolean };
  const landingForms: [name: string, LandingForm][] = [
    ["plan", { make: (repo) => makeCentralWithWork("plan", repo), isBranchShown: false, isBranchKnownToFactory: true }],
    ["wave without a plan", { make: (repo) => makeCentralWithWork("wave", repo), isBranchShown: false, isBranchKnownToFactory: true }],
    ["wave of a plan", { make: waveOfPlan, isBranchShown: true, isBranchKnownToFactory: true }],
    ["chat", { make: (repo) => makeCentralWithWork("chat", repo), isBranchShown: false, isBranchKnownToFactory: false }],
  ];
  test.each(landingForms)("a %s is one entry in its target's first-parent history: %j", async (_name, { make, isBranchShown, isBranchKnownToFactory }) => {
    const repo = makeRepo();
    const central = await make(repo);
    const { target } = central;
    const [before, tip] = [tipOf(repo, target), tipOf(repo, central.branch)];

    await landCentral(central, await landingOf(central));

    expect(git(repo, "rev-list", "--first-parent", "--count", `${before}..${target}`)).toBe("1");
    const parents = ["show", "-s", "--format=%P", target];
    expect(git(repo, ...parents)).toBe(isBranchShown ? `${before} ${tip}` : before);
    expect(factoryGit(repo, ...parents)).toBe(isBranchKnownToFactory ? `${before} ${tip}` : before);
  });

  const mapCases: [CentralKind, target: string, isRendered: boolean][] = [
    ["plan", "main", true],
    ["plan", "side", true],
    ["wave", "main", true],
    ["wave", "side", false],
    ["chat", "main", true],
    ["chat", "side", false],
  ];
  test.each(mapCases)("a %s landing on %s commits the module map: %p", async (kind, target, isRendered) => {
    const repo = makeRepo();
    git(repo, "branch", "side");
    const central = await makeCentralWithWork(kind, repo, target);

    await landCentral(central, await landingOf(central));

    expect(isMapRenderedOn(repo, target)).toBe(isRendered);
  });

  const publishingCases: [CentralKind, target: string, isPublished: boolean][] = [
    ["plan", "main", true],
    ["plan", "side", true],
    ["wave", "main", true],
    ["wave", "side", false],
    ["chat", "main", true],
    ["chat", "side", false],
  ];
  test.each(publishingCases)("a %s landed on %s is pushed and followed by hooks.after_land: %p", async (kind, target, isPublished) => {
    const repo = makeRepo();
    const landed = commit(repo, "factory.yaml", AFTER_LAND_CONFIG, "chore: a hook");
    git(repo, "branch", "side");
    const central = await makeCentralWithWork(kind, repo, target);
    const { config } = await landingOf(central);

    const push = await followLanding(central, landed, { config, env: process.env });

    if (isPublished) await until(async () => (await landHookFiles()).some((name) => name.endsWith(".exit")));
    expect((await landHookFiles()).some((name) => name.endsWith(".json"))).toBe(isPublished);
    expect(push !== null).toBe(isPublished);
  });

  test("a plan's wave landing on the plan's branch is neither rendered nor followed by hooks.after_land", async () => {
    const repo = makeRepo();
    commit(repo, "factory.yaml", AFTER_LAND_CONFIG, "chore: a hook");
    const plan = await makeCentral("plan", repo);
    const wave = await makeWaveOfPlanWithWork(plan);
    const landing = await landingOf(wave);

    const { result } = await landCentral(wave, landing);
    const landed = tipOf(repo, plan.branch);
    const push = await followLanding(wave, landed, { config: landing.config, env: process.env });

    expect(result).toMatchObject({ kind: "merged", merge: { commit: landed } });
    expect(isMapRenderedOn(repo, landed)).toBe(false);
    expect(push).toBeNull();
    expect(await landHookFiles()).toEqual([]);
  });
});

describe("clean-up", () => {
  test.each(KINDS)("%s: a branch the target holds goes with its worktree, and a second run finds nothing to do", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentral(kind, repo);

    expect(await cleanUpCentral(central)).toEqual({ tip: tipOf(repo, "main"), isBranchKept: false });
    await expectNothingLeft(repo, central.branch);
    expect(await cleanUpCentral(central)).toEqual({ tip: null, isBranchKept: false });
  });

  test.each(KINDS)("%s: a branch with commits the target lacks stays, however often it is cleaned up", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentral(kind, repo);
    const own = commitOnCentral(central, "own.txt", "own\n");

    for (const _run of ["first", "second"]) expect(await cleanUpCentral(central)).toEqual({ tip: own, isBranchKept: true });

    expect(tipOf(repo, central.branch)).toBe(own);
    expect(await heldSlots()).toBe(0);
  });

  test.each(KINDS)("%s: a branch whose target was deleted stays", async (kind) => {
    const repo = makeRepo();
    const central = { ...(await makeCentral(kind, repo)), target: "deleted" };

    expect((await cleanUpCentral(central)).isBranchKept).toBe(true);
  });

  const landedCases: [CentralKind, isBranchKept: boolean][] = [
    ["plan", true],
    ["wave", false],
    ["chat", true],
  ];
  test.each(landedCases)("%s: landed with commits the target lacks, the branch stays: %p", async (kind, isBranchKept) => {
    const repo = makeRepo();
    const central = await makeCentral(kind, repo);
    commitOnCentral(central, "own.txt", "own\n");

    expect((await cleanUpCentral(central, { isLanded: true })).isBranchKept).toBe(isBranchKept);

    expect(branchExists(repo, central.branch)).toBe(isBranchKept);
  });
});

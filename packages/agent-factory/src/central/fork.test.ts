/** Forks and clean-ups of central branches of every kind, on temp git repositories (`fork.ts`). */
import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { acquireSlot, lookPiSlots } from "../pool/pi-slots.ts";
import { expectError, git, makeRepo, setMachine, useCoreFixture } from "../task/core-test-kit.ts";
import { saveDeadTaskWork } from "../task/merge.ts";
import { commitOnCentral, KINDS, makeCentral } from "./central-test-kit.ts";
import { RULES, type CentralBranch, type CentralKind } from "./central.ts";
import { cleanUpCentral, forkCentral, removeLeftover, type CentralFork } from "./fork.ts";

useCoreFixture();

/** The branch of the forks made by hand (`forkOf`); one of `makeCentral` has a name of its own. */
const BRANCH = "collected";

const forkOf = (kind: CentralKind, repo: string, base: string | null = "refs/heads/main"): CentralFork => ({
  kind,
  id: `${kind}-1`,
  repo,
  branch: BRANCH,
  target: "main",
  base,
  rules: RULES[kind],
});

const branchExists = (repo: string, branch = BRANCH): boolean => git(repo, "branch", "--list", branch) !== "";
const tipOf = (repo: string, branch = BRANCH): string => git(repo, "rev-parse", branch);
const isCheckedOut = (repo: string, branch = BRANCH): boolean => git(repo, "worktree", "list", "--porcelain").includes(`branch refs/heads/${branch}`);
const heldSlots = async (): Promise<number> => (await lookPiSlots()).slots.filter(({ owner }) => owner !== null).length;

/** A commit the target lacks. */
const commitOwnWork = (central: CentralBranch): string => commitOnCentral(central, "own.txt", "own\n");

async function expectNothingLeft(repo: string, branch = BRANCH): Promise<void> {
  expect(branchExists(repo, branch)).toBe(false);
  expect(isCheckedOut(repo, branch)).toBe(false);
  expect(await heldSlots()).toBe(0);
}

describe("forkCentral", () => {
  test.each(KINDS)("%s: the branch at the base, checked out in the worktree its rules give it", async (kind) => {
    const repo = makeRepo();

    const { worktree } = await forkCentral(forkOf(kind, repo));

    expect(tipOf(repo)).toBe(git(repo, "rev-parse", "main"));
    expect(worktree === null).toBe(kind === "wave");
    if (worktree !== null) expect(git(worktree, "branch", "--show-current")).toBe(BRANCH);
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

  test("no free pi-slot is busy and leaves no branch", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo();
    const lease = await acquireSlot({ repo, checkout: { commit: "main" }, owner: { kind: "task", id: "t1" }, stop: () => false, saveDeadHolderWork: saveDeadTaskWork });

    await expectError(forkCentral(forkOf("chat", repo)), "busy");

    expect(branchExists(repo)).toBe(false);
    await lease!.release();
  });

  test.each(KINDS)("%s: an existing branch is refused and stays, an unknown base is not found", async (kind) => {
    const repo = makeRepo();
    await expectError(forkCentral(forkOf(kind, repo, "missing")), "not_found");
    expect(branchExists(repo)).toBe(false);
    git(repo, "branch", BRANCH);

    await expectError(forkCentral(forkOf(kind, repo)), "refused");

    expect(branchExists(repo)).toBe(true);
  });

  test("a branch gone on with keeps its commits, also when its record cannot be written", async () => {
    const repo = makeRepo();
    git(repo, "branch", BRANCH);
    const own = commitOwnWork({ ...forkOf("chat", repo), worktree: null });
    const goneOnWith = forkOf("chat", repo, null);

    await expect(forkCentral(goneOnWith, () => Promise.reject(new Error("the disk is full")))).rejects.toThrow("the disk is full");
    expect(tipOf(repo)).toBe(own);
    const { worktree } = await forkCentral(goneOnWith);

    expect(git(worktree!, "rev-parse", "HEAD")).toBe(own);
  });
});

describe("removeLeftover", () => {
  test("a leftover without own commits goes with its worktree, so the fork can be made again", async () => {
    const repo = makeRepo();
    const { worktree } = await forkCentral(forkOf("plan", repo));

    await removeLeftover({ ...forkOf("plan", repo), worktree: null });

    expect(existsSync(worktree!)).toBe(false);
    await forkCentral(forkOf("plan", repo));
  });

  test("a leftover with own commits is refused and keeps its worktree", async () => {
    const repo = makeRepo();
    const central = await forkCentral(forkOf("plan", repo));
    const own = commitOwnWork(central);

    await expectError(removeLeftover({ ...central, worktree: null }), "refused");

    expect(tipOf(repo)).toBe(own);
    expect(isCheckedOut(repo)).toBe(true);
  });

  test.each([
    { change: "an untracked file", file: "open.txt" },
    { change: "a changed tracked file", file: "factory.yaml" },
  ])("a leftover worktree with $change stays as it is, the refusal names its path", async ({ file }) => {
    const repo = makeRepo();
    const central = await forkCentral(forkOf("plan", repo));
    const worktree = central.worktree!;
    writeFileSync(join(worktree, file), "open\n");

    const refused = removeLeftover({ ...central, worktree: null });

    await expect(refused).rejects.toMatchObject({ code: "refused", message: expect.stringContaining(worktree) });
    expect(readFileSync(join(worktree, file), "utf8")).toBe("open\n");
    expect(git(worktree, "branch", "--show-current")).toBe(BRANCH);
  });

  test("ignored files hold back no removal, nor does a worktree whose folder is gone", async () => {
    const repo = makeRepo();
    writeFileSync(join(repo, ".git", "info", "exclude"), "cache.txt\n");
    const ignoring = await forkCentral(forkOf("plan", repo));
    writeFileSync(join(ignoring.worktree!, "cache.txt"), "cache\n");
    await removeLeftover(ignoring);
    await expectNothingLeft(repo);

    const gone = await forkCentral(forkOf("plan", repo));
    rmSync(gone.worktree!, { recursive: true });
    await removeLeftover(gone);
    await expectNothingLeft(repo);
  });
});

describe("cleanUpCentral", () => {
  test.each(KINDS)("%s: a branch the target holds goes with its worktree, and a second run finds nothing to do", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentral(kind, repo);

    expect(await cleanUpCentral(central)).toEqual({ tip: git(repo, "rev-parse", "main"), isBranchKept: false });
    await expectNothingLeft(repo, central.branch);
    expect(await cleanUpCentral(central)).toEqual({ tip: null, isBranchKept: false });
  });

  test.each(KINDS)("%s: a branch with commits the target lacks stays, however often it is cleaned up", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentral(kind, repo);
    const own = commitOwnWork(central);

    for (const _run of ["first", "second"]) expect(await cleanUpCentral(central)).toEqual({ tip: own, isBranchKept: true });

    expect(tipOf(repo, central.branch)).toBe(own);
    expect(await heldSlots()).toBe(0);
  });

  test("a branch whose target was deleted stays", async () => {
    const repo = makeRepo();
    const central = { ...(await makeCentral("wave", repo)), target: "deleted" };

    expect((await cleanUpCentral(central)).isBranchKept).toBe(true);
  });

  test.each([
    { kind: "wave", isBranchKept: false },
    { kind: "chat", isBranchKept: true },
  ] as const)("$kind: landed with commits the target lacks, the branch stays: $isBranchKept", async ({ kind, isBranchKept }) => {
    const repo = makeRepo();
    const central = await makeCentral(kind, repo);
    commitOwnWork(central);

    expect((await cleanUpCentral(central, { isLanded: true })).isBranchKept).toBe(isBranchKept);

    expect(branchExists(repo, central.branch)).toBe(isBranchKept);
  });

  test("a chat's open work is committed onto the branch; a second run leaves the freed slot's next files alone", async () => {
    const repo = makeRepo();
    const central = await makeCentral("chat", repo);
    writeFileSync(join(central.worktree!, "open.txt"), "open\n");

    const { tip, isBranchKept } = await cleanUpCentral(central, { openWorkMessage: "chore: open work" });

    expect(isBranchKept).toBe(true);
    expect(git(repo, "show", `${central.branch}:open.txt`)).toBe("open");
    expect(git(repo, "show", "-s", "--format=%s", central.branch)).toBe("chore: open work");
    writeFileSync(join(central.worktree!, "another-owner.txt"), "not ours\n");
    expect((await cleanUpCentral(central)).tip).toBe(tip);
  });

  test("a wave's branch checked out in the pi-slot of a dead runner is freed and deleted", async () => {
    const repo = makeRepo();
    const central = await makeCentral("wave", repo);
    const lease = (await acquireSlot({ repo, checkout: { commit: "main" }, owner: { kind: "wave", id: central.id }, stop: () => false, saveDeadHolderWork: saveDeadTaskWork }))!;
    await lease.release();
    git(lease.slot.dir, "checkout", "--quiet", central.branch);

    await cleanUpCentral(central);

    expect(branchExists(repo, central.branch)).toBe(false);
  });
});

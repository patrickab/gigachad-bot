/**
 * Forks and clean-ups of central branches (`fork.ts`) on temp git repositories: what one kind of checkout or open work adds.
 * The rules all kinds share are in `kinds.test.ts`.
 */
import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { acquireSlot } from "../pool/pi-slots.ts";
import { expectError, git } from "../base/base-test-kit.ts";
import { makeRepo, setMachine, useCoreFixture } from "../task/core-test-kit.ts";
import { saveDeadTaskWork } from "../task/prepare-branch.ts";
import { FactoryError } from "../base/util.ts";
import { branchExists, commitOnCentral, expectNothingLeft, FORK_BRANCH, forkOf, isCheckedOut, makeCentral, recordedFork } from "./central-test-kit.ts";
import type { CentralBranch } from "./central.ts";
import { cleanUpCentral, forkCentral, removeLeftover } from "./fork.ts";

useCoreFixture();

const tipOf = (repo: string): string => git(repo, "rev-parse", FORK_BRANCH);

/** A commit the target lacks. */
const commitOwnWork = (central: CentralBranch): string => commitOnCentral(central, "own.txt", "own\n");

describe("forkCentral", () => {
  test("the record step gets the branch with its worktree, and its answer is the fork's", async () => {
    const repo = makeRepo();

    const recorded = await forkCentral(forkOf("plan", repo), async ({ branch, worktree }) => ({ branch, checkedOut: git(worktree!, "branch", "--show-current") }));

    expect(recorded).toEqual({ branch: FORK_BRANCH, checkedOut: FORK_BRANCH });
  });

  test("no free pi-slot is busy and leaves no branch", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo();
    const lease = await acquireSlot({ repo, checkout: { commit: "main" }, owner: { kind: "task", id: "t1" }, stop: () => false, saveDeadHolderWork: saveDeadTaskWork });

    await expectError(recordedFork(forkOf("chat", repo)), "busy");

    expect(branchExists(repo)).toBe(false);
    await lease!.release();
  });

  test("a branch gone on with keeps its commits, also when its record cannot be written", async () => {
    const repo = makeRepo();
    git(repo, "branch", FORK_BRANCH);
    const own = commitOwnWork({ ...forkOf("chat", repo), worktree: null, sources: [] });
    const goneOnWith = forkOf("chat", repo, null);

    await expect(forkCentral(goneOnWith, () => Promise.reject(new Error("the disk is full")))).rejects.toThrow("the disk is full");
    expect(tipOf(repo)).toBe(own);
    const { worktree } = await recordedFork(goneOnWith);

    expect(git(worktree!, "rev-parse", "HEAD")).toBe(own);
  });

  test("a failed record step whose undo cannot delete the branch keeps the record's error and names the branch", async () => {
    const repo = makeRepo();
    const elsewhere = `${repo}-elsewhere`;

    const forked = forkCentral(forkOf("chat", repo), async () => {
      // git deletes no branch that a worktree has checked out.
      git(repo, "worktree", "add", "--force", elsewhere, FORK_BRANCH);
      throw new FactoryError("busy", "the disk is full");
    });

    await expect(forked).rejects.toMatchObject({ code: "busy", message: expect.stringMatching(new RegExp(`^the disk is full.*left over: .*${FORK_BRANCH}`)) });
    expect(branchExists(repo)).toBe(true);
  });
});

describe("removeLeftover", () => {
  test("a leftover without own commits goes with its worktree, so the fork can be made again", async () => {
    const repo = makeRepo();
    const { worktree } = await recordedFork(forkOf("plan", repo));

    await removeLeftover({ ...forkOf("plan", repo), worktree: null });

    expect(existsSync(worktree!)).toBe(false);
    await recordedFork(forkOf("plan", repo));
  });

  test("a leftover with own commits is refused and keeps its worktree", async () => {
    const repo = makeRepo();
    const central = await recordedFork(forkOf("plan", repo));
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
    const central = await recordedFork(forkOf("plan", repo));
    const worktree = central.worktree!;
    writeFileSync(join(worktree, file), "open\n");

    const refused = removeLeftover({ ...central, worktree: null });

    await expect(refused).rejects.toMatchObject({ code: "refused", message: expect.stringContaining(worktree) });
    expect(readFileSync(join(worktree, file), "utf8")).toBe("open\n");
    expect(git(worktree, "branch", "--show-current")).toBe(FORK_BRANCH);
  });

  test("ignored files hold back no removal, nor does a worktree whose folder is gone", async () => {
    const repo = makeRepo();
    writeFileSync(join(repo, ".git", "info", "exclude"), "cache.txt\n");
    const ignoring = await recordedFork(forkOf("plan", repo));
    writeFileSync(join(ignoring.worktree!, "cache.txt"), "cache\n");
    await removeLeftover(ignoring);
    await expectNothingLeft(repo);

    const gone = await recordedFork(forkOf("plan", repo));
    rmSync(gone.worktree!, { recursive: true });
    await removeLeftover(gone);
    await expectNothingLeft(repo);
  });
});

describe("cleanUpCentral", () => {
  test("a branch that is gone leaves the worktree of a branch below its name alone", async () => {
    const repo = makeRepo();
    const other = `${repo}-other`;
    git(repo, "worktree", "add", "--quiet", "-b", `${FORK_BRANCH}/other`, other);

    await cleanUpCentral({ ...forkOf("plan", repo), worktree: null, sources: [] });

    expect(git(other, "branch", "--show-current")).toBe(`${FORK_BRANCH}/other`);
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

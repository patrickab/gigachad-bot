import { describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { git, until } from "../base/base-test-kit.ts";
import { caseDir, folderStateDir, makeRepo, setMachine, useCoreFixture } from "../task/core-test-kit.ts";
import { runCommand } from "../base/run.ts";
import { releaseApps, serveApp } from "./app-claims.ts";
import { acquireSlot, lookPiSlots, pinnedSlot, pinSlot, unpinSlot, type PiSlot, type SlotLease, type SlotOwner } from "./pi-slots.ts";
import { detachOrphanedBranch } from "../central-worktree/central.ts";
import { writeTask } from "../task/tasks.ts";
import { saveDeadTaskWork } from "../task/prepare-branch.ts";
import { scoutSnapshotRef } from "../agents/scouts.ts";

useCoreFixture();

const never = (): boolean => false;

function commit(repo: string, file: string): string {
  writeFileSync(join(repo, file), file);
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", file);
  return git(repo, "rev-parse", "HEAD");
}

async function acquire(repo: string, owner: SlotOwner): Promise<SlotLease | null> {
  return await acquireSlot({ repo, checkout: { commit: git(repo, "rev-parse", "HEAD") }, owner, stop: never, saveDeadHolderWork: saveDeadTaskWork });
}

/** One look at the pool: null when the acquire would have to queue. */
async function acquireAtOnce(repo: string, owner: SlotOwner, child = false): Promise<SlotLease | null> {
  return await acquireSlot({ repo, checkout: { commit: git(repo, "rev-parse", "HEAD") }, owner, child, stop: () => true, saveDeadHolderWork: saveDeadTaskWork });
}

async function pin(repo: string, owner: SlotOwner): Promise<PiSlot | null> {
  return await pinSlot({ repo, checkout: { commit: git(repo, "rev-parse", "HEAD") }, owner, saveDeadHolderWork: saveDeadTaskWork });
}

const workspace: SlotOwner = { kind: "workspace", id: "ws1" };

/** Commits an app `main` to `repo`, whose pool command notes each action in `calls`. */
function declareApp(repo: string): void {
  writeFileSync(join(repo, "factory.yaml"), `app_slots: [sh, -c, 'echo "$0" >> calls; echo "{\\"url\\": \\"u\\"}"']\npreview:\n  apps:\n    main: {description: The app}\n`);
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "apps");
}

/** A task of `repo` whose process died holding a slot with the uncommitted `work.txt` in it: its branch. */
async function dieHoldingWork(repo: string): Promise<string> {
  const baseSha = git(repo, "rev-parse", "HEAD");
  const mainBranch = git(repo, "branch", "--show-current");
  const id = crypto.randomUUID();
  const branch = `task-${id}`;
  git(repo, "branch", branch);
  const sessionDir = join(caseDir, "sessions");
  mkdirSync(sessionDir, { recursive: true });
  const taskEntry = { type: "custom", customType: "factory-task", data: { branch, mainBranch, baseSha } };
  writeFileSync(join(sessionDir, `2026_${id}.jsonl`), `${JSON.stringify(taskEntry)}\n`);
  await writeTask({ id, repo, branch, title: "feat: dead", sessionId: id, sessionDir, createdAt: "2026-01-01T00:00:00.000Z", tag: "t", plan: null, wave: null, origin: null, start: "" });
  const script = join(caseDir, "hold-task.ts");
  writeFileSync(
    script,
    `import { writeFileSync } from "node:fs";\n` +
      `import { acquireSlot } from ${JSON.stringify(join(import.meta.dir, "pi-slots.ts"))};\n` +
      `import { saveDeadTaskWork } from ${JSON.stringify(join(import.meta.dir, "..", "task", "prepare-branch.ts"))};\n` +
      `const lease = await acquireSlot({ repo: ${JSON.stringify(repo)}, checkout: { branch: ${JSON.stringify(branch)} }, owner: { kind: "task", id: ${JSON.stringify(id)} }, stop: () => false, saveDeadHolderWork: saveDeadTaskWork });\n` +
      `writeFileSync(lease!.slot.dir + "/work.txt", "work");\n`,
  );
  expect(await Bun.spawn(["bun", script], { env: process.env }).exited).toBe(0);
  return branch;
}

describe("acquireSlot on temp git repositories", () => {
  test("a released slot of the repository is reused at the new commit", async () => {
    setMachine({ agentSlots: 2 });
    const repo = makeRepo(true, "a");
    commit(repo, "x");
    const first = (await acquire(repo, { kind: "task", id: "t1" }))!;
    await first.release();
    const commitY = commit(repo, "y");

    const second = (await acquire(repo, { kind: "wave", id: "w1" }))!;

    expect(second.slot).toEqual(first.slot);
    expect(git(second.slot.dir, "rev-parse", "HEAD")).toBe(commitY);
    const look = await lookPiSlots();
    expect(look.slots.map(({ slot, owner }) => ({ id: slot.id, owner }))).toEqual([{ id: first.slot.id, owner: { kind: "wave", id: "w1" } }]);
  });

  test("a freed slot goes to the task that queued first, before a later orchestrator", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo(true, "a");
    const holder = (await acquire(repo, { kind: "task", id: "t1" }))!;
    const order: string[] = [];
    const queue = async (owner: SlotOwner): Promise<void> => {
      const lease = (await acquire(repo, owner))!;
      order.push(owner.id);
      await lease.release();
    };
    const task = queue({ kind: "task", id: "t2" });
    await until(async () => (await lookPiSlots()).waiting.length === 1);
    const wave = queue({ kind: "wave", id: "w1" });
    await until(async () => (await lookPiSlots()).waiting.length === 2);

    await holder.release();
    await Promise.all([task, wave]);

    expect(order).toEqual(["t2", "w1"]);
  });

  test("a child gets a slot above the cap at once, removed again at its release", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo(true, "a");
    const holder = (await acquire(repo, { kind: "task", id: "t1" }))!;

    const child = (await acquireSlot({ repo, checkout: { commit: git(repo, "rev-parse", "HEAD") }, owner: { kind: "scout", id: "s1" }, child: true, stop: never, saveDeadHolderWork: saveDeadTaskWork }))!;

    expect(child.slot.id).not.toBe(holder.slot.id);
    const look = await lookPiSlots();
    expect(look.slots).toHaveLength(2);
    expect(look.waiting).toEqual([]);
    await child.release();
    expect((await lookPiSlots()).slots.map(({ slot }) => slot.id)).toEqual([holder.slot.id]);
    expect(existsSync(child.slot.dir)).toBe(false);
    await holder.release();
  });

  test("at the cap a free slot of another repository is evicted", async () => {
    setMachine({ agentSlots: 1 });
    const repoA = makeRepo(true, "a");
    const repoB = makeRepo(true, "b");
    const slotA = (await acquire(repoA, { kind: "task", id: "t1" }))!;
    await slotA.release();

    const slotB = (await acquire(repoB, { kind: "task", id: "t2" }))!;

    expect(existsSync(slotA.slot.dir)).toBe(false);
    expect(git(repoA, "worktree", "list")).not.toContain(slotA.slot.dir);
    expect((await lookPiSlots()).slots.map(({ slot }) => slot.repo)).toEqual([slotB.slot.repo]);
  });

  test("evicting a dead holder's slot frees the app claimed from its folder", async () => {
    setMachine({ agentSlots: 1 });
    const repoA = makeRepo(true, "a");
    const repoB = makeRepo(true, "b");
    declareApp(repoA);
    const slotA = (await acquire(repoA, { kind: "scout", id: "s1" }))!;
    await serveApp(runCommand, slotA.slot.dir, "claim", "main");
    // Its holder dies: the lease is gone, the owner still written.
    rmSync(join(folderStateDir(slotA.slot), "lease"));

    await acquire(repoB, { kind: "task", id: "t2" });

    expect(readFileSync(join(repoA, "calls"), "utf8").trim().split("\n")).toEqual(["claim", "release"]);
    expect(await releaseApps(runCommand, slotA.slot.dir)).toBe(false);
  });

  test("a slot released with unsaved work frees its app, and the next lease is handed its holder to save", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo(true, "a");
    declareApp(repo);
    const holder: SlotOwner = { kind: "task", id: "t1" };
    const lease = (await acquire(repo, holder))!;
    await serveApp(runCommand, lease.slot.dir, "claim", "main");

    await lease.releaseWithUnsavedWork();

    expect(readFileSync(join(repo, "calls"), "utf8").trim().split("\n")).toEqual(["claim", "release"]);
    const saved: SlotOwner[] = [];
    const saveDeadHolderWork = async (_slot: PiSlot, deadHolder: SlotOwner) => void saved.push(deadHolder);
    const next = (await acquireSlot({ repo, checkout: { commit: "HEAD" }, owner: { kind: "wave", id: "w1" }, stop: () => true, saveDeadHolderWork }))!;
    expect(next.slot).toEqual(lease.slot);
    expect(saved).toEqual([holder]);
    await next.release();
  });

  test("a child's slot above the cap is removed although its detach fails", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo(true, "a");
    const holder = (await acquire(repo, { kind: "task", id: "t1" }))!;
    const child = (await acquireSlot({ repo, checkout: { commit: git(repo, "rev-parse", "HEAD") }, owner: { kind: "scout", id: "s1" }, child: true, stop: never, saveDeadHolderWork: saveDeadTaskWork }))!;

    rmSync(child.slot.dir, { recursive: true, force: true });
    await expect(child.release()).rejects.toThrow();

    expect((await lookPiSlots()).slots.map(({ slot }) => slot.id)).toEqual([holder.slot.id]);
    await holder.release();
  });

  test("detachOrphanedBranch skips a registered slot whose folder is missing", async () => {
    setMachine({ agentSlots: 2 });
    const repo = makeRepo(true, "a");
    const lease = (await acquire(repo, { kind: "task", id: "t1" }))!;
    rmSync(lease.slot.dir, { recursive: true, force: true });

    await detachOrphanedBranch(repo, git(repo, "rev-parse", "--abbrev-ref", "HEAD"));
  });

  test("a pinned slot is neither leased, evicted nor removed by later acquires at the cap", async () => {
    setMachine({ agentSlots: 1 });
    const repoA = makeRepo(true, "a");
    const repoB = makeRepo(true, "b");
    const pinned = (await pin(repoA, workspace))!;
    writeFileSync(join(pinned.dir, "open-work.txt"), "work");

    expect(await acquireAtOnce(repoA, { kind: "task", id: "t1" })).toBeNull();
    expect(await acquireAtOnce(repoB, { kind: "task", id: "t2" })).toBeNull();
    const child = (await acquireAtOnce(repoA, { kind: "scout", id: "s1" }, true))!;
    await child.release();

    expect(child.slot.id).not.toBe(pinned.id);
    expect(await pinnedSlot(workspace)).toEqual(pinned);
    expect(existsSync(join(pinned.dir, "open-work.txt"))).toBe(true);
    expect((await lookPiSlots()).slots.map(({ slot, owner }) => ({ id: slot.id, owner }))).toEqual([{ id: pinned.id, owner: workspace }]);
  });

  test("an unreadable record of a pinned slot fails the acquire, naming it, and keeps the folder's work", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo(true, "a");
    const pinned = (await pin(repo, workspace))!;
    writeFileSync(join(pinned.dir, "open-work.txt"), "work");
    const record = join(folderStateDir(pinned), "slot.json");
    // A link to itself cannot be read, by root neither, yet a new record could replace it.
    rmSync(record);
    symlinkSync(record, record);

    const failure = await acquireAtOnce(repo, { kind: "task", id: "t1" }).then(() => "", String);

    expect(failure).toContain(record);
    expect(readFileSync(join(pinned.dir, "open-work.txt"), "utf8")).toBe("work");
  });

  test("a slot whose record is missing is no slot: the acquire takes its folder anew", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo(true, "a");
    const first = (await acquire(repo, { kind: "task", id: "t1" }))!;
    await first.release();
    rmSync(join(folderStateDir(first.slot), "slot.json"));

    const second = (await acquireAtOnce(repo, { kind: "task", id: "t2" }))!;

    expect(second.slot).toEqual(first.slot);
    await second.release();
  });

  test("pinSlot answers null when every slot within the cap is held or pinned", async () => {
    setMachine({ agentSlots: 2 });
    const repo = makeRepo(true, "a");
    await pin(repo, workspace);
    const holder = (await acquire(repo, { kind: "task", id: "t1" }))!;

    expect(await pin(repo, { kind: "workspace", id: "ws2" })).toBeNull();
    expect(await pinnedSlot({ kind: "workspace", id: "ws2" })).toBeNull();
    expect((await lookPiSlots()).slots).toHaveLength(2);
    await holder.release();
  });

  test("unpinSlot frees the slot for the next acquire and is a no-op without a pin", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo(true, "a");
    await unpinSlot(workspace);
    const pinned = (await pin(repo, workspace))!;

    await unpinSlot(workspace);
    await unpinSlot(workspace);

    expect(await pinnedSlot(workspace)).toBeNull();
    const lease = (await acquireAtOnce(repo, { kind: "task", id: "t1" }))!;
    expect(lease.slot).toEqual(pinned);
    await lease.release();
  });

  test("a slot pinned without an owner is leased again, also after that holder died", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo(true, "a");
    const { slot, release } = (await acquire(repo, { kind: "task", id: "t1" }))!;
    await release();
    const slotStateDir = folderStateDir(slot);
    const stateFile = join(slotStateDir, "slot.json");
    writeFileSync(stateFile, JSON.stringify({ ...JSON.parse(readFileSync(stateFile, "utf8")), owner: null, pinned: true }));

    const holder = await acquireAtOnce(repo, { kind: "scout", id: "s1" });
    expect(holder?.slot).toEqual(slot);
    // Its holder dies: the lease is gone, the owner still written.
    rmSync(join(slotStateDir, "lease"));

    const next = await acquireAtOnce(repo, { kind: "scout", id: "s2" });
    expect(next?.slot).toEqual(slot);
    await next!.release();
  });

  test("a dead task holder's work is committed on its branch before another owner gets the slot", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo(true, "a");
    const baseSha = git(repo, "rev-parse", "HEAD");
    const branch = await dieHoldingWork(repo);

    const lease = (await acquire(repo, { kind: "wave", id: "w1" }))!;

    expect(git(repo, "log", "-1", "--format=%s", branch)).toBe("chore: the task's work at rest");
    expect(git(repo, "show", `${branch}:work.txt`)).toBe("work");
    expect(git(lease.slot.dir, "status", "--porcelain")).toBe("");
    expect(git(lease.slot.dir, "rev-parse", "HEAD")).toBe(baseSha);
    await lease.release();
  });

  test("a dead task holder's work that cannot be saved stays in its folder until a later acquire commits it", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo(true, "a");
    const branch = await dieHoldingWork(repo);
    const { dir } = (await lookPiSlots()).slots[0]!.slot;
    const indexLock = join(git(dir, "rev-parse", "--absolute-git-dir"), "index.lock");
    writeFileSync(indexLock, "");

    const failure = await acquire(repo, { kind: "wave", id: "w1" }).then(() => "", String);

    expect(failure).toContain(dir);
    expect(failure).toContain("index.lock");
    expect(readFileSync(join(dir, "work.txt"), "utf8")).toBe("work");

    rmSync(indexLock);
    const lease = (await acquireAtOnce(repo, { kind: "wave", id: "w2" }))!;

    expect(lease.slot.dir).toBe(dir);
    expect(git(repo, "show", `${branch}:work.txt`)).toBe("work");
    await lease.release();
  });

  const unreadyCheckouts = {
    "mid merge, a conflict in it": (repo: string, dir: string) => {
      commit(repo, "conflict.txt");
      writeFileSync(join(dir, "conflict.txt"), "the task's");
      git(dir, "add", "conflict.txt");
      git(dir, "commit", "--quiet", "-m", "task's side");
      expect(() => git(dir, "merge", "--quiet", git(repo, "rev-parse", "HEAD"))).toThrow();
    },
    "on a detached HEAD with a commit of its own": (_repo: string, dir: string) => {
      git(dir, "checkout", "--quiet", "--detach");
      writeFileSync(join(dir, "conflict.txt"), "committed while detached");
      git(dir, "add", "conflict.txt");
      git(dir, "commit", "--quiet", "-m", "detached");
    },
    "on a detached HEAD that only a scout's snapshot holds": (repo: string, dir: string) => {
      git(dir, "checkout", "--quiet", "--detach");
      writeFileSync(join(dir, "conflict.txt"), "committed while detached");
      git(dir, "add", ".");
      git(dir, "commit", "--quiet", "-m", "detached");
      const snapshot = git(dir, "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "snapshot");
      git(repo, "update-ref", scoutSnapshotRef("s1"), snapshot);
    },
  };

  for (const [state, prepare] of Object.entries(unreadyCheckouts)) {
    test(`a dead task holder's work in a checkout ${state} is kept under a ref and the slot leased`, async () => {
      setMachine({ agentSlots: 1 });
      const repo = makeRepo(true, "a");
      await dieHoldingWork(repo);
      const { dir } = (await lookPiSlots()).slots[0]!.slot;
      prepare(repo, dir);
      const left = readFileSync(join(dir, "conflict.txt"), "utf8");

      const lease = (await acquireAtOnce(repo, { kind: "wave", id: "w1" }))!;

      const ref = git(repo, "for-each-ref", "--format=%(refname)", "refs/factory/tasks");
      expect(git(repo, "show", `${ref}:work.txt`)).toBe("work");
      expect(git(repo, "show", `${ref}:conflict.txt`)).toBe(left.trim());
      await lease.release();
    });
  }

  test("a dead task holder's work that cannot be kept either fails the acquire and stays in its folder", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo(true, "a");
    await dieHoldingWork(repo);
    const { dir } = (await lookPiSlots()).slots[0]!.slot;
    git(dir, "checkout", "--quiet", "--detach");
    // A ref of this name leaves no room for any ref below it.
    git(repo, "update-ref", "refs/factory", "HEAD");

    const failure = await acquire(repo, { kind: "wave", id: "w1" }).then(() => "", String);

    expect(failure).toContain(dir);
    expect(readFileSync(join(dir, "work.txt"), "utf8")).toBe("work");
  });

  test("a dead holder whose folder is missing does not fail the acquire", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo(true, "a");
    await dieHoldingWork(repo);
    rmSync((await lookPiSlots()).slots[0]!.slot.dir, { recursive: true, force: true });

    const lease = (await acquireAtOnce(repo, { kind: "wave", id: "w1" }))!;

    expect(existsSync(lease.slot.dir)).toBe(true);
    await lease.release();
  });
});

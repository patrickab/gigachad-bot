import { describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { git, until } from "../base/base-test-kit.ts";
import { folderStateDir, makeRepo, setMachine, useCoreFixture } from "../task/core-test-kit.ts";
import { acquireSlot, lookPiSlots, type SlotLease, type SlotOwner } from "./pi-slots.ts";
import { refreshSlotPackages } from "./pi-slots-folder.ts";
import { acquireReadingFolder, lookReadingFolders, readingFolderCap } from "./reading-folders.ts";

useCoreFixture();

const GIB = 2 ** 30;
const HOOK_MARKER = "hook-ran";
const never = (): boolean => false;
const wave: SlotOwner = { kind: "wave", id: "w1" };
const scout: SlotOwner = { kind: "scout", id: "s1" };

const headOf = (dir: string): string => git(dir, "rev-parse", "HEAD");

function commitFile(repo: string, file: string, content = file): string {
  writeFileSync(join(repo, file), content);
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", file);
  return headOf(repo);
}

async function lease(repo: string, options: { owner?: SlotOwner; commit?: string; prefer?: string; child?: boolean } = {}): Promise<SlotLease> {
  return (await acquireReadingFolder({ repo, commit: headOf(repo), owner: wave, stop: never, ...options }))!;
}

const folderIds = async (): Promise<string[]> => (await lookReadingFolders()).slots.map(({ slot }) => slot.id);

describe("acquireReadingFolder on temp git repositories", () => {
  test("a lease is a bare detached worktree at the asked commit", async () => {
    const repo = makeRepo();
    commitFile(repo, ".gitignore", ".venv\nnode_modules\n");
    const asked = commitFile(repo, "factory.yaml", `gates: []\nhooks:\n  after_create:\n    - [sh, -c, "touch ${HOOK_MARKER}"]\n`);
    commitFile(repo, "later.txt");
    mkdirSync(join(repo, "node_modules"));
    mkdirSync(join(repo, ".venv"));

    const { slot } = await lease(repo, { commit: asked });

    expect(headOf(slot.dir)).toBe(asked);
    expect(git(slot.dir, "branch", "--show-current")).toBe("");
    expect(git(slot.dir, "status", "--porcelain", "--ignored")).toBe("");
    expect(existsSync(join(git(slot.dir, "rev-parse", "--absolute-git-dir"), "pi-slot.packages.json"))).toBe(false);
    expect(await refreshSlotPackages(slot.dir)).toEqual([]);
    expect(existsSync(join(slot.dir, HOOK_MARKER))).toBe(false);
  });

  test("a lease links its dependencies, and the next one without any drops them", async () => {
    process.env.FACTORY_READING_FOLDERS = "1";
    const repo = makeRepo();
    const library = makeRepo(true, "library");
    const dependencies = { plan: "p", dependencies: [{ repo: library, commit: headOf(library) }] };

    const linked = (await acquireReadingFolder({ repo, commit: headOf(repo), dependencies, owner: wave, stop: never }))!;
    expect(existsSync(join(linked.slot.dir, ".deps", "library", "a.txt"))).toBe(true);
    await linked.release();

    const { slot } = await lease(repo);
    expect(existsSync(join(slot.dir, ".deps"))).toBe(false);
  });

  test("a freed folder is reused, the preferred one first, and holds only the next commit's files", async () => {
    process.env.FACTORY_READING_FOLDERS = "2";
    const repo = makeRepo();
    commitFile(repo, ".gitignore", "node_modules\n");
    const leases = [await lease(repo), await lease(repo)];
    for (const { slot } of leases) {
      mkdirSync(join(slot.dir, "node_modules"));
      writeFileSync(join(slot.dir, "node_modules", "left.js"), "left");
      writeFileSync(join(slot.dir, "a.txt"), "modified");
    }
    for (const { release } of leases) await release();
    const next = commitFile(repo, "next.txt");

    // Preferring each in turn: one of them is not the pool's own first choice
    for (const { slot } of leases) {
      const reused = await lease(repo, { prefer: slot.dir });
      expect(reused.slot).toEqual(slot);
      expect(headOf(slot.dir)).toBe(next);
      expect(git(slot.dir, "status", "--porcelain", "--ignored")).toBe("");
      await reused.release();
    }
  });

  test("a full pi-slot pool neither delays a reading folder nor sees it", async () => {
    setMachine({ agentSlots: 1 });
    const repo = makeRepo();
    const task: SlotOwner = { kind: "task", id: "t1" };
    await acquireSlot({ repo, checkout: { commit: headOf(repo) }, owner: task, stop: never, saveDeadHolderWork: async () => {} });
    const before = await lookPiSlots();

    const reading = await acquireReadingFolder({ repo, commit: headOf(repo), owner: wave, stop: () => true });

    expect(reading).not.toBeNull();
    expect(await lookPiSlots()).toEqual(before);
  });

  test("at the cap a later taker waits for a release", async () => {
    process.env.FACTORY_READING_FOLDERS = "1";
    const repo = makeRepo();
    const holder = await lease(repo);
    const queued = lease(repo, { owner: scout });
    await until(async () => (await lookReadingFolders()).waiting.length === 1);

    await holder.release();

    expect((await queued).slot).toEqual(holder.slot);
  });

  test("a taker whose stop turns true while it waits gets null", async () => {
    process.env.FACTORY_READING_FOLDERS = "1";
    const repo = makeRepo();
    await lease(repo);
    let isStopped = false;
    const queued = acquireReadingFolder({ repo, commit: headOf(repo), owner: scout, stop: () => isStopped });
    await until(async () => (await lookReadingFolders()).waiting.length === 1);

    isStopped = true;

    expect(await queued).toBeNull();
  });

  test("at the cap a free folder of another repository is evicted", async () => {
    process.env.FACTORY_READING_FOLDERS = "1";
    const evicted = await lease(makeRepo(true, "a"));
    await evicted.release();

    const { slot } = await lease(makeRepo(true, "b"));

    expect(existsSync(evicted.slot.dir)).toBe(false);
    expect(await folderIds()).toEqual([slot.id]);
  });

  test("a child at the cap gets a folder above it, removed at its release", async () => {
    process.env.FACTORY_READING_FOLDERS = "1";
    const repo = makeRepo();
    const holder = await lease(repo);

    const child = await lease(repo, { owner: scout, child: true });

    expect(await folderIds()).toHaveLength(2);
    await child.release();
    expect(await folderIds()).toEqual([holder.slot.id]);
    expect(existsSync(child.slot.dir)).toBe(false);
  });

  test("a folder whose holder died is leased again, what it left discarded", async () => {
    process.env.FACTORY_READING_FOLDERS = "1";
    const repo = makeRepo();
    const { slot } = await lease(repo);
    writeFileSync(join(slot.dir, "left.txt"), "left");
    // Its holder dies: the lease is gone, the owner still written.
    rmSync(join(folderStateDir(slot), "lease"));

    const next = await lease(repo, { owner: scout });

    expect(next.slot).toEqual(slot);
    expect(existsSync(join(slot.dir, "left.txt"))).toBe(false);
  });
});

test.each([
  { memoryBytes: 24 * GIB - 1, env: {}, expected: 4 },
  { memoryBytes: 24 * GIB, env: {}, expected: 20 },
  { memoryBytes: 48 * GIB - 1, env: {}, expected: 20 },
  { memoryBytes: 48 * GIB, env: {}, expected: 60 },
  { memoryBytes: 48 * GIB, env: { FACTORY_READING_FOLDERS: "3" }, expected: 3 },
  { memoryBytes: 48 * GIB, env: { FACTORY_READING_FOLDERS: "0" }, expected: 60 },
  { memoryBytes: 48 * GIB, env: { FACTORY_READING_FOLDERS: "-2" }, expected: 60 },
  { memoryBytes: 48 * GIB, env: { FACTORY_READING_FOLDERS: "1.5" }, expected: 60 },
])("readingFolderCap with $memoryBytes bytes and $env is $expected", ({ memoryBytes, env, expected }) => {
  expect(readingFolderCap(env, memoryBytes)).toBe(expected);
});

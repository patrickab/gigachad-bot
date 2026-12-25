/** The scout's runner (`scout-runner.ts`): its brief, a run end to end in a reading folder, whom a scout is attributed to, and the report's MEMORY section. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdirSync, readdirSync, readFileSync, readlinkSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { caseDir, fakeRecord, git, ID_1, ID_2, makeRepo, until, useCoreFixture } from "../task/core-test-kit.ts";
import { startIdleScouts } from "./scout-test-kit.ts";
import { acquireSlot, lookPiSlots } from "../pool/pi-slots.ts";
import { acquireReadingFolder, lookReadingFolders } from "../pool/reading-folders.ts";
import { callAction } from "../core.ts";
import { saveDeadTaskWork } from "../task/prepare-branch.ts";
import { writeTask } from "../task/tasks.ts";
import { cancelScout, scoutDir, scoutDirs, scoutSnapshotRef, startScout, waitForScout, type ScoutDeclaration, type ScoutView } from "./scouts.ts";

// Registered before the fixture's hooks, so it runs while the case's agent dir is still set: every scout of the case ends.
let startRealScouts = () => {};
afterEach(async () => {
  startRealScouts();
  for (const dir of await scoutDirs()) await cancelScout(dir);
});
useCoreFixture();

beforeEach(() => {
  Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores") });
});

function declarationIn(repo: string): ScoutDeclaration {
  return {
    id: "s1",
    caller: { kind: "session", id: "x" },
    repo,
    cwd: repo,
    concern: "CONCERN",
    questions: ["QUESTION"],
    mapStore: basename(repo),
    plan: null,
    writes: [],
    length: "normal",
    commit: git(repo, "rev-parse", "HEAD"),
    agent: { tier: "small", model: "a/m", thinking: null },
    createdAt: "2000-01-01T00:00:00Z",
  } as ScoutDeclaration;
}

/** The folder that the session of the scout `id` of `caller` ran in. */
function scoutFolder({ caller, id }: Pick<ScoutDeclaration, "caller" | "id">): string {
  const sessionDir = join(scoutDir(caller, id), "session");
  const sessionFile = readdirSync(sessionDir).find((name) => name.endsWith(".jsonl"))!;
  const header = JSON.parse(readFileSync(join(sessionDir, sessionFile), "utf8").split("\n", 1)[0]) as { cwd: string };
  return readlinkSync(header.cwd);
}

test("a scout run end to end through startScout with the host's fake pi; its report has no MEMORY section when it wrote nothing", async () => {
  const repo = makeRepo();
  const declaration = { ...declarationIn(repo), id: crypto.randomUUID() };
  process.env.FAKE_SCOUT = JSON.stringify({ report: "RESULT\nthe answer" });
  writeFileSync(join(repo, "later.txt"), "later\n");
  git(repo, "add", "later.txt");
  git(repo, "commit", "-qm", "later");

  git(repo, "update-ref", scoutSnapshotRef(declaration.id), declaration.commit);
  const dir = await startScout(declaration);
  const { scout } = await waitForScout(dir);

  expect(scout).toMatchObject({ state: "done" });
  expect(scout.usage?.cost).toBeGreaterThan(0);
  expect(readFileSync(join(dir, "report.md"), "utf8")).toBe("RESULT\nthe answer\n");
  const slotDir = scoutFolder(declaration);
  const { slots } = await lookReadingFolders();
  expect(slots.find(({ slot }) => slot.dir === slotDir)).toBeDefined();
  expect(git(slotDir, "rev-parse", "HEAD")).toBe(declaration.commit);
  await until(() => git(repo, "for-each-ref", "refs/factory/scouts") === "");
  expect(slots.filter(({ owner }) => owner?.kind === "scout")).toEqual([]);
  expect((await lookPiSlots()).slots).toEqual([]);
});

test("a scout is its caller's, found in a reading folder or a coder's pi-slot", async () => {
  startRealScouts = startIdleScouts();
  const repo = makeRepo();
  await writeTask({ ...fakeRecord(ID_2, repo), wave: ID_1 });
  const commit = git(repo, "rev-parse", "HEAD");
  const wave = { kind: "wave" as const, id: ID_1 };
  const coder = { kind: "task" as const, id: ID_2 };
  const readerLease = (await acquireReadingFolder({ repo, commit, owner: wave, stop: () => false }))!;
  const coderLease = (await acquireSlot({ repo, checkout: { commit }, owner: coder, stop: () => false, saveDeadHolderWork: saveDeadTaskWork }))!;
  try {
    for (const { cwd, caller } of [{ cwd: readerLease.slot.dir, caller: wave }, { cwd: coderLease.slot.dir, caller: coder }]) {
      const request = { concern: `asked by a ${caller.kind}`, writes: ["src"] };
      const { scout } = (await callAction("scouts.start", request, { cwd, origin: "session-1" })) as { scout: ScoutView };
      expect(scout.caller).toEqual(caller);
    }
  } finally {
    await readerLease.release();
    await coderLease.release();
  }
});

test("a done scout's report ends with a MEMORY section of its written log", async () => {
  const repo = makeRepo();
  mkdirSync(join(repo, "sub"));
  writeFileSync(join(repo, "sub", "b.txt"), "b\n");
  git(repo, "add", "sub");
  git(repo, "commit", "-qm", "sub");
  const declaration = { ...declarationIn(repo), id: crypto.randomUUID(), writes: ["", "sub"], commit: git(repo, "rev-parse", "HEAD") };
  const writes = [
    { directory: "", summary: "ROOT-OVERVIEW", description: "ROOT-OVERVIEW" },
    { directory: "sub", summary: "SUB-OVERVIEW", description: "SUB-OVERVIEW" },
  ];
  process.env.FAKE_SCOUT = JSON.stringify({ writes, report: "RESULT\nthe answer" });
  git(repo, "update-ref", scoutSnapshotRef(declaration.id), declaration.commit);
  const dir = await startScout(declaration);
  expect((await waitForScout(dir)).scout).toMatchObject({ state: "done" });

  const report = readFileSync(join(dir, "report.md"), "utf8");
  expect(report.trimEnd().endsWith("MEMORY\n- (the root)\n- sub")).toBe(true);
});

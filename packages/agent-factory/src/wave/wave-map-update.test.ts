/** The map update of a wave in review (`wave-map-update.ts`) over real git repos and a real map store; its scouts start as idle ones. */
import { afterEach, beforeEach, expect, mock, spyOn, test } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readDirectories, readNote, writeNote, writeOverview, type Author } from "memory-store/repo-map";
import { startIdleScouts } from "../agents/scout-test-kit.ts";
import { cancelScout, planScouts, readScout, recordScoutState, SCOUT_LIMIT, scoutDirs, scoutJob, sendScout } from "../agents/scouts.ts";
import { git, until } from "../base/base-test-kit.ts";
import { NO_USAGE } from "../base/util.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import * as mapGapsModule from "../task/map-gaps.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { scoutsSection } from "./orchestrator.ts";
import { recordWaveKept } from "./wave-kept.ts";
import { updateWaveMap } from "./wave-map-update.ts";
import { settleJobs } from "./wave-process.ts";
import { runWave, startMapUpdate } from "./wave-runner.ts";
import { appendWaveEvent, createWave, readWave } from "./wave-store.ts";
import { BRANCH, commit, declaration, REVIEWER } from "./wave-test-kit.ts";
import { lookWave } from "./wave-views.ts";

const STORE = "repo";
const PLAN = "repo/one";
const AUTHOR: Author = { role: "scout", id: "earlier" };

// Registered before the fixture's hooks, so it runs while the case's home is still set.
afterEach(async () => {
  for (const dir of await scoutDirs()) await cancelScout(dir);
});
useInProcessRunners();
useCoreFixture();
let startRealScouts = () => {};
beforeEach(() => (startRealScouts = startIdleScouts()));
afterEach(() => {
  startRealScouts();
  mock.restore();
});

const sourcePath = (index: number) => `src/file-${String(index).padStart(3, "0")}.ts`;

/** A repo whose `src` has an overview and a note per file, `fileCount` of them. */
async function mappedRepo(fileCount: number): Promise<string> {
  const repo = makeRepo();
  mkdirSync(join(repo, "src"));
  const paths = Array.from({ length: fileCount }, (_, index) => sourcePath(index));
  for (const path of paths) writeFileSync(join(repo, path), `/** Source. */\nexport const name = "${path}";\n`);
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "sources");
  for (const path of paths) {
    const { contentHash } = await readNote(repo, path, { store: STORE });
    await writeNote({ store: STORE, repositoryDir: repo, path, contentHash: contentHash!, author: AUTHOR, summary: `Note of ${path}.`, description: "", consumes: [], provides: [] });
  }
  await writeOverview({ store: STORE, repositoryDir: repo, directory: "src", base: null, author: AUTHOR, parts: { summary: "The sources." } });
  return repo;
}

/** A wave in review, approved at its tip: its change gives each file of `changedPaths` another header, which makes its note and its directory's overview stale. */
async function reviewingWave(repo: string, changedPaths: string[]): Promise<string> {
  const id = crypto.randomUUID();
  const base = git(repo, "rev-parse", "main");
  await createWave(declaration(id, { repo, plan: PLAN, title: "feat: Wave one", base, origin: null }));
  git(repo, "checkout", "--quiet", "-b", BRANCH);
  for (const path of changedPaths) writeFileSync(join(repo, path), "/** Changed source. */\n");
  commit(repo, "change.txt", "x\n", "feat: change");
  git(repo, "checkout", "--quiet", "main");
  await appendWaveEvent(id, { kind: "stage", stage: "reviewing", reason: null });
  await appendWaveEvent(id, { kind: "review", round: 1, commit: git(repo, "rev-parse", BRANCH), sessionId: null, agent: REVIEWER, verdict: "approved", status: "ok", findings: [], usage: NO_USAGE, wallMs: 0 });
  return id;
}

async function update(id: string): Promise<string[]> {
  const logged: string[] = [];
  await updateWaveMap((await readWave(id)).fold, [], (text) => logged.push(text));
  return logged;
}

const scouts = async () => Promise.all((await scoutDirs()).map(async (dir) => ({ dir, ...(await readScout(dir)) })));
const stateOf = async (dir: string) => (await readScout(dir)).fold.state;

/** A scout the wave's orchestrator sent. */
async function orchestratorScout(id: string, repo: string): Promise<string> {
  const { dir } = await sendScout({ type: "scout", task: "how a works", params: {}, caller: { kind: "wave", id }, plan: PLAN, repo, waveOverrides: null, dir: repo });
  return dir;
}

test("the stale pages of a wave's own change belong to exactly one scout each, all at the wave's tip and fewer than a caller may run", async () => {
  const repo = await mappedRepo(60);
  const changed = Array.from({ length: 55 }, (_, index) => sourcePath(index));
  const id = await reviewingWave(repo, changed);
  await update(id);

  const sent = await scouts();
  const ownedPages = sent.flatMap(({ declaration: { concern } }) => [...concern.matchAll(/^- (src\S*)$/gm)].map(([, page]) => page));
  expect(ownedPages.sort()).toEqual(["src", ...changed]);
  expect(sent.flatMap(({ declaration: { params: { writes } } }) => writes)).toEqual(["src"]);
  expect(new Set(sent.map(({ declaration }) => declaration.commit))).toEqual(new Set([git(repo, "rev-parse", BRANCH)]));
  expect(sent.length).toBeGreaterThan(1);
  expect(sent.length).toBeLessThan(SCOUT_LIMIT);
});

test("all overviews go to one scout, which may also write those above them", async () => {
  const repo = await mappedRepo(30);
  await writeOverview({ store: STORE, repositoryDir: repo, directory: "", base: null, author: AUTHOR, parts: { summary: "The repository." } });
  const id = await reviewingWave(repo, Array.from({ length: 30 }, (_, index) => sourcePath(index)));
  await update(id);
  const writes = (await scouts()).map(({ declaration }) => declaration.params.writes);
  expect(writes.filter((directories) => directories.length > 0).map((directories) => directories.toSorted())).toEqual([["", "src"]]);
  expect(writes).toHaveLength(2);
});

/** Another branch gives `path` other content and writes its note and `src`'s overview for it. */
async function writePagesForOtherCode(repo: string, path: string): Promise<void> {
  git(repo, "checkout", "--quiet", "-b", "other");
  commit(repo, path, "/** Source of another branch. */\n", "feat: other");
  const { contentHash, note } = await readNote(repo, path, { store: STORE });
  await writeNote({ store: STORE, repositoryDir: repo, path, contentHash: contentHash!, author: AUTHOR, summary: "Note for other code.", description: "", consumes: [], provides: [] });
  const { directories } = await readDirectories(repo, { store: STORE, commit: git(repo, "rev-parse", "HEAD") });
  const base = directories.find((directory) => directory.path === "src")!.overview!.version;
  await writeOverview({ store: STORE, repositoryDir: repo, directory: "src", base, author: AUTHOR, parts: { summary: "The sources of other code." } });
  git(repo, "checkout", "--quiet", "main");
}

test("a stale page whose text was written for other code than the wave started from is marked for its scout", async () => {
  const repo = await mappedRepo(2);
  await writePagesForOtherCode(repo, sourcePath(1));
  const id = await reviewingWave(repo, [sourcePath(0), sourcePath(1)]);
  await update(id);
  const [{ declaration }] = await scouts();
  const listedPages = [...declaration.concern.matchAll(/^- (src.*)$/gm)].map(([, page]) => page);
  expect(listedPages).toEqual([sourcePath(0), `${sourcePath(1)} (other code)`, "src (other code)"]);
});

test("a wave whose change leaves no page stale sends no scout", async () => {
  const id = await reviewingWave(await mappedRepo(1), []);
  expect(await update(id)).toEqual([]);
  expect(await scoutDirs()).toEqual([]);
});

test("an update running for the same tip is not started again, one for an older tip is replaced", async () => {
  const repo = await mappedRepo(1);
  const id = await reviewingWave(repo, [sourcePath(0)]);
  await update(id);
  await update(id);
  const [first, ...others] = await scoutDirs();
  expect(others).toEqual([]);

  git(repo, "checkout", "--quiet", BRANCH);
  const tip = commit(repo, "fix.txt", "fix\n", "fix: the review's finding");
  git(repo, "checkout", "--quiet", "main");
  await update(id);
  const running = (await scouts()).filter(({ fold }) => fold.state === "queued");
  expect(await stateOf(first)).toBe("cancelled");
  expect(running.map(({ declaration }) => declaration.commit)).toEqual([tip]);
});

/** The attempts to find stale pages: each fails, as with a map store that does not read. */
const breakMapStore = () => spyOn(mapGapsModule, "staleMapPages").mockRejectedValue(new Error("the map store does not read"));
const breakScoutRunner = () => void (scoutJob.runner = "/missing/scout-runner.ts");

test.each([
  { failure: "map store does not read", breakUpdate: breakMapStore, scoutCount: 0 },
  { failure: "scout dies at its start", breakUpdate: breakScoutRunner, scoutCount: 1 },
])("a reviewing wave whose $failure lands all the same", async ({ breakUpdate, scoutCount }) => {
  const repo = await mappedRepo(1);
  const id = await reviewingWave(repo, [sourcePath(0)]);
  breakUpdate();
  await runWave(id);
  const { fold, events } = await readWave(id);
  expect(fold.stage).toBe("merged");
  expect(events.filter((event) => event.kind === "note")).toEqual([]);
  expect(await scoutDirs()).toHaveLength(scoutCount);
}, 30_000);

test("an update asked for while a failing one runs follows it", async () => {
  const id = await reviewingWave(await mappedRepo(1), [sourcePath(0)]);
  const { fold } = await readWave(id);
  spyOn(mapGapsModule, "staleMapPages").mockRejectedValueOnce(new Error("the map store does not read"));
  startMapUpdate(fold, []);
  startMapUpdate(fold, []);
  await settleJobs();
  expect(await scoutDirs()).toHaveLength(1);
});

test("a merged wave's update goes on after its kept record, its other scouts are cancelled and it shows as final", async () => {
  const repo = await mappedRepo(1);
  const id = await reviewingWave(repo, [sourcePath(0)]);
  await update(id);
  const [updateDir] = await scoutDirs();
  await recordScoutState(updateDir, "running");
  const orchestratorDir = await orchestratorScout(id, repo);

  await appendWaveEvent(id, { kind: "stage", stage: "merged", reason: null });
  await recordWaveKept(id);
  expect([await stateOf(updateDir), await stateOf(orchestratorDir)]).toEqual(["running", "cancelled"]);
  const { view, agents } = await lookWave(id);
  expect([view.stage, view.stages, view.scouts]).toEqual(["merged", [], []]);
  expect(agents.filter((agent) => agent.active)).toEqual([]);
  expect((await readWave(id)).fold.kept!.runs.some((run) => run.active)).toBe(false);
});

test("a cancelled wave's update is cancelled with it", async () => {
  const id = await reviewingWave(await mappedRepo(1), [sourcePath(0)]);
  await update(id);
  await appendWaveEvent(id, { kind: "stage", stage: "cancelled", reason: null });
  await recordWaveKept(id);
  const [updateDir] = await scoutDirs();
  expect(await stateOf(updateDir)).toBe("cancelled");
  await update(id);
  expect(await scoutDirs()).toHaveLength(1);
});

test("the orchestrator's list of the plan's scouts leaves the update out", async () => {
  const repo = await mappedRepo(1);
  const id = await reviewingWave(repo, [sourcePath(0)]);
  await update(id);
  await orchestratorScout(id, repo);
  await until(async () => (await planScouts(PLAN)).length === 2);
  const section = (await scoutsSection(PLAN)).join("\n");
  expect(section).toContain("how a works");
  expect(section).not.toContain("Map update");
});

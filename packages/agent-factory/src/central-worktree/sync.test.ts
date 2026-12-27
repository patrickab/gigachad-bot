/**
 * What a sync (`sync.ts`) does for one kind or one rule value, over real git repos: what a wave's orchestrator and a
 * workspace's agent are told, when a workspace may be merged into, the merge into a checkout someone works in, and how
 * a branch takes in its sources, with hooks made here since no kind's records are needed for it. The rules
 * all kinds share are in `kinds.test.ts`. Green tips have no `merge_gates`, or a merged wave's `merge.to` marks them.
 */
import { afterAll, beforeEach, describe, expect, spyOn, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { WaveDeclaration } from "../answers.ts";
import { callAction } from "../actions/namespaces.ts";
import { runCommand, type Exec } from "../base/run.ts";
import { registerRepo } from "../base/home.ts";
import { memoryStoreRoot } from "../base/store.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { syncRecords } from "../plan/sync-facts.ts";
import * as slotFolder from "../pool/pi-slots-folder.ts";
import { git, restoreEnv, until } from "../base/base-test-kit.ts";
import { approvedPlanStore, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { appendWaveEvent, createWave, listWaves, readWaveSyncs, wavePokePath } from "../wave/wave-store.ts";
import { syncedWaves } from "../wave/wave-sync.ts";
import * as waveKit from "../wave/wave-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { syncMovedTarget } from "../workspace/target-moved-runner.ts";
import { syncAtStep } from "../workspace/workspace-sync.ts";
import { announceSession, beginTurn, endTurn, workspaceOfRoot } from "../workspace/workspace-turns.ts";
import { commitOnCentral, makeCentral, recordAsWaveMerge } from "./central-test-kit.ts";
import { RULES, type CentralBranch, type SyncConflict } from "./central.ts";
import { proofsOfCommit } from "./proof.ts";
import * as centralSync from "./sync.ts";

const { affectedFiles, SYNC_DIFF_LINES, syncDependents, syncMessage, syncWorktree } = centralSync;

describe("plans and waves", () => {
  const { BRANCH, commit, declaration, eachWave, holding, setState, useWaveFixture, WAVE } = waveKit;
  const test = useWaveFixture();

  const CENTRAL = "central";
  const PLAN_WAVE_BRANCH = "central-w1";

  const contains = (repo: string, branch: string, commitId: string): boolean => {
    try {
      git(repo, "merge-base", "--is-ancestor", commitId, branch);
      return true;
    } catch {
      return false;
    }
  };

  /** A repo whose plan's central branch and the plan's building wave (`tasks` with their declared files) sit on `main`. */
  async function plannedWave(config: string, tasks: { key: string; files: string[] }[]): Promise<string> {
    process.env.MEMORY_STORE_ROOT = join(waveKit.caseDir, "stores");
    const store = `plan-${crypto.randomUUID()}`;
    // The store exists before the wave is declared, so the wave's home lies in it.
    mkdirSync(join(memoryStoreRoot(), store), { recursive: true });
    const repo = join(waveKit.caseDir, "repo");
    mkdirSync(repo);
    git(repo, "init", "--quiet", "-b", "main");
    commit(repo, "factory.yaml", config, "init");
    const base = commit(repo, "lib.ts", "export const lib = 1;\n", "feat: lib");
    git(repo, "branch", CENTRAL, "main");
    git(repo, "branch", PLAN_WAVE_BRANCH, "main");
    await appendPlanEvent(store, { kind: "declared", repo, planName: store, branch: CENTRAL, worktree: repo, target: "main", brainstormRepo: repo, origin: null });
    await createWave(declaration(WAVE(), { repo, plan: store, branch: PLAN_WAVE_BRANCH, target: CENTRAL, base, origin: null }));
    const specs = tasks.map(({ key, files }) => ({ key, title: `feat: ${key}`, request: `do ${key}`, after: [], id: `id-${key}`, files }));
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: specs });
    return repo;
  }

  /** Commits on `main` a change a merged wave produced: the target's gate is green without a proof. */
  async function greenCommit(repo: string, file: string, text: string): Promise<string> {
    const commitId = commit(repo, file, text, "feat: the target moves");
    await recordAsWaveMerge(repo, commitId);
    return commitId;
  }

  const sync = (repo: string, target = "main") => holding(() => syncMovedTarget(repo, target));

  test("a green target reaches the plan's central branch and its wave's, with one WaveSync per new tip naming the affected tasks", async () => {
    const repo = await plannedWave("gates: []\n", [
      { key: "alpha-task", files: ["lib.ts"] },
      { key: "beta-task", files: ["docs/"] },
    ]);

    const unrelated = await greenCommit(repo, "unrelated.txt", "unrelated\n");
    await sync(repo);
    expect([contains(repo, CENTRAL, unrelated), contains(repo, PLAN_WAVE_BRANCH, unrelated)]).toEqual([true, true]);
    const [silent] = await readWaveSyncs(WAVE());
    expect(silent).toMatchObject({ commit: git(repo, "rev-parse", PLAN_WAVE_BRANCH), message: null });
    expect(existsSync(wavePokePath(WAVE()))).toBe(false);

    const libChange = await greenCommit(repo, "lib.ts", "export const lib = 2;\n");
    await sync(repo);
    const syncs = await readWaveSyncs(WAVE());
    expect(syncs).toHaveLength(2);
    expect(syncs[1].commit).toBe(git(repo, "rev-parse", PLAN_WAVE_BRANCH));
    expect(contains(repo, PLAN_WAVE_BRANCH, libChange)).toBe(true);
    expect(syncs[1].message).toContain("alpha-task");
    expect(syncs[1].message).not.toContain("beta-task");
    expect(existsSync(wavePokePath(WAVE()))).toBe(true);
    // No task would conflict: files, commit titles and the command in place of the diff.
    expect(syncs[1].hasConflict).toBe(false);
    expect(syncs[1].message).toContain("- lib.ts");
    expect(syncs[1].message).toContain("feat: the target moves");
    expect(syncs[1].message).not.toContain("@@");
    const diffCommand = syncs[1].message?.match(/^git diff .*$/m)?.[0] ?? "false";
    expect(execFileSync("sh", ["-c", diffCommand], { cwd: repo, encoding: "utf8" })).toContain("+export const lib = 2;");

    await sync(repo);
    expect(await readWaveSyncs(WAVE())).toHaveLength(2);
  }, 30_000);

  test("a task merged into the wave's central branch yields a WaveSync naming the affected sibling tasks, not the merged one", async () => {
    const repo = await eachWave(["alpha", "beta", "gamma"], "running");
    setState("alpha", "done");
    // The merge of alpha: its work, and a change to the file beta added on its own branch.
    git(repo, "branch", "-f", BRANCH, "task-alpha");
    const work = join(waveKit.caseDir, "merged");
    git(repo, "worktree", "add", "--quiet", work, BRANCH);
    commit(work, "beta.txt", "merged\n", "feat: the merged task's change");
    git(repo, "worktree", "remove", work);

    await sync(repo);

    const syncs = await readWaveSyncs(WAVE());
    expect(syncs).toHaveLength(1);
    expect(syncs[0].commit).toBe(git(repo, "rev-parse", BRANCH));
    expect(syncs[0].message).toContain("beta");
    expect(syncs[0].message).not.toContain("alpha");
    expect(syncs[0].message).not.toContain("gamma");
    // beta's branch added the same file: a predicted conflict keeps the diff.
    expect(syncs[0].hasConflict).toBe(true);
    expect(syncs[0].message).toContain("+merged");
  }, 30_000);

  test("a wave under review is not synced, the plan's central branch it will merge into is", async () => {
    const repo = await plannedWave("gates: []\n", [{ key: "alpha-task", files: ["lib.ts"] }]);
    await appendWaveEvent(WAVE(), { kind: "stage", stage: "reviewing", reason: null });
    const reviewedTip = git(repo, "rev-parse", PLAN_WAVE_BRANCH);
    const libChange = await greenCommit(repo, "lib.ts", "export const lib = 2;\n");

    await sync(repo);

    expect(contains(repo, CENTRAL, libChange)).toBe(true);
    expect(git(repo, "rev-parse", PLAN_WAVE_BRANCH)).toBe(reviewedTip);
    expect(await readWaveSyncs(WAVE())).toEqual([]);
    expect(existsSync(wavePokePath(WAVE()))).toBe(false);
  }, 30_000);

  test("a wave whose review begins while the run syncs another branch does not get the target merged in", async () => {
    const repo = await eachWave(["alpha"], "running");
    const reviewedTip = git(repo, "rev-parse", BRANCH);
    const slowBranch = await makeCentral("plan", repo);
    const slowKind: centralSync.SyncHooks = {
      openBranches: () => Promise.resolve([slowBranch]),
      syncOwn: async () => {
        await appendWaveEvent(WAVE(), { kind: "stage", stage: "reviewing", reason: null });
        return null;
      },
    };
    const waves = syncedWaves(syncRecords, () => listWaves({ repo }));
    await greenCommit(repo, "unrelated.txt", "unrelated\n");

    await holding(() => syncDependents(repo, "main", process.env, { kinds: [slowKind, waves], landed: syncRecords.landed }));

    expect(git(repo, "rev-parse", BRANCH)).toBe(reviewedTip);
  }, 30_000);
});

describe("workspaces, sources and what a sync tells", () => {
  const { declaration } = waveKit;
  useInProcessRunners();
  useCoreFixture();

  describe("a branch and its sources", () => {
    /** A new branch at `main` that lands there and builds on `upstreams`; the id of each as a source is its branch. */
    function branchOn(repo: string, branch: string, upstreams: readonly CentralBranch[] = []): CentralBranch {
      git(repo, "branch", branch, "main");
      const sources = upstreams.map((upstream) => ({ id: upstream.branch, label: `wave ${upstream.branch}`, ref: `refs/heads/${upstream.branch}` }));
      return { kind: "wave", id: branch, repo, branch, target: "main", worktree: null, rules: RULES.wave, sources, startedOn: null };
    }

    const tipOf = (repo: string, ref: string): string => git(repo, "rev-parse", ref);
    const fileOf = (repo: string, branch: string, file: string): string => git(repo, "show", `${branch}:${file}`);
    const holds = (repo: string, branch: string, commitId: string): boolean => git(repo, "branch", "--contains", commitId, "--list", branch) !== "";

    /** The hooks of `branches`; `seen` gets the branch of each finished look, in order. */
    function recordingHooks(branches: CentralBranch[], seen: string[] = []): centralSync.SyncHooks {
      return { openBranches: () => Promise.resolve(branches), afterSync: async ({ branch }) => void seen.push(branch) };
    }

    const run = (repo: string, start: string, hooks: centralSync.SyncHooks): Promise<void> =>
      syncDependents(repo, start, process.env, { kinds: [hooks], landed: syncRecords.landed });

    test("a branch gets the target and all its sources beside its own commits", async () => {
      const repo = makeRepo();
      const [first, second] = [branchOn(repo, "first"), branchOn(repo, "second")];
      const central = branchOn(repo, "central", [first, second]);
      const commits = [first, second, central].map((branch) => commitOnCentral(branch, `${branch.branch}.txt`, "new\n"));
      commits.push(waveKit.commit(repo, "b.txt", "b\n", "feat: b"));

      const sync = await centralSync.syncCentral(central);

      expect(sync).toEqual({ tip: tipOf(repo, "central"), merged: 3, conflicts: [], deferred: null });
      expect(commits.map((commitId) => holds(repo, "central", commitId))).toEqual([true, true, true, true]);
    });

    test("a conflicting source keeps neither the target nor another source out and is answered with id, commit and files", async () => {
      const repo = makeRepo();
      const [conflicting, fitting] = [branchOn(repo, "conflicting"), branchOn(repo, "fitting")];
      const central = branchOn(repo, "central", [conflicting, fitting]);
      const own = commitOnCentral(central, "a.txt", "own\n");
      const refused = commitOnCentral(conflicting, "a.txt", "other\n");
      const taken = [commitOnCentral(fitting, "c.txt", "c\n"), waveKit.commit(repo, "b.txt", "b\n", "feat: b")];

      const sync = await centralSync.syncCentral(central);

      expect(sync.conflicts).toEqual([{ from: { kind: "source", id: "conflicting" }, commit: refused, files: ["a.txt"] }]);
      expect([own, ...taken, refused].map((commitId) => holds(repo, "central", commitId))).toEqual([true, true, true, false]);
    });

    test("a target commit that conflicts is no conflict once a source brings it in resolved", async () => {
      const repo = makeRepo();
      const source = branchOn(repo, "source");
      commitOnCentral(source, "a.txt", "source\n");
      const central = branchOn(repo, "central", [source]);
      git(repo, "branch", "-f", "central", "source");
      const targetTip = waveKit.commit(repo, "a.txt", "target\n", "feat: a");
      const resolution = join(repo, "..", "resolution");
      git(repo, "worktree", "add", "--quiet", resolution, "source");
      git(resolution, "merge", "--quiet", "-X", "ours", "-m", "merge main", "main");

      const sync = await centralSync.syncCentral(central);

      expect(sync.conflicts).toEqual([]);
      expect(holds(repo, "central", targetTip)).toBe(true);
    });

    test("a source's lines the branch changed further do not conflict once the source arrives through the target too", async () => {
      const repo = makeRepo();
      const source = branchOn(repo, "source");
      const central = branchOn(repo, "central", [source]);
      commitOnCentral(source, "a.txt", "source\n");
      waveKit.commit(repo, "b.txt", "b\n", "feat: b");
      await centralSync.syncCentral(central);
      commitOnCentral(central, "a.txt", "source, changed further\n");
      git(repo, "merge", "--quiet", "--no-ff", "-m", "feat: the source lands", "source");

      const sync = await centralSync.syncCentral(central);

      expect(sync.conflicts).toEqual([]);
      expect(holds(repo, "central", tipOf(repo, "main"))).toBe(true);
      expect(fileOf(repo, "central", "a.txt")).toBe("source, changed further");
    });

    test.each(["main", "source"])("sources merge while the target has no green tip, in a run started at %s", async (start) => {
      const repo = makeRepo();
      const source = branchOn(repo, "source");
      const central = branchOn(repo, "central", [source]);
      const ofSource = commitOnCentral(source, "c.txt", "c\n");
      const red = waveKit.commit(repo, "factory.yaml", 'gates: []\nmerge_gates: [["false"]]\n', "chore: a gate that fails");

      await run(repo, start, recordingHooks([central]));

      expect([holds(repo, "central", ofSource), holds(repo, "central", red)]).toEqual([true, false]);
    }, 60_000);

    test("a chain and a diamond of sources are synced in order, each branch once", async () => {
      const repo = makeRepo();
      const root = branchOn(repo, "root");
      const [left, right] = [branchOn(repo, "left", [root]), branchOn(repo, "right", [root])];
      const joined = branchOn(repo, "joined", [left, right]);
      const last = branchOn(repo, "last", [joined, root]);
      const unrelated = branchOn(repo, "unrelated");
      const moved = commitOnCentral(root, "root.txt", "root\n");
      const seen: string[] = [];

      await run(repo, "root", recordingHooks([last, unrelated, joined, right, left, root], seen));

      expect(seen).toEqual(["right", "left", "joined", "last"]);
      expect(holds(repo, "last", moved)).toBe(true);
    });

    test("branches in a loop are skipped, the others synced", async () => {
      const repo = makeRepo();
      const [one, two] = [branchOn(repo, "one"), branchOn(repo, "two")];
      const loop = [{ ...one, sources: [{ id: "two", label: "two", ref: "refs/heads/two" }] }, { ...two, sources: [{ id: "one", label: "one", ref: "refs/heads/one" }] }];
      const other = branchOn(repo, "other");
      const moved = waveKit.commit(repo, "b.txt", "b\n", "feat: b");
      const seen: string[] = [];

      await run(repo, "main", recordingHooks([...loop, other], seen));

      expect(seen).toEqual(["other"]);
      expect(holds(repo, "other", moved)).toBe(true);
    });

    test("settle gets the conflicts before afterSync, and is not called without any", async () => {
      const repo = makeRepo();
      const [conflicting, clean] = [branchOn(repo, "conflicting"), branchOn(repo, "clean")];
      commitOnCentral(conflicting, "a.txt", "own\n");
      const targetTip = waveKit.commit(repo, "a.txt", "target\n", "feat: a");
      const calls: [string, string, (readonly SyncConflict[])?][] = [];

      await run(repo, "main", {
        openBranches: () => Promise.resolve([conflicting, clean]),
        settle: async ({ branch }, conflicts) => void calls.push(["settle", branch, conflicts]),
        afterSync: async ({ branch }) => void calls.push(["afterSync", branch]),
      });

      expect(calls).toEqual([
        ["settle", "conflicting", [{ from: { kind: "target" }, commit: targetTip, files: ["a.txt"] }]],
        ["afterSync", "conflicting"],
        ["afterSync", "clean"],
      ]);
    });

    test("moves announced while a run is at work end in one further run that reads the last tip", async () => {
      const repo = makeRepo();
      const central = branchOn(repo, "central");
      const seen: string[] = [];
      const announced: Promise<void>[] = [];
      let endedCount = 0;
      let last = "";
      const hooks = recordingHooks([central], seen);
      const busy: centralSync.SyncHooks = {
        ...hooks,
        afterSync: async () => {
          for (const file of ["b.txt", "c.txt", "d.txt"]) {
            last = waveKit.commit(repo, file, "new\n", `feat: ${file}`);
            announced.push(run(repo, "main", hooks).then(() => void endedCount++));
          }
          // Two of the three find another one waiting and end while this run still holds the lock.
          await until(() => endedCount === 2);
        },
      };

      await run(repo, "main", busy);
      await Promise.all(announced);

      expect(seen).toEqual(["central"]);
      expect(holds(repo, "central", last)).toBe(true);
    });
  });

  async function openOn(repo: string, isAnnounced = true): Promise<{ id: string; path: string }> {
    const { id, worktree } = await makeCentral("chat", repo);
    const path = worktree!;
    const record = await workspaceOfRoot(path);
    if (isAnnounced) await announceSession(record!);
    return { id, path };
  }

  async function registeredRepo(): Promise<string> {
    const repo = makeRepo();
    await registerRepo(repo);
    return repo;
  }

  function commitTo(cwd: string, file: string, text: string): string {
    writeFileSync(join(cwd, file), text);
    git(cwd, "add", "-A");
    git(cwd, "commit", "--quiet", "-m", `edit ${file}`);
    return git(cwd, "rev-parse", "HEAD");
  }

  const holds = (path: string, file: string): boolean => existsSync(join(path, file));

  test("a workspace in a turn is not touched from outside: it syncs itself at its step", async () => {
    const repo = await registeredRepo();
    const { id, path } = await openOn(repo);
    await beginTurn(id, "session");
    commitTo(repo, "b.txt", "b\n");

    await syncMovedTarget(repo, "main");
    expect(holds(path, "b.txt")).toBe(false);

    expect(await syncAtStep(id, "session", process.env)).toBeNull();
    expect(holds(path, "b.txt")).toBe(true);
  });

  test("another session's turn in the same worktree holds the step sync back until it ends", async () => {
    const repo = await registeredRepo();
    const { id, path } = await openOn(repo);
    await beginTurn(id, "session");
    await beginTurn(id, "fork");
    commitTo(repo, "b.txt", "b\n");

    await syncAtStep(id, "session", process.env);
    expect(holds(path, "b.txt")).toBe(false);

    await endTurn(id, "fork");
    await syncAtStep(id, "session", process.env);
    expect(holds(path, "b.txt")).toBe(true);
  });

  test("a workspace whose agent announces no turns is left to its host", async () => {
    const repo = await registeredRepo();
    const { path } = await openOn(repo, false);
    commitTo(repo, "b.txt", "b\n");

    await syncMovedTarget(repo, "main");

    expect(holds(path, "b.txt")).toBe(false);
  });

  test("a conflict is told to the running agent once, and cleared once it is resolved", async () => {
    const repo = await registeredRepo();
    const { id, path } = await openOn(repo);
    await beginTurn(id, "session");
    writeFileSync(join(path, "a.txt"), "workspace a\n");
    commitTo(repo, "a.txt", "target a\n");

    const told = await syncAtStep(id, "session", process.env);
    expect(told?.isConflict).toBe(true);
    expect(told?.text).toContain("`a.txt`");
    expect(await syncAtStep(id, "session", process.env)).toBeNull();

    commitTo(path, "a.txt", "both a\n");
    expect(await syncAtStep(id, "session", process.env)).toBeNull();
    expect(await callAction("workspaces.get", { id })).toMatchObject({ state: "open", conflict: null, behind: 0 });
  });

  function commitFiles(cwd: string, files: string[], text: string): void {
    for (const file of files) writeFileSync(join(cwd, file), text);
    git(cwd, "add", "-A");
    git(cwd, "commit", "--quiet", "-m", `edit ${files.join(" ")}`);
  }

  test("conflicting open work is told once while its files are resolved one step at a time", async () => {
    const repo = await registeredRepo();
    commitFiles(repo, ["a.txt", "b.txt"], "base\n");
    const { id, path } = await openOn(repo);
    await beginTurn(id, "session");
    for (const file of ["a.txt", "b.txt"]) writeFileSync(join(path, file), "workspace\n");
    commitFiles(repo, ["a.txt", "b.txt"], "target\n");

    expect((await syncAtStep(id, "session", process.env))?.isConflict).toBe(true);
    writeFileSync(join(path, "a.txt"), "both\n");
    expect(await syncAtStep(id, "session", process.env)).toBeNull();
    expect(await callAction("workspaces.get", { id })).toMatchObject({ conflict: { files: ["b.txt"], toldFiles: ["a.txt", "b.txt"] } });
    writeFileSync(join(path, "b.txt"), "both\n");
    expect(await syncAtStep(id, "session", process.env)).toBeNull();
    expect(await callAction("workspaces.get", { id })).toMatchObject({ state: "open", conflict: null });
  });

  test("a second move waits while conflict markers are left, then reaches the agent with every file it changed", async () => {
    const repo = await registeredRepo();
    commitFiles(repo, ["a.txt", "b.txt"], "1\n2\n3\n4\n5\n");
    const { id, path } = await openOn(repo);
    await beginTurn(id, "session");
    writeFileSync(join(path, "a.txt"), "workspace\n");
    writeFileSync(join(path, "b.txt"), "1\n2\n3\n4\nworkspace\n");
    commitTo(repo, "a.txt", "target one\n");
    expect((await syncAtStep(id, "session", process.env))?.isConflict).toBe(true);
    const conflicted = readFileSync(join(path, "a.txt"), "utf8");

    commitTo(repo, "b.txt", "target\n2\n3\n4\n5\n");
    const second = commitTo(repo, "a.txt", "target two\n");
    expect(await syncAtStep(id, "session", process.env)).toBeNull();
    expect(readFileSync(join(path, "a.txt"), "utf8")).toBe(conflicted);
    expect(Bun.spawnSync(["git", "merge-base", "--is-ancestor", second, "HEAD"], { cwd: path }).exitCode).toBe(1);

    writeFileSync(join(path, "a.txt"), "workspace and target one\n");
    const told = await syncAtStep(id, "session", process.env);
    expect(told?.isConflict).toBe(true);
    expect(told?.text).toContain("`a.txt`");
    expect(told?.text).toContain("b.txt");
    expect(readFileSync(join(path, "a.txt"), "utf8")).toContain("target two");
    expect(readFileSync(join(path, "b.txt"), "utf8")).toBe("target\n2\n3\n4\nworkspace\n");
  });

  test("a conflict of commits is told once until its merge is committed, also behind a red tip, and anew for a later one", async () => {
    const repo = await registeredRepo();
    commitFiles(repo, ["a.txt", "b.txt"], "base\n");
    const { id, path } = await openOn(repo);
    await beginTurn(id, "session");
    commitFiles(path, ["a.txt", "b.txt"], "workspace\n");
    commitFiles(repo, ["a.txt", "b.txt"], "target\n");
    expect((await syncAtStep(id, "session", process.env))?.isConflict).toBe(true);

    Bun.spawnSync(["git", "merge", "main"], { cwd: path });
    for (const file of ["a.txt", "b.txt"]) {
      writeFileSync(join(path, file), "both\n");
      expect(await syncAtStep(id, "session", process.env)).toBeNull();
    }
    // The turn ends with the merge not committed: the resting sync keeps the conflict and what was told of it.
    await endTurn(id, "session");
    const greenConfig = readFileSync(join(repo, "factory.yaml"), "utf8");
    commitMergeGate(repo, '["false"]');
    await syncMovedTarget(repo, "main");
    expect(await callAction("workspaces.get", { id })).toMatchObject({ conflict: { files: ["a.txt", "b.txt"], toldFiles: ["a.txt", "b.txt"] } });

    git(path, "add", "-A");
    git(path, "commit", "--quiet", "-m", "merge main");
    await syncMovedTarget(repo, "main");
    expect(await callAction("workspaces.get", { id })).toMatchObject({ state: "open", conflict: null });

    writeFileSync(join(repo, "factory.yaml"), greenConfig);
    commitTo(repo, "a.txt", "target again\n");
    await beginTurn(id, "session");
    expect((await syncAtStep(id, "session", process.env))?.text).toContain("`a.txt`");
  }, 60_000);

  test("a conflict reaches the agent though the affected files could not be found", async () => {
    const repo = await registeredRepo();
    commitFiles(repo, ["a.txt"], "base\n");
    const { id, path } = await openOn(repo);
    await beginTurn(id, "session");
    writeFileSync(join(path, "a.txt"), "workspace\n");
    commitFiles(repo, ["a.txt"], "target\n");
    const affected = spyOn(centralSync, "affectedFiles").mockRejectedValue(new Error("store_malformed"));
    try {
      expect((await syncAtStep(id, "session", process.env))?.text).toContain("`a.txt`");
      expect(affected).toHaveBeenCalled();
    } finally {
      affected.mockRestore();
    }
  });

  test("a conflict reaches the agent though the packages could not be refreshed after the sync", async () => {
    const repo = await registeredRepo();
    commitFiles(repo, ["bun.lock"], "base\n");
    const { id, path } = await openOn(repo);
    await beginTurn(id, "session");
    writeFileSync(join(path, "bun.lock"), "workspace\n");
    commitFiles(repo, ["bun.lock"], "target\n");
    const refresh = spyOn(slotFolder, "refreshSlotPackages").mockRejectedValue(new Error("the install failed"));
    try {
      expect((await syncAtStep(id, "session", process.env))?.text).toContain("`bun.lock`");
    } finally {
      refresh.mockRestore();
    }
    const view = await callAction("workspaces.get", { id });
    expect(view).toMatchObject({ conflict: { files: ["bun.lock"], toldFiles: ["bun.lock"] } });
    expect(view).not.toHaveProperty("conflictFiles");
  });

  test("staged changes hold the step sync back until they are committed", async () => {
    const repo = await registeredRepo();
    const { id, path } = await openOn(repo);
    await beginTurn(id, "session");
    writeFileSync(join(path, "new.txt"), "new\n");
    git(path, "add", "new.txt");
    commitTo(repo, "b.txt", "b\n");

    await syncAtStep(id, "session", process.env);
    expect(git(path, "diff", "--cached", "--name-only")).toBe("new.txt");
    expect(holds(path, "b.txt")).toBe(false);

    git(path, "commit", "--quiet", "-m", "new");
    await syncAtStep(id, "session", process.env);
    expect(holds(path, "b.txt")).toBe(true);
  });

  /** Commits a factory.yaml whose merge gate is `gate` onto the repo's main. */
  function commitMergeGate(repo: string, gate: string): void {
    commitTo(repo, "factory.yaml", `${readFileSync(join(repo, "factory.yaml"), "utf8")}\nmerge_gates:\n  - ${gate}\n`);
  }

  test("a conflict with a tip that is not green is told to nobody, neither while its proof runs nor once it failed", async () => {
    const repo = await registeredRepo();
    const { id, path } = await openOn(repo);
    commitTo(path, "a.txt", "workspace a\n");
    writeFileSync(join(repo, "a.txt"), "target a\n");
    commitMergeGate(repo, '["false"]');
    const tip = git(repo, "rev-parse", "main");

    await beginTurn(id, "session");
    expect(await syncAtStep(id, "session", process.env)).toBeNull();
    await until(async () => (await proofsOfCommit(repo, tip))[0]?.state === "failing");
    expect(await syncAtStep(id, "session", process.env)).toBeNull();
    await endTurn(id, "session");
    await syncMovedTarget(repo, "main");

    expect(await callAction("workspaces.get", { id })).toMatchObject({ state: "open", conflict: null });
  }, 60_000);

  test("a host's sync changes nothing under another session's running turn", async () => {
    const repo = await registeredRepo();
    const { id, path } = await openOn(repo);
    await beginTurn(id, "fork");
    commitTo(repo, "b.txt", "b\n");

    expect(await callAction("workspaces.sync", { id })).toMatchObject({ merged: 0, conflict: null });
    expect(holds(path, "b.txt")).toBe(false);

    await endTurn(id, "fork");
    expect(await callAction("workspaces.sync", { id })).toMatchObject({ merged: 1 });
  });

  test("a session's landing is proven once, and its passing full run brings it to the other workspaces", async () => {
    const repo = await registeredRepo();
    commitMergeGate(repo, '["sleep", "1"]');
    const landing = await openOn(repo);
    const other = await openOn(repo);
    writeFileSync(join(landing.path, "b.txt"), "b\n");

    await callAction("workspaces.land", { id: landing.id });
    await until(() => holds(other.path, "b.txt"), 60_000);

    expect(await proofsOfCommit(repo, git(repo, "rev-parse", "main"))).toHaveLength(1);
  }, 90_000);

  test("a refused checkout reset is answered with its files; tip and uncommitted changes stay as they were", async () => {
    const repo = makeRepo();
    const central = await makeCentral("plan", repo);
    const worktree = central.worktree!;
    const tip = git(repo, "rev-parse", central.branch);
    writeFileSync(join(worktree, "a.txt"), "uncommitted\n");
    commitTo(repo, "a.txt", "target\n");

    const sync = await centralSync.syncCentral(central);

    expect(sync).toMatchObject({ tip, merged: 0, conflicts: [], deferred: "checkout-reset", refusedMove: { files: ["a.txt"] } });
    expect(git(repo, "rev-parse", central.branch)).toBe(tip);
    expect(readFileSync(join(worktree, "a.txt"), "utf8")).toBe("uncommitted\n");
  });

  describe("sync messages", () => {
  let waveSerial = 0;

    function commitFiles(repo: string, files: Record<string, string>, message: string): string {
      for (const [path, text] of Object.entries(files)) writeFileSync(join(repo, path), text);
      git(repo, "add", "-A");
      git(repo, "commit", "--quiet", "-m", message);
      return git(repo, "rev-parse", "HEAD");
    }

    /** A wave of `repo` whose merge produced `to`. */
    async function mergedWave(repo: string, to: string, overrides: Partial<WaveDeclaration>): Promise<void> {
      const id = `50000000-0000-4000-8000-${String(++waveSerial).padStart(12, "0")}`;
      await createWave(declaration(id, { repo, ...overrides }));
      await appendWaveEvent(id, { at: new Date().toISOString(), kind: "merge", from: "base", to });
    }

    test("affectedFiles: changed files the work touches or imports, empty when unaffected", async () => {
      const repo = makeRepo();
      const commit = commitFiles(
        repo,
        { "lib.ts": "export const lib = 1;\n", "util.ts": "export const util = 1;\n", "app.ts": 'import { lib } from "./lib.ts";\nexport const app = lib;\n', "other.ts": "export const other = 1;\n" },
        "sources",
      );
      const cases: { changed: string[]; touched: string[]; affected: string[] }[] = [
        { changed: ["lib.ts", "other.ts"], touched: ["other.ts"], affected: ["other.ts"] },
        { changed: ["lib.ts"], touched: ["app.ts"], affected: ["lib.ts"] },
        { changed: ["app.ts", "lib.ts"], touched: ["app.ts"], affected: ["app.ts", "lib.ts"] },
        { changed: ["util.ts"], touched: ["app.ts"], affected: [] },
        { changed: ["lib.ts"], touched: [], affected: [] },
        { changed: ["gone.ts", "lib.ts"], touched: ["app.ts", "gone.ts"], affected: ["gone.ts", "lib.ts"] },
      ];
      for (const { changed, touched, affected } of cases) {
        expect([changed, touched, await affectedFiles(repo, commit, changed, touched)]).toEqual([changed, touched, affected]);
      }
    });

    test("syncMessage: conflicts first, the served specification, the diff capped with the rest named", async () => {
      const repo = makeRepo();
      const from = git(repo, "rev-parse", "HEAD");
      const bigText = Array.from({ length: SYNC_DIFF_LINES + 50 }, (_, index) => `line ${index}`).join("\n");
      const to = commitFiles(repo, { "big.txt": `${bigText}\n`, "small.txt": "small\n" }, "feat: the target moves");
      const { plan, specificationIds } = await approvedPlanStore(repo, [{ title: "Sync the target" }]);
      await mergedWave(repo, to, { plan: plan.plan, specifications: specificationIds });

      const message = await syncMessage({ cwd: repo, from, to, files: ["big.txt", "small.txt"], conflicts: ["conflicted.ts"] }, syncRecords);

      const addedLines = message.split("\n").filter((line) => line.startsWith("+line") || line === "+small");
      expect(addedLines.length).toBeLessThanOrEqual(SYNC_DIFF_LINES);
      expect(message).toContain(`git diff ${from} ${to} -- big.txt`);
      expect(message).toContain(`git diff ${from} ${to} -- small.txt`);
      expect(message.indexOf("conflicted.ts")).toBeLessThan(message.indexOf("big.txt"));
      expect(message).toContain(`${specificationIds[0]} Sync the target`);
      expect(message).toContain(join("brainstorm", "run", "specification.jsonl"));
      expect(message).toContain("feat: the target moves");
    });
  });
});

/** `syncWorktree`: what an agent has in its working tree after its target's tip was merged in, and its base that follows. */
describe("a checkout someone works in", () => {
  const savedEnv = { ...process.env };
  process.env.GIT_CONFIG_GLOBAL = "/dev/null";
  process.env.GIT_CONFIG_SYSTEM = "/dev/null";
  afterAll(() => restoreEnv(savedEnv));

  const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-worktree-sync-test-")));
  afterAll(() => rmSync(scratch, { recursive: true, force: true }));

  const TASK = { branch: "task", mainBranch: "main" };

  function gitIn(root: string, ...args: string[]): string {
    return execFileSync("git", ["-C", root, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();
  }

  let repo: string;
  let worktree: string;
  let counter = 0;

  /** A repo on `main` holding `README.md` and `other.txt`, and a task worktree on `task` off it. */
  beforeEach(() => {
    counter += 1;
    repo = join(scratch, `repo-${counter}`);
    worktree = join(scratch, `wt-${counter}`);
    mkdirSync(repo);
    gitIn(repo, "init", "--quiet", "--initial-branch", "main");
    gitIn(repo, "config", "user.name", "Factory Test");
    gitIn(repo, "config", "user.email", "factory@test.invalid");
    writeFileSync(join(repo, "README.md"), "readme\n");
    writeFileSync(join(repo, "other.txt"), "other\n");
    gitIn(repo, "add", "-A");
    gitIn(repo, "commit", "--quiet", "-m", "base");
    gitIn(repo, "worktree", "add", "--quiet", "-b", "task", worktree, "main");
  });

  /** Commits `content` to `file` on main; the new tip. */
  function commitOnMain(file: string, content: string): string {
    writeFileSync(join(repo, file), content);
    gitIn(repo, "commit", "--quiet", "-am", `main edit of ${file}`);
    return gitIn(repo, "rev-parse", "main");
  }

  test("the merge keeps uncommitted work the synced commit does not touch, and brings in what it changes", async () => {
    writeFileSync(join(worktree, "README.md"), "task readme\n");
    writeFileSync(join(worktree, "new.txt"), "new\n");
    const tip = commitOnMain("other.txt", "main other\n");

    const sync = await syncWorktree(runCommand, worktree, TASK, tip);

    expect(sync?.conflicts).toEqual([]);
    expect(readFileSync(join(worktree, "other.txt"), "utf8")).toBe("main other\n");
    expect(readFileSync(join(worktree, "README.md"), "utf8")).toBe("task readme\n");
    expect(gitIn(worktree, "diff", "--name-only", "HEAD")).toBe("README.md");
    expect(gitIn(worktree, "ls-files", "--others")).toBe("new.txt");
  });

  test("a file both sides changed holds conflict markers and is listed", async () => {
    writeFileSync(join(worktree, "README.md"), "task readme\n");
    const tip = commitOnMain("README.md", "main readme\n");

    const sync = await syncWorktree(runCommand, worktree, TASK, tip);

    expect(sync?.conflicts).toEqual(["README.md"]);
    const readme = readFileSync(join(worktree, "README.md"), "utf8");
    expect(readme).toContain("<<<<<<<");
    expect(readme).toContain("task readme");
    expect(readme).toContain("main readme");
  });

  test("the task's base becomes the synced commit", async () => {
    const before = gitIn(repo, "rev-parse", "main");
    const tip = commitOnMain("other.txt", "main other\n");

    const sync = await syncWorktree(runCommand, worktree, TASK, tip);

    expect(sync).toMatchObject({ from: before, to: tip });
    expect(gitIn(worktree, "merge-base", "HEAD", "main")).toBe(tip);
    expect(gitIn(worktree, "symbolic-ref", "--short", "HEAD")).toBe("task");
  });

  test("a HEAD that conflicts with the synced commit is left as it is and the conflict answered: no commit holds markers", async () => {
    writeFileSync(join(worktree, "README.md"), "task readme\n");
    gitIn(worktree, "commit", "--quiet", "-am", "task's round");
    const head = gitIn(worktree, "rev-parse", "HEAD");
    const tip = commitOnMain("README.md", "main readme\n");

    const sync = await syncWorktree(runCommand, worktree, TASK, tip);

    expect(sync).toMatchObject({ to: tip, isSynced: false, conflicts: ["README.md"] });
    expect(gitIn(worktree, "rev-parse", "HEAD")).toBe(head);
    expect(readFileSync(join(worktree, "README.md"), "utf8")).toBe("task readme\n");
  });

  /** Runs commands for real but fails the first `git <subcommand>`. */
  function failingOnce(subcommand: string): Exec {
    let hasFailed = false;
    return async (argv, options) => {
      if (hasFailed || argv[1] !== subcommand) return runCommand(argv, options);
      hasFailed = true;
      return runCommand(["git", "rev-parse", "--verify", "refs/heads/absent"], options);
    };
  }

  test.each([
    ["before HEAD moved", "update-ref"],
    ["after HEAD moved", "reset"],
  ])("a sync that fails once the files are placed, %s, leaves files and HEAD as they were", async (_name, failingSubcommand) => {
    writeFileSync(join(worktree, "README.md"), "task readme\n");
    writeFileSync(join(worktree, "new.txt"), "new\n");
    const head = gitIn(worktree, "rev-parse", "HEAD");
    writeFileSync(join(repo, "added.txt"), "added on main\n");
    gitIn(repo, "add", "added.txt");
    const tip = commitOnMain("other.txt", "main other\n");

    await expect(syncWorktree(failingOnce(failingSubcommand), worktree, TASK, tip)).rejects.toThrow(`git ${failingSubcommand}`);

    expect(gitIn(worktree, "rev-parse", "HEAD")).toBe(head);
    expect(gitIn(worktree, "symbolic-ref", "--short", "HEAD")).toBe("task");
    expect(readFileSync(join(worktree, "README.md"), "utf8")).toBe("task readme\n");
    expect(readFileSync(join(worktree, "new.txt"), "utf8")).toBe("new\n");
    expect(readFileSync(join(worktree, "other.txt"), "utf8")).toBe("other\n");
    // Neither the synced commit's files nor a changed index are left behind.
    expect(gitIn(worktree, "status", "--porcelain").split("\n")).toEqual(["M README.md", "?? new.txt"]);
  });
});

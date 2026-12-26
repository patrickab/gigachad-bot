/** The tasks a wave's syncs, review and merge add (`wave-fixes.ts`), over the fixture of `core-test-kit.ts`. */
import { describe, expect, spyOn } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../core.ts";
import { caseTests, git } from "../base/base-test-kit.ts";
import { makeRepo, recordById, taskOf, useCoreFixture, waveId } from "../task/core-test-kit.ts";
import { getWave } from "../actions/actions-test-kit.ts";
import { runCommand } from "../base/run.ts";
import { unlockFile } from "../base/lock.ts";
import * as releaseRoots from "../base/release-roots.ts";
import { syncDependents, type CentralBranch, type LandedCommits, type SyncConflict } from "../central-worktree/central.ts";
import { mergeTask } from "../task/merge.ts";
import { DEFAULT_PROTECTED, parseFactoryConfig } from "../base/config.ts";
import { startWaveTasks } from "./wave-task-start.ts";
import { cancelledConflictDetail, conflictTask, markersCommit, ProtectedConflictError } from "./wave-fixes.ts";
import { waveCentral, type NewWaveEvent } from "./wave-record.ts";
import { appendWaveEvent, createWave, listWaves, lockWave, pokeWave, readWave, waveLockPath } from "./wave-store.ts";
import { syncedWaves } from "./wave-sync.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";

const runners = useInProcessRunners();
useCoreFixture();

const test = caseTests();

/** The event as an earlier release wrote it. */
function ofEarlierRelease(event: NewWaveEvent): NewWaveEvent {
  if (event.kind !== "conflict") return event;
  const { from: _from, ...earlier } = event;
  return earlier;
}

describe("waves", () => {
  /** A wave on a stack commit whose change of g.txt conflicts with its target's, its conflict task of an earlier release started. */
  async function startedConflictTask() {
    const repo = makeRepo();
    const commit = (file: string, content: string, subject: string) => {
      writeFileSync(join(repo, file), content);
      git(repo, "add", "-A");
      git(repo, "commit", "--quiet", "-m", subject);
      return git(repo, "rev-parse", "HEAD");
    };
    git(repo, "checkout", "--quiet", "-b", "main-factory-w9");
    const stack = commit("f.txt", "reviewed\n", "factory: stack");
    const head = commit("g.txt", "wave\n", "feat: the wave's g");
    git(repo, "checkout", "--quiet", "main");
    commit("f.txt", "landed\n", "feat: the predecessor's f");
    const target = commit("g.txt", "main\n", "feat: main's g");
    const id = waveId(2, 7);
    await createWave({ id, repo, tag: "factory/w9", plan: null, title: "feat: w", request: "r", branch: "main-factory-w9", target: "main", base: stack, origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await appendWaveEvent(id, { kind: "tasks", tasks: [] });
    const conflict = await conflictTask((await readWave(id)).fold, "review", []);
    if (conflict === null) throw new Error("no conflict task");
    for (const event of conflict.events) await appendWaveEvent(id, ofEarlierRelease(event));
    expect(conflict.events[0]).toMatchObject({ kind: "conflict", files: ["g.txt"] });
    expect(await startWaveTasks(id)).toEqual([conflict.key]);
    const record = await recordById(taskOf(await getWave(id), conflict.key).taskId);
    return { id, repo, record, head, target };
  }

  test("the conflict task of a wave on a stack commit merges from the stack commit: the predecessor's landed form stays", async () => {
    const { repo, record } = await startedConflictTask();
    expect(git(repo, "show", `${record.branch}:f.txt`)).toBe("landed");
    expect(git(repo, "show", `${record.branch}:g.txt`)).toContain("<<<<<<<");
  });

  test("the conflict task of a stacked wave that merged its target holds nothing of its predecessor but the landed form", async () => {
    const repo = makeRepo();
    const branch = "main-factory-w9";
    const commit = (files: Record<string, string>, subject: string) => {
      for (const [file, content] of Object.entries(files)) writeFileSync(join(repo, file), content);
      git(repo, "add", "-A");
      git(repo, "commit", "--quiet", "-m", subject);
      return git(repo, "rev-parse", "HEAD");
    };
    git(repo, "checkout", "--quiet", "-b", branch);
    const stack = commit({ "pred.txt": "reviewed\n", "proof.test.ts": "proof\n" }, "factory: stack");
    commit({ "g.txt": "wave\n" }, "feat: the wave's g");
    git(repo, "checkout", "--quiet", "main");
    commit({ "other.txt": "other\n" }, "feat: main's other");
    git(repo, "checkout", "--quiet", branch);
    git(repo, "merge", "--quiet", "--no-edit", "main");
    git(repo, "checkout", "--quiet", "main");
    commit({ "pred.txt": "landed\n", "g.txt": "main\n" }, "feat: the predecessor and main's g");
    const id = waveId(2, 8);
    await createWave({ id, repo, tag: "factory/w9", plan: null, title: "feat: w", request: "r", branch, target: "main", base: stack, origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await appendWaveEvent(id, { kind: "tasks", tasks: [] });
    const { fold } = await readWave(id);
    const conflict = await conflictTask(fold, "review", []);
    const event = conflict?.events[0];
    if (event?.kind !== "conflict") throw new Error("no conflict event");
    expect(event.files).toEqual(["g.txt"]);
    const markers = await markersCommit(fold, { ...event, at: "2026-01-01T00:00:00.000Z" });
    expect(git(repo, "diff", "--name-only", "main", markers)).toBe("g.txt");
  });

  /** A wave and its target that both changed the `base` files, on `main`; answers the wave's id and both tips. */
  async function conflictingWave(base: Record<string, string>, onWave: Record<string, string>, onTarget: Record<string, string>) {
    const repo = makeRepo();
    const branch = "main-factory-w9";
    const commit = (files: Record<string, string>, subject: string) => {
      for (const [file, content] of Object.entries(files)) writeFileSync(join(repo, file), content);
      git(repo, "add", "-A");
      git(repo, "commit", "--quiet", "-m", subject);
      return git(repo, "rev-parse", "HEAD");
    };
    const start = commit(base, "base");
    git(repo, "checkout", "--quiet", "-b", branch);
    const head = commit(onWave, "feat: the wave's change");
    git(repo, "checkout", "--quiet", "main");
    const target = commit(onTarget, "feat: main's change");
    const id = waveId(2, 9);
    await createWave({ id, repo, tag: "factory/w9", plan: null, title: "feat: w", request: "r", branch, target: "main", base: start, origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await appendWaveEvent(id, { kind: "tasks", tasks: [] });
    return { id, repo, branch, start, head, target };
  }

  test("a conflict task starts on the wave's factory.yaml whole, other files with markers, and its request names the target's version", async () => {
    const waveConfig = 'gates: [["false"]]\n';
    const { id, repo, start, target } = await conflictingWave(
      { "g.txt": "base\n" },
      { "factory.yaml": waveConfig, "g.txt": "wave\n" },
      { "factory.yaml": 'gates: [["true"]]\n', "g.txt": "main\n" },
    );
    const conflict = await conflictTask((await readWave(id)).fold, "review", []);
    if (conflict === null) throw new Error("no conflict task");
    for (const event of conflict.events) await appendWaveEvent(id, event);
    expect(await startWaveTasks(id)).toEqual([conflict.key]);
    const { branch } = await recordById(taskOf(await getWave(id), conflict.key).taskId);
    expect(git(repo, "show", `${branch}:factory.yaml`)).toBe(waveConfig.trim());
    expect(git(repo, "show", `${branch}:g.txt`)).toContain("<<<<<<<");
    const request = JSON.stringify(conflict.events);
    expect(request).toContain(`${target}:factory.yaml`);
    expect(request).toContain(`${start}:factory.yaml`);
  });

  test("a target that deleted a factory.yaml the wave changed: the conflict task starts on the wave's", async () => {
    const { id, repo, branch, head } = await conflictingWave({ "g.txt": "base\n" }, { "factory.yaml": "merge_gates: []\n" }, { "g.txt": "main\n" });
    git(repo, "rm", "--quiet", "factory.yaml");
    git(repo, "commit", "--quiet", "-m", "chore: no factory");
    const { fold } = await readWave(id);
    const event = (await conflictTask(fold, "review", []))?.events[0];
    if (event?.kind !== "conflict") throw new Error("no conflict event");
    const markers = await markersCommit(fold, { ...event, at: "2026-01-01T00:00:00.000Z" });
    expect(git(repo, "show", `${markers}:factory.yaml`)).toBe("merge_gates: []");
    expect(git(repo, "rev-parse", branch)).toBe(head);
  });

  test("a wave that conflicts in a file its target's tip protects gets no conflict task: it blocks, conflict, naming the file", async () => {
    const { id, repo, branch, head } = await conflictingWave(
      { "g.txt": "base\n", "locked.txt": "base\n" },
      { "g.txt": "wave\n", "locked.txt": "wave\n" },
      { "factory.yaml": "gates: []\nprotected: [locked.txt]\n", "g.txt": "main\n", "locked.txt": "main\n" },
    );
    await appendWaveEvent(id, { kind: "stage", stage: "reviewing", reason: null });
    await pokeWave(id);
    await runners.ended();
    const wave = await getWave(id);
    expect([wave.stage, wave.reason, wave.tasks]).toEqual(["blocked", "conflict", []]);
    expect(wave.detail).toContain("locked.txt");
    expect(git(repo, "rev-parse", branch)).toBe(head);
  });

  test("a conflict in a file only the wave itself protects gets no conflict task: its coder works by that protection", async () => {
    const { id } = await conflictingWave(
      { "g.txt": "base\n" },
      { "factory.yaml": "gates: []\nprotected: [g.txt, factory.yaml]\n", "g.txt": "wave\n" },
      { "g.txt": "main\n" },
    );
    await expect(conflictTask((await readWave(id)).fold, "review", [])).rejects.toBeInstanceOf(ProtectedConflictError);
  });

  test("a protected file the target changed without a conflict keeps no conflict task from the wave", async () => {
    const { id } = await conflictingWave({ "g.txt": "base\n" }, { "g.txt": "wave\n" }, { "factory.yaml": "gates: []\nprotected: [factory.yaml]\n", "g.txt": "main\n" });
    expect(await conflictTask((await readWave(id)).fold, "review", [])).not.toBeNull();
  });

  /** One sync run of the waves below `main`, whose tip counts as green. */
  async function syncWaves(repo: string): Promise<void> {
    const landed: LandedCommits = { isWaveMerge: async () => true, isPlanLanding: async () => true };
    const records = { landed, servedSpecifications: async () => [], isWaveConflictTask: async () => false };
    await syncDependents(repo, "main", process.env, { kinds: [syncedWaves(records, (of) => listWaves({ repo: of }))], landed });
  }

  test("a sync conflict becomes one task beside an unmoved central branch, whose merge settles it for later syncs", async () => {
    const { id, repo, branch, head, target } = await conflictingWave({ "g.txt": "base\n" }, { "g.txt": "wave\n" }, { "g.txt": "main\n" });
    // Held, so that only this test drives the wave.
    await lockWave(id);
    try {
      await syncWaves(repo);
      await syncWaves(repo);
      const { fold } = await readWave(id);
      expect(fold.conflicts).toMatchObject([{ phase: "sync", key: "conflict-1", head, onto: target, files: ["g.txt"], from: { kind: "target" } }]);
      expect(fold.tasks.map((task) => task.key)).toEqual(["conflict-1"]);
      expect(await startWaveTasks(id)).toEqual(["conflict-1"]);
      expect(git(repo, "rev-parse", branch)).toBe(head);

      const record = await recordById(taskOf(await getWave(id), "conflict-1").taskId);
      const start = git(repo, "rev-parse", record.branch);
      expect(git(repo, "show", `${start}:g.txt`)).toContain("<<<<<<<");
      const folder = join(repo, "..", "resolving");
      git(repo, "worktree", "add", "--quiet", "-b", "resolving", folder, start);
      writeFileSync(join(folder, "g.txt"), "both\n");
      const outcome = await mergeTask({
        recordAs: { kind: "merge", wave: id, plan: null, task: "conflict-1", taskId: null },
        exec: runCommand,
        cleanup: runCommand,
        root: folder,
        round: 1,
        task: { title: record.title, request: "r", settings: { branch, maxRounds: 1 }, branch: "resolving", mainBranch: branch, baseSha: start, mergesIn: target },
        config: { ...parseFactoryConfig(undefined), protected: DEFAULT_PROTECTED },
        lands: { kind: "committed-worktree", message: { title: record.title, body: "" }, refusesStaleNotes: false },
        gates: { kind: "none" },
        intent: () => undefined,
      });
      expect(outcome.result.kind).toBe("merged");
      expect(git(repo, "show", "-s", "--format=%P", branch)).toBe(`${head} ${target}`);

      writeFileSync(join(repo, "h.txt"), "main\n");
      git(repo, "add", "-A");
      git(repo, "commit", "--quiet", "-m", "feat: main's h");
      await syncWaves(repo);
      expect(git(repo, "merge-base", branch, "main")).toBe(git(repo, "rev-parse", "main"));
      expect([git(repo, "show", `${branch}:g.txt`), (await readWave(id)).fold.conflicts.length]).toEqual(["both", 1]);
    } finally {
      await unlockFile(waveLockPath(id));
    }
  });

  test("a sync conflict of a wave that a runner of another release drives gets no task", async () => {
    const { id, repo } = await conflictingWave({ "g.txt": "base\n" }, { "g.txt": "wave\n" }, { "g.txt": "main\n" });
    const root = spyOn(releaseRoots, "taskFactoryRoot").mockResolvedValue("/releases/another");
    try {
      await syncWaves(repo);
    } finally {
      root.mockRestore();
    }
    expect((await readWave(id)).fold).toMatchObject({ conflicts: [], tasks: [] });
  });

  test("a conflict with a source gives a task that names it by its label, also when the target changed a protected file", async () => {
    const { id, repo, branch, start, head } = await conflictingWave({ "g.txt": "base\n" }, { "g.txt": "wave\n" }, { "factory.yaml": "gates: []\nprotected: [factory.yaml]\n" });
    git(repo, "checkout", "--quiet", "-b", "upstream", start);
    writeFileSync(join(repo, "g.txt"), "upstream\n");
    git(repo, "commit", "--quiet", "-am", "feat: the upstream's g");
    const source = git(repo, "rev-parse", "HEAD");
    const from = { kind: "source" as const, id: "upstream-id" };
    const conflict = await conflictTask((await readWave(id)).fold, "sync", ["g.txt"], { from, commit: source, files: ["g.txt"] }, "wave plan/upstream");
    expect(conflict?.events[0]).toMatchObject({ kind: "conflict", phase: "sync", head, onto: source, files: ["g.txt"], from });
    const request = JSON.stringify(conflict?.events[1]);
    for (const named of [`${source.slice(0, 12)} of wave plan/upstream`, branch, "feat: the upstream's g"]) expect(request).toContain(named);
  });

  test("a sync conflict in a protected file keeps no other conflict of that sync from becoming a task", async () => {
    const { id, repo, start, target } = await conflictingWave(
      { "g.txt": "base\n", "locked.txt": "base\n" },
      { "g.txt": "wave\n", "locked.txt": "wave\n" },
      { "factory.yaml": "gates: []\nprotected: [locked.txt]\n", "g.txt": "main\n" },
    );
    git(repo, "checkout", "--quiet", "-b", "upstream", start);
    writeFileSync(join(repo, "locked.txt"), "upstream\n");
    git(repo, "commit", "--quiet", "-am", "feat: the upstream's locked");
    const source = git(repo, "rev-parse", "HEAD");
    const central: CentralBranch = { ...waveCentral((await readWave(id)).fold), sources: [{ id: "upstream-id", label: "upstream", ref: "refs/heads/upstream" }] };
    const conflicts: SyncConflict[] = [
      { from: { kind: "source", id: "upstream-id" }, commit: source, files: ["locked.txt"] },
      { from: { kind: "target" }, commit: target, files: ["g.txt"] },
    ];
    const landed: LandedCommits = { isWaveMerge: async () => true, isPlanLanding: async () => true };
    const records = { landed, servedSpecifications: async () => [], isWaveConflictTask: async () => false };
    await lockWave(id);
    try {
      await syncedWaves(records, (of) => listWaves({ repo: of })).settle?.(central, conflicts, process.env);
    } finally {
      await unlockFile(waveLockPath(id));
    }
    expect((await readWave(id)).fold.conflicts).toMatchObject([{ onto: target, files: ["g.txt"] }]);
  });

  test("a wave blocks once before its review for a conflict task that was cancelled, and no sync adds a second", async () => {
    const { id, repo, branch, head } = await conflictingWave({ "g.txt": "base\n" }, { "g.txt": "wave\n" }, { "g.txt": "main\n" });
    const conflict = await conflictTask((await readWave(id)).fold, "sync", ["g.txt"]);
    const doneTask = { key: "done", title: "feat: the wave's change", request: "r", after: [], id: crypto.randomUUID() };
    for (const event of conflict?.events ?? []) await appendWaveEvent(id, event);
    await appendWaveEvent(id, { kind: "tasks", tasks: [doneTask], dropped: ["conflict-1"] });
    const { fold, events } = await readWave(id);
    const states = new Map([["done", "done" as const]]);
    expect(await cancelledConflictDetail(fold, states, events)).toContain("conflict-1");
    await syncWaves(repo);
    expect((await readWave(id)).fold.conflicts).toHaveLength(1);

    await appendWaveEvent(id, { kind: "stage", stage: "blocked", reason: "conflict" });
    expect(await cancelledConflictDetail(fold, states, (await readWave(id)).events)).toBeNull();
    expect(git(repo, "rev-parse", branch)).toBe(head);
  });

  test("a cancelled conflict task of an earlier release puts the wave's commits back on its branch and blocks the wave; the target stays", async () => {
    const { id, repo, record, head, target } = await startedConflictTask();
    expect(git(repo, "rev-parse", "main-factory-w9")).toBe(target);
    await callAction("tasks.cancel", { id: record.id });
    await runners.ended();
    const wave = await getWave(id);
    expect([wave.stage, wave.reason]).toEqual(["blocked", "conflict"]);
    expect([git(repo, "rev-parse", "main-factory-w9"), git(repo, "rev-parse", "main")]).toEqual([head, target]);
  });
});

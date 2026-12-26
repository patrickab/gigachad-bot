/** The tasks a wave's review and merge add (`wave-fixes.ts`), over the fixture of `core-test-kit.ts`. */
import { describe, expect } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../core.ts";
import { caseTests, git } from "../base/base-test-kit.ts";
import { makeRepo, recordById, taskOf, useCoreFixture, waveId } from "../task/core-test-kit.ts";
import { getWave } from "../actions/actions-test-kit.ts";
import { startWaveTasks } from "./wave-task-start.ts";
import { conflictTask, markersCommit } from "./wave-fixes.ts";
import { appendWaveEvent, createWave, pokeWave, readWave } from "./wave-store.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";

const runners = useInProcessRunners();
useCoreFixture();

const test = caseTests();

describe("waves", () => {
  /** A wave on a stack commit whose change of g.txt conflicts with its target's, its conflict task started. */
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
    for (const event of conflict.events) await appendWaveEvent(id, event);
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

  test("a conflict task starts on the target's factory.yaml whole, other files with markers, and its request names the wave's version", async () => {
    const targetConfig = 'gates: [["true"]]\n';
    const { id, repo, start, head } = await conflictingWave(
      { "g.txt": "base\n" },
      { "factory.yaml": 'gates: [["false"]]\n', "g.txt": "wave\n" },
      { "factory.yaml": targetConfig, "g.txt": "main\n" },
    );
    const conflict = await conflictTask((await readWave(id)).fold, "review", []);
    if (conflict === null) throw new Error("no conflict task");
    for (const event of conflict.events) await appendWaveEvent(id, event);
    expect(await startWaveTasks(id)).toEqual([conflict.key]);
    const { branch } = await recordById(taskOf(await getWave(id), conflict.key).taskId);
    expect(git(repo, "show", `${branch}:factory.yaml`)).toBe(targetConfig.trim());
    expect(git(repo, "show", `${branch}:g.txt`)).toContain("<<<<<<<");
    const request = JSON.stringify(conflict.events);
    expect(request).toContain(`${head}:factory.yaml`);
    expect(request).toContain(`${start}:factory.yaml`);
  });

  test("a target that deleted a factory.yaml the wave changed: the conflict task starts without one", async () => {
    const { id, repo, branch, head } = await conflictingWave({ "g.txt": "base\n" }, { "factory.yaml": "merge_gates: []\n" }, { "g.txt": "main\n" });
    git(repo, "rm", "--quiet", "factory.yaml");
    git(repo, "commit", "--quiet", "-m", "chore: no factory");
    const { fold } = await readWave(id);
    const event = (await conflictTask(fold, "review", []))?.events[0];
    if (event?.kind !== "conflict") throw new Error("no conflict event");
    const markers = await markersCommit(fold, { ...event, at: "2026-01-01T00:00:00.000Z" });
    expect(git(repo, "ls-tree", "--name-only", markers, "factory.yaml")).toBe("");
    expect(git(repo, "rev-parse", branch)).toBe(head);
  });

  test("a wave whose change touches a file its target's tip protects gets no conflict task: it blocks, conflict, naming the file", async () => {
    const { id, repo, branch, head } = await conflictingWave(
      { "g.txt": "base\n", "locked.txt": "base\n" },
      { "g.txt": "wave\n", "locked.txt": "wave\n" },
      { "factory.yaml": "gates: []\nprotected: [locked.txt]\n", "g.txt": "main\n" },
    );
    await appendWaveEvent(id, { kind: "stage", stage: "reviewing", reason: null });
    await pokeWave(id);
    await runners.ended();
    const wave = await getWave(id);
    expect([wave.stage, wave.reason, wave.tasks]).toEqual(["blocked", "conflict", []]);
    expect(wave.detail).toContain("locked.txt");
    expect(git(repo, "rev-parse", branch)).toBe(head);
  });

  test("a protection only the wave itself adds keeps no conflict task from it", async () => {
    const { id } = await conflictingWave(
      { "g.txt": "base\n" },
      { "factory.yaml": "gates: []\nprotected: [g.txt, factory.yaml]\n", "g.txt": "wave\n" },
      { "g.txt": "main\n" },
    );
    expect(await conflictTask((await readWave(id)).fold, "review", [])).not.toBeNull();
  });

  test("a cancelled conflict task puts the wave's commits back on its branch and blocks the wave; the target stays", async () => {
    const { id, repo, record, head, target } = await startedConflictTask();
    expect(git(repo, "rev-parse", "main-factory-w9")).toBe(target);
    await callAction("tasks.cancel", { id: record.id });
    await runners.ended();
    const wave = await getWave(id);
    expect([wave.stage, wave.reason]).toEqual(["blocked", "conflict"]);
    expect([git(repo, "rev-parse", "main-factory-w9"), git(repo, "rev-parse", "main")]).toEqual([head, target]);
  });
});

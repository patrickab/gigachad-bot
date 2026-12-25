/** The tasks a wave's review and merge add (`wave-fixes.ts`), over the fixture of `core-test-kit.ts`. */
import { describe, expect } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../core.ts";
import { caseTests, getWave, git, makeRepo, recordById, taskOf, useCoreFixture, waveId } from "../task/core-test-kit.ts";
import { startWaveTasks } from "./wave-task-start.ts";
import { conflictTask, markersCommit } from "./wave-fixes.ts";
import { appendWaveEvent, createWave, readWave } from "./wave-store.ts";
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

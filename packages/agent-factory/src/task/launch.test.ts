/** Starting and deleting a task (`launch.ts`) with real git; only `launchTask` starts real runners, whose coders are threads of the fake Pi engine. */
import { describe, expect, spyOn, test } from "bun:test";
import { existsSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { userInfo } from "node:os";
import { join } from "node:path";
import { git, until } from "../base/base-test-kit.ts";
import { caseDir, fakeRecord, ID_1, makeRepo, runnerEnded, useCoreFixture } from "./core-test-kit.ts";
import { deleteTask, launchTask, stackCommit, taskInboxPath } from "./launch.ts";
import * as lock from "../base/lock.ts";
import { runCommand } from "../base/run.ts";
import { listTasks, readStoredTask, tasksDir, taskStart, writeTask, type TaskRecord } from "./tasks.ts";
import { sessionThread } from "../agents/agent-runs.ts";
import { useFakePiModels, useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";

const agents = useInProcessAgents();
useCoreFixture();

/** A repo with `factory.yaml` committed as `config` (none: null). */
function repoWith(config: string | null, name = "repo"): string {
  const repo = makeRepo(false, name);
  if (config === null) return repo;
  writeFileSync(join(repo, "factory.yaml"), config);
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "config");
  return repo;
}

describe("launchTask", () => {
  test("a branch on the base commit and the record; the task still targets its branch", async () => {
    const repo = makeRepo();
    agents.isolated();
    useFakePiModels(repo);
    git(repo, "checkout", "--quiet", "-b", "feature");
    writeFileSync(join(repo, "f.txt"), "f\n");
    git(repo, "add", "-A");
    git(repo, "commit", "--quiet", "-m", "feature");
    git(repo, "checkout", "--quiet", "main");
    const stack = git(repo, "commit-tree", "feature^{tree}", "-p", "feature", "-m", "factory: stack");

    const record = await launchTask({ repo, target: "feature", title: "Add a Greeting!", request: "say hi", base: stack });

    expect(record.repo).toBe(repo);
    expect(record.branch).toMatch(/^add-a-greeting-[0-9a-f]{8}$/);
    expect(record.branch.endsWith(record.id.slice(0, 8))).toBe(true);
    expect(git(repo, "rev-parse", record.branch)).toBe(stack);
    expect(JSON.parse((await taskStart(record)).replace("/factory start ", "")).settings.branch).toBe("feature");
    expect(record.sessionDir).toBe(join(caseDir, "agent", "factory", "sessions", `--${record.repo.slice(1).replaceAll("/", "-")}--`));
    expect(record.sessionId).not.toBe("");
    expect([record.tag, record.plan, record.wave]).toEqual([userInfo().username, null, null]);
    expect(await listTasks()).toEqual([record]);
    await until(() => runnerEnded(record));
    expect(await sessionThread({ dir: record.sessionDir, id: record.sessionId })).not.toBeNull();
  });

  test("the record holds no start command; its start file existed before it", async () => {
    const repo = makeRepo();
    agents.isolated();
    useFakePiModels(repo);
    const record = await launchTask({ repo, target: "main", title: "Add b", request: "add b.txt" });

    const [listed] = await listTasks();
    expect(listed).not.toHaveProperty("start");
    const writtenAt = (extension: string) => statSync(join(tasksDir(), `${record.id}.${extension}`), { bigint: true }).mtimeNs;
    expect(writtenAt("start")).toBeLessThan(writtenAt("json"));
    await until(() => runnerEnded(record));
  });

  test("a runner that looks for its record as soon as it is spawned finds it", async () => {
    const repo = makeRepo();
    agents.isolated();
    useFakePiModels(repo);
    const startRunner = lock.startRunner;
    const recordsAtSpawn: (TaskRecord | null)[] = [];
    const spawning = spyOn(lock, "startRunner").mockImplementation(async (runner) => {
      const isTaskRunner = runner.lock.startsWith(tasksDir());
      if (isTaskRunner) recordsAtSpawn.push(await readStoredTask(runner.argv[1]!));
      await startRunner(runner);
    });
    try {
      const record = await launchTask({ repo, target: "main", title: "Add b", request: "add b.txt" });
      expect(recordsAtSpawn).toEqual([record]);
      await until(() => runnerEnded(record));
    } finally {
      spawning.mockRestore();
    }
  });

  test("a start whose runner cannot be spawned leaves neither the branch nor a file of the task", async () => {
    const repo = makeRepo();
    const id = crypto.randomUUID();
    const spawning = spyOn(lock, "startRunner").mockImplementation(async (runner) => {
      await lock.unlockFile(runner.lock);
      throw new Error("no process");
    });
    try {
      await expect(launchTask({ repo, target: "main", title: "Broken", request: "r", id })).rejects.toThrow("no process");
    } finally {
      spawning.mockRestore();
    }
    expect(git(repo, "branch", "--list", "broken-*")).toBe("");
    expect(readdirSync(tasksDir()).filter((name) => name.startsWith(id))).toEqual([]);
  });

  test("a start that fails and cannot delete its branch answers the start's error and names the branch", async () => {
    const repo = makeRepo();
    // A worktree that holds the branch makes git refuse to delete it.
    const spawning = spyOn(lock, "startRunner").mockImplementation(async (runner) => {
      await lock.unlockFile(runner.lock);
      const { branch } = (await readStoredTask(runner.argv[1]!))!;
      git(repo, "worktree", "add", "--quiet", join(caseDir, "holder"), branch);
      throw new Error("no process");
    });
    try {
      await expect(launchTask({ repo, target: "main", title: "Broken", request: "r" })).rejects.toThrow(/no process.*; left over: the branch broken-[0-9a-f]{8} in /);
    } finally {
      spawning.mockRestore();
    }
    expect(git(repo, "branch", "--list", "broken-*")).not.toBe("");
    expect(await listTasks()).toEqual([]);
  });

  test("a target branch without factory.yaml: refused before any branch", async () => {
    const repo = repoWith(null);
    const refusal = launchTask({ repo, target: "main", title: "t", request: "r" });
    await expect(refusal).rejects.toMatchObject({ code: "refused" });
    expect(git(repo, "branch", "--list", "t-*")).toBe("");
  });

  test("a start whose agent cannot run leaves neither the branch nor the record", async () => {
    const repo = makeRepo();
    agents.unreachable();
    await expect(launchTask({ repo, target: "main", title: "Broken", request: "r" })).rejects.toThrow();
    expect(git(repo, "branch", "--list", "broken-*")).toBe("");
    expect(await listTasks()).toEqual([]);
  });
});

describe("stackCommit", () => {
  /** Commits `files` on top of `parent` without moving a ref: the commit and its tree. */
  function commitOn(repo: string, parent: string, files: Record<string, string>): { commit: string; tree: string } {
    git(repo, "checkout", "--quiet", "--detach", parent);
    for (const [file, text] of Object.entries(files)) writeFileSync(join(repo, file), text);
    git(repo, "add", "-A");
    git(repo, "commit", "--quiet", "-m", "change");
    const commit = git(repo, "rev-parse", "HEAD");
    git(repo, "checkout", "--quiet", "main");
    return { commit, tree: git(repo, "rev-parse", `${commit}^{tree}`) };
  }

  type Case = { name: string; build: (repo: string, root: string) => { base: string; tree: string }[]; files: Record<string, string> | null };
  const cases: Case[] = [
    {
      name: "a moved branch, changes on other files",
      build: (repo, root) => {
        const changes = [commitOn(repo, root, { "b.txt": "b\n" }), commitOn(repo, root, { "c.txt": "c\n" })];
        git(repo, "reset", "--quiet", "--hard", commitOn(repo, root, { "a.txt": "moved\n" }).commit);
        return changes.map((change) => ({ base: root, tree: change.tree }));
      },
      files: { "a.txt": "moved\n", "b.txt": "b\n", "c.txt": "c\n" },
    },
    {
      name: "a chain",
      build: (repo, root) => {
        const first = commitOn(repo, root, { "b.txt": "b\n" });
        const second = commitOn(repo, first.commit, { "c.txt": "c\n" });
        return [{ base: root, tree: first.tree }, { base: first.commit, tree: second.tree }];
      },
      files: { "a.txt": "a\n", "b.txt": "b\n", "c.txt": "c\n" },
    },
    {
      name: "two changes of one line",
      build: (repo, root) => [commitOn(repo, root, { "a.txt": "one\n" }), commitOn(repo, root, { "a.txt": "two\n" })].map((change) => ({ base: root, tree: change.tree })),
      files: null,
    },
    {
      name: "a change of a line the tip changed",
      build: (repo, root) => {
        const change = commitOn(repo, root, { "a.txt": "mine\n" });
        git(repo, "reset", "--quiet", "--hard", commitOn(repo, root, { "a.txt": "tip\n" }).commit);
        return [{ base: root, tree: change.tree }];
      },
      files: null,
    },
  ];

  for (const { name, build, files } of cases) {
    test(`on a real repository: ${name}`, async () => {
      const repo = makeRepo(false);
      const changes = build(repo, git(repo, "rev-list", "--max-parents=0", "HEAD"));
      const refsBefore = git(repo, "for-each-ref");
      const tip = git(repo, "rev-parse", "main");

      const stack = await stackCommit(runCommand, repo, "main", changes);

      expect(git(repo, "for-each-ref")).toBe(refsBefore);
      if (files === null) return expect(stack).toBeNull();
      expect(git(repo, "rev-list", "--parents", "-n", "1", stack!)).toBe(`${stack} ${tip}`);
      const held = Object.fromEntries(git(repo, "ls-tree", "--name-only", stack!).split("\n").map((file) => [file, git(repo, "show", `${stack}:${file}`) + "\n"]));
      expect(held).toEqual(files);
    });
  }
});

describe("deleteTask", () => {
  test("removes the task's own branch through git, never another", async () => {
    const repo = makeRepo();
    git(repo, "branch", "--quiet", "precious");
    const record = fakeRecord(ID_1, repo);
    git(repo, "branch", "--quiet", record.branch);
    await writeTask(record);
    writeFileSync(taskInboxPath(record.id), `${JSON.stringify({ text: "hi" })}\n`);
    writeFileSync(`${taskInboxPath(record.id)}.read`, "0\n");
    await deleteTask(record);
    expect(existsSync(taskInboxPath(record.id))).toBe(false);
    expect(existsSync(`${taskInboxPath(record.id)}.read`)).toBe(false);
    expect(git(repo, "branch", "--list", "precious")).toBe("precious");
    expect(git(repo, "branch", "--list", record.branch)).toBe("");
    expect(await listTasks()).toEqual([]);
  });
});

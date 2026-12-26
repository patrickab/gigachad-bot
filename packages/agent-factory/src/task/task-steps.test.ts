/** The diff of a task (`task-steps.ts`), on a real repository of `core-test-kit.ts`. */
import { expect, test } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { git } from "../base/base-test-kit.ts";
import { fakeRecord, ID_1, makeRepo, TASK_ENTRY, useCoreFixture, writeSession } from "./core-test-kit.ts";
import { stackCommit } from "./launch.ts";
import { taskDiff } from "./task-steps.ts";
import { runCommand } from "../base/run.ts";

useCoreFixture();

/** Commits `file` on the branch checked out in `repo`. */
function commitFile(repo: string, file: string): void {
  writeFileSync(join(repo, file), "one\n");
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", file);
}

test("the diff of a task on a stack commit holds only its own file", async () => {
  const repo = makeRepo();
  const target = git(repo, "rev-parse", "main");
  git(repo, "checkout", "--quiet", "-b", "predecessor");
  commitFile(repo, "predecessor.txt");
  const stack = (await stackCommit(runCommand, repo, "main", [{ base: target, tree: git(repo, "rev-parse", "predecessor^{tree}") }]))!;
  const record = fakeRecord(ID_1, repo);
  git(repo, "checkout", "--quiet", "-b", record.branch, stack);
  commitFile(repo, "own.txt");
  writeSession(record, [{ ...TASK_ENTRY, data: { ...TASK_ENTRY.data, baseSha: stack } }]);

  const diff = await taskDiff(record);

  expect(diff.base).toBe(stack);
  expect(diff.files).toEqual([{ path: "own.txt", added: 1, removed: 0 }]);
  expect(diff.diff).not.toContain("predecessor.txt");
});

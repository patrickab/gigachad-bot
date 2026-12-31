/** The settings namespace's actions (`actions-settings.ts`), over the fixture of `core-test-kit.ts`. */
import { describe, expect, test } from "bun:test";
import { callAction } from "../core.ts";
import { commitSettings, expectError, git } from "../base/base-test-kit.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { listTasks } from "../task/tasks.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";

useCoreFixture();

describe("models", () => {
  test("a model not on the list: tasks.start (committed or override) is refused", async () => {
    const repo = makeRepo();
    commitSettings(repo, { models: { big: "c/d" } });
    await callAction("models.set", { models: ["a/b"] });
    await expectError(callAction("tasks.start", { title: "feat: t", request: "r", overrides: { models: { big: "q/q" } } }, { cwd: repo }), "refused");
    await expectError(callAction("tasks.start", { title: "feat: t", request: "r" }, { cwd: repo }), "refused");
    expect(await listTasks()).toEqual([]);
  });
});

describe("repositories", () => {
  test("repos.list names those of the registered repositories that have a brainstorm", async () => {
    const [planned, unplanned] = [makeRepo(true, "planned"), makeRepo(true, "unplanned")];
    await callAction("repos.add", { repo: planned });
    await callAction("repos.add", { repo: unplanned });
    await openBrainstorm(planned);

    const answer = await callAction("repos.list", {});

    expect(answer.repos).toEqual([planned, unplanned].sort());
    expect(answer.with_brainstorm).toEqual([planned]);
  });
});

describe("settings", () => {
  test("settings.get answers the settings committed on the default branch and where they come from", async () => {
    const repo = makeRepo();
    commitSettings(repo, { maxRounds: 3 });
    const answer = await callAction("settings.get", { repo });
    expect(answer).toMatchObject({ stored: { maxRounds: 3 }, resolved: { maxRounds: 3, models: expect.any(Object), roles: expect.any(Object) }, defaults: { maxRounds: expect.any(Number) } });
    expect(answer.source).toEqual({ path: "factory.yaml", branch: "main", commit: git(repo, "rev-parse", "main") });
  });
});

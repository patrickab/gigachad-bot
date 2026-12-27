/**
 * The core's own part (`core.ts`): `callAction`'s errors and that it reaches every action of the table, over the fixture of `core-test-kit.ts`.
 * The areas' tests: `actions-tasks.test.ts`, `actions-waves.test.ts`.
 */
import { describe, expect, test } from "bun:test";
import { openBrainstorm } from "./plan/brainstorm.ts";
import { loadAction } from "./actions/action-loading.ts";
import { ACTIONS, callAction } from "./core.ts";
import { expectError, failure } from "./base/base-test-kit.ts";
import { caseDir, fakeRecord, ID_1, ID_2, makeRepo, useCoreFixture } from "./task/core-test-kit.ts";
import { writeTask } from "./task/tasks.ts";

useCoreFixture();

describe("loadAction", () => {
  test("loads every action of the table by its name alone, as the table's own", async () => {
    const names = Object.keys(ACTIONS);
    const loaded = await Promise.all(names.map(loadAction));
    const missingNames = names.filter((name, index) => loaded[index] !== ACTIONS[name as keyof typeof ACTIONS]);
    expect(names).toContain("tasks.list");
    expect(missingNames).toEqual([]);
  });

  test("an unknown name is no action, in a known namespace, an unknown one and one named like an object's own members", async () => {
    for (const name of ["tasks.fly", "tasks", "fly.list", "toString", ""]) {
      expect(await loadAction(name)).toBeUndefined();
      const error = await failure(callAction(name));
      expect(error).toMatchObject({ code: "invalid", message: `unknown action "${name}"` });
    }
  });
});

describe("callAction", () => {
  test("invalid: an ambiguous id", async () => {
    await writeTask(fakeRecord(ID_1, "/r"));
    await writeTask(fakeRecord(ID_2, "/r"));
    await expectError(callAction("tasks.get", { id: "abc" }), "invalid");
  });

  test("invalid names what is wrong: an unknown action, an unknown key, a missing required one, a wrong type; null counts as absent", async () => {
    const cases = [
      { name: "tasks.fly", params: {}, named: "tasks.fly" },
      { name: "tasks.get", params: { id: "x", bogus: 1 }, named: "bogus" },
      { name: "tasks.get", params: {}, named: "id" },
      { name: "tasks.get", params: { id: null }, named: "id" },
      { name: "tasks.timeline", params: { id: "x", since: "1" }, named: "since" },
      { name: "waves.add", params: { id: "x", tasks: [{ key: "k" }] }, named: "tasks.0.title" },
    ];
    for (const { name, params, named } of cases) {
      const error = await failure(callAction(name, params));
      expect(error.code).toBe("invalid");
      expect(error.message).toContain(named);
    }
    expect(await callAction("tasks.list", { repo: null, tag: null })).toEqual({ tasks: [] });
  });

  test("not_found: an unknown id, a path outside git", async () => {
    await expectError(callAction("tasks.get", { id: "zz" }), "not_found");
    await expectError(callAction("branches.list", {}, { cwd: caseDir }), "not_found");
  });

  test("a Log's MemoryStoreError becomes a FactoryError with its code and message", async () => {
    const repo = makeRepo();
    await openBrainstorm(repo);
    const cases = [
      { params: { record: "idea", op: "edit", id: "idea-9", based_on_seq: 0, data: { title: "k" } }, code: "not_found", message: "no item idea-9" },
      { params: { record: "plan", op: "add", data: {} }, code: "invalid", message: "field approved" },
    ] as const;
    for (const { params, code, message } of cases) {
      const error = await failure(callAction("brainstorm.call", { repo, ...params }, { origin: "view-session" }));
      expect(error.code).toBe(code);
      expect(error.message).toContain(message);
    }
  });
});

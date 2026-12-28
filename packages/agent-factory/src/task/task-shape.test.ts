/** Tests of a task's body: the rules across fields, the shapes the actions' schema refuses, its markdown and test files. */
import { describe, expect, test } from "bun:test";
import { checkTaskBody, TEST_KINDS, type StructuredBody, type TaskTest, type TestKind, taskMarkdown, testFiles } from "./task-shape.ts";
import { callAction } from "../actions/action-loading.ts";
import { FactoryError } from "../base/util.ts";

const aTest = (name: string, kind: TestKind): TaskTest => ({ file: `src/${name}.test.ts`, kind, proves: `${name} proves` });

const fullBody: StructuredBody = {
  change: "rework the parser",
  contracts: [{ name: "task-shape", fact: "rendering" }, { name: "core" }],
  tests: [aTest("alpha", "acceptance"), aTest("beta", "lasting"), aTest("gamma", "lasting")],
};
const structuredTask = { ...fullBody, files: ["src/waves.ts", "src/core.ts"] };

describe("checkTaskBody", () => {
  test.each([
    ["text", { key: "k", title: "t", request: "do x" }, { request: "do x" }],
    ["minimal structured", { key: "k", title: "t", change: "c", tests: [] }, { change: "c", contracts: [], tests: [] }],
    ["full structured", { key: "k", title: "t", ...fullBody }, fullBody],
    ["ui test", { change: "c", tests: [aTest("view", "ui")] }, { change: "c", contracts: [], tests: [aTest("view", "ui")] }],
  ])("accepts %s", (_name, raw, expected) => {
    expect(checkTaskBody(raw, "tasks[0]")).toEqual(expected);
  });

  test.each([
    ["request and change", { request: "r", change: "c", tests: [] }],
    ["neither", {}],
    ["empty request", { request: "" }],
    ["empty change", { change: "", tests: [] }],
    ["change without tests", { change: "c" }],
    ["text with tests", { request: "r", tests: [] }],
  ])("refuses %s", (_name, raw) => {
    let thrown: unknown;
    try {
      checkTaskBody(raw, "tasks[0]");
    } catch (error) {
      thrown = error;
    }
    expect(thrown).toBeInstanceOf(FactoryError);
    expect((thrown as FactoryError).code).toBe("invalid");
  });
});

const { proves: _proves, ...testWithoutProves } = aTest("x", "lasting");
test.each([
  ["old-shape tests by kind", { change: "c", tests: { unit: [aTest("x", "lasting")] } }],
  ["test without proves", { change: "c", tests: [testWithoutProves] }],
  ["unknown kind", { change: "c", tests: [{ ...aTest("x", "lasting"), kind: "unit" }] }],
  ["test with empty file", { change: "c", tests: [{ ...aTest("x", "lasting"), file: "" }] }],
  ["contract without name", { change: "c", tests: [], contracts: [{ fact: "f" }] }],
])("the schema of an action that writes a task refuses %s", async (_name, body) => {
  const call = callAction("waves.add", { id: "any", tasks: [{ key: "k", title: "feat: t", ...body }] });
  await expect(call).rejects.toMatchObject({ code: "invalid" });
});

describe("taskMarkdown", () => {
  test("a text task renders as its request", () => {
    expect(taskMarkdown({ request: "do x\n", files: ["src/a.ts"] })).toBe("do x\n");
  });

  test("a structured task holds every value", () => {
    const text = taskMarkdown(structuredTask);
    const values = [fullBody.change, "task-shape", "rendering", "core", ...structuredTask.files, ...fullBody.tests.flatMap((t) => Object.values(t))];
    for (const value of values) expect(text).toContain(value);
  });

  test("an empty test list shows none", () => {
    expect(taskMarkdown({ ...structuredTask, tests: [] })).toContain("### Tests\nnone");
  });
});

describe("testFiles", () => {
  const twice: StructuredBody = { ...fullBody, tests: [...fullBody.tests, aTest("alpha", "acceptance")] };
  test.each([
    ["every kind", twice, undefined, ["src/alpha.test.ts", "src/beta.test.ts", "src/gamma.test.ts"]],
    ["acceptance only", twice, ["acceptance"] as const, ["src/alpha.test.ts"]],
    ["a ui test by default", { ...fullBody, tests: [aTest("view", "ui")] }, undefined, []],
    ["a ui test asked for", { ...fullBody, tests: [aTest("view", "ui"), aTest("beta", "lasting")] }, TEST_KINDS, ["src/beta.test.ts"]],
    ["a text task", { request: "do x" }, undefined, []],
  ])("%s", (_name, task, kinds, expected) => {
    expect(testFiles(task, kinds)).toEqual(expected);
  });
});

/**
 * The Pi factory tool through its child call (`bun src/cli.ts <action> - --tool`) and `factoryCall` (`--call`) on the
 * real core. Its calls always run the real child: other files of `src/pi/` replace it and count on this one.
 */
import { beforeEach, expect, test } from "bun:test";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { callAction } from "../core.ts";
import { assignAgentValues, commitSettings } from "../base/base-test-kit.ts";
import { caseDir, fakeRecord, ID_1, makeRepo, runnerHolding, TASK_ENTRY, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { factoryToolError } from "../views/agent-view.ts";
import { callFactoryTool } from "../actions/factory-tool.ts";
import { taskLockPath, writeTask } from "../task/tasks.ts";
import type { TaskView } from "../answers.ts";
import { useKeptCliSpecs } from "./cli-test-kit.ts";
import { installStandInRunners } from "../wave/stand-in-runners-test-kit.ts";
import { callCli } from "../base/release-call.ts";
import { FactoryError } from "../base/util.ts";
import { registerFactoryTool } from "./register-factory-tool.ts";
import { createScoutTracker } from "../actions/spawn-subagent-tool.ts";
import { factoryCall } from "../actions/factory-call.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { ASSIGNMENT_ENV } from "../base/thread-record.ts";

useCoreFixture();
useKeptCliSpecs();
// The suite may run inside a factory pi: only the session's branch says whether a call is a task session's.
beforeEach(() => delete process.env[ASSIGNMENT_ENV]);

type Execute = (id: string, params: unknown, signal: AbortSignal | undefined, onUpdate: undefined, ctx: unknown) => Promise<any>;

/** The registered factory tool, called from a session `sessionId` in `cwd` whose branch is `branch`. */
function factoryTool(cwd: string, sessionId = "test-session", branch: unknown[] = []) {
  let execute: Execute | undefined;
  const pi = { registerTool: (tool: { execute: Execute }) => (execute = tool.execute) } as unknown as ExtensionAPI;
  registerFactoryTool(pi, createScoutTracker({ isCoder: () => false }), { agentText: false });
  const ctx = { cwd, sessionManager: { getSessionId: () => sessionId, getBranch: () => branch } };
  return (params: unknown, signal?: AbortSignal) => execute!("call", params, signal, undefined, ctx);
}

test.each([
  ["a reading action that succeeds", { action: "tasks.list" }],
  ["a reading action that fails", { action: "tasks.get", id: "no-such-task" }],
])("%s answers what callFactoryTool gives", async (_name, params) => {
  const repo = makeRepo();
  const options = { cwd: repo, origin: "test-session" };
  const expected = await callFactoryTool(params, "supervisor", options).then(
    ({ text, result, card }) => ({ content: [{ type: "text", text }], details: { result, card } }),
    (error: unknown) => ({ content: [{ type: "text", text: factoryToolError(error) }], details: undefined, isError: true }),
  );
  expect(await factoryTool(repo)(params)).toEqual(expected);
});

test("the session is the origin of a started task", async () => {
  installStandInRunners(["task"]);
  const answer = await factoryTool(makeRepo(), "tool-session")({ action: "tasks.start", title: "feat: add b", request: "add b.txt" });
  const task = answer.details.result as TaskView;
  const read = (await callAction("tasks.get", { id: task.id })) as TaskView;
  expect(read.origin).toBe("tool-session");
});

test("a task session is offered no mutating action", async () => {
  const repo = makeRepo();
  const call = factoryTool(repo, "test-session", [TASK_ENTRY]);
  expect((await call({ action: "tasks.start", title: "feat: add b", request: "add b.txt" })).isError).toBe(true);
  expect(((await callAction("tasks.list", {})) as { tasks: unknown[] }).tasks).toHaveLength(0);
  expect((await call({ action: "tasks.list" })).isError).toBe(true);
});

test("an abort ends a waiting call", async () => {
  const repo = makeRepo();
  const call = factoryTool(repo);
  const task = fakeRecord(ID_1, repo);
  await writeTask(task);
  writeSession(task, [TASK_ENTRY, { type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:01:00.000Z", data: { state: "running", round: 1, reason: "start" } }]);
  await runnerHolding(taskLockPath(task.id), task.sessionId, { ...process.env, FACTORY_FAKE_RUNNER_END: join(caseDir, "runner-end") });
  const abort = new AbortController();
  const waiting = call({ action: "tasks.wait", ids: [task.id], timeoutMs: 60_000 }, abort.signal);
  setTimeout(() => abort.abort(), 500);
  expect((await waiting).isError).toBe(true);
  expect(abort.signal.aborted).toBe(true);
}, 20_000);

test("scouts.start through the command is refused when only the assignment file names a scout", async () => {
  const unassign = assignAgentValues({ [AGENT_VALUE.scoutId]: "scout-1" });
  try {
    expect(process.env[AGENT_VALUE.scoutId]).toBeUndefined();
    const packageRoot = join(import.meta.dirname, "../..");
    // `caseDir` is no git repository, so a call that is not refused starts no scout either.
    const call = callCli(packageRoot, "scouts.start", { type: "scout", task: "where is a.txt" }, { cwd: caseDir, env: { ...process.env } });
    await expect(call).rejects.toMatchObject({ code: "refused" });
  } finally {
    unassign();
  }
});

test("factoryCall answers an action's result, and a refused action throws a FactoryError with the core's code", async () => {
  const repo = makeRepo();
  commitSettings(repo, { maxRounds: 3 });
  expect(await factoryCall("settings.get", { repo }, { cwd: repo })).toEqual(await callAction("settings.get", { repo }));
  const coreError = await callAction("tasks.get", { id: "no-such-task" }).catch((error: FactoryError) => error);
  const childError = await factoryCall("tasks.get", { id: "no-such-task" }, { cwd: repo }).catch((error: unknown) => error);
  expect(childError).toBeInstanceOf(FactoryError);
  expect((childError as FactoryError).code).toBe((coreError as FactoryError).code);
});

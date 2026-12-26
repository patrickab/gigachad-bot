/**
 * What the tests that run actions (`callAction`) share beside `task/core-test-kit.ts`: starting and reading tasks and
 * waves in its fixture, and a stub of the task runners, for tests of what an action records, answers or sends rather
 * than of the run itself.
 * - `callInProcess`: a stand-in for `factoryCall`, whose every call starts the factory CLI as a child process
 * - `stubTaskRunners` replaces `startRunner` (`base/lock.ts`) for the whole process: a file using it registers
 *   `afterEach(() => mock.restore())`, else the stub reaches the test files after it
 */
import { spyOn, type Mock } from "bun:test";
import { appendFileSync } from "node:fs";
import type { factoryCall } from "./factory-call.ts";
import { sessionFile } from "../agents/agent-runs.ts";
import type { TaskView, WaveView } from "../answers.ts";
import * as lock from "../base/lock.ts";
import { callAction } from "../core.ts";
import { fakeRecord, makeRepo, recordOf, stateEntry, TAG, TASK_ENTRY, writeSession } from "../task/core-test-kit.ts";
import type { TaskRecord } from "../task/tasks.ts";

export type FactoryCall = typeof factoryCall;
const asJson = <Value>(value: Value): Value => JSON.parse(JSON.stringify(value)) as Value;
/** `factoryCall` on this process's core, its params and result JSON as through the child. */
export const callInProcess = (async (action, params, options) => asJson(await callAction(action, asJson(params), options))) as FactoryCall;

export async function startTask(repo: string, title = "feat: add b"): Promise<TaskRecord> {
  return recordOf((await callAction("tasks.start", { title, request: "add b.txt" }, { cwd: repo })) as TaskView);
}

export async function registeredRepo(withConfig = true): Promise<string> {
  const repo = makeRepo(withConfig);
  await callAction("repos.add", {}, { cwd: repo });
  return repo;
}

export async function startWave(repo: string, tasks: unknown, extra: Record<string, unknown> = {}): Promise<WaveView> {
  const params = { tag: TAG, title: "feat: Wave one", request: "review the wave", tasks, ...extra };
  return ((await callAction("waves.start", params, { cwd: repo, origin: "session-0" })) as { wave: WaveView }).wave;
}

export const getWave = async (id: string) => ((await callAction("waves.get", { id })) as { wave: WaveView }).wave;

/** Stands in for every task runner the test starts: it leaves the task `blocked` at once, without a process. */
export function stubTaskRunners(): Mock<typeof lock.startRunner> {
  return spyOn(lock, "startRunner").mockImplementation(async (runner) => {
    const [, id, sessionDir, sessionId] = runner.argv as [string, string, string, string];
    const session = await sessionFile({ dir: sessionDir, id: sessionId });
    if (session === null) writeSession({ ...fakeRecord(id, "/r"), sessionDir, sessionId }, [TASK_ENTRY, stateEntry("blocked")]);
    else appendFileSync(session, `${JSON.stringify(stateEntry("blocked"))}\n`);
    await lock.unlockFile(runner.lock);
  });
}

/** Each command sent through a new runner: the task's id and the command. */
export const sentCommands = (startRunner: Mock<typeof lock.startRunner>) => startRunner.mock.calls.map(([runner]) => [runner.argv[1], runner.argv.at(-1)]);

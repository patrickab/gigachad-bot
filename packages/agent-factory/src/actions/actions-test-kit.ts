/**
 * What the tests that run actions (`callAction`) share beside `task/core-test-kit.ts`: starting and reading tasks and
 * waves in its fixture, and a stub of the task runners, for tests of what an action records, answers or sends rather
 * than of the run itself.
 * - `callInProcess`: a stand-in for `factoryCall`, whose every call starts the factory CLI as a child process
 * - `runToolCallsInProcess`: the same for the calls of a tool (`callFactoryToolChild`, `factoryView`), until its undo
 * - `openTestPools`: the real message host with the real kinds, open in this process; `orchestratedWave` sets up the pool
 *   of an orchestrator whose supervising session a test can change
 * - `stubTaskRunners` replaces `startRunner` (`base/lock.ts`) for the whole process: a file using it registers
 *   `afterEach(() => mock.restore())`, else the stub reaches the test files after it
 */
import { spyOn, type Mock } from "bun:test";
import { appendFileSync, mkdirSync } from "node:fs";
import { basename } from "node:path";
import type { Engine } from "harness-bridge";
import type { NewPoolMessage, PoolMessage } from "harness-bridge/message-pools";
import * as cliCalls from "./factory-call.ts";
import { actionView, callFactoryTool } from "./factory-tool.ts";
import { sessionFile } from "../agents/agent-runs.ts";
import { pointClientAt, postMessage } from "../agents/message-client.ts";
import { openMessageHost } from "../agents/message-host.ts";
import { poolName, postAddress } from "../agents/messages.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import type { TaskView, WaveView } from "../answers.ts";
import * as lock from "../base/lock.ts";
import { callAction } from "../core.ts";
import { fakeRecord, makeRepo, recordOf, stateEntry, TAG, TASK_ENTRY, writeSession } from "../task/core-test-kit.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { MESSAGE_KINDS } from "../plan/message-kinds.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import type { TaskRecord } from "../task/tasks.ts";
import { createWave } from "../wave/wave-store.ts";
import { declaration } from "../wave/wave-test-kit.ts";

export type FactoryCall = typeof cliCalls.factoryCall;
const asJson = <Value>(value: Value): Value => JSON.parse(JSON.stringify(value)) as Value;
/** `factoryCall` on this process's core, its params and result JSON as through the child. */
export const callInProcess = (async (action, params, options) => asJson(await callAction(action, asJson(params), options))) as FactoryCall;

export function runToolCallsInProcess(): () => void {
  const toolCall = spyOn(cliCalls, "callFactoryToolChild").mockImplementation(({ params, role, cwd, origin, signal }) => callFactoryTool(params, role, { cwd, origin, signal }));
  const view = spyOn(cliCalls, "factoryView").mockImplementation(async (action, params, result) => actionView(action, params, result));
  return () => {
    toolCall.mockRestore();
    view.mockRestore();
  };
}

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

/** Opens the message host of this case's factory home for this process's client; answers how to close it. */
export async function openTestPools(arrived?: (message: PoolMessage) => void): Promise<() => Promise<void>> {
  const { dir } = toolServerPaths();
  mkdirSync(dir, { recursive: true });
  // Posts never reach a session, so the pools never call their engine.
  const host = await openMessageHost({ kinds: MESSAGE_KINDS, engine: {} as Engine, stateDir: dir, arrived });
  pointClientAt(host);
  return async () => {
    pointClientAt(null);
    await host.close();
  };
}

/** A wave with an orchestrator, of a plan of its own in `repo` that `session` supervises. */
export async function orchestratedWave(repo: string, session: string) {
  mkdirSync(repo, { recursive: true });
  const { plan } = (await openBrainstorm(repo)).logs;
  const planName = `plan-${crypto.randomUUID()}`;
  const store = `${basename(repo)}/${planName}`;
  await appendPlanEvent(store, { kind: "declared", repo, planName, branch: planName, worktree: repo, target: "main", brainstormRepo: repo, origin: null });
  const { id } = await plan.add({ plan_name: planName, approved: "yes" }, "user");
  const supervise = async (sessions: string[]) => void (await plan.edit(id, { factory_plans: [store], sessions }, "factory", (await plan.get(id))!.seq));
  await supervise([session]);

  const wave = crypto.randomUUID();
  // Without an origin no session's look retries it for want of a runner.
  await createWave(declaration(wave, { repo, plan: store, tag: `${planName}/w1`, goal: "a goal", origin: null }));
  const pool = poolName({ kind: "orchestrator", wave });
  const orchestrator = postAddress({ role: "orchestrator", wave });
  const supervisor = postAddress({ role: "supervisor", pool });
  return {
    wave,
    supervisor,
    /** Makes the first of `sessions` the supervising one. */
    supervise,
    tellSupervisor: (text: string) => postMessage({ kind: "message", pool, from: orchestrator, to: supervisor, text }),
    tellOrchestrator: (text: string, data?: NewPoolMessage["data"]) => postMessage({ kind: "message", pool, from: supervisor, to: orchestrator, text, ...(data === undefined ? {} : { data }) }),
  };
}

/** Each command sent through a new runner: the task's id and the command. */
export const sentCommands = (startRunner: Mock<typeof lock.startRunner>) => startRunner.mock.calls.map(([runner]) => [runner.argv[1], runner.argv.at(-1)]);

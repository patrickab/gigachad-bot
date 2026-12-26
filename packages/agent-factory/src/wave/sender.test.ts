/**
 * A message to a running coder names its sender (`messageTask` in `wave-task-steps.ts`), and the orchestrator is told the
 * supervisor's. A process that only holds the task's lock stands in for its runner.
 */
import { afterEach, expect, mock, spyOn, test } from "bun:test";
import { existsSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { PostAddress } from "harness-bridge/message-pools";
import { orchestratedWave } from "../actions/actions-test-kit.ts";
import { callFactoryTool } from "../actions/factory-tool.ts";
import { pendingMessages } from "../agents/message-client.ts";
import { messageData, postAddress } from "../agents/messages.ts";
import { until } from "../base/base-test-kit.ts";
import { callAction } from "../core.ts";
import { caseDir, makeRepo, runnerEnded, runnerHolding, taskEntry, useCoreFixture, writeRestingTask } from "../task/core-test-kit.ts";
import { taskInboxPath } from "../task/launch.ts";
import { taskLockPath } from "../task/tasks.ts";
import { useInProcessPools } from "./in-process-agents-test-kit.ts";
import * as waveStore from "./wave-store.ts";

useInProcessPools();
useCoreFixture();
afterEach(() => mock.restore());

const waitingAt = async (post: PostAddress) => (await pendingMessages(post)).map(({ message }) => message);

test("a message to a running coder carries its sender and reaches no inbox file; only the supervisor's is told to the orchestrator", async () => {
  spyOn(waveStore, "pokeWave").mockResolvedValue(true);
  const repo = makeRepo();
  const { wave } = await orchestratedWave(repo, "session-0");
  const task = taskEntry("a");
  const record = await writeRestingTask(repo, "running", { id: task.id, wave });
  await waveStore.appendWaveEvent(wave, { kind: "tasks", tasks: [task] });
  await waveStore.appendWaveEvent(wave, { kind: "task", key: "a", taskId: record.id, sessionId: record.sessionId });
  await waveStore.appendWaveEvent(wave, { kind: "stage", stage: "building", reason: null });
  const runnerEnd = join(caseDir, "runner-end");
  const runner = await runnerHolding(taskLockPath(record.id), record.sessionId, { ...process.env, FAKE_RUNNER_END: runnerEnd });
  await until(async () => !(await runnerEnded(record)));

  await callAction("tasks.message", { id: record.id, text: "stop here" }, { origin: "session-0" });
  await callFactoryTool({ action: "tasks.message", key: "a", text: "go on" }, "orchestrator", { wave });
  writeFileSync(runnerEnd, "");
  await runner.exited;

  const toCoder = await waitingAt(postAddress({ role: "coder", wave, key: "a" }));
  expect(toCoder.map((message) => [message.text, messageData(message).author])).toEqual([["stop here", "supervisor"], ["go on", undefined]]);
  expect(existsSync(taskInboxPath(record.id))).toBe(false);
  const told = (await waitingAt(postAddress({ role: "orchestrator", wave }))).map(({ text }) => text);
  expect(told).toEqual([expect.stringContaining("stop here")]);
});

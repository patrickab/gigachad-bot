/**
 * The limits of a thread coder (`thread-task.ts`), on the Pi engine with harness-bridge's fake native Pi: a write
 * outside the worktree is refused and leaves no file, and a run whose output reaches `outputStopTokens` ends its round
 * `blocked` with the output-limit reason after the coder's handoff run.
 */
import { expect, test } from "bun:test";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fakePiPrompt, reply, reportUsage, writeFileToolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import { TIERS, type StoredSettings } from "../answers.ts";
import { lockHeld } from "../base/lock.ts";
import { agentConfigPath } from "../base/settings.ts";
import { stopProcesses } from "../base/spawn.ts";
import { callAction, type TaskView } from "../core.ts";
import { caseDir, commitSettings, fakePiEngine, git, makeRepo, recordOf, runnerEnded, until, useCoreFixture } from "./core-test-kit.ts";
import { OUTPUT_LIMIT_REASON } from "./output-limits.ts";
import { lastFactoryState } from "./session-inbox.ts";
import { isResting } from "./state.ts";
import type { TaskRecord } from "./tasks.ts";

useCoreFixture();

const ENGINE_TEST_TIMEOUT_MS = 180_000;
const STATE_WAIT_MS = 90_000;
/** A model the fake Pi harness offers. */
const FAKE_PI_MODEL_ID = "fake/echo";

async function stopToolServer(): Promise<void> {
  const { lock } = toolServerPaths();
  if (!existsSync(lock)) return;
  const pid = Number(readFileSync(lock, "utf8").split(" ")[0]);
  await stopProcesses(async () => ((await lockHeld(lock)) ? [pid] : []), "the tool server");
}

/** Starts a task with `request` on the Pi engine, its repository's settings `settings`; answers its state once it rests and its runner ended. */
async function restedThreadTask(request: string, settings: StoredSettings): Promise<{ repo: string; state: { state: string; reason: string } }> {
  const pi = fakePiEngine(caseDir);
  try {
    writeFileSync(agentConfigPath(), pi.agentsYaml({ agents: true }));
    const modelsPath = join(caseDir, "agent", "factory", "models.yaml");
    writeFileSync(modelsPath, Bun.YAML.stringify([...(Bun.YAML.parse(readFileSync(modelsPath, "utf8")) as string[]), FAKE_PI_MODEL_ID]));
    const repo = makeRepo();
    commitSettings(repo, { models: Object.fromEntries(TIERS.map((tier) => [tier, FAKE_PI_MODEL_ID])), ...settings });
    const record: TaskRecord = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
    const restingState = async () => {
      const last = await lastFactoryState(record.sessionDir, record.sessionId);
      return last !== undefined && isResting(last.state) ? last : undefined;
    };
    await until(async () => (await restingState()) !== undefined && (await runnerEnded(record)), STATE_WAIT_MS);
    return { repo, state: (await restingState())! };
  } finally {
    await stopToolServer();
    await pi.stop();
  }
}

test(
  "a thread coder's write outside its worktree is refused and leaves no file",
  async () => {
    const outside = join(caseDir, "outside.txt");
    const request = fakePiPrompt(writeFileToolCall(outside, "outside\n"), writeFileToolCall("b.txt", "b\n"), reply("added b"));
    const { repo, state } = await restedThreadTask(request, {});
    expect(state.state).toBe("done");
    expect(existsSync(outside)).toBe(false);
    expect(git(repo, "show", "main:b.txt")).toBe("b");
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a thread coder's run past outputStopTokens ends its round blocked with the output-limit reason",
  async () => {
    const { state } = await restedThreadTask(reportUsage(), { outputStopTokens: 1 });
    expect(state).toMatchObject({ state: "blocked", reason: OUTPUT_LIMIT_REASON });
  },
  ENGINE_TEST_TIMEOUT_MS,
);

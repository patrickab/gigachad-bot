/**
 * The limits of a thread coder (`thread-task.ts`), on the Pi engine with harness-bridge's fake native Pi: a write
 * outside the worktree is refused and leaves no file, and a run whose output reaches `outputStopTokens` ends its round
 * `blocked` with the output-limit reason after the coder's handoff run. The path forms that lead out of the worktree
 * are also put to a Pi coder's session (`pi/task-session.ts`), which gets them as the model wrote them.
 */
import { expect, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, symlinkSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext, ToolCallEvent } from "@earendil-works/pi-coding-agent";
import { fakePiPrompt, reply, writeFileToolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import { TIERS, type StoredSettings } from "../answers.ts";
import { lockHeld } from "../base/lock.ts";
import { agentConfigPath } from "../base/settings.ts";
import { stopProcesses } from "../base/spawn.ts";
import { callAction, type TaskView } from "../core.ts";
import { createTaskSession } from "../pi/task-session.ts";
import { caseDir, commitSettings, fakePiEngine, git, makeRepo, recordOf, runnerEnded, TASK_ENTRY, until, useCoreFixture } from "./core-test-kit.ts";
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

type RestedTask = { repo: string; state: { state: string; reason: string } };

/** Starts a task with `request` in a repository `name` of its own with `settings`, `prepare`d before; answers its state once it rests and its runner ended. */
async function restedThreadTask(name: string, request: string, settings: StoredSettings, prepare: (repo: string) => void = () => undefined): Promise<RestedTask> {
  const repo = makeRepo(true, name);
  prepare(repo);
  commitSettings(repo, { models: Object.fromEntries(TIERS.map((tier) => [tier, FAKE_PI_MODEL_ID])), ...settings });
  const record: TaskRecord = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
  const restingState = async () => {
    const last = await lastFactoryState(record.sessionDir, record.sessionId);
    return last !== undefined && isResting(last.state) ? last : undefined;
  };
  await until(async () => (await restingState()) !== undefined && (await runnerEnded(record)), STATE_WAIT_MS);
  return { repo, state: (await restingState())! };
}

test("a Pi coder's file tool is refused every path form that leads out of its worktree", () => {
  const worktree = join(caseDir, "worktree");
  const outside = join(caseDir, "outside");
  mkdirSync(worktree);
  mkdirSync(outside);
  symlinkSync(outside, join(worktree, "linked"));
  const branch = [TASK_ENTRY, { type: "custom", customType: "factory-state", data: { state: "running", round: 1, reason: "start" } }];
  const ctx = { cwd: worktree, sessionManager: { getBranch: () => branch } } as unknown as ExtensionContext;
  const session = createTaskSession({} as ExtensionAPI, () => undefined);
  session.sessionTree(ctx);
  const isRefused = (toolName: string, input: unknown) => session.toolCall({ toolName, input } as ToolCallEvent, ctx)?.block === true;

  const escapes = ["linked/new.txt", "linked/new/deep.txt", "~", "~/new.txt", `@${outside}/new.txt`, "@../new.txt", "@~/new.txt", "@linked/new.txt"];
  const writes = (path: string): [toolName: string, input: unknown][] => [["write", { path }], ["edit", { path }], ["hashline_edit", { input: `[${path}#1A2B]\nPUT 1.=1:\n+x` }]];
  const passed = escapes.flatMap((path) => writes(path).filter(([toolName, input]) => !isRefused(toolName, input)).map(([toolName]) => `${toolName} ${path}`));
  expect(passed).toEqual([]);

  const inside = ["new.txt", "@new.txt", "new/~/deep.txt"];
  expect(inside.filter((path) => isRefused("write", { path }))).toEqual([]);
});

// One test for both limits: the engine's service and the tool server start once for the two tasks.
test(
  "a thread coder's write outside its worktree is refused and leaves no file; a run past outputStopTokens ends its round blocked with the output-limit reason",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml({ agents: true }));
      const modelsPath = join(caseDir, "agent", "factory", "models.yaml");
      writeFileSync(modelsPath, Bun.YAML.stringify([...(Bun.YAML.parse(readFileSync(modelsPath, "utf8")) as string[]), FAKE_PI_MODEL_ID]));

      const outside = join(caseDir, "outside");
      mkdirSync(outside);
      const escapes = [join(outside, "absolute.txt"), "linked/through-symlink.txt", "~/through-home.txt"];
      const linkOutside = (repo: string) => {
        symlinkSync(outside, join(repo, "linked"));
        git(repo, "add", "linked");
        git(repo, "commit", "--quiet", "-m", "a link out of the repository");
      };
      const request = fakePiPrompt(...escapes.map((path) => writeFileToolCall(path, "outside\n")), writeFileToolCall("b.txt", "b\n"), reply("added b"));
      const guarded = await restedThreadTask("guarded", request, {}, linkOutside);
      expect(guarded.state.state).toBe("done");
      expect(git(guarded.repo, "show", "main:b.txt")).toBe("b");
      expect(readdirSync(outside)).toEqual([]);
      expect(existsSync(join(homedir(), "through-home.txt"))).toBe(false);
      // The fake Pi takes `~` for a directory name: a write let through would have landed as `~/through-home.txt`.
      expect(git(guarded.repo, "ls-tree", "-r", "--name-only", "main", "--", "~")).toBe("");

      const limited = await restedThreadTask("limited", fakePiPrompt(reply("a long answer")), { outputStopTokens: 1 });
      expect(limited.state).toMatchObject({ state: "blocked", reason: OUTPUT_LIMIT_REASON });
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

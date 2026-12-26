/**
 * The limits of a thread coder (`thread-task.ts`), on the Pi engine with harness-bridge's fake native Pi: a write
 * outside the worktree is refused and leaves no file (a `hashline_edit` by the paths its input names), and a run whose output reaches `outputStopTokens` ends its round
 * `blocked` with the output-limit reason after the coder's handoff run. The path forms that lead out of the worktree
 * are also put to a Pi coder's session (`pi/task-session.ts`), which gets them as the model wrote them.
 *
 * Of the user's Pi settings the coder's thread gets those that act on a headless run (`agents/thread-agent.ts`), not
 * their default model or tools. The fake Pi takes a default thinking level only at a model switch, not at its start
 * as Pi does, so the case switches the running thread to its own model.
 */
import { expect, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, symlinkSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext, ToolCallEvent } from "@earendil-works/pi-coding-agent";
import type { ModelId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";
import { sessionLaunchPaths } from "../../../harness-bridge/src/pi/launch.ts";
import { busyUntilAborted, FAKE_PI_SECOND_MODEL, fakePiNativeCommand, fakePiPrompt, reply, toolCall, writeFileToolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { sessionThread } from "../agents/agent-runs.ts";
import { agentSessionEntries } from "../agents/thread-transcript.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import { TIERS, type StoredSettings } from "../answers.ts";
import { lockHeld } from "../base/lock.ts";
import { sessionFolder } from "../base/session-move.ts";
import { agentConfigPath } from "../base/settings.ts";
import { stopProcesses } from "../base/spawn.ts";
import { callAction, type TaskView } from "../core.ts";
import { createTaskSession } from "../pi/task-session.ts";
import { commitSettings, fakePiEngine, git, until } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, recordOf, runnerEnded, TASK_ENTRY, useCoreFixture } from "./core-test-kit.ts";
import { OUTPUT_LIMIT_REASON } from "./output-limits.ts";
import { lastFactoryState } from "./session-inbox.ts";
import { isResting } from "./state.ts";
import type { TaskRecord } from "./tasks.ts";

useCoreFixture();

const ENGINE_TEST_TIMEOUT_MS = 180_000;
const STATE_WAIT_MS = 90_000;
/** A model the fake Pi harness offers. */
const FAKE_PI_MODEL_ID = "fake/echo";

/** Paths that lead out of a worktree holding a link `linked` to the directory `outside`, as a model may write them. */
const escapeForms = (outside: string): string[] =>
  ["linked/new.txt", "linked/new/deep.txt", "~", "~/new.txt", `@${outside}/new.txt`, "@../new.txt", "@~/new.txt", "@linked/new.txt", `file://${outside}/new.txt`];
const hashlineInput = (path: string) => ({ input: `[${path}#1A2B]\nPUT 1.=1:\n+x` });

/** Lets thread coders run on the fake Pi's model. */
function useThreadCoders(pi: ReturnType<typeof fakePiEngine>): void {
  writeFileSync(agentConfigPath(), pi.agentsYaml());
  const modelsPath = join(caseDir, "agent", "factory", "models.yaml");
  writeFileSync(modelsPath, Bun.YAML.stringify([...(Bun.YAML.parse(readFileSync(modelsPath, "utf8")) as string[]), FAKE_PI_MODEL_ID]));
}

function linkOutsideIn(repo: string, outside: string): void {
  symlinkSync(outside, join(repo, "linked"));
  git(repo, "add", "linked");
  git(repo, "commit", "--quiet", "-m", "a link out of the repository");
}

async function stopToolServer(): Promise<void> {
  const { lock } = toolServerPaths();
  if (!existsSync(lock)) return;
  const pid = Number(readFileSync(lock, "utf8").split(" ")[0]);
  await stopProcesses(async () => ((await lockHeld(lock)) ? [pid] : []), "the tool server");
}

type RestedTask = { repo: string; record: TaskRecord; state: { state: string; reason: string } };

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
  return { repo, record, state: (await restingState())! };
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

  const writes = (path: string): [toolName: string, input: unknown][] => [["write", { path }], ["edit", { path }], ["hashline_edit", hashlineInput(path)]];
  const passed = escapeForms(outside).flatMap((path) => writes(path).filter(([toolName, input]) => !isRefused(toolName, input)).map(([toolName]) => `${toolName} ${path}`));
  expect(passed).toEqual([]);

  const inside = ["new.txt", "@new.txt", "new/~/deep.txt"];
  expect(inside.filter((path) => isRefused("write", { path }))).toEqual([]);
});

test(
  "a thread coder's hashline_edit outside its worktree is refused in every path form the Pi way refuses",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      useThreadCoders(pi);
      const outside = join(caseDir, "outside");
      mkdirSync(outside);
      const paths = [...escapeForms(outside), "new.txt"];
      const edits = paths.map((path) => toolCall({ name: "hashline_edit", input: hashlineInput(path), output: "edited" }));
      const request = fakePiPrompt(...edits, writeFileToolCall("b.txt", "b\n"), reply("added b"));
      const { record } = await restedThreadTask("hashline", request, {}, (repo) => linkOutsideIn(repo, outside));

      const entries = await agentSessionEntries({ dir: record.sessionDir, id: record.sessionId });
      type ToolResult = { role: string; toolName: string; isError: boolean };
      const results = entries.flatMap((entry) => (entry.type === "message" ? [entry.message as ToolResult] : []));
      const isRefused = results.filter((message) => message.role === "toolResult" && message.toolName === "hashline_edit").map((message) => message.isError);
      expect(isRefused).toEqual(paths.map((path) => path !== "new.txt"));
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

// One test for both limits: the engine's service and the tool server start once for the two tasks.
test(
  "a thread coder's write outside its worktree is refused and leaves no file; a run past outputStopTokens ends its round blocked with the output-limit reason",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      useThreadCoders(pi);

      const outside = join(caseDir, "outside");
      mkdirSync(outside);
      const escapes = [join(outside, "absolute.txt"), "linked/through-symlink.txt", "~/through-home.txt"];
      const request = fakePiPrompt(...escapes.map((path) => writeFileToolCall(path, "outside\n")), writeFileToolCall("b.txt", "b\n"), reply("added b"));
      const guarded = await restedThreadTask("guarded", request, {}, (repo) => linkOutsideIn(repo, outside));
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

// Last: its cancel binds this process's `connectEngine` to the case's engine.
test(
  "a thread coder launched without a thinking level runs at the user's default level and has the user's retry settings, while the user's default model and tools do not reach it",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      useThreadCoders(pi);
      const headlessSettings = { defaultThinkingLevel: "high", retry: { maxRetries: 7 } };
      const launchSettings = { defaultProvider: FAKE_PI_SECOND_MODEL.provider, defaultModel: FAKE_PI_SECOND_MODEL.id, defaultTools: ["read"] };
      writeFileSync(join(pi.agentDir, "settings.json"), JSON.stringify({ ...headlessSettings, ...launchSettings }));
      const repo = makeRepo(true, "settings");
      commitSettings(repo, { models: Object.fromEntries(TIERS.map((tier) => [tier, FAKE_PI_MODEL_ID])) });
      const request = fakePiPrompt(writeFileToolCall("started.txt", "s\n"), busyUntilAborted());
      const record = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
      const session = { dir: record.sessionDir, id: record.sessionId };
      await until(() => existsSync(join(sessionFolder(session), "started.txt")), STATE_WAIT_MS);

      const engine = await connectPi({ agentDir: pi.agentDir, stateDir: pi.stateDir, piCommand: fakePiNativeCommand() });
      try {
        const thread = (await sessionThread(session))!;
        const threadSettingsPath = join(sessionLaunchPaths(pi.stateDir, thread).agentDir, "settings.json");
        expect(JSON.parse(readFileSync(threadSettingsPath, "utf8"))).toEqual(headlessSettings);
        const switched = await engine.setModel(thread, { model: FAKE_PI_MODEL_ID as ModelId });
        expect(switched).toMatchObject({ model: FAKE_PI_MODEL_ID, thinking: headlessSettings.defaultThinkingLevel });
      } finally {
        await engine.close();
        await callAction("tasks.cancel", { id: record.id });
        await until(() => runnerEnded(record), STATE_WAIT_MS);
      }
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

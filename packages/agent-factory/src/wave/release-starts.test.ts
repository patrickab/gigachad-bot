/**
 * Which release a wave's and a task's runner starts from, and that a start from an older release does its work there
 * (contract release-starts), over releases with the package's real code. A runner that is only asked which release it
 * runs from is a stand-in (`stand-in-runners-test-kit.ts`): its command line names the release as a real one's does.
 */
import { describe, expect } from "bun:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { appendFileSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../core.ts";
import { caseTests, failure, git, makeCurrentRelease, until } from "../base/base-test-kit.ts";
import { ID_1, messagesTaken, recordById, spec, stateEntry, taskOf, useCoreFixture, writeRestingTask } from "../task/core-test-kit.ts";
import { getWave, registeredRepo, startTask, startWave } from "../actions/actions-test-kit.ts";
import { liveRunners, stopRunners } from "../task/launch.ts";
import { listTasks, type TaskRecord } from "../task/tasks.ts";
import { installStandInRunners } from "./stand-in-runners-test-kit.ts";
import { useInProcessAgents } from "./in-process-agents-test-kit.ts";
import { appendWaveEvent, createWave, listWaves, liveWaveRunners, readWave, pokeWave, pokeWaveRunner, stopWaveRunners } from "./wave-store.ts";
import { declaration } from "./wave-test-kit.ts";
import { postAddress } from "../agents/messages.ts";
import { sessionFile } from "../agents/agent-runs.ts";
import { NO_USAGE } from "../base/util.ts";
import { ASSIGNMENT_ENV } from "../base/thread-record.ts";

const agents = useInProcessAgents();
useCoreFixture();

// A suite that runs inside a factory pi would give the chats its role.
const test = caseTests(() => {
  delete process.env[ASSIGNMENT_ENV];
});

const COMMIT_A = "a".repeat(40);
const COMMIT_B = "b".repeat(40);

/** The release commits the command lines of the processes `pids` name. */
const releasesOf = (pids: number[]): (string | undefined)[] => pids.map((pid) => readFileSync(`/proc/${pid}/cmdline`, "utf8").match(/\/releases\/([0-9a-f]{40})\//)?.[1]);

/** The record of the wave's task `key` once its runner runs. */
async function runningTask(wave: string, key: string): Promise<TaskRecord> {
  await until(async () => taskOf(await getWave(wave), key).state === "running");
  return recordById(taskOf(await getWave(wave), key).taskId);
}

const WAVE_RUNNER = "src/wave/wave-runner.ts";
const TASK_RUNNER = "src/task/runner.ts";

const CHAT = "chat-session";

type ToolAnswer = { content: { text: string }[]; isError?: boolean };
type Execute = (id: string, params: unknown, signal: undefined, onUpdate: undefined, context: unknown) => Promise<ToolAnswer>;

/** What a chat in `repo` that loaded the plugin from the release at `root` calls: its `factory` and `brainstorm` tools, answering their text. */
async function openChat(root: string, repo: string) {
  const { registerFactoryTool } = (await import(join(root, "src/pi/register-factory-tool.ts"))) as typeof import("../pi/register-factory-tool.ts");
  const { createScoutTracker } = (await import(join(root, "src/actions/spawn-subagent-tool.ts"))) as typeof import("../actions/spawn-subagent-tool.ts");
  const { supervisorBrainstormTool } = (await import(join(root, "src/actions/brainstorm-session.ts"))) as typeof import("../actions/brainstorm-session.ts");
  const { openBrainstorm } = (await import(join(root, "src/plan/brainstorm.ts"))) as typeof import("../plan/brainstorm.ts");
  let execute: Execute | undefined;
  const pi = { registerTool: (tool: { execute: Execute }) => (execute = tool.execute) } as unknown as ExtensionAPI;
  registerFactoryTool(pi, createScoutTracker({ isCoder: () => false }), { agentText: false });
  const context = { cwd: repo, sessionManager: { getSessionId: () => CHAT, getBranch: () => [] } };
  const brainstormTool = supervisorBrainstormTool(await openBrainstorm(repo, CHAT), CHAT);
  const text = (answer: ToolAnswer) => answer.content.map((part) => part.text).join("\n");
  return {
    factory: async (params: Record<string, unknown>) => text(await execute!("call", params, undefined, undefined, context)),
    brainstorm: async (params: Record<string, unknown>) => text((await brainstormTool.execute("call", params)) as ToolAnswer),
  };
}

/** Replaces `text`, which the file `path` of the release at `root` holds, by `replacement`. */
function changeSource(root: string, path: string, text: string, replacement: string): void {
  const source = readFileSync(join(root, path), "utf8");
  if (!source.includes(text)) throw new Error(`${path} does not hold ${text}`);
  writeFileSync(join(root, path), source.replace(text, replacement));
}

/** A key of `factory.yaml` only a changed release knows. */
const NEW_KEY = "known_to_b_only";

function commitNewKey(repo: string): void {
  appendFileSync(join(repo, "factory.yaml"), `${NEW_KEY}: true\n`);
  git(repo, "commit", "--quiet", "--all", "-m", "chore: use the new key");
}

/** Replaces the `entry` of the release at `root` by `script`. */
const breakRunner = (root: string, entry: string, script: string): void => writeFileSync(join(root, entry), script);

describe("the release a start runs on", () => {
  test("a live wave keeps its release and its tasks follow it; every new start runs from the current one", async () => {
    installStandInRunners(["task"]);
    const repo = await registeredRepo();
    makeCurrentRelease(COMMIT_A);
    const wave = await startWave(repo, [spec("a")]);
    const taskA = await runningTask(wave.id, "a");
    const waveRunner = await liveWaveRunners(wave.id);
    expect(releasesOf(waveRunner)).toEqual([COMMIT_A]);

    makeCurrentRelease(COMMIT_B);
    // Started by the wave itself, and by this process, which runs neither release.
    await callAction("waves.add", { id: wave.id, tasks: [spec("b")] });
    expect(releasesOf(await liveRunners(await runningTask(wave.id, "b")))).toEqual([COMMIT_A]);
    await stopRunners(taskA);
    await callAction("tasks.retry", { id: taskA.id });
    expect(releasesOf(await liveRunners(taskA))).toEqual([COMMIT_A]);
    expect(await liveWaveRunners(wave.id)).toEqual(waveRunner);

    installStandInRunners();
    const laterWave = await startWave(repo, [spec("c")], { tag: "factory/w2" });
    expect(releasesOf(await liveWaveRunners(laterWave.id))).toEqual([COMMIT_B]);
    expect(releasesOf(await liveRunners(await startTask(repo)))).toEqual([COMMIT_B]);

    await stopWaveRunners(wave.id);
    expect(await pokeWave(wave.id)).toBe(true);
    expect(releasesOf(await liveWaveRunners(wave.id))).toEqual([COMMIT_B]);
  }, 60_000);

  test("a current release whose runners cannot run fails the start naming its commit, leaves nothing, and a live wave goes on", async () => {
    installStandInRunners();
    const repo = await registeredRepo();
    const wave = await startWave(repo, [spec("a")]);
    const waveRunner = await liveWaveRunners(wave.id);
    expect(waveRunner).toHaveLength(1);
    const branches = git(repo, "branch", "--list");

    installStandInRunners([]);
    const broken = makeCurrentRelease(COMMIT_B);
    breakRunner(broken, WAVE_RUNNER, 'throw new Error("broken release");\n');
    breakRunner(broken, TASK_RUNNER, 'console.error("broken release");\nprocess.exit(1);\n');
    for (const start of [() => startWave(repo, [spec("c")], { tag: "factory/w2" }), () => startTask(repo)]) {
      const error = await failure(start());
      expect(error.code).toBe("failed");
      expect(error.message).toContain(COMMIT_B);
      // The cause as the runner stated it, ending the message: neither Bun's stack nor its version line.
      expect(error.message).toMatch(/\((error: )?broken release\)$/);
    }
    expect(git(repo, "branch", "--list")).toBe(branches);
    expect((await listWaves({ scope: "all" })).map((file) => file.declaration.id)).toEqual([wave.id]);
    expect(await listTasks()).toEqual([]);

    // Its runner starts the added task from its own release: "a live wave keeps its release and its tasks follow it".
    await callAction("waves.add", { id: wave.id, tasks: [spec("b")] });
    expect((await getWave(wave.id)).tasks.map((task) => task.key)).toEqual(["a", "b"]);
    expect(await liveWaveRunners(wave.id)).toEqual(waveRunner);
  }, 60_000);

  test("a failed start names its own error, never that of an earlier start in the same log", async () => {
    installStandInRunners();
    const repo = await registeredRepo();
    const wave = await startWave(repo, [spec("a")]);
    await stopWaveRunners(wave.id);
    installStandInRunners([]);
    const root = makeCurrentRelease(COMMIT_A);
    breakRunner(root, WAVE_RUNNER, 'throw new Error("older failure");\n');
    expect((await failure(pokeWaveRunner(wave.id))).message).toContain("older failure");
    breakRunner(root, WAVE_RUNNER, "process.exit(1);\n");
    expect((await failure(pokeWaveRunner(wave.id))).message).not.toContain("older failure");
  }, 60_000);
});

describe("a start from an older release", () => {
  test("a chat starts a wave, a lone task and an approved plan in the current release as their origin, its reads stay on its own", async () => {
    installStandInRunners();
    const repo = await registeredRepo();
    const chatRoot = makeCurrentRelease(COMMIT_A);
    changeSource(chatRoot, "src/actions/actions-tasks.ts", '"no tasks"', '"no tasks, says A"');
    const chat = await openChat(chatRoot, repo);
    const keysTable = "export const KEYS: Record<string, { schema: Schema; default?: unknown; form: FormFields }> = {";
    changeSource(makeCurrentRelease(COMMIT_B), "src/base/config.ts", keysTable, `${keysTable} ${NEW_KEY}: { schema: bool(), form: {} },`);
    commitNewKey(repo);

    expect(await chat.factory({ action: "tasks.list" })).toContain("no tasks, says A");

    await chat.factory({ action: "waves.start", tag: "factory/w1", title: "feat: Wave one", request: "review the wave", tasks: [spec("a")] });
    await chat.factory({ action: "tasks.start", title: "feat: add b", request: "add b.txt" });
    await chat.brainstorm({ record: "specification", op: "add", data: { plan_name: "p", title: "feat: c", today: [], requirements: ["REQ c"], constraints: [] } });
    const approval = await chat.brainstorm({ record: "plan", op: "add", data: { plan_name: "p", approved: "yes" } });
    expect(approval).toContain("declared waves p/");

    const waves = (await listWaves()).map((file) => file.declaration);
    expect(waves.map(({ plan, origin }) => ({ isPlanned: plan !== null, origin })).sort((left, right) => Number(left.isPlanned) - Number(right.isPlanned))).toEqual([
      { isPlanned: false, origin: CHAT },
      { isPlanned: true, origin: CHAT },
    ]);
    for (const wave of waves) expect(releasesOf(await liveWaveRunners(wave.id))).toEqual([COMMIT_B]);
    const [loneTask] = (await listTasks()).filter((record) => record.wave === null);
    expect(loneTask.origin).toBe(CHAT);
    expect(releasesOf(await liveRunners(loneTask))).toEqual([COMMIT_B]);
  }, 60_000);

  test("a wave of an older release goes on, runs the gates it knows and tells its supervisor once of a newer release's key", async () => {
    installStandInRunners(["task"]);
    const repo = await registeredRepo();
    const gateRuns = join(repo, "..", "gate-runs");
    writeFileSync(join(repo, "factory.yaml"), `gates:\n  - [sh, -c, 'echo ran >> ${gateRuns}']\nrender_map: false\n`);
    git(repo, "commit", "--quiet", "--all", "-m", "chore: a gate that leaves a trace");
    makeCurrentRelease(COMMIT_A);
    const wave = await startWave(repo, [spec("a")]);
    const task = await runningTask(wave.id, "a");
    const [waveRunner] = await liveWaveRunners(wave.id);

    makeCurrentRelease(COMMIT_B);
    commitNewKey(repo);
    git(repo, "worktree", "add", "--quiet", "../work", wave.branch);
    const work = join(repo, "../work");
    git(work, "merge", "--quiet", "main");
    writeFileSync(join(work, "added.txt"), "added\n");
    git(work, "add", "-A");
    git(work, "commit", "--quiet", "-m", "feat: add a");
    const tip = git(work, "rev-parse", "HEAD");
    git(repo, "worktree", "remove", work);
    await appendWaveEvent(wave.id, { kind: "review", round: 1, commit: tip, sessionId: null, agent: { tier: "big", model: "test/reviewer", thinking: null }, verdict: "approved", status: "ok", findings: [], usage: NO_USAGE, wallMs: 0 });
    await stopRunners(task);
    const session = await sessionFile({ dir: task.sessionDir, id: task.sessionId });
    appendFileSync(session!, `${JSON.stringify(stateEntry("done"))}\n`);
    await pokeWave(wave.id);
    expect(releasesOf([waveRunner])).toEqual([COMMIT_A]);
    await until(async () => (await getWave(wave.id)).stage !== "building" && !(await getWave(wave.id)).running, 40_000);

    expect((await readWave(wave.id)).fold).toMatchObject({ stage: "merged", detail: null });
    expect(readFileSync(gateRuns, "utf8")).toContain("ran\n");
    const notes = (await readWave(wave.id)).events.filter((event) => event.kind === "note");
    expect(notes).toEqual([expect.objectContaining({ by: "release", text: expect.stringContaining(NEW_KEY) })]);
  }, 60_000);

  test("a refusal reaches the chat as the action made it, a CLI that cannot run with its release and cause", async () => {
    const repo = await registeredRepo();
    const params = { action: "tasks.start", title: "no conventional title", request: "add b.txt" };
    // Without a release yet: the action runs in this process.
    const refusal = await failure(callAction("tasks.start", { title: params.title, request: params.request }, { cwd: repo }));
    const chat = await openChat(makeCurrentRelease(COMMIT_A), repo);
    const root = makeCurrentRelease(COMMIT_B);
    expect(await chat.factory(params)).toStartWith(`${refusal.code}: ${refusal.message}`);

    breakRunner(root, "src/cli.ts", 'throw new Error("broken release");\n');
    const answer = await chat.factory({ ...params, title: "feat: add b" });
    expect(answer).toStartWith("failed: ");
    expect(answer).toContain(COMMIT_B);
    expect(answer).toContain("(error: broken release)");
    expect(await listTasks()).toEqual([]);
  }, 60_000);

  test("a blocked task's retry fails naming the release whose runner cannot run; one that runs passes on the orchestrator's message as its own", async () => {
    const repo = await registeredRepo();
    makeCurrentRelease(COMMIT_A);
    const wave = crypto.randomUUID();
    await createWave(declaration(wave, { repo, plan: "plan", goal: "GOAL" }));
    await appendWaveEvent(wave, { kind: "tasks", tasks: [{ ...spec("a"), after: [], id: ID_1 }] });
    const record = await writeRestingTask(repo, "blocked", { id: ID_1, wave });
    const root = makeCurrentRelease(COMMIT_B);
    const runner = readFileSync(join(root, TASK_RUNNER), "utf8");
    breakRunner(root, TASK_RUNNER, 'throw new Error("broken release");\n');
    const error = await failure(callAction("tasks.retry", { id: record.id }));
    expect(error.code).toBe("failed");
    expect(error.message).toContain(COMMIT_B);
    expect(error.message).toContain("broken release");

    writeFileSync(join(root, TASK_RUNNER), runner);
    agents.isolated();
    await callAction("tasks.retry", { id: record.id, message: "try the other way" }, { sender: "orchestrator" });
    await until(async () => (await messagesTaken(record)).length > 0);
    const [taken] = await messagesTaken(record);
    expect(taken).toStartWith("Message ");
    expect(taken).toContain(postAddress({ role: "orchestrator", wave }));
    expect(taken).toContain("try the other way");
    // The cleanup ends the tool server before the runners: one still at work would start another.
    await stopRunners(record);
  }, 60_000);
});

/**
 * What a wave's running agents keep when the engine service ends during their turn, on the real Pi service with
 * harness-bridge's fake native Pi: the wave blocks naming the engine, `waves.retry` continues it, and a service still
 * away at a retry blocks it again. Coders go on in their threads with their work; a reviewer judges anew; an
 * orchestrator is prompted again and finds what it had written.
 * - The orchestrator's script reaches it as a supervisor's message, which every turn repeats until one settles, so its
 *   retried turn writes the same task and contract again
 * - The reviewer's prompt holds the tasks' requests, and the fake plays what it holds: a coder's script only pauses its
 *   turn and answers (one coder with an approving verdict), which makes the reviewer's turn take as long and approve.
 *   The test writes the coder's work into its worktree during the pause
 * - Once a test has lost the engine for the last time, `endTurnPauses` takes the pauses out of the requests: the
 *   reviewer's last turn approves at once, a retried coder's prompt holds none anyway
 */
import { expect, test } from "bun:test";
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { callServerTool, fakePiPrompt, streamedText } from "../../../harness-bridge/test/support/fakePi.ts";
import { sessionThread } from "../agents/agent-runs.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import { TIERS } from "../answers.ts";
import { lockHeld } from "../base/lock.ts";
import { sessionFolder } from "../base/session-move.ts";
import { agentConfigPath } from "../base/settings.ts";
import { writeStore } from "../base/store-test-kit.ts";
import { stopProcesses } from "../base/spawn.ts";
import { callAction } from "../core.ts";
import { commitSettings, fakePiEngine, git, until, type FakePiEngine } from "../base/base-test-kit.ts";
import { caseDir, runnerEnded, useCoreFixture } from "../task/core-test-kit.ts";
import { getWave, registeredRepo, startWave } from "../actions/actions-test-kit.ts";
import { lastFactoryState } from "../task/session-inbox.ts";
import { listTasks, type TaskRecord } from "../task/tasks.ts";
import { readContract } from "./contracts.ts";
import { appendWaveEvent, readWave } from "./wave-store.ts";

useCoreFixture();

const ENGINE_TEST_TIMEOUT_MS = 180_000;
const STATE_WAIT_MS = 60_000;
const FAKE_PI_MODEL_ID = "fake/echo";
/** How long a coder's turn stays open, in which the test stops the service. */
const TURN_PAUSE_MS = 5_000;
const TASK_KEYS = ["a", "b"];

/** A repository whose waves run as threads of the engine `pi` on the fake model. */
async function makeThreadRepo(pi: FakePiEngine): Promise<string> {
  writeFileSync(agentConfigPath(), pi.agentsYaml());
  const modelsPath = join(caseDir, "agent", "factory", "models.yaml");
  writeFileSync(modelsPath, Bun.YAML.stringify([...(Bun.YAML.parse(readFileSync(modelsPath, "utf8")) as string[]), FAKE_PI_MODEL_ID]));
  const repo = await registeredRepo();
  writeFileSync(join(repo, "factory.yaml"), "task_gates: []\n");
  git(repo, "add", "-A");
  git(repo, "commit", "-qm", "chore: settings");
  commitSettings(repo, { models: Object.fromEntries(TIERS.map((tier) => [tier, FAKE_PI_MODEL_ID])) });
  return repo;
}

/** The turns of `role`'s threads that took their prompt. */
function startedTurns(pi: FakePiEngine, role: "coder" | "reviewer"): number {
  const sessions = join(pi.agentDir, "sessions");
  const files = existsSync(sessions) ? [...new Bun.Glob("**/*.jsonl").scanSync(sessions)] : [];
  const contents = files.map((file) => readFileSync(join(sessions, file), "utf8"));
  return contents.filter((content) => content.includes(`"name":"${role}:`) && content.includes('"role":"user"')).length;
}

const sessionOf = (record: TaskRecord) => ({ dir: record.sessionDir, id: record.sessionId });

const tasksOf = async (waveId: string) => (await listTasks()).filter((task) => task.wave === waveId);

/** The script of the coder of `key`: a pause, then its part of the verdict. The reviewer's one answer joins both parts. */
function coderScript(key: string, pauseMs: number): string {
  const verdict = key === TASK_KEYS[0] ? JSON.stringify({ findings: [] }) : "";
  return fakePiPrompt(streamedText([verdict], { pauseMs }));
}

/** Rewrites the requests of the blocked wave: what plays them from now on answers without a pause. */
async function endTurnPauses(waveId: string): Promise<void> {
  for (const key of TASK_KEYS) await appendWaveEvent(waveId, { kind: "update", key, request: coderScript(key, 0) });
}

/** A wave of two coders in the middle of their turns, each with an uncommitted file `<key>.new`. */
async function startBusyWave(pi: FakePiEngine) {
  const repo = await makeThreadRepo(pi);
  const tasks = TASK_KEYS.map((key) => ({ key, title: `feat: add ${key}`, request: coderScript(key, TURN_PAUSE_MS), review: false }));
  const wave = await startWave(repo, tasks);
  await until(() => startedTurns(pi, "coder") === TASK_KEYS.length, STATE_WAIT_MS);
  const records = await tasksOf(wave.id);
  // The runner records a thread once its start returned, which its turn can precede.
  await until(async () => (await Promise.all(records.map((record) => sessionThread(sessionOf(record))))).every((thread) => thread !== null), STATE_WAIT_MS);
  for (const record of records) {
    const key = TASK_KEYS.find((candidate) => record.title.endsWith(candidate))!;
    writeFileSync(join(sessionFolder(sessionOf(record)), `${key}.new`), `${key}\n`);
  }
  return { repo, wave, records };
}

/** Keeps every new service from starting, as an engine that is down; answers the undo. */
function keepServiceAway(pi: FakePiEngine): () => void {
  const movedAside = `${pi.stateDir}.away`;
  mkdirSync(pi.stateDir, { recursive: true });
  renameSync(pi.stateDir, movedAside);
  writeFileSync(pi.stateDir, "");
  return () => {
    rmSync(pi.stateDir);
    renameSync(movedAside, pi.stateDir);
  };
}

/** Ends the service without letting it tell anyone, as a crash does. */
function killService(pi: FakePiEngine): void {
  const log = readFileSync(join(pi.stateDir, "service.log"), "utf8");
  const pid = [...log.matchAll(/^Pi service (\d+) serves /gm)].at(-1)![1];
  process.kill(Number(pid), "SIGKILL");
}

async function stopServices(pi: FakePiEngine): Promise<void> {
  const { lock } = toolServerPaths();
  if (existsSync(lock)) {
    const pid = Number(readFileSync(lock, "utf8").split(" ")[0]);
    await stopProcesses(async () => ((await lockHeld(lock)) ? [pid] : []), "the tool server");
  }
  await pi.stop();
}

/** Waits until the wave rests blocked and the runners of its tasks ended. */
async function blocked(waveId: string) {
  await until(async () => {
    const haveRunnersEnded = await Promise.all((await tasksOf(waveId)).map(runnerEnded));
    return (await getWave(waveId)).stage === "blocked" && haveRunnersEnded.every(Boolean);
  }, STATE_WAIT_MS);
  return getWave(waveId);
}

async function expectLanded(repo: string, waveId: string): Promise<void> {
  await until(async () => (await getWave(waveId)).stage === "merged", STATE_WAIT_MS);
  for (const key of TASK_KEYS) expect(git(repo, "show", `main:${key}.new`)).toBe(key);
}

test(
  "coders that lose the engine block the wave; a retry without it blocks again, one with it continues their threads and work",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const { repo, wave, records } = await startBusyWave(pi);
      const threads = await Promise.all(records.map((record) => sessionThread(sessionOf(record))));

      await pi.stop();
      const lost = await blocked(wave.id);
      expect(lost.reason).toBe("infra");
      expect(lost.detail).toMatch(/task [ab] lost the engine/);
      const reasons = await Promise.all(records.map(async (record) => (await lastFactoryState(record.sessionDir, record.sessionId))?.reason));
      expect(reasons).toEqual(records.map(() => expect.stringMatching(/^engine: /)));

      await pi.stop();
      const restoreService = keepServiceAway(pi);
      const { refused } = (await callAction("waves.retry", { id: wave.id })) as { refused: { id: string }[] };
      expect(refused.map(({ id }) => id).sort()).toEqual(records.map((record) => record.id).sort());
      expect((await blocked(wave.id)).detail).toContain("lost the engine");
      restoreService();

      await endTurnPauses(wave.id);
      await callAction("waves.retry", { id: wave.id });
      await expectLanded(repo, wave.id);
      expect(await Promise.all(records.map((record) => sessionThread(sessionOf(record))))).toEqual(threads);
    } finally {
      await stopServices(pi);
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "coders whose service dies and stays away block the wave; with it back a retry continues their threads and work",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const { repo, wave, records } = await startBusyWave(pi);
      const threads = await Promise.all(records.map((record) => sessionThread(sessionOf(record))));

      killService(pi);
      const restoreService = keepServiceAway(pi);
      const lost = await blocked(wave.id);
      expect(lost.reason).toBe("infra");
      const reasons = await Promise.all(records.map(async (record) => (await lastFactoryState(record.sessionDir, record.sessionId))?.reason));
      expect(reasons).toEqual(records.map(() => expect.stringMatching(/^engine: /)));
      restoreService();

      await endTurnPauses(wave.id);
      await callAction("waves.retry", { id: wave.id });
      await expectLanded(repo, wave.id);
      expect(await Promise.all(records.map((record) => sessionThread(sessionOf(record))))).toEqual(threads);
    } finally {
      await stopServices(pi);
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

/** Waits until a turn of the wave's orchestrator closed; fails at once on a blocked wave, showing why. */
async function orchestrated(waveId: string): Promise<void> {
  const isOrchestrated = async () => (await readWave(waveId)).events.some((event) => event.kind === "orchestrated");
  await until(async () => (await isOrchestrated()) || (await getWave(waveId)).stage === "blocked", STATE_WAIT_MS);
  const { stage, detail } = await getWave(waveId);
  expect({ stage, detail, isOrchestrated: await isOrchestrated() }).toMatchObject({ isOrchestrated: true });
}

/** A turn that adds task `a` and writes the contract `seam`, then stays open in its closing until the file `heldBy` exists. */
function orchestratorScript(waveId: string, heldBy: string): string {
  const tasks = [{ key: "a", title: "feat: add a", request: "add a", review: false }];
  const closing = JSON.stringify({ summary: "orchestrated", decisions: [{ decision: "one task", reason: "it is small" }] });
  return fakePiPrompt(
    callServerTool("factory", "contract_write", { name: "seam", op: { op: "write_doc", text: "SEAM" } }),
    callServerTool("factory", "factory", { action: "waves.add", id: waveId, tasks }),
    streamedText([closing, "\n"], { pauseMs: 0, heldBy }),
  );
}

/** The keys of the wave's tasks and how often it lists the contract `seam`, with that contract's text. */
async function writtenByOrchestrator(waveId: string) {
  const { fold } = await readWave(waveId);
  return {
    tasks: fold.tasks.map(({ key }) => key),
    seamListings: (fold.contracts ?? []).filter((name) => name === "seam").length,
    seam: [...(await readContract(fold.plan!, "seam")).values()],
  };
}

test(
  "an orchestrator that loses the engine blocks the wave; a retry without it blocks again, one with it keeps what it wrote",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const repo = await makeThreadRepo(pi);
      writeStore(join(caseDir, "stores"), "engine", { memories: {}, docs: {}, dirs: ["run"] });
      const closingReleased = join(caseDir, "closing-released");
      // Away from the start, so the script is there before the first turn that reaches the engine.
      let restoreService = keepServiceAway(pi);
      const wave = await startWave(repo, undefined, { goal: "GOAL", plan: "engine" });
      await blocked(wave.id);
      // Through the log: the tool server that holds the message pools does not start without the service.
      await appendWaveEvent(wave.id, { kind: "message", text: orchestratorScript(wave.id, closingReleased) });
      restoreService();
      await callAction("waves.retry", { id: wave.id });
      // Both writes are done; the turn is held in its closing.
      await until(() => existsSync(`${closingReleased}.asked`), STATE_WAIT_MS);
      await until(async () => (await getWave(wave.id)).tasks.length === 1, STATE_WAIT_MS);
      await until(async () => (await tasksOf(wave.id)).length === 1 && (await runnerEnded((await tasksOf(wave.id))[0])), STATE_WAIT_MS);
      const written = await writtenByOrchestrator(wave.id);
      expect(written).toMatchObject({ tasks: ["a"], seamListings: 1 });

      await pi.stop();
      const lost = await blocked(wave.id);
      expect(lost.reason).toBe("infra");
      expect(lost.detail).toMatch(/the orchestrator failed: .*Pi (service|process)/);

      await pi.stop();
      restoreService = keepServiceAway(pi);
      await callAction("waves.retry", { id: wave.id });
      const stillLost = await blocked(wave.id);
      expect(stillLost.reason).toBe("infra");
      // The retry finds the old service gone or none to start.
      expect(stillLost.detail).toMatch(/the orchestrator failed: .*Pi (service|engine)/);
      restoreService();

      writeFileSync(closingReleased, "");
      await callAction("waves.retry", { id: wave.id });
      await orchestrated(wave.id);
      expect(await writtenByOrchestrator(wave.id)).toEqual(written);
    } finally {
      await stopServices(pi);
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a reviewer that loses the engine blocks the wave; a retry without it blocks again, one with it lands the wave",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const { repo, wave } = await startBusyWave(pi);
      // It plays the coders' pauses, so the service stops during its turn.
      await until(() => startedTurns(pi, "reviewer") === 1, STATE_WAIT_MS);

      await pi.stop();
      const lost = await blocked(wave.id);
      expect(lost.reason).toBe("review_failed");
      expect(lost.detail).toMatch(/Pi (service|process)/);

      await pi.stop();
      const restoreService = keepServiceAway(pi);
      await callAction("waves.retry", { id: wave.id });
      const stillLost = await blocked(wave.id);
      expect(stillLost.reason).toBe("review_failed");
      expect(stillLost.detail).toContain("Pi engine, which cannot be reached");
      restoreService();

      await endTurnPauses(wave.id);
      await callAction("waves.retry", { id: wave.id });
      await expectLanded(repo, wave.id);
    } finally {
      await stopServices(pi);
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

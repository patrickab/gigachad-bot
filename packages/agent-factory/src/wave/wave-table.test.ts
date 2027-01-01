/** A final wave's kept table (`wave-table.ts`, `wave-kept.ts`): its rows and role figures, and that it outlives the session files. */
import { expect, spyOn } from "bun:test";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { HarnessId, ModelId } from "harness-bridge";
import { fakePiPrompt, reply } from "../../../harness-bridge/test/support/fakePi.ts";
import { recordSessionThread } from "../agents/agent-runs.ts";
import { fakePiEngine } from "../base/base-test-kit.ts";
import { closeEngine, connectEngine } from "../base/engine.ts";
import { agentConfigPath } from "../base/settings.ts";
import { orchestratorHome } from "./orchestrator.ts";
import { recordWaveKept } from "./wave-kept.ts";
import { appendWaveEvent, readWave, waveReviewsDir } from "./wave-store.ts";
import { runWave } from "./wave-runner.ts";
import { waveTable } from "./wave-table.ts";
import * as waveViews from "./wave-views.ts";
import { caseDir, endedScout, seedAgentRecord, seedOrchestratorRecord, sessionCall, sessionPath, useWaveFixture, WAVE, waveRepo, writeJsonl } from "./wave-test-kit.ts";
import { TASK_ENTRY } from "../task/core-test-kit.ts";

const test = useWaveFixture();
const ENGINE_TEST_TIMEOUT_MS = 60_000;

test("a final wave keeps its table with one row per agent, and answers it after the session files are gone", async () => {
  const repo = await waveRepo();
  const wave = WAVE();
  const { dir: orchestratorDir, sessionId } = orchestratorHome(wave);
  const prompt = { type: "message", timestamp: "2026-01-01T00:00:01.000Z", message: { role: "user", content: [{ type: "text", text: "orchestrate" }] } };
  writeJsonl(join(orchestratorDir, `0_${sessionId}.jsonl`), [prompt, sessionCall("2026-01-01T00:00:02.000Z", 0.1)]);
  await seedOrchestratorRecord(wave);
  writeJsonl(join(waveReviewsDir(wave), `0_${wave}.jsonl`), [sessionCall("2026-01-01T00:00:03.000Z", 0.2)]);
  await seedAgentRecord(`reviewer:${wave}`, "reviewer", { kind: "wave", id: wave }, { dir: waveReviewsDir(wave), id: wave });
  const scoutSession = await endedScout({ kind: "wave", id: wave }, repo, null, "2026-01-01T00:00:04.000Z", [sessionCall("2026-01-01T00:00:04.000Z", 0.3)]);
  await appendWaveEvent(wave, { kind: "stage", stage: "merged", reason: null });
  await recordWaveKept(wave);

  const kept = (await readWave(wave)).fold.kept!.table;
  const roleFiguresOf = (row: (typeof kept.rows)[number]) => [row.coder, row.orchestrator, row.reviewer, row.scout].flatMap((figures, index) => (figures === undefined ? [] : [["coder", "orchestrator", "reviewer", "scout"][index]]));
  const rows = kept.rows.map((row) => ({ role: row.role, name: row.name, figures: roleFiguresOf(row), hasSession: row.figures !== null }));
  expect(rows.toSorted((a, b) => a.name.localeCompare(b.name))).toEqual([
    { role: "scout", name: "c", figures: ["scout"], hasSession: true },
    { role: "coder", name: "feat: Task a", figures: ["coder"], hasSession: true },
    { role: "coder", name: "feat: Task b", figures: ["coder"], hasSession: true },
    { role: "orchestrator", name: "orchestrator", figures: ["orchestrator"], hasSession: true },
    { role: "reviewer", name: "reviewer", figures: ["reviewer"], hasSession: true },
  ]);
  expect(kept.byRole.coder?.count).toBe(2);

  for (const dir of [join(caseDir, "sessions"), orchestratorDir, waveReviewsDir(wave), join(scoutSession, "..")]) rmSync(dir, { recursive: true, force: true });
  expect(await waveTable(wave)).toEqual(kept);
});

test(
  "with an unreachable engine no incomplete table is kept, and the runner's later look keeps the whole one",
  async () => {
    await waveRepo();
    const wave = WAVE();
    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
      const engine = (await connectEngine(() => {}))!;
      const agent = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
      const thread = (await engine.createSession({ agent, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace: caseDir })).id;
      await engine.awaitTurn(await engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(reply("REVIEWED")) }] }));
      mkdirSync(waveReviewsDir(wave), { recursive: true });
      await recordSessionThread({ dir: waveReviewsDir(wave), id: wave }, thread);
      await seedAgentRecord(`reviewer:${wave}`, "reviewer", { kind: "wave", id: wave }, { dir: waveReviewsDir(wave), id: wave });
      await appendWaveEvent(wave, { kind: "stage", stage: "merged", reason: null });

      // Without the `engine` key only a running service is used, and none runs at the default place.
      await closeEngine();
      writeFileSync(agentConfigPath(), "");
      expect(await recordWaveKept(wave)).toBe(false);
      expect((await readWave(wave)).fold.kept).toBeUndefined();

      // The engine comes back between the look and the table: the look's figures still miss the thread.
      const lookWave = waveViews.lookWave;
      const lookBeforeEngine = spyOn(waveViews, "lookWave").mockImplementation(async (...args) => {
        const look = await lookWave(...args);
        await closeEngine();
        writeFileSync(agentConfigPath(), pi.agentsYaml());
        return look;
      });
      try {
        expect(await recordWaveKept(wave)).toBe(false);
      } finally {
        lookBeforeEngine.mockRestore();
      }
      expect((await readWave(wave)).fold.kept).toBeUndefined();

      await runWave(wave);
      const reviewer = (await readWave(wave)).fold.kept!.table.rows.find((row) => row.role === "reviewer")!;
      expect(reviewer.figures!.output.total).toBeGreaterThan(0);
    } finally {
      await closeEngine();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test("the runner of a final wave whose figures cannot be computed ends by itself and keeps no record", async () => {
  const repo = await waveRepo();
  const wave = WAVE();
  const scoutSession = await endedScout({ kind: "wave", id: wave }, repo, null, "2026-01-01T00:00:04.000Z", []);
  writeFileSync(join(scoutSession, "..", "..", "scout.jsonl"), "");
  await appendWaveEvent(wave, { kind: "stage", stage: "merged", reason: null });

  await runWave(wave);
  expect((await readWave(wave)).fold.kept).toBeUndefined();
});

test("a round's gates written together at its end count their summed time as gates, none of it as coding", async () => {
  await waveRepo();
  // After the wave's declaration (now), so the task's time on the chain is not clipped away.
  const startMs = Date.now() + 3_600_000;
  const at = (seconds: number) => new Date(startMs + seconds * 1000).toISOString();
  const gate = (durationMs: number) => ({ type: "custom", customType: "factory-gate", timestamp: at(120), data: { round: 1, phase: "gates", argv: ["true"], exitCode: 0, killed: false, durationMs, outputTail: "" } });
  const done = { type: "custom", customType: "factory-state", timestamp: at(120), data: { state: "done", round: 1, reason: "" } };
  // Gates of 60s then 10s, both entries written at 120s: 50s of coding before them.
  writeJsonl(sessionPath("a"), [{ type: "session", version: 3, id: "a", cwd: caseDir }, { ...TASK_ENTRY, timestamp: at(0) }, gate(60_000), gate(10_000), done]);
  await appendWaveEvent(WAVE(), { at: at(200), kind: "stage", stage: "merged", reason: null });

  const chain = (await waveTable(WAVE())).flow.longestChain!;
  expect(chain.keys).toEqual(["a"]);
  expect(chain.codingMs).toBe(50_000);
  expect(chain.notCodingMs.gates).toBe(70_000);
});

test("two gates written one millisecond apart both count as gate time in the wave's flow", async () => {
  await waveRepo();
  const startMs = Date.now() + 3_600_000;
  const at = (ms: number) => new Date(startMs + ms).toISOString();
  const gate = (ms: number, durationMs: number) => ({ type: "custom", customType: "factory-gate", timestamp: at(ms), data: { round: 1, phase: "gates", argv: ["true"], exitCode: 0, killed: false, durationMs, outputTail: "" } });
  const done = { type: "custom", customType: "factory-state", timestamp: at(120_001), data: { state: "done", round: 1, reason: "" } };
  writeJsonl(sessionPath("a"), [{ type: "session", version: 3, id: "a", cwd: caseDir }, { ...TASK_ENTRY, timestamp: at(0) }, gate(120_000, 60_000), gate(120_001, 10_000), done]);
  await appendWaveEvent(WAVE(), { at: at(200_000), kind: "stage", stage: "merged", reason: null });

  const chain = (await waveTable(WAVE())).flow.longestChain!;
  expect(chain.codingMs).toBe(50_001);
  expect(chain.notCodingMs.gates).toBe(70_000);
});

test("a task's time waiting for an answer is not coding, in the wave's flow", async () => {
  await waveRepo();
  const startMs = Date.now() + 3_600_000;
  const at = (seconds: number) => new Date(startMs + seconds * 1000).toISOString();
  const state = (seconds: number, name: string) => ({ type: "custom", customType: "factory-state", timestamp: at(seconds), data: { state: name, round: 1, reason: "" } });
  writeJsonl(sessionPath("a"), [{ type: "session", version: 3, id: "a", cwd: caseDir }, { ...TASK_ENTRY, timestamp: at(0) }, state(30, "waiting_answer"), state(90, "running"), state(100, "done")]);
  await appendWaveEvent(WAVE(), { at: at(200), kind: "stage", stage: "merged", reason: null });

  const chain = (await waveTable(WAVE())).flow.longestChain!;
  expect(chain.codingMs).toBe(40_000);
  expect(chain.notCodingMs.waiting_answer).toBe(60_000);
});

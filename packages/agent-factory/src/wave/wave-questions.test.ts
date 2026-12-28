/** The orchestrator's own questions (`wave-questions.ts`): which one a log leaves open, and what recording one writes. */
import { afterAll, describe, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdtempSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { restoreEnv } from "../base/base-test-kit.ts";
import { unlockFile } from "../base/lock.ts";
import { awaitsOrchestratorAnswer, openOrchestratorQuestion, recordOrchestratorAnswer, recordOrchestratorQuestion } from "./wave-questions.ts";
import type { WaveEvent } from "./wave-record.ts";
import { createWave, lockWave, readWave, waveDir, waveLockPath } from "./wave-store.ts";
import { declaration } from "./wave-test-kit.ts";

const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-questions-test-")));
const savedEnv = { ...process.env };
process.env.PI_CODING_AGENT_DIR = join(scratch, "agent");
process.env.MEMORY_STORE_ROOT = join(scratch, "stores");

afterAll(() => {
  restoreEnv(savedEnv);
  rmSync(scratch, { recursive: true, force: true });
});

const own = (text: string, fields: { message?: string; default?: string | null; taskId?: string } = {}): WaveEvent => ({ at: "t", kind: "note", by: "orchestrator", taskId: null, text, ...fields });
const answered = (question: string | null): WaveEvent => ({ at: "t", kind: "answered", question });
const message: WaveEvent = { at: "t", kind: "message", text: "M" };
const asked = own("Q1", { message: "q1", default: null });
const emptyOrchestratingWave = { stage: "orchestrating" as const, tasks: [], fixes: 0, conflicts: [], minorsTasks: [] };

describe("the open question of a log", () => {
  test.each<[name: string, events: WaveEvent[], open: string | null, rests: boolean]>([
    ["asked", [asked], "Q1", true],
    ["answered by id", [asked, answered("q1")], null, false],
    ["answered before the question", [answered("q1"), asked], null, false],
    ["another id answered", [asked, answered("q2")], "Q1", true],
    ["a message does not answer an id", [asked, message], "Q1", true],
    ["with a default", [own("Q1", { message: "q1", default: "main" })], "Q1", false],
    ["a newer one with a default", [asked, own("Q2", { message: "q2", default: "main" })], "Q2", true],
    ["without an id", [own("Q1")], "Q1", true],
    ["without an id, then a message", [own("Q1"), message], null, false],
    ["without an id, then answered null", [own("Q1"), answered(null)], null, false],
    ["asked again after the answer", [own("Q1"), answered(null), own("Q2")], "Q2", true],
    ["a coder's question passed on", [own("Q1", { taskId: "task-1" })], null, false],
  ])("%s", (_, events, open, rests) => {
    expect(openOrchestratorQuestion(events)?.text ?? null).toBe(open);
    expect(awaitsOrchestratorAnswer(emptyOrchestratingWave, events)).toBe(rests);
  });
});

test("a second recording of one question or answer changes nothing", async () => {
  const id = crypto.randomUUID();
  await createWave(declaration(id, { goal: "a goal" }));
  // Held as a live runner would: the answer's poke starts no process.
  await lockWave(id);
  const question = { id: "q1", text: "Which branch?", default: null };
  await recordOrchestratorQuestion(id, question);
  await recordOrchestratorQuestion(id, question);
  await recordOrchestratorAnswer(id, "q1");
  await recordOrchestratorAnswer(id, "q1");
  await recordOrchestratorAnswer(id, null);
  await unlockFile(waveLockPath(id));
  expect((await readWave(id)).events.map((event) => event.kind)).toEqual(["note", "answered"]);
});

test("with the wave's kept fold missing, recording a question and its answer ends and records each once", async () => {
  const id = crypto.randomUUID();
  await createWave(declaration(id, { goal: "a goal" }));
  await lockWave(id);
  // In a process of its own, killed at the time limit: a recording that waits for its own lock never ends.
  const recordWithoutKeptFold = async (call: string): Promise<void> => {
    rmSync(join(waveDir(id), "wave.fold"));
    const script = `import { recordOrchestratorAnswer, recordOrchestratorQuestion } from ${JSON.stringify(join(import.meta.dir, "wave-questions.ts"))};
await ${call};
console.log("recorded");`;
    const { stdout } = await promisify(execFile)(process.execPath, ["-e", script], { env: { ...process.env }, timeout: 10_000, killSignal: "SIGKILL" });
    expect(stdout).toBe("recorded\n");
  };
  await recordWithoutKeptFold(`recordOrchestratorQuestion("${id}", { id: "q1", text: "Which branch?", default: null })`);
  await recordWithoutKeptFold(`recordOrchestratorAnswer("${id}", "q1")`);
  await unlockFile(waveLockPath(id));
  expect((await readWave(id)).events.map((event) => event.kind)).toEqual(["note", "answered"]);
});

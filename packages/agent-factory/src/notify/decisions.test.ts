/**
 * Decisions (contract `cards`): the cause a supervisor's action settles is read from state at call time, the card of
 * its tool result answers that notice's key, and the session's log lists them in order, also after a restart.
 */
import { describe, expect, test } from "bun:test";
import { mkdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { WaveStage } from "../answers.ts";
import { wavePath } from "../base/home.ts";
import { callAction, type TaskView } from "../core.ts";
import { expectError, RUN } from "../base/base-test-kit.ts";
import { caseDir, fakeRecord, ID_1, makeRepo, TASK_ENTRY, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { appendDecision, readDecisions, taskCause, taskMessageCause } from "./decisions.ts";
import { callFactoryTool } from "../actions/factory-tool.ts";
import { lookWave } from "../wave/wave-views.ts";
import { writeTask } from "../task/tasks.ts";
import { pendingNotices, taskNotice, type NoticeWave } from "./notify.ts";
import { appendWaveEvent, createWave, readWave } from "../wave/wave-store.ts";
import { useInProcessPools } from "../wave/in-process-agents-test-kit.ts";
import { declaration } from "../wave/wave-test-kit.ts";

useInProcessPools();
useCoreFixture();

const tool = (params: Record<string, unknown>, origin: string) => callFactoryTool(params, "supervisor", { origin });

let waveCount = 0;
/** A wave written directly (no runner); `goal` makes it orchestrated. */
async function writeWave(origin: string | null, goal?: string): Promise<string> {
  waveCount += 1;
  const id = `52000000-${RUN}-4000-8000-${String(waveCount).padStart(12, "0")}`;
  const repo = makeRepo(true, `repo-orchestrate-${waveCount}`);
  await createWave(declaration(id, { repo, tag: `orchestrate/w${waveCount}`, plan: null, origin, goal }));
  return id;
}

const noticesOf = (tasks: TaskView[], wave: NoticeWave) => pendingNotices(tasks, [wave], {}, null, () => []);

const taskLogEntry = (customType: string, data: object, timestamp = "2026-01-01T00:00:01.000Z") => ({ type: "custom", customType, timestamp, data });

/** Puts a `bun` that does nothing first on PATH: a runner the test starts ends at once. */
function withRunnersEndingAtOnce(): void {
  const bin = join(caseDir, "idle-bin");
  mkdirSync(bin);
  symlinkSync(Bun.which("true")!, join(bin, "bun"));
  process.env.PATH = `${bin}:${process.env.PATH}`;
}

describe("decisions", () => {
  test("an answer to a question names that question's notice key; the log holds it under the session", async () => {
    const origin = `decide-q-${RUN}`;
    withRunnersEndingAtOnce();
    const record = fakeRecord(ID_1, makeRepo());
    await writeTask(record);
    writeSession(record, [TASK_ENTRY, taskLogEntry("factory-question", { text: "Which table?" }), taskLogEntry("factory-state", { state: "waiting_answer", round: 1, reason: "question" })]);
    const asked = (await callAction("tasks.get", { id: record.id })) as TaskView;
    const question = taskNotice(asked, origin);
    expect(question?.key).toStartWith(`task:${record.id}:waiting_answer:`);
    const answer = await tool({ action: "tasks.message", id: record.id, text: "use the old table" }, origin);
    expect(answer.card).toMatchObject({ kind: "decision", answers: question?.key, text: "use the old table" });
    expect(await readDecisions(origin)).toEqual([{ at: expect.any(String), card: answer.card }]);
  });

  test.each<WaveStage>(["building", "orchestrating"])("the answer to a question the orchestrator passed on names its note on that question, while the wave is %s", async (stage) => {
    const origin = `decide-passed-on-${stage}-${RUN}`;
    withRunnersEndingAtOnce();
    const wave = await writeWave(origin, "build it");
    const record = { ...fakeRecord(ID_1, (await readWave(wave)).fold.repo), wave, origin };
    await writeTask(record);
    await appendWaveEvent(wave, { kind: "tasks", tasks: [{ key: "a", title: record.title, request: "do a", after: [], id: record.id }] });
    await appendWaveEvent(wave, { kind: "task", key: "a", taskId: record.id, sessionId: record.sessionId });
    await appendWaveEvent(wave, { kind: "stage", stage, reason: null });
    const asked: object[] = [];
    const ask = (minute: number) => {
      const at = `2026-01-01T00:0${minute}:00.000Z`;
      asked.push(taskLogEntry("factory-question", { text: `QUESTION-${minute}` }, at), taskLogEntry("factory-state", { state: "waiting_answer", round: 1, reason: "question" }, at));
      writeSession(record, [TASK_ENTRY, ...asked]);
    };
    const passOn = (minute: number) => appendWaveEvent(wave, { at: `2026-01-01T00:0${minute}:30.000Z`, kind: "note", by: "orchestrator", taskId: record.id, text: `QUESTION-${minute}` });
    const sentNoteKeys = async () => {
      const task = (await callAction("tasks.get", { id: record.id })) as TaskView;
      return noticesOf([task], await lookWave(wave)).map((notice) => notice.key).filter((key) => key.startsWith(`wave:${wave}:note:`));
    };
    const answer = async () => (await tool({ action: "tasks.message", id: record.id, text: "ANSWER" }, origin)).card;

    ask(1);
    await passOn(1);
    const [firstNote] = await sentNoteKeys();
    expect(firstNote).toBeDefined();
    expect(await answer()).toMatchObject({ kind: "decision", answers: firstNote });

    ask(2);
    expect(await answer()).not.toHaveProperty("answers");
    await passOn(2);
    const secondNote = (await sentNoteKeys()).find((key) => key !== firstNote);
    expect(secondNote).toBeDefined();
    expect(await answer()).toMatchObject({ kind: "decision", answers: secondNote });
  });

  test("an action on a task that holds a standing wave answers the wave's standstill notice", async () => {
    const origin = `decide-standstill-${RUN}`;
    withRunnersEndingAtOnce();
    const wave = await writeWave(origin);
    const record = { ...fakeRecord(ID_1, (await readWave(wave)).fold.repo), wave, origin };
    await writeTask(record);
    writeSession(record, [TASK_ENTRY, taskLogEntry("factory-state", { state: "blocked", round: 1, reason: "stopped" })]);
    await appendWaveEvent(wave, { kind: "tasks", tasks: [{ key: "a", title: record.title, request: "do a", after: [], id: record.id }] });
    await appendWaveEvent(wave, { kind: "task", key: "a", taskId: record.id, sessionId: record.sessionId });
    await appendWaveEvent(wave, { kind: "stage", stage: "building", reason: null });
    const task = (await callAction("tasks.get", { id: record.id })) as TaskView;
    const [notice] = noticesOf([task], await lookWave(wave));
    expect(notice?.key).toStartWith(`wave:${wave}:standstill:`);
    const answer = await tool({ action: "tasks.cancel", id: record.id }, origin);
    expect(answer.card).toMatchObject({ kind: "decision", answers: notice?.key });
  });

  test("only a removed wave leaves a task without one: an unreadable wave is no cause of the task's own", async () => {
    const wave = await writeWave(null);
    const record = { ...fakeRecord(ID_1, (await readWave(wave)).fold.repo), wave };
    await writeTask(record);
    writeSession(record, [TASK_ENTRY, taskLogEntry("factory-state", { state: "blocked", round: 1, reason: "stopped" })]);
    writeFileSync(wavePath(wave), "no log\n");
    await expect(taskCause(record.id)).rejects.toThrow();
    rmSync(wavePath(wave));
    expect((await taskCause(record.id))?.answers).toStartWith(`task:${record.id}:blocked:`);
  });

  test("waves.message answers the orchestrator's open question and settles its notice", async () => {
    const origin = `decide-orchestrator-${RUN}`;
    const id = await writeWave(origin, "build it");
    await appendWaveEvent(id, { kind: "note", by: "orchestrator", taskId: null, text: "QUESTION-1" });
    const questionNotice = async () => noticesOf([], await lookWave(id)).find((notice) => notice.key.startsWith(`wave:${id}:note:`));
    const asked = await questionNotice();
    expect(asked?.needsAnswer).toBe(true);
    const answer = await tool({ action: "waves.message", id, text: "ANSWER-1" }, origin);
    expect((await readWave(id)).events.at(-1)).toMatchObject({ kind: "answered", question: null });
    expect(answer.result).toMatchObject({ question: "QUESTION-1" });
    expect(answer.card).toMatchObject({ kind: "decision", answers: asked?.key });
    expect((await questionNotice())?.needsAnswer).toBe(false);
    expect(await readDecisions(origin)).toEqual([{ at: expect.any(String), card: answer.card }]);
    const again = await tool({ action: "waves.message", id, text: "ANSWER-2" }, origin);
    expect(again.card).not.toHaveProperty("answers");
    expect(again.result).toMatchObject({ question: null });
  });

  test.each([
    ["the question the task waits with", "waiting_answer", "awaited", true],
    ["another question while the task waits", "waiting_answer", "other", false],
    // A blocked task goes on with any answer.
    ["a question of a blocked task", "blocked", "other", true],
  ] as const)("tasks.message that answers %s", async (_name, state, question, isSettling) => {
    const record = fakeRecord(ID_1, makeRepo());
    await writeTask(record);
    writeSession(record, [TASK_ENTRY, taskLogEntry("factory-question", { text: "Which table?", message: "awaited" }), taskLogEntry("factory-state", { state, round: 1, reason: "question" })]);

    const cause = await taskMessageCause(record.id, question);

    if (isSettling) expect(cause?.answers).toStartWith(`task:${record.id}:${state}:`);
    else expect(cause).toBeNull();
  });

  test("waves.message refuses a wave without an orchestrator or one that is over, and an empty text", async () => {
    const cases = [
      { goal: undefined, stage: undefined, text: "hi", code: "refused" },
      { goal: "build it", stage: "merged", text: "hi", code: "refused" },
      { goal: "build it", stage: "cancelled", text: "hi", code: "refused" },
      { goal: "build it", stage: undefined, text: "", code: "invalid" },
    ] as const;
    for (const { goal, stage, text, code } of cases) {
      const id = await writeWave(null, goal);
      if (stage !== undefined) await appendWaveEvent(id, { kind: "stage", stage, reason: null });
      const before = (await readWave(id)).events;
      await expectError(callAction("waves.message", { id, text }), code);
      expect((await readWave(id)).events).toEqual(before);
    }
  });

  test("the list is in order", async () => {
    const origin = `decide-r-${RUN}`;
    const card = (title: string) => ({ v: 1 as const, kind: "decision" as const, tone: "quiet" as const, title });
    await appendDecision(origin, card("first"));
    await appendDecision(origin, card("second"));
    const listed = (await callAction("decisions.list", { origin }));
    expect(listed.decisions.map((entry) => entry.card.title)).toEqual(["first", "second"]);
    expect(await callAction("decisions.list", {}, { origin })).toEqual(listed);
    await expectError(callAction("decisions.list", {}), "invalid");
  });

  test("a decision on the owner's behalf is read back by its session beside the settling ones, in order", async () => {
    const origin = `decide-behalf-${RUN}`;
    const settled = { v: 1 as const, kind: "decision" as const, tone: "quiet" as const, title: "settled" };
    await appendDecision(origin, settled);
    await tool({ action: "decisions.record", what: "keep the old table", alternative: "migrate it", about: "wave-1" }, origin);
    await tool({ action: "decisions.record", what: "retry once", alternative: "cancel the task" }, origin);
    const { decisions } = await callAction("decisions.list", { origin });
    expect(decisions).toEqual([
      { at: expect.any(String), card: settled },
      { at: expect.any(String), card: expect.objectContaining({ title: "keep the old table" }), onBehalf: { what: "keep the old table", alternative: "migrate it", about: "wave-1" } },
      { at: expect.any(String), card: expect.objectContaining({ title: "retry once" }), onBehalf: { what: "retry once", alternative: "cancel the task" } },
    ]);
  });
});

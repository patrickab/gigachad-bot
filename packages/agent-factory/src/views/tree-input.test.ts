/** The session's agents outside its waves and its look beside an unreadable wave (`tree-input.ts`), over the fixture of `core-test-kit.ts`. */
import { appendFileSync, existsSync, mkdirSync, readFileSync, rmSync } from "node:fs";
import { basename, join } from "node:path";
import { describe, expect } from "bun:test";
import { caseTests } from "../base/base-test-kit.ts";
import { fakeRecord, makeRepo, taskId, TASK_ENTRY, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { noticeInputs, sessionAgents } from "./tree-input.ts";
import { listWaveAnswer } from "./wave-answers.ts";
import { scoutDir, writeScoutDeclaration } from "../agents/scouts.ts";
import type { AgentCaller } from "../agents/agent-runs.ts";
import { markBrainstormSession, openBrainstorm } from "../plan/brainstorm.ts";
import { tasksDir, writeTask } from "../task/tasks.ts";
import { appendWaveEvent, createWave, removeWave, wavePath } from "../wave/wave-store.ts";
import { declaration, writeScoutSession } from "../wave/wave-test-kit.ts";

useCoreFixture();

const test = caseTests();

const ORIGIN = "session-a";
const waveId = (head: string) => `${head}000000-0000-4000-8000-000000000000`;

/** Appends an event kind this release does not know to the wave's log; answers how a look names the wave. */
function makeUnreadable(id: string) {
  const lastAction = JSON.parse(readFileSync(wavePath(id), "utf8").trimEnd().split("\n").at(-1)!);
  appendFileSync(wavePath(id), `${JSON.stringify({ ...lastAction, seq: lastAction.seq + 1, data: { kind: "from_a_newer_release" } })}\n`);
  return { kind: "wave" as const, id, why: expect.stringContaining("from_a_newer_release") };
}

describe("waves", () => {
  test("sessionAgents answers the coder and scouts of a session's task outside a wave and the session's own scouts", async () => {
    const repo = makeRepo();
    const at = (second: number) => `2026-01-01T00:00:0${second}.000Z`;
    const own = { ...fakeRecord(taskId(1), repo), origin: "session-a", createdAt: at(1) };
    const other = { ...fakeRecord(taskId(2), repo), origin: "session-b", createdAt: at(1) };
    for (const record of [own, other]) await writeTask(record);
    const scoutUsage = { input: 100, output: 1, cacheRead: 0, cacheWrite: 0, cost: 0.25 };
    writeSession(own, [
      TASK_ENTRY,
      { type: "message", timestamp: at(2), message: { role: "assistant", content: [{ type: "text", text: "work" }], usage: { input: 10, output: 1, cost: { total: 0.5 } } } },
      { type: "custom", customType: "factory-state", timestamp: at(5), data: { state: "blocked", round: 1, reason: "gates" } },
    ]);
    writeSession(other, [TASK_ENTRY]);
    const scout = async (caller: AgentCaller, createdAt: string) => {
      const scoutId = crypto.randomUUID();
      const dir = scoutDir(caller, scoutId);
      await writeScoutDeclaration(dir, { id: scoutId, role: "scout", answerContract: null, caller, repo, cwd: repo, concern: "c", params: { writes: ["map/a/b"] }, mapStore: "map", plan: null, commit: "c", agent: { tier: "small", model: "test/scout", thinking: null }, createdAt });
      await writeScoutSession(dir, caller, scoutUsage);
    };
    await scout({ kind: "task", id: own.id }, at(4));
    await scout({ kind: "session", id: "session-a" }, at(6));

    const agents = await sessionAgents("session-a");
    expect(agents.map((agent) => [agent.id, agent.wave, agent.usage?.cost])).toEqual([
      [`coder:${own.id}`, null, 0.5],
      [expect.stringMatching(/^scout:/), null, 0.25],
      [expect.stringMatching(/^scout:/), null, 0.25],
    ]);
  });

  test("a look and the session's agents take only the session's tasks and its peers', with and without an index, less the skipped", async () => {
    const repo = makeRepo();
    const foreignRepo = `${repo}-foreign`;
    const [ownWave, planWave, peerWave] = [waveId("41"), waveId("52"), waveId("63")];
    await createWave(declaration(ownWave, { repo, tag: "t/own", plan: null, origin: ORIGIN }));
    await createWave(declaration(planWave, { repo, tag: "t/plan", plan: "p/plan", origin: null }));
    await createWave(declaration(peerWave, { repo, tag: "t/peer", plan: null, origin: "session-b" }));
    const stored = async (n: number, fields: { repo?: string; origin: string | null; wave: string | null }) => {
      const record = { ...fakeRecord(taskId(n), repo), createdAt: `2026-01-01T00:00:0${n}.000Z`, ...fields };
      await writeTask(record);
      writeSession(record, [TASK_ENTRY]);
      return record.id;
    };
    const alone = await stored(1, { origin: ORIGIN, wave: null });
    const skippedAlone = await stored(2, { origin: ORIGIN, wave: null });
    const inOwnWave = await stored(3, { origin: ORIGIN, wave: ownWave });
    const inPlanWave = await stored(4, { origin: null, wave: planWave });
    const peer = await stored(5, { origin: "session-b", wave: peerWave });
    const skippedPeer = await stored(6, { origin: "session-b", wave: null });
    await stored(7, { repo: foreignRepo, origin: "session-c", wave: null });

    const indexDir = join(tasksDir(), "index");
    const skip = { tasks: new Set([skippedAlone]), peers: new Set([skippedPeer]) };
    const agentIds = [alone, skippedAlone].map((id) => `coder:${id}`);
    const answers = async () => {
      const all = await noticeInputs(ORIGIN, {}, repo, true);
      const withSkips = await noticeInputs(ORIGIN, skip, repo, true);
      const looks = [all, withSkips].map((look) => ({ tasks: look.tasks.map((task) => task.id), peers: look.peers.tasks.map((task) => task.id), agents: look.tree?.others.map((agent) => agent.id) }));
      return { looks, agents: (await sessionAgents(ORIGIN)).map((agent) => agent.id) };
    };
    const expected = {
      looks: [
        { tasks: [alone, skippedAlone, inOwnWave, inPlanWave], peers: [peer, skippedPeer], agents: agentIds },
        { tasks: [alone, inOwnWave, inPlanWave], peers: [peer], agents: agentIds },
      ],
      agents: agentIds,
    };
    expect(existsSync(indexDir)).toBe(false);
    expect(await answers()).toEqual(expected);
    expect(await answers()).toEqual(expected);
    rmSync(indexDir, { recursive: true });
    expect((await sessionAgents(ORIGIN)).map((agent) => agent.id)).toEqual(agentIds);
  });

  test("a look and the wave listing answer every readable wave and its tasks beside an unreadable one, which they name", async () => {
    const repo = makeRepo();
    const [unreadable, after, ended] = [waveId("41"), waveId("52"), waveId("63")];
    await createWave(declaration(unreadable, { repo, tag: "t/unreadable", plan: null, origin: ORIGIN }));
    await createWave(declaration(after, { repo, tag: "t/after", plan: null, origin: ORIGIN, after: [unreadable] }));
    await createWave(declaration(ended, { repo, tag: "t/ended", plan: null, origin: ORIGIN }));
    await appendWaveEvent(ended, { at: "2026-01-01T00:00:00.000Z", kind: "stage", stage: "merged", reason: null });
    const readableTask = { ...fakeRecord(taskId(1), repo), origin: ORIGIN, wave: after };
    const taskOfUnreadable = { ...fakeRecord(taskId(2), repo), origin: ORIGIN, wave: unreadable };
    for (const record of [readableTask, taskOfUnreadable]) await writeTask(record);
    const named = makeUnreadable(unreadable);

    const look = await noticeInputs(ORIGIN, {}, repo, true);
    expect(look.waves.map(({ view }) => [view.id, view.stage, view.interrupted, view.stuck])).toEqual([[after, "queued", false, false]]);
    expect(look.tasks.map((task) => task.id)).toEqual([readableTask.id]);
    expect([look.tree?.ended.map((fold) => fold.id), look.tree?.unknown]).toEqual([[ended], [named]]);

    const listed = await listWaveAnswer({ origin: ORIGIN });
    expect([listed.waves.map((wave) => wave.id), listed.tree.unknown.filter((item) => item.kind === "wave")]).toEqual([[after], [named]]);
    // The fixture's cleanup lists every wave.
    await removeWave(unreadable);
  });

  test("a listing answers no brainstorm while a wave of its plans is unreadable, and names that wave", async () => {
    const repo = makeRepo();
    const store = `${basename(repo)}/p`;
    mkdirSync(join(process.env.MEMORY_STORE_ROOT!, store), { recursive: true });
    const brainstorm = await openBrainstorm(repo);
    await brainstorm.logs.plan.add({ plan_name: "p", approved: "yes", factory_plans: [store] }, "factory");
    await markBrainstormSession(ORIGIN, repo);
    const unreadable = waveId("41");
    await createWave(declaration(unreadable, { repo, tag: "p/a", plan: store }));
    const named = makeUnreadable(unreadable);

    const listed = await listWaveAnswer({ origin: ORIGIN });
    expect([listed.brainstorm, listed.brainstormRef, listed.tree.unknown]).toEqual([null, { repo, store: brainstorm.store }, [named]]);
    await removeWave(unreadable);
  });
});

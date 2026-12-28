/**
 * The building stage of the wave runner (`wave-build.ts`), run by `runWave` over real git repos. Runners and agents run in
 * the test process, and a test of the building alone skips the wave's review and landing (`skipReview`). The test of a
 * failing launch starts real task runners, whose coder is a thread on harness-bridge's fake native Pi.
 */
import { afterAll, afterEach, beforeEach, describe, expect, mock, spyOn } from "bun:test";
import { appendFileSync, existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import type { WaveChangelog } from "agent-definitions/contracts";
import { NO_USAGE } from "../base/util.ts";
import { join } from "node:path";
import { callAction } from "../core.ts";
import { git, noted, until } from "../base/base-test-kit.ts";
import { pokeWave, wavePokePath, appendWaveEvent, appendWaveEvents, createWave, noteToSupervisor, readWave } from "./wave-store.ts";
import * as waveStore from "./wave-store.ts";
import { readRunFacts, recordRunFact } from "../base/run-facts.ts";
import { runWave } from "./wave-runner.ts";
import { choice } from "./wave-process.ts";
import * as waveReview from "./wave-review.ts";
import { handOverEntry } from "../task/core-test-kit.ts";
import { findingText } from "../task/findings.ts";
import { stackCommit } from "../task/launch.ts";
import { requestCancel, writeTask } from "../task/tasks.ts";
import { runCommand } from "../base/run.ts";
import * as locks from "../base/lock.ts";
import * as spawns from "../base/spawn.ts";
import { BRANCH, caseDir, commit, eachWave, expectLandedAsOne, folded, getWave, holding, keepTaskRunners, sessionPath, setState, spec, states, taskId, taskRecord, TAG, timeline, useWaveFixture, WAVE, waveRepo } from "./wave-test-kit.ts";
import { writeStore } from "../base/store-test-kit.ts";
import { create } from "../base/store.ts";
import { busyUntilAborted, fakePiPrompt } from "../../../harness-bridge/test/support/fakePi.ts";
import { TIERS, type State, type WaveView } from "../answers.ts";
import type { WaveEvent, WaveFold } from "./wave-record.ts";
import { relayReason } from "./wave-build.ts";
import { lookWave } from "./wave-views.ts";
import { pendingNotices } from "../notify/notify.ts";
import type { Engine } from "harness-bridge";
import type { MessageId, PoolMessage } from "harness-bridge/message-pools";
import * as messageClient from "../agents/message-client.ts";
import * as threadTranscript from "../agents/thread-transcript.ts";
import { openMessageHost, type MessageHost } from "../agents/message-host.ts";
import { poolName, postAddress, type PoolKind } from "../agents/messages.ts";
import { FactoryError } from "../base/util.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { MESSAGE_KINDS } from "../plan/message-kinds.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import * as planStage from "../plan/plan-stage.ts";
import { relayChanges, untoldItems, type UntoldItems, type WakeUp } from "./orchestrator.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { useInProcessAgents } from "./in-process-agents-test-kit.ts";

/** A model the fake Pi harness offers. */
const FAKE_PI_MODEL_ID = "fake/echo";

const agents = useInProcessAgents();
const runners = useInProcessRunners();
const test = useWaveFixture();
afterEach(() => mock.restore());

/** The wave merges once its build is over, neither reviewed nor landed. */
const skipReview = () => spyOn(waveReview, "review").mockResolvedValue(choice("merged", null));

type WaitResult = { waves: WaveView[]; attention: string[]; timedOut: boolean };
const waitWave = async (timeoutMs: number) => (await callAction("tasks.wait", { wave: WAVE(), timeoutMs })) as WaitResult;

describe("the wave runner", () => {

  test("all tasks cancelled: the wave ends cancelled without a review", async () => {
    await waveRepo(undefined, "cancelled");
    await runWave(WAVE());
    expect([(await getWave()).stage, (await getWave()).reviews]).toEqual(["cancelled", []]);
  });

  test("all tasks cancelled: the ended wave is looked at once more as final, for the plan stage", async () => {
    await waveRepo(undefined, "cancelled");
    const landFinishedPlan = spyOn(planStage, "landFinishedPlan");
    try {
      await runWave(WAVE());
      expect(landFinishedPlan.mock.calls.map(([fold]) => fold.stage)).toEqual(["cancelled"]);
    } finally {
      landFinishedPlan.mockRestore();
    }
  });

  test("all tasks of a plan's wave cancelled: its session gets the notice of its end", async () => {
    await waveRepo(undefined, "cancelled", {}, "plan-store", "deliver b and c");
    await runWave(WAVE());
    const notices = pendingNotices([], [await lookWave(WAVE())], {}, "supervisor-session");
    expect(notices.map((notice) => notice.key)).toEqual([expect.stringContaining(`wave:${WAVE()}:cancelled:`)]);
  });

  test("a cancel whose caller died is completed by the look, no task runner starting, and the wave goes on to its review", async () => {
    await waveRepo();
    setState("b", "blocked");
    await requestCancel(taskId(2));
    spyOn(locks, "startRunner").mockImplementation(async ({ lock }) => {
      await locks.unlockFile(lock);
      throw new Error("no runner starts");
    });
    const review = skipReview();
    await runWave(WAVE());
    expect((await getWave()).tasks.map((task) => task.state)).toEqual(["done", "cancelled"]);
    expect(review).toHaveBeenCalledTimes(1);
  });

});

/** The closing of a wave whose plan is complete or not. */
const closingEvent = (plan_complete: boolean) => ({ kind: "orchestrated" as const, summary: "s", goal: "deliver b and c", plan_complete });

describe("relayReason", () => {
  const NOW = Date.parse("2026-01-01T01:00:00.000Z");
  const minutesAgo = (minutes: number) => new Date(NOW - minutes * 60_000).toISOString();
  const handoff = (key: string, minutes = 1) => ({ key, title: key, handoff: "h", hasOpenPoints: true, at: minutesAgo(minutes) });
  const closedHandoff = (key: string, minutes = 1) => ({ ...handoff(key, minutes), hasOpenPoints: false });
  const NOTHING: UntoldItems = { messages: [], contractChanges: [], handoffs: [], syncMessages: [], stuckTests: [], isEmpty: true };
  const untold = (items: Partial<UntoldItems>): UntoldItems => ({ ...NOTHING, isEmpty: false, ...items });
  const syncMessage = (hasConflict: boolean) => ({ at: minutesAgo(50), message: "s", hasConflict });
  const conflictSync = untold({ syncMessages: [syncMessage(true)] });
  const cleanSync = untold({ syncMessages: [syncMessage(false)] });
  const contract = { at: minutesAgo(1), kind: "contract" as const, name: "api", paths: [], changes: [], done: [] };

  const stuckTest = { task: "id-a", key: "a", test: "t", runs: 3, spentMs: 1, at: minutesAgo(1) };
  const HANDED_OFF: WakeUp = { reason: "handoffs_before_task", because: "every task that c waits for has handed off" };

  // a and b are at work; c waits for both.
  const cases: [name: string, untold: UntoldItems, states: Record<string, State>, told: string[], wakeUp: WakeUp | null][] = [
    ["nothing untold", NOTHING, { a: "running", b: "running" }, [], null],
    ["a handoff while another coder c waits for works: held", untold({ handoffs: [handoff("a")] }), { a: "reviewing", b: "running" }, [], null],
    ["a sync with a conflict alone: held however old", conflictSync, { a: "running", b: "running" }, [], null],
    ["a sync with a conflict once c's tasks are through", conflictSync, { a: "reviewing", b: "reviewing" }, ["a", "b"], HANDED_OFF],
    ["a sync without a conflict at that moment", cleanSync, { a: "reviewing", b: "reviewing" }, ["a", "b"], null],
    ["the last handoff c waits for, its review still running", untold({ handoffs: [handoff("a"), handoff("b")] }), { a: "reviewing", b: "reviewing" }, [], HANDED_OFF],
    ["the same with a's handoff told before", untold({ handoffs: [handoff("b")] }), { a: "done", b: "reviewing" }, ["a"], HANDED_OFF],
    ["a held handoff at its limit", untold({ handoffs: [handoff("a", 10)] }), { a: "reviewing", b: "running" }, [], { reason: "handoff_overdue", because: "a handoff has waited for you long enough" }],
    ["the supervisor's message", untold({ messages: [{ at: minutesAgo(0), text: "m", question: null }] }), { a: "running", b: "running" }, [], { reason: "supervisor_message", because: "the supervisor wrote to you" }],
    ["a contract change", untold({ contractChanges: [contract] }), { a: "running", b: "running" }, [], { reason: "contract_changed", because: "a contract the wave lists changed" }],
    ["a slow test repeated without a pass", untold({ stuckTests: [stuckTest] }), { a: "running", b: "running" }, [], { reason: "test_stuck", because: "a coder runs the same slow test again and again without a pass" }],
  ];
  for (const [name, items, taskStates, told, wakeUp] of cases) {
    test(name, async () => {
      const fold = await folded([spec("a"), spec("b"), spec("c", ["a", "b"])], ["a", "b"]);
      expect(relayReason(fold, states(taskStates), [{ at: "t", kind: "told", count: 0, handoffs: told }], items, NOW)).toEqual(wakeUp);
    });
  }

  test("an answer to the orchestrator's own question: due at once", async () => {
    const fold = await folded([spec("a"), spec("b")], ["a", "b"]);
    const answered = { at: "t", kind: "answered" as const, question: null };
    expect(relayReason(fold, states({ a: "running", b: "running" }), [answered], NOTHING, NOW)).toEqual({ reason: "question_answered", because: "your question was answered" });
  });

  test("c started after b passed its review without a handoff, a's still queued: due at once", async () => {
    const fold = await folded([spec("a"), spec("b"), spec("c", ["a", "b"])], ["a", "b", "c"]);
    const items = untold({ handoffs: [handoff("a")] });
    expect(relayReason(fold, states({ a: "reviewing", b: "merging", c: "running" }), [], items, NOW)).toEqual({ reason: "task_started_uninformed", because: "c started before you read a handoff it waited for" });
    const unrelated = await folded([spec("a"), spec("b"), spec("c", ["b"])], ["a", "b", "c"]);
    expect(relayReason(unrelated, states({ a: "reviewing", b: "merging", c: "running" }), [], items, NOW)).toBeNull();
  });

  test("the last coder at work handed off and nothing is pending: due, else the wave never reviews", async () => {
    const fold = await folded([spec("a"), spec("b")], ["a", "b"]);
    expect(relayReason(fold, states({ a: "done", b: "reviewing" }), [], untold({ handoffs: [handoff("a"), handoff("b")] }), NOW)).toEqual({ reason: "no_coder_at_work", because: "no coder is at work" });
  });

  test("a sync with a conflict and no coder at work: due; one without wakes nobody, also while the plan is not complete", async () => {
    const fold = await folded([spec("a"), spec("b")], ["a", "b"]);
    const resting = states({ a: "done", b: "done" });
    expect(relayReason(fold, resting, [], conflictSync, NOW)?.reason).toBe("no_coder_at_work");
    expect(relayReason(fold, resting, [], cleanSync, NOW)).toBeNull();
    expect(relayReason(fold, resting, [{ at: "t", ...closingEvent(false) }], cleanSync, NOW)).toBeNull();
  });

  describe("of handoffs with nothing open", () => {
    const COMPLETE: WaveEvent[] = [{ at: "t", ...closingEvent(true) }];
    const twoTasks = () => folded([spec("a"), spec("b")], ["a", "b"]);
    const threeTasks = () => folded([spec("a"), spec("b"), spec("c")], ["a", "b", "c"]);
    const reasonOf = (fold: WaveFold, taskStates: Record<string, State>, items: Partial<UntoldItems>, events = COMPLETE) => relayReason(fold, states(taskStates), events, untold(items), NOW)?.reason ?? null;

    test("a complete plan: nobody is woken", async () => {
      const cWaits = await folded([spec("a"), spec("b"), spec("c", ["a", "b"])], ["a", "b"]);
      const cStarted = await folded([spec("a"), spec("b"), spec("c", ["a", "b"])], ["a", "b", "c"]);
      const both = [closedHandoff("a"), closedHandoff("b")];
      const reasons = {
        beforeTask: reasonOf(cWaits, { a: "reviewing", b: "reviewing" }, { handoffs: both }),
        noCoderAtWork: reasonOf(await twoTasks(), { a: "done", b: "done" }, { handoffs: both }),
        startedUninformed: reasonOf(cStarted, { a: "reviewing", b: "merging", c: "running" }, { handoffs: [closedHandoff("a")] }),
        overdue: reasonOf(await twoTasks(), { a: "reviewing", b: "running" }, { handoffs: [closedHandoff("a", 60)] }),
      };
      expect(reasons).toEqual({ beforeTask: null, noCoderAtWork: null, startedUninformed: null, overdue: null });
    });

    test("one open handoff or an untold sync with a conflict beside them wakes; the time limit counts for the open one alone", async () => {
      const resting: Record<string, State> = { a: "done", b: "done" };
      const sync = syncMessage(true);
      expect(reasonOf(await twoTasks(), resting, { handoffs: [closedHandoff("a"), handoff("b")] })).toBe("no_coder_at_work");
      expect(reasonOf(await twoTasks(), resting, { handoffs: [closedHandoff("a"), closedHandoff("b")], syncMessages: [sync] })).toBe("no_coder_at_work");
      expect(reasonOf(await twoTasks(), resting, { handoffs: [closedHandoff("a"), closedHandoff("b")], syncMessages: [syncMessage(false)] })).toBeNull();
      const cAtWork: Record<string, State> = { a: "reviewing", b: "reviewing", c: "running" };
      expect(reasonOf(await threeTasks(), cAtWork, { handoffs: [closedHandoff("a", 60), handoff("b")] })).toBeNull();
      expect(reasonOf(await threeTasks(), cAtWork, { handoffs: [closedHandoff("a"), handoff("b", 10)] })).toBe("handoff_overdue");
    });

    test("a plan not complete by its last closing, or by one of an older release: due", async () => {
      const { plan_complete: _absent, ...olderClosing } = closingEvent(true);
      for (const last of [closingEvent(false), olderClosing]) {
        expect(reasonOf(await twoTasks(), { a: "done", b: "done" }, { handoffs: [closedHandoff("a")] }, [...COMPLETE, { at: "t", ...last }])).toBe("no_coder_at_work");
      }
    });
  });
});

const ORCHESTRATOR = () => postAddress({ role: "orchestrator", wave: WAVE() });
const OWN_POOL = () => poolName({ kind: "orchestrator", wave: WAVE() });
const SUPERVISOR = () => postAddress({ role: "supervisor", pool: OWN_POOL() });
const supervisorSays = (text: string) => messageClient.say({ pool: OWN_POOL(), from: SUPERVISOR(), to: ORCHESTRATOR(), text, author: "supervisor" });
const askSupervisor = (text: string, fallback: string | null = null) => messageClient.postMessage({ kind: "question", pool: OWN_POOL(), from: ORCHESTRATOR(), to: SUPERVISOR(), text, default: fallback });
const launchedTurns = async () => (await readWave(WAVE())).events.flatMap((event) => (event.kind === "orchestrator_launch" ? [event.turn] : []));
/** The recorded reasons of the wave's orchestrator turns. */
const wakeReasons = async () => (await readRunFacts({ wave: WAVE() })).orchestratorTurns.map(({ reason }) => reason);
const turnPrompts = () => noted<{ prompt: string }>("reviewed").map(({ prompt }) => prompt);
/** Two pokes, each taken by a look: the second look follows a whole one. */
async function lookTwice(): Promise<void> {
  for (let look = 0; look < 2; look++) {
    await pokeWave(WAVE());
    await until(() => !existsSync(wavePokePath(WAVE())), 20_000);
  }
}

describe("the pool messages of a building wave's orchestrator", () => {
  /** The wave, its tasks at work, in a plan its brainstorm knows; answers the plan's pool. */
  async function waveOfPlan(): Promise<string> {
    const stores = join(caseDir, "stores");
    const store = "plan-messages";
    process.env.MEMORY_STORE_ROOT = stores;
    writeStore(stores, store, { memories: {}, docs: {}, dirs: ["run"] });
    const repo = await waveRepo(undefined, "running", {}, store, "deliver b and c");
    await keepTaskRunners();
    const { logs } = await openBrainstorm(repo);
    await appendPlanEvent(store, { kind: "declared", repo, planName: "messages", branch: "messages", worktree: repo, target: "main", brainstormRepo: repo, origin: null });
    const { id } = await logs.plan.add({ plan_name: "messages", approved: "yes" }, "user");
    await logs.plan.edit(id, { factory_plans: [store] }, "factory", (await logs.plan.get(id))!.seq);
    return poolName({ kind: "plan", plan: id });
  }

  const relayDeps = { cancelled: () => false, signal: new AbortController().signal, log: () => {} };
  async function relay(deps = relayDeps): Promise<void> {
    const { fold } = await readWave(WAVE());
    await relayChanges({ ...fold, plan: fold.plan as string }, [], { reason: "pool_message", because: "REASON" }, deps);
  }
  const waitingTexts = async () => (await messageClient.pendingMessages(ORCHESTRATOR())).map(({ message }) => message.text);

  test("a plain message starts no turn and comes with the next; another orchestrator's question starts one, given with how to reply", async () => {
    const pool = await waveOfPlan();
    const other = { pool, from: postAddress({ role: "orchestrator", wave: crypto.randomUUID() }), to: ORCHESTRATOR() };
    await messageClient.postMessage({ kind: "message", ...other, text: "PLAIN" });
    await lookTwice();
    expect([await launchedTurns(), await waitingTexts()]).toEqual([[], ["PLAIN"]]);

    const question = await messageClient.postMessage({ kind: "question", ...other, text: "WHICH-SHAPE", default: "the old one" });
    await pokeWave(WAVE());
    await until(async () => (await waitingTexts()).length === 0, 20_000);
    await lookTwice();
    const prompts = turnPrompts();
    expect([await launchedTurns(), prompts.length]).toEqual([["relaying"], 1]);
    const positions = ["PLAIN", "WHICH-SHAPE", "intercom", "## This turn"].map((text) => prompts[0].indexOf(text));
    expect(positions[0]).toBeGreaterThan(-1);
    expect(positions).toEqual(positions.toSorted((left, right) => left - right));
    expect(prompts[0]).toContain(question.id);
    expect(prompts[0]).toContain("you are woken because a message came for you.");
    expect(await wakeReasons()).toEqual(["pool_message"]);
  }, 40_000);

  test("messages of a turn cut short come again; those of a settled turn do not, also when their confirmation was lost", async () => {
    await waveOfPlan();
    await supervisorSays("ONCE");
    await relay({ ...relayDeps, cancelled: () => true });
    expect(await waitingTexts()).toEqual(["ONCE"]);

    const confirmation = spyOn(messageClient, "confirmMessages").mockRejectedValueOnce(new FactoryError("failed", "gone"));
    await relay();
    confirmation.mockRestore();
    expect(turnPrompts().at(-1)).toContain("ONCE");
    expect(await waitingTexts()).toEqual(["ONCE"]);

    await relay();
    expect(turnPrompts().at(-1)).not.toContain("ONCE");
    expect(await waitingTexts()).toEqual([]);
  }, 30_000);

  test("the supervisor's answer to a question without a pool message starts one turn", async () => {
    await waveOfPlan();
    await noteToSupervisor(WAVE(), "OLD-QUESTION", null, "orchestrator");
    await supervisorSays("OLD-ANSWER");
    await until(async () => (await launchedTurns()).length === 1 && (await waitingTexts()).length === 0, 20_000);
    await lookTwice();
    expect(await launchedTurns()).toEqual(["relaying"]);
    expect(turnPrompts()[0]).toContain("OLD-ANSWER");
  }, 40_000);

  test("an answer to a question without a pool message that comes while a turn runs starts the next turn", async () => {
    await waveOfPlan();
    const gate = join(caseDir, "turn-released");
    process.env.FAKE_REVIEW_GATE = gate;
    await noteToSupervisor(WAVE(), "OLD-QUESTION", null, "orchestrator");
    await messageClient.postMessage({ kind: "question", pool: OWN_POOL(), from: SUPERVISOR(), to: ORCHESTRATOR(), text: "FIRST", default: "d" });
    await pokeWave(WAVE());
    await until(() => noted("reviewing").length === 1, 20_000);
    await supervisorSays("LATE-ANSWER");
    writeFileSync(gate, "");
    await until(async () => (await waitingTexts()).length === 0, 20_000);
    await lookTwice();
    expect(await launchedTurns()).toEqual(["relaying", "relaying"]);
    expect(turnPrompts().map((prompt) => prompt.includes("LATE-ANSWER"))).toEqual([false, true]);
  }, 40_000);
});

describe("a coder's handoff", () => {
  const prose = (text: string) => ({ type: "message", timestamp: "2026-01-01T00:00:00.000Z", message: { role: "assistant", content: [{ type: "text", text }], stopReason: "stop" } });
  /** Appends what the coder of the wave's task `key` ends with to its session. */
  const report = (key: string, entry: object) => appendFileSync(sessionPath(key), `${JSON.stringify(entry)}\n`);
  const relayTurns = async () => (await readWave(WAVE())).events.filter((event) => event.kind === "orchestrator_launch" && event.turn === "relaying").length;
  const toldHandoffs = async () => (await readWave(WAVE())).events.flatMap((event) => (event.kind === "told" ? (event.handoffs ?? []) : []));

  const cases: [name: string, setUp: () => unknown, reports: Record<string, object>, told: string[]][] = [
    ["absent: one relay turn tells each task's whole final message, whatever its prose says", skipReview, { a: prose("A is done.\nHandoff\nOpen points: none"), b: prose("B is done, nothing more.") }, ["A is done.\nHandoff\nOpen points: none", "B is done, nothing more."]],
    ["with an open point: one relay turn, then the wave is reviewed and lands", () => {}, { a: handOverEntry({ open_points: ["b needs x"] }) }, ["b needs x"]],
  ];
  for (const [name, setUp, reports, told] of cases) {
    test(name, async () => {
      setUp();
      // The plan's store takes the decisions of the orchestrator's closing.
      const plan = `plan-${crypto.randomUUID()}`;
      await create(plan, ["run"]);
      await waveRepo(undefined, "done", {}, plan, "deliver b and c");
      for (const [key, entry] of Object.entries(reports)) report(key, entry);
      await runWave(WAVE());
      const taskKeys = (await getWave()).tasks.map((task) => task.key);
      const relayPrompt = noted<{ prompt: string }>("reviewed").find((turn) => turn.prompt.includes("you are woken because"))?.prompt;
      expect([await relayTurns(), (await getWave()).stage]).toEqual([1, "merged"]);
      for (const text of told) expect(relayPrompt).toContain(text);
      expect((await toldHandoffs()).toSorted()).toEqual(taskKeys.toSorted());
    }, 30_000);
  }

  const NOTHING_OPEN = handOverEntry({ done: "A-IS-BUILT" });
  /** The wave of tasks a and b in `state`, its plan complete. */
  async function completeWave(state: State): Promise<void> {
    const plan = `plan-${crypto.randomUUID()}`;
    await create(plan, ["run"]);
    await waveRepo(undefined, state, {}, plan, "deliver b and c");
    if (state === "running") await keepTaskRunners();
    await appendWaveEvent(WAVE(), closingEvent(true));
  }

  test("with nothing open, of every task: the wave is reviewed and lands without a relay turn", async () => {
    await completeWave("done");
    for (const key of ["a", "b"]) report(key, NOTHING_OPEN);
    await runWave(WAVE());
    const view = await getWave();
    expect([await relayTurns(), view.stage, view.reviews.length]).toEqual([0, "merged", 1]);
  }, 30_000);

  test("with an open point beside one with nothing open: a complete plan still gets its relay turn", async () => {
    await completeWave("done");
    report("a", handOverEntry({ open_points: ["b needs x"] }));
    report("b", NOTHING_OPEN);
    await runWave(WAVE());
    expect([await relayTurns(), (await getWave()).stage]).toEqual([1, "merged"]);
  }, 30_000);

  test("with nothing open waits for the next turn, which another reason brings, and is told in it", async () => {
    await completeWave("running");
    report("a", NOTHING_OPEN);
    setState("a", "done");
    await lookTwice();
    expect([await relayTurns(), await toldHandoffs()]).toEqual([0, []]);

    await messageClient.postMessage({ kind: "question", pool: OWN_POOL(), from: SUPERVISOR(), to: ORCHESTRATOR(), text: "HOW-FAR", default: "d" });
    await pokeWave(WAVE());
    await until(async () => (await toldHandoffs()).length > 0, 20_000);
    expect(await toldHandoffs()).toEqual(["a"]);
    for (const text of ["HOW-FAR", "A-IS-BUILT"]) expect(turnPrompts()[0]).toContain(text);
    expect(await wakeReasons()).toEqual(["pool_message"]);
  }, 40_000);
});

describe("a test a coder of an orchestrated wave repeats", () => {
  const SLOW_MS = 4 * 60_000;
  const FAST_MS = 10_000;
  const TEST = "tests/slow.test.ts::hangs";

  let runCount = 0;
  /** Records the next run of `test` by the coder of task `id`, as `factory slot` does. */
  const recordRun = async (id: string, durationMs = SLOW_MS, outcome: "passed" | "failed" = "failed", test = TEST) => {
    const startedMs = Date.UTC(2026, 0, 1, runCount++);
    await recordRunFact({
      ...{ fact: "command", wave: WAVE(), plan: null, task: id, agent: null, use: "check", command: "tests", booking: null, exit: 1, limited: true },
      startedAt: new Date(startedMs).toISOString(),
      endedAt: new Date(startedMs + durationMs).toISOString(),
      usage: { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null },
      tests: [{ name: test, outcome }],
    });
  };
  const relayPrompts = () => turnPrompts().filter((prompt) => prompt.includes("you are woken because"));
  const toldCount = async () => (await readWave(WAVE())).events.filter((event) => event.kind === "told").length;

  test("wakes the orchestrator once per report: at the third slow failure and the sixth, not before nor for an ended streak", async () => {
    const repo = await waveRepo(undefined, "running", {}, "plan-store", "deliver b and c");
    await keepTaskRunners();
    const a = taskRecord(repo, "a", 1);
    for (let run = 0; run < 3; run++) await recordRun(a.id, FAST_MS, "failed", "tests/fast.test.ts");
    for (let run = 0; run < 3; run++) await recordRun(a.id, SLOW_MS, "failed", "tests/cured.test.ts");
    await recordRun(a.id, SLOW_MS, "passed", "tests/cured.test.ts");
    for (let run = 0; run < 2; run++) await recordRun(a.id);
    await lookTwice();
    expect([relayPrompts(), await toldCount()]).toEqual([[], 0]);

    await recordRun(a.id);
    await pokeWave(WAVE());
    await until(async () => (await toldCount()) === 1, 30_000);
    expect(relayPrompts()[0]).toContain(`The coder of a ran ${TEST} 3 times in a row without a pass, 12 min in all`);
    expect(relayPrompts()[0]).not.toContain("tests/cured.test.ts");

    for (let run = 0; run < 2; run++) await recordRun(a.id);
    await lookTwice();
    expect([relayPrompts().length, await toldCount()]).toEqual([1, 1]);

    await recordRun(a.id);
    await pokeWave(WAVE());
    await until(async () => (await toldCount()) === 2, 30_000);
    expect(relayPrompts()[1]).toContain(`${TEST} 6 times in a row without a pass, 24 min in all`);
  }, 90_000);

  test("of a task that is not at work wakes nobody", async () => {
    const repo = await waveRepo(undefined, "running", {}, "plan-store", "deliver b and c");
    const a = taskRecord(repo, "a", 1);
    for (let run = 0; run < 3; run++) await recordRun(a.id);
    setState("a", "reviewing");
    const { fold, events } = await readWave(WAVE());
    expect((await untoldItems(fold, events)).stuckTests).toEqual([]);
    setState("a", "running");
    expect((await untoldItems(fold, events)).stuckTests).toHaveLength(1);
  });
});

/**
 * Until each test's end the pools know a stand-in for the kind of the coders' pools (contract coder-pools), in which
 * every address is a member.
 */
function useCoderPools(): void {
  const coderKind: PoolKind = { name: "coder", seatsOf: async () => [], members: async () => [], standing: async () => ({ state: "member" }) };
  // A case's folder is made after this hook.
  const scratch = mkdtempSync(join(tmpdir(), "coder-pools-"));
  let host: MessageHost | null = null;
  beforeEach(async () => {
    await host?.close();
    const kinds = [...MESSAGE_KINDS.filter(({ name }) => name !== "coder"), coderKind];
    host = await openMessageHost({ kinds, engine: {} as Engine, stateDir: mkdtempSync(join(scratch, "case-")) });
    messageClient.pointClientAt(host);
  });
  afterAll(async () => {
    await host?.close();
    rmSync(scratch, { recursive: true, force: true });
  });
}

describe("a coder's messages to its orchestrator", () => {
  useCoderPools();

  const coderToOrchestrator = (key: string) => ({ pool: poolName({ kind: "coder", wave: WAVE(), key }), from: postAddress({ role: "coder", wave: WAVE(), key }), to: ORCHESTRATOR() });
  /** The coder of `key` rests on the question `text`, as its runner leaves it; without `message` it was asked before the pools. */
  function restOnQuestion(key: string, text: string, message?: MessageId): void {
    const asked = { type: "custom", customType: "factory-question", timestamp: "2026-01-01T00:00:00.000Z", data: { text, message } };
    appendFileSync(sessionPath(key), `${JSON.stringify(asked)}\n`);
    setState(key, "waiting_answer");
  }
  async function askAsCoder(key: string, text: string): Promise<MessageId> {
    const { id } = await messageClient.postMessage({ kind: "question", ...coderToOrchestrator(key), text, default: null });
    restOnQuestion(key, text, id);
    return id;
  }
  const orchestratedWave = () => waveRepo(undefined, "running", {}, "plan-store", "deliver b and c");
  const notedTasks = async () => (await readWave(WAVE())).events.flatMap((event) => (event.kind === "note" && event.by === "orchestrator" && event.taskId !== null ? [event.taskId] : []));
  const settledTurns = async () => (await readWave(WAVE())).events.filter((event) => event.kind === "told").length;
  const turnsSettled = async (count: number) => {
    await pokeWave(WAVE());
    await until(async () => (await settledTurns()) === count, 20_000);
    await lookTwice();
  };
  /** One turn, held while `act` runs. */
  async function duringTurn(act: () => Promise<unknown>): Promise<void> {
    const gate = join(caseDir, "turn-gate");
    process.env.FAKE_REVIEW_GATE = gate;
    await pokeWave(WAVE());
    await until(() => noted("reviewing").length === 1, 20_000);
    await act();
    writeFileSync(gate, "");
    await turnsSettled(1);
  }

  test("a question starts a turn, which reads how to reply; left unanswered it is noted to the supervisor once", async () => {
    await orchestratedWave();
    const question = await askAsCoder("a", "WHICH-TABLE");
    await turnsSettled(1);
    for (const text of ["WHICH-TABLE", question]) expect(turnPrompts()[0]).toContain(text);
    await lookTwice();
    expect([await launchedTurns(), await notedTasks()]).toEqual([["relaying"], [taskId(1)]]);
  }, 40_000);

  test("a question answered in its turn is not noted, though its task still waits", async () => {
    await orchestratedWave();
    const question = await askAsCoder("a", "WHICH-TABLE");
    const { pool, from: coder } = coderToOrchestrator("a");
    await duringTurn(() => messageClient.postMessage({ kind: "answer", question, pool, from: ORCHESTRATOR(), to: coder, text: "users" }));
    expect(await notedTasks()).toEqual([]);
  }, 40_000);

  test("a question is not noted while the orchestrator's own is open; once that is answered and the next turn leaves it open, it is", async () => {
    await orchestratedWave();
    await askAsCoder("a", "WHICH-TABLE");
    await duringTurn(() => askSupervisor("WHICH-TABLE-FOR-THE-CODER"));
    expect([await launchedTurns(), await notedTasks()]).toEqual([["relaying"], []]);

    await supervisorSays("THE-ANSWER");
    await turnsSettled(2);
    expect(turnPrompts()[1]).toContain("THE-ANSWER");
    expect([await launchedTurns(), await notedTasks()]).toEqual([["relaying", "relaying"], [taskId(1)]]);
  }, 40_000);

  test("an open question from before the pools is posted once, from its coder", async () => {
    await orchestratedWave();
    restOnQuestion("a", "WHICH-TABLE");
    await turnsSettled(1);
    await lookTwice();
    const questions = await messageClient.openQuestions(ORCHESTRATOR());
    expect(questions).toMatchObject([{ ...coderToOrchestrator("a"), text: "WHICH-TABLE", default: null }]);
    expect([await launchedTurns(), await notedTasks()]).toEqual([["relaying"], [taskId(1)]]);
  }, 40_000);

  test("a plain message wakes nobody while a coder works, and gets a turn before the wave's final review", async () => {
    skipReview();
    await orchestratedWave();
    await keepTaskRunners();
    // Told already, so that no handoff wakes the orchestrator.
    await appendWaveEvent(WAVE(), { kind: "told", count: 0, handoffs: ["a", "b"] });
    await messageClient.postMessage({ kind: "message", ...coderToOrchestrator("b"), text: "LAST-WORD" });
    await lookTwice();
    expect(await launchedTurns()).toEqual([]);

    for (const key of ["a", "b"]) setState(key, "done");
    await pokeWave(WAVE());
    await until(async () => (await getWave()).stage === "merged", 20_000);
    expect(turnPrompts()[0]).toContain("LAST-WORD");
    expect(turnPrompts()[0]).toContain("you are woken because a coder's message waits for you and no coder is at work.");
    expect((await wakeReasons())[0]).toBe("coder_message");
    const steps = (await timeline()).flatMap((event) => (event.kind === "stage" ? [event.stage] : event.kind === "told" ? ["told"] : []));
    expect(steps.slice(0, 4)).toEqual(["building", "told", "told", "reviewing"]);
  }, 40_000);

  test("a question of a conflict's coder gets its turn before the wave is planned", async () => {
    await orchestratedWave();
    const tip = git(join(caseDir, "repo"), "rev-parse", "main");
    await appendWaveEvent(WAVE(), { kind: "conflict", phase: "sync", key: "a", head: tip, onto: tip, files: ["a.txt"], from: { kind: "source", id: "upstream" } });
    await appendWaveEvent(WAVE(), { kind: "stage", stage: "orchestrating", reason: null });
    await askAsCoder("a", "WHICH-SIDE");
    await turnsSettled(1);
    expect([await launchedTurns(), (await getWave()).stage]).toEqual([["relaying"], "orchestrating"]);
  }, 40_000);
});

describe("an orchestrator turn running in the background", () => {
  test("tasks start and verdicts go out while a relay turn runs; the wave reviews only after it ended", async () => {
    skipReview();
    const repo = await waveRepo(undefined, "done", {}, "plan-store", "deliver b and c");
    // a's handoff is untold: a relay turn, held until the gate opens.
    appendFileSync(sessionPath("a"), `${JSON.stringify(handOverEntry({ open_points: ["b needs x"] }))}\n`);
    const gate = join(caseDir, "turn-gate");
    Object.assign(process.env, { FAKE_REVIEW_GATE: gate, FAKE_PI_START_END: "done" });
    // b rests reviewing with its approval recorded; c may start.
    const b = taskRecord(repo, "b", 2);
    git(repo, "branch", b.branch, BRANCH);
    setState("b", "reviewing");
    await appendWaveEvent(WAVE(), { kind: "task_review", key: "b", taskId: b.id, round: 1, tree: "t", base: "b", change: "c", contracts: null, sessionId: WAVE(), agent: { tier: "small", model: "test/reviewer", thinking: null }, verdict: "approved", status: "ok", findings: [], usage: NO_USAGE, wallMs: 1 });
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: [{ key: "c", title: "feat: Task c", request: "do c", after: [], id: crypto.randomUUID() }] });

    const running = runWave(WAVE());
    const statesOf = async () => (await getWave()).tasks.map((task) => task.state);
    const isRelayHeld = () => noted<string>("reviewing").includes("wave");
    await until(async () => isRelayHeld() && (await statesOf()).every((state) => state === "done"), 20_000);
    expect([noted("reviewed"), (await getWave()).stage]).toEqual([[], "building"]);

    const released = new Date().toISOString();
    writeFileSync(gate, "");
    await running;
    const reviewing = (await timeline()).find((event) => event.kind === "stage" && event.stage === "reviewing");
    expect([(await getWave()).stage, (reviewing?.at ?? "") >= released]).toEqual(["merged", true]);
  }, 40_000);
});

describe("task reviews running in the background", () => {
  test("a look starts the review of each task due while another's runs, and never a second one of a task under review", async () => {
    skipReview();
    // a rests reviewing; b still runs.
    await eachWave(["a", "b"]);
    setState("b", "running");
    // Every review holds until the gate opens.
    const gate = join(caseDir, "review-gate");
    process.env.FAKE_REVIEW_GATE = gate;
    const taskReviewsStarted = () => noted<string>("reviewing").filter((key) => key !== "wave");
    const look = async () => {
      await pokeWave(WAVE());
      await until(() => !existsSync(wavePokePath(WAVE())), 20_000);
    };

    const running = runWave(WAVE());
    await until(() => taskReviewsStarted().includes("a"), 20_000);
    setState("b", "reviewing");
    await look();
    await until(() => taskReviewsStarted().includes("b"), 20_000);
    await look();
    await look();
    expect([taskReviewsStarted(), noted("reviewed")]).toEqual([["a", "b"], []]);

    writeFileSync(gate, "");
    await running;
    const reviews = (await readWave(WAVE())).fold.taskReviews.map((review) => [review.key, review.round]).toSorted();
    expect([taskReviewsStarted(), reviews]).toEqual([["a", "b"], [["a", 1], ["b", 1]]]);
  }, 40_000);
});

describe("a wave that comes after another and builds on its branch", () => {
  const UPSTREAM = "main-factory-p0";
  const UPSTREAM_REF = "refs/factory/waves/factory-p0";

  /** Commits `file` onto the upstream's branch, or an empty commit. */
  function upstreamCommit(repo: string, file: string | null, text = ""): string {
    git(repo, "checkout", "--quiet", UPSTREAM);
    if (file === null) git(repo, "commit", "--quiet", "--allow-empty", "-m", "feat: nothing");
    else commit(repo, file, text, `feat: ${file}`);
    git(repo, "checkout", "--quiet", "main");
    return git(repo, "rev-parse", UPSTREAM);
  }

  /** The wave `WAVE()`, its tasks a and b done, started after a built wave whose branch holds `files`. */
  async function waveAfterBuilt(files: Record<string, string>, config?: string): Promise<{ repo: string; upstream: string }> {
    const repo = await waveRepo(config);
    const upstream = crypto.randomUUID();
    const base = git(repo, "rev-parse", "main");
    git(repo, "branch", UPSTREAM);
    for (const [file, text] of Object.entries(files)) upstreamCommit(repo, file, text);
    await createWave({ id: upstream, repo, tag: "factory/p0", plan: null, title: "feat: wave p0", request: "r", branch: UPSTREAM, target: "main", base, origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await appendWaveEvent(upstream, { kind: "stage", stage: "blocked", reason: "rejected", built: true });
    await appendWaveEvent(WAVE(), { kind: "update", after: [upstream] });
    await appendWaveEvent(WAVE(), { kind: "start", base });
    return { repo, upstream };
  }

  /** The upstream lands as a wave does: a merge commit of its last commit, which its ref keeps; its branch is gone. */
  async function landUpstream(repo: string, upstream: string): Promise<void> {
    const from = git(repo, "rev-parse", "main");
    git(repo, "update-ref", UPSTREAM_REF, UPSTREAM);
    git(repo, "merge", "--quiet", "--no-ff", "-m", "feat: wave p0", UPSTREAM);
    git(repo, "branch", "-D", UPSTREAM);
    await appendWaveEvents(upstream, [{ kind: "merge", from, to: git(repo, "rev-parse", "main"), ref: UPSTREAM_REF }, { kind: "stage", stage: "merged", reason: null }]);
  }

  /** No sync run of a moved target starts: every announcement is lost. */
  function loseAnnouncements(): void {
    const spawn = spawns.spawnDetached;
    spyOn(spawns, "spawnDetached").mockImplementation(async (...spawned) => (spawned[0].some((argument) => argument.endsWith("target-moved-runner.ts")) ? undefined : spawn(...spawned)));
  }

  const stages = async () => (await timeline()).flatMap((event) => (event.kind === "stage" ? [event.stage] : []));
  const holds = (repo: string, commitId: string) => git(repo, "merge-base", BRANCH, commitId) === commitId;

  for (const from of ["building", "reviewing", "merging"] as const) {
    test(`from ${from} it is held until its upstream merged and gets its last commit, though no announcement comes`, async () => {
      const { repo, upstream } = await waveAfterBuilt({ "p.txt": "p\n" });
      loseAnnouncements();
      if (from !== "building") await appendWaveEvent(WAVE(), { kind: "stage", stage: from, reason: null });
      const main = git(repo, "rev-parse", "main");
      const running = runWave(WAVE());
      await until(async () => (await readWave(WAVE())).fold.isBuilt, 20_000);
      const held = await readWave(WAVE());
      expect([held.fold.stage, held.fold.reviews, git(repo, "rev-parse", "main")]).toEqual(["building", [], main]);
      expect((await getWave()).detail).toContain("factory/p0");
      expect(holds(repo, git(repo, "rev-parse", UPSTREAM))).toBe(true);

      const last = upstreamCommit(repo, null);
      await landUpstream(repo, upstream);
      await pokeWave(WAVE());
      await running;
      const { fold } = await readWave(WAVE());
      expect([fold.stage, fold.conflicts]).toEqual(["merged", []]);
      expect(git(repo, "merge-base", fold.reviews[0]!.commit!, last)).toBe(last);
      expect(git(repo, "log", "--first-parent", "--format=%s", "main")).toBe("feat: Wave one\nfeat: wave p0\ninit");
    }, 40_000);
  }

  test("held back again after an added task was built it records the second hold, and an open hold appends nothing on further looks", async () => {
    const { repo } = await waveAfterBuilt({});
    const builtEvents = async () => (await readWave(WAVE())).events.filter((event) => event.kind === "stage" && event.built === true).length;
    const running = runWave(WAVE());
    await until(async () => (await builtEvents()) === 1, 20_000);
    await lookTwice();
    expect(await builtEvents()).toBe(1);

    // The added task arrives already done, so the next look finds the wave built again.
    const added = taskRecord(repo, "c", 3);
    await writeTask(added);
    setState("c", "done");
    await appendWaveEvents(WAVE(), [
      { kind: "tasks", tasks: [{ key: "c", title: "feat: Task c", request: "do c", after: [], id: added.id }] },
      { kind: "task", key: "c", taskId: added.id, sessionId: added.sessionId },
    ]);
    await pokeWave(WAVE());
    await until(async () => (await builtEvents()) === 2, 20_000);
    await lookTwice();
    const { mergeHold } = (await readWave(WAVE())).fold;
    expect([await builtEvents(), mergeHold.since !== null, mergeHold.ms > 0]).toEqual([2, true, true]);

    await callAction("waves.cancel", { id: WAVE() });
    await running;
  }, 40_000);

  test("an upstream that merged without changing a file lets it go on", async () => {
    const { repo, upstream } = await waveAfterBuilt({});
    loseAnnouncements();
    upstreamCommit(repo, null);
    await landUpstream(repo, upstream);
    await runWave(WAVE());
    expect((await getWave()).stage).toBe("merged");
  }, 40_000);

  test("while its conflict with the upstream is open no other task starts and it is not reviewed, also once the upstream merged", async () => {
    const { repo, upstream } = await waveAfterBuilt({ "b.txt": "p's b\n" });
    loseAnnouncements();
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: [{ key: "c", title: "feat: Add d", request: "add d", after: [], id: crypto.randomUUID() }] });
    const running = runWave(WAVE());
    const stateOf = async (key: string) => (await getWave()).tasks.find((task) => task.key === key)?.state;
    await until(async () => (await stateOf("conflict-1")) === "blocked", 20_000);
    await landUpstream(repo, upstream);
    await pokeWave(WAVE());
    await until(() => !existsSync(wavePokePath(WAVE())));
    await pokeWave(WAVE());
    await until(() => !existsSync(wavePokePath(WAVE())));
    const view = await getWave();
    expect([view.stage, await stateOf("c"), (await readWave(WAVE())).fold.isBuilt]).toEqual(["building", "pending", false]);
    expect(view.detail).toContain("conflict-1");
    await callAction("waves.cancel", { id: WAVE() });
    await running;
    expect(await stages()).not.toContain("reviewing");
  }, 40_000);

  test("an upstream that conflicts in a protected file blocks it at once, conflict, naming the file", async () => {
    const { repo } = await waveAfterBuilt({ "b.txt": "p's b\n" }, 'gates:\n  - ["true"]\nprotected: [b.txt]\n');
    const head = git(repo, "rev-parse", BRANCH);
    await runWave(WAVE());
    const view = await getWave();
    expect([view.stage, view.reason, view.tasks.map((task) => task.key)]).toEqual(["blocked", "conflict", ["a", "b"]]);
    expect(view.detail).toContain("b.txt");
    expect(git(repo, "rev-parse", BRANCH)).toBe(head);
  }, 40_000);

  test("a retry after the conflict task was cancelled makes the conflict work again before the review", async () => {
    const { repo, upstream } = await waveAfterBuilt({ "b.txt": "p's b\n" });
    loseAnnouncements();
    await landUpstream(repo, upstream);
    const running = runWave(WAVE());
    const taskOf = async (key: string) => (await getWave()).tasks.find((task) => task.key === key);
    await until(async () => (await taskOf("conflict-1"))?.state === "blocked", 20_000);
    await callAction("tasks.cancel", { id: (await taskOf("conflict-1"))!.taskId });
    await running;
    // The runner may rest on the blocked task already: the cancel then starts another.
    await until(async () => (await getWave()).stage === "blocked", 20_000);
    expect((await getWave()).reason).toBe("conflict");
    await callAction("waves.retry", { id: WAVE() });
    await until(async () => (await taskOf("conflict-2")) !== undefined, 20_000);
    expect((await readWave(WAVE())).fold.reviews).toEqual([]);
  }, 40_000);
});

describe("a wave stacked on a wave not merged", () => {
  /**
   * The wave an earlier release started on the stack commit of a predecessor at `merging` whose branch changes p.txt to `reviewed`,
   * then its own commits (b.txt, c.txt) on top; its tasks rest in `state`. Answers the repo and the predecessor.
   */
  async function stackedWave(state: string): Promise<{ repo: string; predecessor: string }> {
    const repo = await waveRepo(undefined, state);
    git(repo, "branch", "--force", BRANCH, "main");
    const predecessor = crypto.randomUUID();
    const base = git(repo, "rev-parse", "main");
    git(repo, "checkout", "--quiet", "-b", "main-factory-p0");
    commit(repo, "p.txt", "reviewed\n", "feat: p");
    git(repo, "checkout", "--quiet", "main");
    await createWave({ id: predecessor, repo, tag: "factory/p0", plan: null, title: "feat: wave p0", request: "r", branch: "main-factory-p0", target: "main", base, origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await appendWaveEvent(predecessor, { kind: "stage", stage: "merging", reason: null });
    await appendWaveEvent(WAVE(), { kind: "update", after: [predecessor] });
    const stack = await stackCommit(runCommand, repo, "main", [{ base, tree: git(repo, "rev-parse", "main-factory-p0^{tree}") }]);
    git(repo, "branch", "--force", BRANCH, stack!);
    await appendWaveEvent(WAVE(), { kind: "start", base: stack! });
    const work = join(caseDir, "work-stacked");
    git(repo, "worktree", "add", "--quiet", work, BRANCH);
    commit(work, "b.txt", "b\n", "feat: add b");
    commit(work, "c.txt", "c\n", "feat: add c");
    git(repo, "worktree", "remove", work);
    return { repo, predecessor };
  }

  /** Once the runner took a second poke, a look since the first one ended: the wave waits for its predecessor. */
  async function runnerLooked(): Promise<void> {
    for (let poke = 0; poke < 2; poke += 1) {
      await pokeWave(WAVE());
      await until(() => !existsSync(wavePokePath(WAVE())), 20_000);
    }
  }

  test("it reviews only after its predecessor landed, then lands only its own commits onto the landed change", async () => {
    const { repo, predecessor } = await stackedWave("done");
    const running = runWave(WAVE());
    await runnerLooked();
    expect((await getWave()).detail).toContain("factory/p0");
    expect((await timeline()).some((event) => event.stage === "reviewing")).toBe(false);
    expect((await getWave()).stage).toBe("building");
    const landed = commit(repo, "p.txt", "landed\n", "feat: p landed");
    await appendWaveEvent(predecessor, { kind: "stage", stage: "merged", reason: null });
    await pokeWave(WAVE());
    await running;
    expect((await getWave()).stage).toBe("merged");
    expectLandedAsOne(repo, "feat: p landed\ninit");
    expect(git(repo, "show", "main:p.txt")).toBe("landed");
    expect(git(repo, "diff", "--name-only", landed, "main").split("\n")).toEqual(["b.txt", "c.txt"]);
  }, 40_000);

  test("a rejected predecessor keeps it building, and so does a cancelled one, its unfinished task at work", async () => {
    const { repo, predecessor } = await stackedWave("done");
    const b = taskRecord(repo, "b", 2);
    git(repo, "branch", b.branch, BRANCH);
    await appendWaveEvent(predecessor, { kind: "stage", stage: "blocked", reason: "rejected" });
    const running = runWave(WAVE());
    await runnerLooked();
    expect((await getWave()).stage).toBe("building");
    setState("b", "running");
    await callAction("waves.cancel", { id: predecessor });
    await runnerLooked();
    const wave = await getWave();
    expect([wave.stage, wave.tasks.find((task) => task.key === "b")?.state]).toEqual(["building", "running"]);
    expect((await timeline()).filter((event) => event.kind === "note")).toHaveLength(1);
    await callAction("waves.cancel", { id: WAVE() });
    await running;
  }, 40_000);
});

describe("a wave never waits silently (invariant 8)", () => {
  test("tasks that can never start: the runner rests, the wave builds with attention and says why once; waves.add drops them", async () => {
    await waveRepo();
    // a was cancelled after b finished; c waits for a and can never start.
    setState("a", "cancelled");
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: [{ key: "c", title: "feat: Add d", request: "add d", after: ["a"], id: crypto.randomUUID() }] });
    expect(await runWave(WAVE())).toBe(0);
    const wave = await getWave();
    expect([wave.stage, wave.running, wave.interrupted, wave.tasks.map((task) => task.state)]).toEqual(["building", false, false, ["cancelled", "done", "pending"]]);
    const said = (await timeline()).filter((event) => event.kind === "stage");
    expect(said).toEqual([{ at: expect.any(String), kind: "stage", stage: "building", reason: null, detail: expect.any(String), standstill: "tasks_unreachable" }]);
    const waited = await waitWave(10_000);
    expect([waited.timedOut, waited.attention, waited.waves[0].stage]).toEqual([false, [WAVE()], "building"]);
    // A second look says nothing new.
    await runWave(WAVE());
    expect((await timeline()).filter((event) => event.kind === "stage")).toHaveLength(1);
    // The supervisor adds a task: c leaves the wave (cancelled), the new one is pending.
    const added = await holding(async () => ((await callAction("waves.add", { id: WAVE(), tasks: [{ key: "c2", title: "feat: Add d again", request: "add d", after: ["b"] }] })) as { wave: WaveView }).wave);
    expect([added.stage, added.tasks.map((task) => [task.key, task.state]), added.counts]).toEqual([
      "building",
      [["a", "cancelled"], ["b", "done"], ["c", "cancelled"], ["c2", "pending"]],
      { total: 2, done: 1 },
    ]);
    expect((await timeline()).at(-1)).toMatchObject({ kind: "tasks", dropped: ["c"] });
  }, 30_000);

  test("a task that fails to launch blocks the wave (infra, the error in its stage event), the one launched beside it stays; waves.retry builds again", async () => {
    // The launch fails in the pi-slot: only a real runner takes one.
    runners.isolated();
    agents.isolated();
    // The after_create hook fails in a new pi-slot at the branch of a task titled "Fail ..." only. d keeps running: at
    // rest it frees its slot, where a slower c would start without the hook, and it needs attention or pokes the wave.
    const models = Object.fromEntries(TIERS.map((tier) => [tier, FAKE_PI_MODEL_ID]));
    const repo = await waveRepo('hooks:\n  after_create:\n    - ["sh", "-c", "case $(git rev-parse --abbrev-ref HEAD) in fail-*) exit 1;; esac"]\ngates:\n  - ["true"]\n', "done", { models });
    const task = (key: string, title: string, request = title) => ({ key, title, request, after: ["a"], id: crypto.randomUUID() });
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: [task("c", "Fail c"), task("d", "Add d", fakePiPrompt(busyUntilAborted()))] });
    expect(await runWave(WAVE())).toBe(0);
    const wave = await getWave();
    expect([wave.stage, wave.reason, wave.running, wave.tasks.map((task) => task.state)]).toEqual(["blocked", "infra", false, ["done", "done", "pending", expect.any(String)]]);
    expect(wave.tasks.map((task) => task.taskId !== null)).toEqual([true, true, false, true]);
    const last = (await timeline()).at(-1);
    expect(last).toMatchObject({ kind: "stage", stage: "blocked", reason: "infra", detail: expect.any(String) });
    expect(JSON.stringify(last)).not.toContain(repo);
    const waited = await waitWave(10_000);
    expect([waited.timedOut, waited.attention]).toEqual([false, [WAVE()]]);
    // A retry with a task not started builds again (not a review).
    const retried = await holding(async () => ((await callAction("waves.retry", { id: WAVE() })) as { wave: WaveView }).wave);
    expect(retried.stage).toBe("building");
  }, 30_000);
});

describe("a wave that stands still", () => {
  /** The wave of a plan whose tasks a and b are done and told; its orchestrator closed with `isPlanComplete`. */
  async function builtWave(isPlanComplete: boolean): Promise<string> {
    const plan = `plan-${crypto.randomUUID()}`;
    await create(plan, ["run"]);
    const repo = await waveRepo(undefined, "done", {}, plan, "deliver b and c");
    await appendWaveEvents(WAVE(), [closingEvent(isPlanComplete), { kind: "told", count: 0, handoffs: ["a", "b"] }]);
    return repo;
  }
  function block(key: string, reason: string, at = "2026-01-01T00:05:00.000Z"): void {
    appendFileSync(sessionPath(key), `${JSON.stringify({ type: "custom", customType: "factory-state", timestamp: at, data: { state: "blocked", round: 1, reason } })}\n`);
  }
  const standstillPrompts = () => turnPrompts().filter((prompt) => prompt.includes("The wave stands still"));
  const recordedCauses = async () => (await readWave(WAVE())).events.flatMap((event) => (event.kind === "stage" && event.standstill !== undefined ? [event.standstill] : []));
  /** The wave `id`, which waits for the merges of the waves `after`. */
  async function linkedWave(id: string, tag: string, repo: string, after: string[]): Promise<void> {
    const base = git(repo, "rev-parse", "main");
    await createWave({ id, repo, tag, plan: null, title: "feat: linked", request: "r", branch: BRANCH, target: "main", base, origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {}, after });
  }

  for (const isPlanComplete of [true, false]) {
    for (const [reason, cause] of [["gates", "task_blocked"], ["stopped", "task_stopped"]] as const) {
      test(`on its last task, blocked: ${reason}, plan_complete ${isPlanComplete}: one turn, then the runner rests with the cause recorded`, async () => {
        await builtWave(isPlanComplete);
        block("b", reason);
        for (let run = 0; run < 2; run++) await runWave(WAVE());
        expect([await wakeReasons(), standstillPrompts().length, await recordedCauses()]).toEqual([["standstill"], 1, [cause]]);
        const { stage, stuck, interrupted, detail } = await getWave();
        expect({ stage, stuck, interrupted }).toEqual({ stage: "building", stuck: true, interrupted: false });
        expect(detail).toContain("task b");
      }, 30_000);
    }
  }

  test("with the wave's kept fold missing as it is recorded: the runner ends, the standstill recorded once", async () => {
    await builtWave(true);
    block("b", "gates");
    const append = waveStore.appendWaveEvents;
    spyOn(waveStore, "appendWaveEvents").mockImplementation((id, events) => {
      rmSync(join(waveStore.waveDir(id), "wave.fold"), { force: true });
      return append(id, events);
    });
    // Bounded: a runner that waits for its own lock never ends.
    const exitCode = await Promise.race([runWave(WAVE()), Bun.sleep(20_000)]);
    expect(exitCode).toBe(0);
    expect(await recordedCauses()).toEqual(["task_blocked"]);
  }, 30_000);

  test("again after its task ran once more: another turn, another record", async () => {
    await builtWave(true);
    block("b", "gates");
    await runWave(WAVE());
    block("b", "gates", "2099-01-01T00:00:00.000Z");
    await runWave(WAVE());
    expect([await wakeReasons(), await recordedCauses()]).toEqual([["standstill", "standstill"], ["task_blocked", "task_blocked"]]);
  }, 30_000);

  test("its recorded cause goes once a task is at work again", async () => {
    await builtWave(true);
    block("b", "gates");
    await runWave(WAVE());
    setState("b", "running");
    await keepTaskRunners();
    await lookTwice();
    expect((await getWave()).detail).toBeNull();
  }, 30_000);

  test("on tasks that can never start: the one turn holds an untold handoff with nothing open and names the waves that wait", async () => {
    const repo = await builtWave(true);
    setState("a", "cancelled");
    await appendWaveEvents(WAVE(), [
      { kind: "tasks", tasks: [{ key: "c", title: "feat: Add d", request: "add d", after: ["a"], id: crypto.randomUUID() }, { key: "d", title: "feat: Add e", request: "add e", after: ["b"], id: taskId(4) }] },
      { kind: "task", key: "d", taskId: taskId(4), sessionId: taskRecord(repo, "d", 4).sessionId },
    ]);
    await writeTask(taskRecord(repo, "d", 4));
    setState("d", "done");
    await linkedWave(crypto.randomUUID(), "factory/waiting", repo, [WAVE()]);
    await runWave(WAVE());
    expect([await wakeReasons(), await recordedCauses()]).toEqual([["standstill"], ["tasks_unreachable"]]);
    for (const text of ["Handoff of d", "factory/waiting", "waves.add"]) expect(standstillPrompts()[0]).toContain(text);
  }, 30_000);

  test("the removal of the task that holds it wakes its resting runner: the wave goes to its review", async () => {
    const review = skipReview();
    await builtWave(true);
    block("b", "gates");
    await runWave(WAVE());
    await callAction("tasks.remove", { id: taskId(2), force: true });
    await until(() => review.mock.calls.length === 1, 20_000);
  }, 30_000);

  test("a ruling on the task that holds it counts as the turn", async () => {
    await builtWave(true);
    block("b", "max_rounds: gates");
    await runWave(WAVE());
    expect([await launchedTurns(), await recordedCauses()]).toEqual([["ruling"], ["task_blocked"]]);
  }, 30_000);

  test("a ruling on a task out of review rounds is given its recorded findings whole", async () => {
    await builtWave(true);
    const finding = { id: "0a1b2c3d", file: "src/a.ts", line: 3, severity: "high" as const, claim: "CLAIM", failing_scenario: "SCENARIO", fix: "FIX" };
    await appendWaveEvent(WAVE(), { kind: "task_review", key: "b", taskId: taskId(2), round: 1, tree: "t", base: "b", change: "c", contracts: null, sessionId: WAVE(), agent: { tier: "small", model: "test/reviewer", thinking: null }, verdict: "rejected", status: "ok", findings: [finding], usage: NO_USAGE, wallMs: 1 });
    block("b", "max_rounds: review");
    await runWave(WAVE());
    expect(turnPrompts().join("\n")).toContain(findingText(finding));
  }, 30_000);

  test("not once all its tasks are done, plan_complete false: it goes to its review without a turn", async () => {
    const review = skipReview();
    await builtWave(false);
    await runWave(WAVE());
    expect([review.mock.calls.length, await launchedTurns(), await recordedCauses()]).toEqual([1, [], []]);
  }, 30_000);

  for (const upstreamState of ["running", "blocked"]) {
    test(`not while its done tasks wait for the merge of a linked wave whose task is ${upstreamState}`, async () => {
      const repo = await builtWave(false);
      const upstream = crypto.randomUUID();
      await linkedWave(upstream, "factory/p0", repo, []);
      const task = { ...taskRecord(repo, "u", 5), wave: upstream };
      await writeTask(task);
      setState("u", upstreamState);
      await appendWaveEvents(upstream, [
        { kind: "tasks", tasks: [{ key: "u", title: "feat: Add u", request: "add u", after: [], id: task.id }] },
        { kind: "task", key: "u", taskId: task.id, sessionId: task.sessionId },
        { kind: "stage", stage: "building", reason: null, built: true },
      ]);
      await appendWaveEvents(WAVE(), [{ kind: "update", after: [upstream] }, { kind: "start", base: git(repo, "rev-parse", "main") }, { kind: "stage", stage: "building", reason: null }]);
      await lookTwice();
      expect([(await getWave()).stage, await launchedTurns(), await recordedCauses()]).toEqual(["building", [], []]);
    }, 30_000);
  }

  test("not while a coder's question is open", async () => {
    await builtWave(true);
    block("a", "gates");
    setState("b", "waiting_answer");
    await lookTwice();
    expect([await launchedTurns(), await recordedCauses()]).toEqual([[], []]);
  }, 30_000);

  test("not while its orchestrator's question is open, one with a default too", async () => {
    await builtWave(true);
    block("b", "gates");
    await appendWaveEvent(WAVE(), { kind: "note", by: "orchestrator", taskId: null, text: "WHICH", message: "question-1", default: "the first" });
    await lookTwice();
    expect([await launchedTurns(), await recordedCauses()]).toEqual([[], []]);
  }, 30_000);
});

describe("a task stacked on a cancelled one", () => {
  const notes = async () => (await timeline()).filter((event) => event.kind === "note");
  const stateOf = async (key: string) => (await getWave()).tasks.find((task) => task.key === key)?.state;
  /** a rests in `aState`, b after a rests `reviewing` in its own worktree (where its session runs). */
  const stackedWave = async (aState: string) => {
    const repo = await waveRepo(undefined, "reviewing");
    const b = taskRecord(repo, "b", 2);
    git(repo, "branch", b.branch, BRANCH);
    setState("a", aState);
  };

  test("is cancelled with one note to the supervisor", async () => {
    await stackedWave("cancelled");
    await runWave(WAVE());
    const wave = await getWave();
    expect(await stateOf("b")).toBe("cancelled");
    const bId = wave.tasks.find((task) => task.key === "b")?.id;
    expect((await notes()).map((event) => event.taskId)).toEqual([bId]);
    await runWave(WAVE());
    expect(await notes()).toHaveLength(1);
  });

  test("is cancelled although the reviewer noted something on it before, and the wave ends", async () => {
    await stackedWave("cancelled");
    await noteToSupervisor(WAVE(), "REMARK", taskId(2));
    await runWave(WAVE());
    expect([await stateOf("b"), (await getWave()).stage]).toEqual(["cancelled", "cancelled"]);
  }, 10_000);

  test("on a blocked one keeps its state and raises no note", async () => {
    await stackedWave("blocked");
    // The review holds until the test's end.
    process.env.FAKE_REVIEW_GATE = join(caseDir, "never");
    expect(await pokeWave(WAVE())).toBe(true);
    // The step reached the review: it passed where stranded tasks are stopped.
    await until(() => noted("reviewing").length > 0);
    expect(await stateOf("b")).toBe("reviewing");
    expect(await notes()).toEqual([]);
  }, 30_000);
});

describe("the texts of a reviewed wave", () => {
  const KEEPS_CHANGELOG = 'gates:\n  - ["true"]\nchangelog: true\n';
  const changelogs = async () => (await readWave(WAVE())).events.flatMap((event) => (event.kind === "changelog" ? [event] : []));

  /** An orchestrated wave of a plan about to merge, its tasks done. */
  async function mergingWave(config?: string): Promise<void> {
    await waveRepo(config, "done", {}, "plan-store", "deliver b and c");
    await appendWaveEvents(WAVE(), [closingEvent(true), { kind: "stage", stage: "merging", reason: null }]);
  }

  test("are its summary alone where factory.yaml keeps no changelog", async () => {
    await mergingWave();
    const asked = spyOn(threadTranscript, "askThreadFor").mockResolvedValue({ entry: "", summary: "# Story" });
    await runWave(WAVE());
    expect((await getWave()).stage).toBe("merged");
    expect(await changelogs()).toMatchObject([{ text: "", summary: "# Story" }]);
    expect(asked).toHaveBeenCalledTimes(1);
  }, 30_000);

  test("do not hold back the merge when the question fails", async () => {
    await mergingWave(KEEPS_CHANGELOG);
    spyOn(threadTranscript, "askThreadFor").mockRejectedValue(new Error("engine lost"));
    await runWave(WAVE());
    expect((await getWave()).stage).toBe("merged");
    const [written, ...others] = await changelogs();
    expect([written?.text, written?.summary, others]).toEqual(["", undefined, []]);
  }, 30_000);

  // Task a resolved a conflict, task b did the wave's own work.
  const mergedAfter: [name: string, mergedLater: ("a" | "b")[], answer: WaveChangelog | Error, last: { text: string; summary?: string }][] = [
    ["are asked for again once a task merged after them", ["b"], { entry: "- NEW", summary: "NEW-SUMMARY" }, { text: "- NEW", summary: "NEW-SUMMARY" }],
    ["keep the entry written before, not the summary, when asking again fails", ["b"], new Error("engine lost"), { text: "- OLD" }],
    ["stay when every task merged before them", [], { entry: "- NEW" }, { text: "- OLD", summary: "OLD-SUMMARY" }],
    ["stay when only a conflict's task merged after them", ["a"], { entry: "- NEW" }, { text: "- OLD", summary: "OLD-SUMMARY" }],
  ];
  for (const [name, mergedLater, answer, last] of mergedAfter) {
    test(name, async () => {
      await mergingWave(KEEPS_CHANGELOG);
      const onto = git(join(caseDir, "repo"), "rev-parse", "main");
      await appendWaveEvents(WAVE(), [
        { kind: "conflict", phase: "sync", key: "a", head: onto, onto, files: ["a.txt"], from: { kind: "source", id: "upstream" } },
        { kind: "changelog", text: "- OLD", summary: "OLD-SUMMARY" },
      ]);
      for (const key of mergedLater) {
        const merged = { type: "custom", customType: "factory-state", timestamp: new Date(Date.now() + 1000).toISOString(), data: { state: "done", round: 2, reason: "r" } };
        appendFileSync(sessionPath(key), `${JSON.stringify(merged)}\n`);
      }
      const asked = spyOn(threadTranscript, "askThreadFor");
      if (answer instanceof Error) asked.mockRejectedValue(answer);
      else asked.mockResolvedValue(answer);
      await runWave(WAVE());
      expect([(await getWave()).stage, asked.mock.calls.length]).toEqual(["merged", mergedLater.includes("b") ? 1 : 0]);
      const { text, summary } = (await changelogs()).at(-1)!;
      expect({ text, ...(summary === undefined ? {} : { summary }) }).toEqual(last);
    }, 30_000);
  }
});

describe("an orchestrator that adds no task", () => {
  /** A started wave of a plan with a goal and no task, its orchestrator closing every turn with `summary` and no task. */
  async function goalWave(summary: string): Promise<void> {
    const repo = join(caseDir, "repo");
    git(caseDir, "init", "--quiet", "-b", "main", repo);
    commit(repo, "a.txt", "a\n", "init");
    git(repo, "branch", BRANCH);
    const base = git(repo, "rev-parse", "main");
    const stores = join(caseDir, "stores");
    writeStore(stores, "plan-goal", { memories: {}, docs: {}, dirs: ["run"] });
    Object.assign(process.env, { MEMORY_STORE_ROOT: stores, FAKE_ORCHESTRATION: summary });
    await createWave({ id: WAVE(), repo, tag: TAG, plan: "plan-goal", title: "feat: w", request: "r", goal: "GOAL", branch: BRANCH, target: "main", base, origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await appendWaveEvent(WAVE(), { kind: "start", base });
  }

  const turns = async () => (await timeline()).filter((event) => event.kind === "orchestrated").length;
  const questions = async () => (await readWave(WAVE())).events.flatMap((event) => (event.kind === "note" && event.by === "orchestrator" && event.taskId === null ? [event.text] : []));

  test("waits for the answer as well when all the wave has is a done conflict task", async () => {
    await goalWave("NOTHING-TO-PLAN");
    const record = taskRecord(join(caseDir, "repo"), "conflict-1", 1);
    const tip = git(record.repo, "rev-parse", "main");
    await appendWaveEvent(WAVE(), { kind: "conflict", phase: "sync", key: "conflict-1", head: tip, onto: tip, files: ["a.txt"], from: { kind: "source", id: "upstream" } });
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: [{ key: "conflict-1", title: "fix: the conflict", request: "r", after: [], id: record.id }] });
    await writeTask(record);
    setState("conflict-1", "done");
    await appendWaveEvent(WAVE(), { kind: "task", key: "conflict-1", taskId: record.id, sessionId: record.sessionId });
    await runWave(WAVE());
    await runWave(WAVE());
    const waiting = await getWave();
    expect([waiting.stage, waiting.interrupted, await turns(), await questions()]).toEqual(["orchestrating", false, 1, ["NOTHING-TO-PLAN"]]);
  }, 30_000);

  const ends: [name: string, end: (question: MessageId) => Promise<unknown>, given: string | null][] = [
    ["answer", () => supervisorSays("THE-ANSWER"), "THE-ANSWER"],
    [
      "return",
      (original) => {
        const returned: PoolMessage = { kind: "returned", id: crypto.randomUUID() as string as MessageId, original, pool: OWN_POOL(), from: SUPERVISOR(), to: ORCHESTRATOR(), at: new Date().toISOString(), text: "QUESTION", inCharge: null };
        return MESSAGE_KINDS.find(({ name }) => name === "orchestrator")!.onStored!(returned);
      },
      null,
    ],
  ];
  for (const [name, end, given] of ends) {
    test(`rests on its own question without a default until its ${name}; a counter-question gets a turn and leaves it resting`, async () => {
      await goalWave("NOTHING-TO-PLAN");
      const { id } = await askSupervisor("QUESTION");
      await runWave(WAVE());
      expect(await launchedTurns()).toEqual([]);

      await messageClient.postMessage({ kind: "question", pool: OWN_POOL(), from: SUPERVISOR(), to: ORCHESTRATOR(), text: "COUNTER-QUESTION", default: "d" });
      await runWave(WAVE());
      expect([await launchedTurns(), (await getWave()).stage, await questions()]).toEqual([["relaying"], "orchestrating", ["QUESTION"]]);
      expect(turnPrompts()[0]).toContain("COUNTER-QUESTION");

      await holding(() => end(id));
      await runWave(WAVE());
      expect(await launchedTurns()).toEqual(["relaying", "orchestrating"]);
      if (given !== null) expect(turnPrompts()[1]).toContain(given);
    }, 30_000);
  }

  test("an own question with a default does not rest it", async () => {
    await goalWave("NOTHING-TO-PLAN");
    await askSupervisor("QUESTION", "the default");
    await runWave(WAVE());
    expect(await launchedTurns()).toEqual(["orchestrating"]);
  }, 30_000);

  test("takes no turn and says why while the message pools cannot be reached, then goes on", async () => {
    await goalWave("NOTHING-TO-PLAN");
    const pools = spyOn(messageClient, "pendingMessages").mockRejectedValue(new FactoryError("failed", "no tool server"));
    const running = runWave(WAVE());
    await until(async () => (await getWave()).detail?.includes("message pools") === true, 20_000);
    await lookTwice();
    expect(await launchedTurns()).toEqual([]);

    pools.mockRestore();
    await pokeWave(WAVE());
    await running;
    expect(await launchedTurns()).toEqual(["orchestrating"]);
    expect((await getWave()).detail).not.toContain("message pools");
  }, 40_000);

  test("waits orchestrating on the factory's question from its closing, takes no turn until waves.message, then its next turn", async () => {
    await goalWave("NOTHING-TO-PLAN");
    await runWave(WAVE());
    const waiting = await getWave();
    expect([waiting.stage, waiting.interrupted, waiting.tasks, await turns(), await questions()]).toEqual(["orchestrating", false, [], 1, ["NOTHING-TO-PLAN"]]);
    // Its question open: another look takes no turn.
    await runWave(WAVE());
    expect(await turns()).toBe(1);
    await holding(() => callAction("waves.message", { id: WAVE(), text: "ANSWER" }));
    expect(existsSync(wavePokePath(WAVE()))).toBe(true);
    await runWave(WAVE());
    const answered = await getWave();
    expect([answered.stage, answered.interrupted, await turns(), await questions()]).toEqual(["orchestrating", false, 2, ["NOTHING-TO-PLAN", "NOTHING-TO-PLAN"]]);
  }, 30_000);
});

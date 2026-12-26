/**
 * What waits for a wave's orchestrator while the factory switches to a release with message pools (`older-messages.ts`).
 * A live runner is a stand-in process that holds the wave's lock and names its release in its command line, as a real one
 * does; its log is judged by the event kinds a release without the pools can fold. Turns are played in the test process
 * (`in-process-agents-test-kit.ts`).
 */
import { afterEach, beforeEach, expect, spyOn } from "bun:test";
import { join } from "node:path";
import type { PoolMessage } from "harness-bridge/message-pools";
import { startMessageReactions } from "../actions/thread-supervisors.ts";
import * as messageClient from "../agents/message-client.ts";
import { poolName, postAddress } from "../agents/messages.ts";
import { caseTests, git, noted, until } from "../base/base-test-kit.ts";
import { releasesDir } from "../base/home.ts";
import { handLockFile } from "../base/lock.ts";
import { ownFactoryRoot, WAVE_RUNNER_ENTRY } from "../base/release-roots.ts";
import { writeStore } from "../base/store-test-kit.ts";
import { memoryStoreRoot } from "../base/store.ts";
import { callAction } from "../core.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { useInProcessAgents } from "./in-process-agents-test-kit.ts";
import { handOverToOlderRunner } from "./older-messages.ts";
import { openOrchestratorQuestion, recordOrchestratorAnswer } from "./wave-questions.ts";
import type { NewWaveEvent } from "./wave-record.ts";
import { runWave } from "./wave-runner.ts";
import * as waveStore from "./wave-store.ts";
import { declaration } from "./wave-test-kit.ts";

const { appendWaveEvent, createWave, liveWaveRunners, lockWave, readWave, waveLockPath } = waveStore;

useInProcessAgents();
useCoreFixture();
const test = caseTests();

const ends: (() => unknown)[] = [];
beforeEach(() => {
  // A turn ends without a task: the wave rests on a question of the factory's own.
  process.env.FAKE_ORCHESTRATION = "orchestrated";
  // A poke would start a detached runner of this checkout.
  const pokeWave = spyOn(waveStore, "pokeWave").mockResolvedValue(true);
  ends.push(() => pokeWave.mockRestore());
});
afterEach(async () => {
  for (const end of ends.splice(0).reverse()) await end();
});

const OLDER_ROOT = () => join(releasesDir(), "a".repeat(40), "packages", "agent-factory");
const OLD_QUESTION: NewWaveEvent = { kind: "note", by: "orchestrator", taskId: null, text: "Which branch?" };
const word = (text: string): NewWaveEvent => ({ kind: "message", text });

/** An orchestrating wave with `events` in its log, and how its supervisor writes into its pool. */
async function orchestratedWave(events: NewWaveEvent[] = []) {
  const id = crypto.randomUUID();
  const repo = makeRepo(true, `repo-${id}`);
  const branch = "main-plan-w1";
  git(repo, "branch", branch);
  const plan = `plan-${id}`;
  // The orchestrator's closing writes its decisions under `run/`.
  writeStore(memoryStoreRoot(), plan, { memories: {}, docs: {}, dirs: ["run"] });
  await createWave(declaration(id, { repo, tag: "plan/w1", plan, goal: "GOAL", branch, base: git(repo, "rev-parse", "main"), origin: null }));
  for (const event of events) await appendWaveEvent(id, event);
  const pool = poolName({ kind: "orchestrator", wave: id });
  const address = { pool, from: postAddress({ role: "supervisor", pool }), to: postAddress({ role: "orchestrator", wave: id }) };
  return {
    id,
    orchestrator: address.to,
    tell: (text: string, data = {}): Promise<PoolMessage> => messageClient.postMessage({ kind: "message", ...address, text, data }),
    ask: (text: string): Promise<PoolMessage> => messageClient.postMessage({ kind: "question", ...address, text, default: null }),
  };
}

/** A live runner of the wave started from the factory root `root`; answers how to end it. */
async function liveRunnerFrom(root: string, wave: string): Promise<() => Promise<void>> {
  // It ends with its input, so also when this process dies.
  const runner = Bun.spawn(["sh", "-c", "read _", "sh", join(root, WAVE_RUNNER_ENTRY), wave], { stdin: "pipe" });
  const end = async () => {
    runner.kill();
    await runner.exited;
  };
  ends.push(end);
  await lockWave(wave);
  await handLockFile(waveLockPath(wave), runner.pid);
  await until(async () => (await liveWaveRunners(wave)).length === 1);
  return end;
}

const messagesInLog = async (wave: string) => (await readWave(wave)).events.flatMap((event) => (event.kind === "message" ? [event.text] : []));
const waitingTexts = async (post: ReturnType<typeof postAddress>) => (await messageClient.pendingMessages(post)).map(({ message }) => message.text);
/** How many of the orchestrator's prompts hold `text`. */
const promptsWith = (text: string) => noted<{ prompt: string }>("reviewed").filter(({ prompt }) => prompt.includes(text)).length;

/** Runs the wave until it rests, then wakes it for one more turn: a message told in the first must not come again. */
async function runTwoTurns(wave: string): Promise<void> {
  await runWave(wave);
  expect(promptsWith("NEXT-ANSWER")).toBe(0);
  await callAction("waves.message", { id: wave, text: "NEXT-ANSWER" });
  await runWave(wave);
  expect(promptsWith("NEXT-ANSWER")).toBe(1);
}

test("the reaction and the repeated look hand each waiting message, waking or plain, to a live older runner once", async () => {
  const { id, orchestrator, tell, ask } = await orchestratedWave();
  await liveRunnerFrom(OLDER_ROOT(), id);
  const stored = [await tell("PLAIN"), await ask("WAKING")];

  const errors: unknown[] = [];
  const reactions = startMessageReactions({ onError: (error) => errors.push(error), graceMs: 1 });
  ends.push(() => reactions.stop());
  stored.forEach((message) => reactions.arrived(message));
  await until(async () => (await waitingTexts(orchestrator)).length === 0);
  await reactions.stop();

  const logged = await messagesInLog(id);
  expect(logged).toEqual(["PLAIN", expect.stringContaining("WAKING")]);
  expect(waveStore.pokeWave).toHaveBeenCalledWith(id);
  expect(errors).toEqual([]);
});

test("a message whose confirmation was lost lands in the log once, and the next runner of this release tells it once", async () => {
  const { id, orchestrator, tell } = await orchestratedWave();
  const endRunner = await liveRunnerFrom(OLDER_ROOT(), id);
  await tell("ONLY-ONCE");
  const confirm = spyOn(messageClient, "confirmMessages").mockRejectedValue(new Error("the process died"));
  try {
    await expect(handOverToOlderRunner(id)).rejects.toThrow("the process died");
    await expect(handOverToOlderRunner(id)).rejects.toThrow("the process died");
  } finally {
    confirm.mockRestore();
  }
  expect(await messagesInLog(id)).toEqual(["ONLY-ONCE"]);
  expect(await waitingTexts(orchestrator)).toEqual(["ONLY-ONCE"]);

  await endRunner();
  await runTwoTurns(id);
  expect(promptsWith("ONLY-ONCE")).toBe(1);
  expect(await waitingTexts(orchestrator)).toEqual([]);
}, 30_000);

test("for a live older runner the handed-over message closes a question without an id, and no event is of a kind it cannot fold", async () => {
  const { id, tell } = await orchestratedWave([OLD_QUESTION]);
  await liveRunnerFrom(OLDER_ROOT(), id);
  await tell("main", { author: "owner" });
  expect(openOrchestratorQuestion((await readWave(id)).events)?.text).toBe("Which branch?");

  expect(await handOverToOlderRunner(id)).toBe(true);
  const { events } = await readWave(id);
  expect(openOrchestratorQuestion(events)).toBeNull();
  expect(events.map((event) => event.kind)).toEqual(["note", "message"]);

  await recordOrchestratorAnswer(id, "an-id");
  expect((await readWave(id)).events).toHaveLength(events.length);
});

test("without a live older runner nothing is handed over", async () => {
  const unrun = await orchestratedWave();
  const current = await orchestratedWave();
  await liveRunnerFrom(ownFactoryRoot, current.id);
  for (const { id, orchestrator, tell } of [unrun, current]) {
    await tell("waits");
    expect(await handOverToOlderRunner(id)).toBe(false);
    expect(await messagesInLog(id)).toEqual([]);
    expect(await waitingTexts(orchestrator)).toEqual(["waits"]);
  }
});

test("an answer stored while an older runner lived, which ended before the handover, still closes the question", async () => {
  const { id, tell } = await orchestratedWave([OLD_QUESTION]);
  const endRunner = await liveRunnerFrom(OLDER_ROOT(), id);
  await tell("main", { author: "owner" });
  await endRunner();

  expect(await handOverToOlderRunner(id)).toBe(false);
  expect((await readWave(id)).events.map((event) => event.kind)).toEqual(["note", "answered"]);
});

test("an open question without an id is answered by the next waves.message, which reaches a turn once", async () => {
  const { id } = await orchestratedWave([OLD_QUESTION]);
  await runWave(id);
  expect(noted("reviewed")).toEqual([]);

  await callAction("waves.message", { id, text: "TAKE-MAIN" });
  await runTwoTurns(id);
  expect(promptsWith("TAKE-MAIN")).toBe(1);
}, 30_000);

test("untold message events of an older log reach the orchestrator's turn once", async () => {
  const { id } = await orchestratedWave([word("TOLD-BEFORE"), { kind: "told", count: 1 }, OLD_QUESTION, word("STILL-UNTOLD")]);
  await runTwoTurns(id);
  expect([promptsWith("TOLD-BEFORE"), promptsWith("STILL-UNTOLD")]).toEqual([0, 1]);
  expect(await messagesInLog(id)).toEqual(["TOLD-BEFORE", "STILL-UNTOLD"]);
}, 30_000);

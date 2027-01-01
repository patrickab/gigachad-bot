/**
 * `waitForTasks`: over workspaces alone it returns once none is landing or reviewing; over a tag, which waves it reads;
 * what starts a read and what does not.
 * - `workspaceReader` counts the reads of a wait: each reads every watched workspace once
 * - A test whose wait must end by a heard change gives it `UNHEARD_TIMEOUT_MS`: unheard, it outlasts the test
 */
import { expect, test } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { WorkspaceState, WorkspaceView } from "../answers.ts";
import { until } from "../base/base-test-kit.ts";
import { caseDir, runnerHolding, useCoreFixture, waveId } from "../task/core-test-kit.ts";
import { lockFile, unlockFile } from "../base/lock.ts";
import { answerSamples } from "../views/view-fixtures.ts";
import { appendWaveEvent, createWave, waveLockPath } from "./wave-store.ts";
import { countWaveReads, declaration } from "./wave-test-kit.ts";
import { waitForTasks, watchedNothing, watchedTag, watchedWave } from "./wave-wait.ts";

useCoreFixture();

const TIMEOUT_MS = 5_000;
const UNHEARD_TIMEOUT_MS = 60_000;
/** Longer than a wait takes from a heard change to its read. */
const PAST_SETTLING_MS = 500;

/** A watched workspace in `state`, its record in a folder of the case; `enter` changes the state and writes the record. */
function workspaceReader(state: { current: WorkspaceState }) {
  const sample: WorkspaceView = answerSamples()["workspaces.get"];
  const dir = join(caseDir, "workspaces");
  mkdirSync(dir, { recursive: true });
  const reader = {
    ids: [sample.id],
    dir,
    reads: 0,
    read: async (): Promise<WorkspaceView> => {
      reader.reads += 1;
      return { ...sample, state: state.current };
    },
    enter: (next: WorkspaceState) => {
      state.current = next;
      writeFileSync(join(dir, `${sample.id}.json`), JSON.stringify({ state: next }));
    },
  };
  return reader;
}

/** A wave that builds, its lock held by this process: it neither rests nor counts as interrupted. Answers its lock. */
async function busyWave(id: string, tag: string): Promise<string> {
  await createWave(declaration(id, { tag, plan: null }));
  const lock = waveLockPath(id);
  await lockFile(lock, "the wave is busy");
  return lock;
}

test("a wait on a workspace in landing returns once its state leaves landing and reviewing, with its view", async () => {
  const workspace = workspaceReader({ current: "landing" });
  const waiting = waitForTasks(watchedNothing, UNHEARD_TIMEOUT_MS, undefined, workspace);
  await until(() => workspace.reads === 1);
  workspace.enter("reviewing");
  await until(() => workspace.reads === 2);
  workspace.enter("open");
  const answer = await waiting;
  expect(answer).toMatchObject({ timedOut: false, attention: [], tasks: [], waves: [] });
  expect(answer.workspaces?.map((view) => view.state)).toEqual(["open"]);
});

test("a wait on a workspace that stays in landing times out with its view", async () => {
  const answer = await waitForTasks(watchedNothing, 100, undefined, workspaceReader({ current: "landing" }));
  expect(answer.timedOut).toBe(true);
  expect(answer.workspaces?.map((view) => view.state)).toEqual(["landing"]);
});

test("a wait that watches no workspace answers without a workspaces member", async () => {
  expect(await waitForTasks(watchedNothing, TIMEOUT_MS, undefined)).not.toHaveProperty("workspaces");
});

test("a wait on a tag reads an unrelated ended wave at most once over several polls and still answers the tag's wave that ends during the wait", async () => {
  const [tagged, unrelated] = [waveId(1, 1), waveId(1, 2)];
  const lock = await busyWave(tagged, "t/a");
  await createWave(declaration(unrelated, { tag: "u/b", plan: null }));
  await appendWaveEvent(unrelated, { kind: "stage", stage: "merged", reason: null });
  const reads = countWaveReads();
  try {
    // The fallback alone reads again: nothing changes until the tagged wave ends.
    const waiting = waitForTasks(watchedTag("t"), TIMEOUT_MS, undefined, undefined, 20);
    while (reads.of(tagged) < 6) await Bun.sleep(20);
    await appendWaveEvent(tagged, { kind: "stage", stage: "merged", reason: null });
    unlockFile(lock);
    const answer = await waiting;
    expect(answer.waves.map((wave) => [wave.id, wave.stage])).toEqual([[tagged, "merged"]]);
    expect(answer.timedOut).toBe(false);
    expect(reads.of(unrelated)).toBe(1);
  } finally {
    reads.restore();
  }
});

test.each([
  ["the wave", watchedWave],
  ["its tag", () => watchedTag("t")],
])("a wait on %s reads only at its start and its deadline while other waves change", async (_name, watchedBy) => {
  const [watched, unrelated] = [waveId(1, 1), waveId(1, 2)];
  await busyWave(watched, "t/a");
  await createWave(declaration(unrelated, { tag: "u/b", plan: null }));
  const looks = workspaceReader({ current: "landing" });
  const waiting = waitForTasks(watchedBy(watched), 2 * PAST_SETTLING_MS, undefined, looks);
  await until(() => looks.reads === 1);
  await appendWaveEvent(unrelated, { kind: "stage", stage: "merged", reason: null });
  expect((await waiting).timedOut).toBe(true);
  expect(looks.reads).toBe(2);
});

test("a wait ends promptly when the watched wave's lock is released after its last event was read", async () => {
  const wave = waveId(1, 1);
  const lock = await busyWave(wave, "t/a");
  const looks = workspaceReader({ current: "open" });
  const waiting = waitForTasks(watchedWave(wave), UNHEARD_TIMEOUT_MS, undefined, looks);
  await until(() => looks.reads === 1);
  await appendWaveEvent(wave, { kind: "stage", stage: "merged", reason: null });
  await until(() => looks.reads === 2);
  await Bun.sleep(PAST_SETTLING_MS);
  unlockFile(lock);
  expect((await waiting).waves.map((view) => [view.stage, view.running])).toEqual([["merged", false]]);
});

test("a change during a read is read afterwards", async () => {
  const workspace = workspaceReader({ current: "landing" });
  const read = async () => {
    const view = await workspace.read();
    if (workspace.reads === 1) workspace.enter("open");
    return view;
  };
  const answer = await waitForTasks(watchedNothing, UNHEARD_TIMEOUT_MS, undefined, { ...workspace, read });
  expect(answer.workspaces?.map((view) => view.state)).toEqual(["open"]);
});

test("a wave that appears under the watched tag during the wait ends it", async () => {
  const [busy, added] = [waveId(1, 1), waveId(1, 2)];
  await busyWave(busy, "t/a");
  const looks = workspaceReader({ current: "open" });
  const waiting = waitForTasks(watchedTag("t"), UNHEARD_TIMEOUT_MS, undefined, looks);
  await until(() => looks.reads === 1);
  // No runner holds it: interrupted, so it needs attention.
  await createWave(declaration(added, { tag: "t/b", plan: null }));
  expect((await waiting).attention).toEqual([added]);
});

test("the fallback finds a wave whose runner was killed", async () => {
  const wave = waveId(1, 1);
  await createWave(declaration(wave, { plan: null }));
  const runner = await runnerHolding(waveLockPath(wave), wave, { ...process.env, FACTORY_FAKE_RUNNER_END: join(caseDir, "runner-end") });
  const looks = workspaceReader({ current: "open" });
  const waiting = waitForTasks(watchedWave(wave), UNHEARD_TIMEOUT_MS, undefined, looks, 100);
  await until(() => looks.reads === 1);
  runner.kill("SIGKILL");
  const answer = await waiting;
  expect([answer.attention, answer.waves[0]?.interrupted]).toEqual([[wave], true]);
});

test("an abort ends the wait at once, also during a read", async () => {
  const controller = new AbortController();
  const hangingRead = { ...workspaceReader({ current: "landing" }), read: () => new Promise<never>(() => undefined) };
  const waiting = waitForTasks(watchedNothing, UNHEARD_TIMEOUT_MS, controller.signal, hangingRead);
  controller.abort();
  await expect(waiting).rejects.toThrow("aborted");
});

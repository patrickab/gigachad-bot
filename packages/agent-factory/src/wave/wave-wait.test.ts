/** `waitForTasks`: over workspaces alone it returns once none is landing or reviewing; over a tag, which waves it reads. */
import { expect, test } from "bun:test";
import type { WorkspaceState, WorkspaceView } from "../answers.ts";
import { useCoreFixture, waveId } from "../task/core-test-kit.ts";
import { lockFile, unlockFile } from "../base/lock.ts";
import { answerSamples } from "../views/view-fixtures.ts";
import { appendWaveEvent, createWave, waveLockPath } from "./wave-store.ts";
import { countWaveReads, declaration } from "./wave-test-kit.ts";
import { waitForTasks, watchedNothing, watchedTag } from "./wave-wait.ts";

useCoreFixture();

const TIMEOUT_MS = 5_000;

function workspaceReader(state: { current: WorkspaceState }) {
  const sample: WorkspaceView = answerSamples()["workspaces.get"];
  return { ids: [sample.id], read: async (): Promise<WorkspaceView> => ({ ...sample, state: state.current }) };
}

test("a wait on a workspace in landing returns once its state leaves landing and reviewing, with its view", async () => {
  const state = { current: "landing" as WorkspaceState };
  const waiting = waitForTasks(watchedNothing, TIMEOUT_MS, undefined, workspaceReader(state));
  setTimeout(() => (state.current = "reviewing"), 50);
  setTimeout(() => (state.current = "open"), 100);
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
  await createWave(declaration(tagged, { tag: "t/a", plan: null }));
  await createWave(declaration(unrelated, { tag: "u/b", plan: null }));
  await appendWaveEvent(unrelated, { kind: "stage", stage: "merged", reason: null });
  // Held as by a runner: the tagged wave neither rests nor counts as interrupted.
  const lock = waveLockPath(tagged);
  await lockFile(lock, "the wave is busy");
  const reads = countWaveReads();
  try {
    const waiting = waitForTasks(watchedTag("t"), TIMEOUT_MS, undefined);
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

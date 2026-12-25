/** `waves.retry` and the automatic retry (`wave-retry.ts`): which blocked waves run again. */
import { expect } from "bun:test";
import { join } from "node:path";
import type { WaveReason, WaveStage, WaveView } from "../answers.ts";
import type { ProofState } from "../central/central.ts";
import { callAction } from "../core.ts";
import { expectError, git } from "../task/core-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { conflictTask } from "./wave-fixes.ts";
import { isRetryDue } from "./wave-retry.ts";
import { appendWaveEvent, readWave } from "./wave-store.ts";
import { startWaveTasks } from "./wave-task-start.ts";
import { BRANCH, caseDir, commit, getWave, useWaveFixture, WAVE, waveCommit, waveRepo } from "./wave-test-kit.ts";

const runners = useInProcessRunners();
const test = useWaveFixture();

const BLOCKED_AT = "2026-12-22T10:00:00.000Z";
const BEFORE = "2026-12-22T09:00:00.000Z";
const AFTER = "2026-12-22T11:00:00.000Z";

const fold = (stage: WaveStage, reason: WaveReason | null) => ({ stage, reason, spent: { since: BLOCKED_AT, ms: {} } });
const proof = (state: ProofState, endedAt: string | null) => ({ state, endedAt });

test("a wave blocked by gates is retried once per tip: only when the tip's first passing proof ended after the block", () => {
  const cases: [string, ReturnType<typeof fold>, ReturnType<typeof proof>[], boolean][] = [
    ["passed after the block", fold("blocked", "gates"), [proof("passed", AFTER)], true],
    ["flaky after the block", fold("blocked", "gates"), [proof("flaky", AFTER)], true],
    ["no proof of the tip", fold("blocked", "gates"), [], false],
    ["only a failing proof", fold("blocked", "gates"), [proof("failing", AFTER)], false],
    ["still running", fold("blocked", "gates"), [proof("running", null)], false],
    ["blocked again after its retry on this tip", fold("blocked", "gates"), [proof("passed", BEFORE)], false],
    ["a second proof of a tip already retried on", fold("blocked", "gates"), [proof("passed", AFTER), proof("passed", BEFORE)], false],
    ["blocked by a conflict", fold("blocked", "conflict"), [proof("passed", AFTER)], false],
    ["building", fold("building", null), [proof("passed", AFTER)], false],
  ];
  for (const [name, wave, proofs, expected] of cases) expect([name, isRetryDue(wave, proofs)]).toEqual([name, expected]);
});

test("a rejected wave is not retried into a merge, though a new review would approve it", async () => {
  const repo = await waveRepo();
  await appendWaveEvent(WAVE(), { kind: "stage", stage: "blocked", reason: "rejected" });
  await expectError(callAction("waves.retry", { id: WAVE() }), "refused");
  await runners.ended();
  const wave = await getWave();
  expect([wave.stage, wave.reason, wave.actions.includes("waves.retry")]).toEqual(["blocked", "rejected", false]);
  expect(git(repo, "log", "--format=%s", "main")).toBe("init");
});

/**
 * A blocked wave whose last conflict task was cancelled: its branch sits on the target's tip `onto`, its own tip was `head`.
 * No conflict task is left, so a retry's review that conflicts again blocks the wave and moves nothing.
 */
async function cancelledConflictWave() {
  const repo = await waveRepo();
  waveCommit(repo, "a.txt", "wave's a\n", "feat: change a");
  const head = git(repo, "rev-parse", BRANCH);
  const onto = commit(repo, "a.txt", "main's a\n", "main: change a");
  await appendWaveEvent(WAVE(), { kind: "conflict", phase: "review", key: "conflict-1", head, onto, files: ["a.txt"] });
  const conflict = await conflictTask((await readWave(WAVE())).fold, "review", []);
  if (conflict === null) throw new Error("no conflict task");
  for (const event of conflict.events) await appendWaveEvent(WAVE(), event);
  expect(await startWaveTasks(WAVE())).toEqual([conflict.key]);
  await appendWaveEvent(WAVE(), { kind: "stage", stage: "blocked", reason: "infra" });
  const task = (await getWave()).tasks.find(({ key }) => key === conflict.key);
  await callAction("tasks.cancel", { id: task?.taskId });
  await runners.ended();
  expect(git(repo, "rev-parse", BRANCH)).toBe(onto);
  return { repo, head, onto };
}

test("a retry after the conflict task was cancelled reviews the wave's own tip, not the target's", async () => {
  const { repo, head } = await cancelledConflictWave();
  await callAction("waves.retry", { id: WAVE() });
  await runners.ended();
  expect(git(repo, "rev-parse", BRANCH)).toBe(head);
});

test("a wave whose branch a worktree holds after its conflict task was cancelled stays blocked until that worktree is gone", async () => {
  const { repo, head, onto } = await cancelledConflictWave();
  const folder = join(caseDir, "holder");
  git(repo, "worktree", "add", "--quiet", folder, BRANCH);
  const { wave } = await callAction("waves.retry", { id: WAVE() }) as { wave: WaveView };
  await runners.ended();
  expect([wave.stage, wave.reason, git(repo, "rev-parse", BRANCH)]).toEqual(["blocked", "conflict", onto]);
  git(repo, "worktree", "remove", folder);
  await callAction("waves.retry", { id: WAVE() });
  await runners.ended();
  expect(git(repo, "rev-parse", BRANCH)).toBe(head);
});

test("a retry lands what someone merged by hand after the conflict task was cancelled", async () => {
  const { repo } = await cancelledConflictWave();
  waveCommit(repo, "a.txt", "both\n", "feat: the wave's change, merged by hand");
  await callAction("waves.retry", { id: WAVE() });
  await runners.ended();
  expect(git(repo, "show", "main:a.txt")).toBe("both");
});

/** `waves.retry` and the automatic retry (`wave-retry.ts`): which blocked waves run again. */
import { expect } from "bun:test";
import type { WaveReason, WaveStage } from "../answers.ts";
<<<<<<< 8a094338705a2355d0194d73e9825c62fb05e530
import type { ProofState } from "../central/central.ts";
=======
import type { ProofState } from "./gates-prove.ts";
import { callAction } from "../core.ts";
import { expectError, git } from "../task/core-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
>>>>>>> d5e765b3edb7f91442e48ce3980bcfbe05f3445d
import { isRetryDue } from "./wave-retry.ts";
import { appendWaveEvent } from "./wave-store.ts";
import { getWave, useWaveFixture, WAVE, waveRepo } from "./wave-test-kit.ts";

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

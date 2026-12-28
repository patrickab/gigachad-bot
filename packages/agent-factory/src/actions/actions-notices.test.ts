/**
 * The notices actions on the real core: a due notice is answered once, whichever process asks, again when released, and
 * an origin-less plan wave's notice reaches a session of its repository, and an unreadable wave costs no other notice.
 */
import { describe, expect, test } from "bun:test";
import { appendFileSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../core.ts";
import { pendingMessages } from "../agents/message-client.ts";
import { openTestPools, orchestratedWave } from "./actions-test-kit.ts";
import { caseDir, fakeRecord, TASK_ENTRY, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { lockFile } from "../base/lock.ts";
import { recordScoutState, scoutDir, scoutLockPath, writeScoutDeclaration } from "../agents/scouts.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { writeTask } from "../task/tasks.ts";
import { appendWaveEvent, createWave, noteToSupervisor, removeWave, wavePath } from "../wave/wave-store.ts";
import { declaration } from "../wave/wave-test-kit.ts";

useCoreFixture();

const TASK_ID = "a0710000-0000-4000-8000-000000000001";
const WAVE_ID = "a0710000-0000-4000-8000-000000000002";
const SCOUT_ID = "a0710000-0000-4000-8000-000000000003";
const UNREADABLE_WAVE_ID = "a0710000-0000-4000-8000-000000000004";

/** The keys `notices.pending` answers `origin` of `repo`, through the core in this process. */
async function pendingKeys(origin: string, repo?: string): Promise<string[]> {
  const look = await callAction("notices.pending", { origin, ...(repo === undefined ? {} : { repo }) });
  return look.notices.map((notice) => notice.key);
}

/** The same call in a CLI child, as the plugin makes it. */
async function pendingKeysInChild(origin: string): Promise<string[]> {
  const child = Bun.spawn(["bun", join(import.meta.dirname, "..", "cli.ts"), "notices.pending", "-", "--call"], { stdin: "pipe", stdout: "pipe", env: process.env });
  child.stdin.write(JSON.stringify({ origin }));
  await child.stdin.end();
  const answer = JSON.parse(await new Response(child.stdout).text()) as { result: { notices: { key: string }[] } };
  return answer.result.notices.map((notice) => notice.key);
}

async function blockedTask(origin: string): Promise<void> {
  const record = { ...fakeRecord(TASK_ID, join(caseDir, "repo")), origin };
  await writeTask(record);
  writeSession(record, [TASK_ENTRY, { type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:01:00.000Z", data: { state: "blocked", round: 1, reason: "gates_failed" } }]);
}

/** Appends an event of a kind this release does not know to the wave's log. */
function makeUnreadable(waveId: string): void {
  const lastAction = JSON.parse(readFileSync(wavePath(waveId), "utf8").trimEnd().split("\n").at(-1)!);
  appendFileSync(wavePath(waveId), `${JSON.stringify({ ...lastAction, seq: lastAction.seq + 1, data: { kind: "from_a_newer_release" } })}\n`);
}

describe("notices.pending", () => {
  test("answers a due notice once, to this process or another", async () => {
    await blockedTask("sess-A");
    const first = await pendingKeys("sess-A");
    expect(first.some((key) => key.startsWith(`task:${TASK_ID}`))).toBe(true);
    expect([await pendingKeysInChild("sess-A"), await pendingKeys("sess-A")]).toEqual([[], []]);
  });

  test("answers an origin-less plan wave's notice to one session of its repository, none of another", async () => {
    const repo = join(caseDir, "repo");
    await createWave({ id: WAVE_ID, repo, tag: "p/w1", plan: "app/plan", title: "wave 1", request: "", branch: "wave-1", target: "main", base: "0".repeat(40), contracts: [], origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await appendWaveEvent(WAVE_ID, { kind: "stage", stage: "blocked", reason: "gates" });
    const elsewhere = await pendingKeys("sess-C", join(caseDir, "other"));
    const [own, peer] = [await pendingKeys("sess-A", repo), await pendingKeys("sess-B", repo)];
    expect([elsewhere, own.filter((key) => key.startsWith(`wave:${WAVE_ID}`)).length, peer]).toEqual([[], 1, []]);
  });

  test("answers a session's notices, a failed landing's as open, while another wave of that landed plan is unreadable", async () => {
    const repo = join(caseDir, "repo");
    const plan = "repo/p";
    await blockedTask("sess-A");
    // First: a wave lies in its plan's store only when that store exists.
    await appendPlanEvent(plan, { kind: "declared", repo, planName: "p", branch: "p", worktree: repo, target: "main", brainstormRepo: repo, origin: null });
    await createWave(declaration(WAVE_ID, { repo, tag: "p/w1", plan, origin: "sess-A" }));
    await createWave(declaration(UNREADABLE_WAVE_ID, { repo, tag: "p/w2", plan, origin: "sess-A" }));
    await appendWaveEvent(WAVE_ID, { kind: "stage", stage: "merged", reason: null });
    await noteToSupervisor(WAVE_ID, "the landing failed", null, "plan_failed");
    await appendPlanEvent(plan, { kind: "landed", target: "main", commit: "0".repeat(40), wavesReadAt: new Date().toISOString() });
    makeUnreadable(UNREADABLE_WAVE_ID);

    const { notices } = await callAction("notices.pending", { origin: "sess-A" });
    const openKeys = notices.filter((notice) => notice.needsAnswer).map((notice) => notice.key);
    const isToldOpen = (keyStart: string) => openKeys.some((key) => key.startsWith(keyStart));
    expect([isToldOpen(`task:${TASK_ID}`), isToldOpen(`wave:${WAVE_ID}:note:`)]).toEqual([true, true]);
    // The fixture's cleanup lists every wave.
    await removeWave(UNREADABLE_WAVE_ID);
  });
});

describe("pool messages", () => {
  test("a message is one notifier's while its process lives, another's once that is dead, and nobody's once delivered", async () => {
    const closePools = await openTestPools();
    const process1 = Bun.spawn(["sleep", "600"]);
    try {
      const { supervisor, tellSupervisor } = await orchestratedWave(join(caseDir, "repo"), "sess-A");
      await tellSupervisor("which way?");
      const claimsFor = async (notifier: string, pid: number) => {
        const { notices } = await callAction("notices.pending", { origin: "sess-A", deliverer: { notifier, pid } });
        return notices.flatMap((notice) => notice.claim ?? []);
      };
      const first = await claimsFor("terminal", process1.pid);
      // Its own look again: the answer of the look before never reached it.
      const again = await claimsFor("terminal", process1.pid);
      const whileHeld = await claimsFor("tool server", process.pid);
      process1.kill();
      await process1.exited;
      const takenOver = await claimsFor("tool server", process.pid);
      expect([first, again, whileHeld, takenOver].map((claims) => claims.length)).toEqual([1, 1, 0, 1]);

      await callAction("notices.delivered", { claims: takenOver });
      expect([await claimsFor("third", process.pid), await pendingMessages(supervisor)]).toEqual([[], []]);
    } finally {
      process1.kill();
      await closePools();
    }
  });
});

describe("notices.release", () => {
  test("makes an answered notice due again", async () => {
    await blockedTask("sess-A");
    const { notices } = await callAction("notices.pending", { origin: "sess-A" });
    await callAction("notices.release", { sendings: notices.flatMap((notice) => notice.sendings) });
    expect(await pendingKeys("sess-A")).toEqual(notices.map((notice) => notice.key));
    expect(notices).toHaveLength(1);
  });
});

describe("notices.claim", () => {
  test("claims a waited scout's report once; notices.pending answers it no more", async () => {
    const caller = { kind: "session" as const, id: "sess-A" };
    const dir = scoutDir(caller, SCOUT_ID);
    // Held by this process, as by a live runner: the scout is not interrupted.
    await lockFile(scoutLockPath(dir), "held by the test");
    await writeScoutDeclaration(dir, { id: SCOUT_ID, role: "scout", answerContract: null, caller, repo: join(caseDir, "repo"), cwd: caseDir, concern: "how a works", params: {}, mapStore: "app", plan: null, commit: "abc", agent: { tier: "small", model: "test/scout", thinking: null }, createdAt: "2026-01-01T00:00:00.000Z" });
    await recordScoutState(dir, "done");
    const claims = [await callAction("notices.claim", { origin: "sess-A", scout: SCOUT_ID }), await callAction("notices.claim", { origin: "sess-A", scout: SCOUT_ID })];
    expect([claims.map((claim) => claim.claimed), await pendingKeys("sess-A")]).toEqual([[true, false], []]);
  });
});

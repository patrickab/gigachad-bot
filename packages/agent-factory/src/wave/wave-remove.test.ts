/** Queued waves taken away under a change of their goals (`withUnstartedWaves`), on real repositories, plan stores and brainstorm records. */
import { describe, expect } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { caseTests, failure, git, until } from "../base/base-test-kit.ts";
import { lookNotices } from "../notify/notice-look.ts";
import { createPlanStore } from "../plan/plan-store.ts";
import { caseDir, makeRepo, runnerHolding, taskEntry, useCoreFixture } from "../task/core-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { withUnstartedWaves } from "./wave-remove.ts";
import { appendWaveEvent, createWave, listWaves, pokeWave, readWave, waveHome, waveLockPath, wavePokePath } from "./wave-store.ts";
import { addGoal, declaration, goalWave } from "./wave-test-kit.ts";

const runners = useInProcessRunners();
useCoreFixture();
const test = caseTests();

/** Two queued waves of the plan `p`, `first` and `second`; the goal of each waits for a goal without a wave, so no runner starts them. */
async function queuedWaves(): Promise<{ repo: string; goals: string[]; waves: string[] }> {
  const repo = makeRepo();
  await createPlanStore(repo, "p", repo, undefined);
  const waitedFor = await addGoal(repo, "p");
  const goals = [await addGoal(repo, "p", [waitedFor]), await addGoal(repo, "p", [waitedFor])];
  const waves = [await goalWave(repo, "p", "first", [goals[0]!], { isQueued: true }), await goalWave(repo, "p", "second", [goals[1]!], { isQueued: true })];
  return { repo, goals, waves };
}

const start = async (id: string): Promise<void> => {
  await appendWaveEvent(id, { kind: "start", base: (await readWave(id)).declaration.base });
};

const stages = async (ids: string[]): Promise<string[]> => Promise.all(ids.map(async (id) => (await readWave(id)).fold.stage));

/** The call's refusal; fails when `act` ran. */
async function refusalOf(ids: string[]): Promise<{ code: string; message: string }> {
  let hasRun = false;
  const { code, message } = await failure(withUnstartedWaves(ids, undefined, async () => void (hasRun = true)));
  expect(hasRun).toBe(false);
  return { code, message };
}

describe("withUnstartedWaves", () => {
  test("removeAll leaves nothing of the waves: no branch, no cancelled stage, no notice, no note on a wave linked to them", async () => {
    const { repo, goals, waves } = await queuedWaves();
    const linked = await goalWave(repo, "p", "linked", [await addGoal(repo, "p", [goals[0]!])], { isQueued: true });
    const logs = await Promise.all(waves.map(async (id) => join(waveHome((await readWave(id)).declaration), "wave.jsonl")));

    const answer = await withUnstartedWaves(waves, undefined, async (removeAll) => {
      await removeAll();
      return "moved";
    });

    expect(answer).toBe("moved");
    expect((await listWaves({ scope: "all" })).map(({ fold }) => fold.id)).toEqual([linked]);
    expect(git(repo, "branch", "--list", "p-first", "p-second")).toBe("");
    for (const log of logs) expect(readFileSync(log, "utf8")).not.toContain("cancelled");
    await pokeWave(linked);
    await runners.ended();
    const { fold, events } = await readWave(linked);
    expect([fold.stage, events]).toEqual(["queued", []]);
    const skip = { tasks: new Set<string>(), waves: new Set<string>(), peers: new Set<string>(), scouts: new Set<string>() };
    const look = await lookNotices({ origin: fold.origin!, repo, lastTurnAt: null, hasTree: false, skip }, () => []);
    expect(look.notices).toEqual([]);
  });

  test("a started wave and one with tasks refuse the call together before act runs", async () => {
    const { waves } = await queuedWaves();
    const [first, second] = waves as [string, string];
    await start(first);
    await appendWaveEvent(second, { kind: "tasks", tasks: [taskEntry("a")] });
    const refused = await refusalOf(waves);
    expect(refused.code).toBe("refused");
    for (const id of waves) expect(refused.message).toContain(id.slice(0, 8));
  });

  test("a wave whose tasks were all cancelled before they started is not refused", async () => {
    const { waves } = await queuedWaves();
    await appendWaveEvent(waves[0]!, { kind: "tasks", tasks: [taskEntry("a")] });
    await appendWaveEvent(waves[0]!, { kind: "tasks", tasks: [], dropped: ["a"] });
    expect(await withUnstartedWaves(waves, undefined, async () => "ran")).toBe("ran");
  });

  test("a wave its runner starts while it is being stopped counts as started", async () => {
    const { waves } = await queuedWaves();
    const id = waves[0]!;
    const ready = join(caseDir, "runner-ready");
    const startsWhenStopped = `
      const { appendWaveEvent } = await import(${JSON.stringify(join(import.meta.dir, "wave-store.ts"))});
      process.on("SIGTERM", async () => {
        await appendWaveEvent(${JSON.stringify(id)}, { kind: "start", base: ${JSON.stringify((await readWave(id)).declaration.base)} });
        process.exit(0);
      });
      await Bun.write(${JSON.stringify(ready)}, "");
      setInterval(() => undefined, 1000);`;
    const runner = await runnerHolding(waveLockPath(id), id, process.env, startsWhenStopped);
    await until(() => existsSync(ready));
    expect((await refusalOf([id])).code).toBe("refused");
    await runner.exited;
  });

  test("a wave that another one names in its after is refused, as nothing would let that one go on", async () => {
    const { repo, waves } = await queuedWaves();
    const { target, base, plan } = (await readWave(waves[0]!)).declaration;
    const naming = crypto.randomUUID();
    await createWave(declaration(naming, { repo, plan, tag: "p/naming", branch: "p-naming", target, base, after: [waves[0]!] }));
    expect((await refusalOf(waves)).message).toContain(naming.slice(0, 8));
  });

  test("an act that throws leaves every wave queued, and a poke that came meanwhile is looked at", async () => {
    const { repo, waves } = await queuedWaves();
    const thrown = withUnstartedWaves(waves, undefined, async () => {
      for (const id of waves) await pokeWave(id);
      throw new Error("a check failed");
    });
    await expect(thrown).rejects.toThrow("a check failed");
    await runners.ended();
    expect(waves.map((id) => existsSync(wavePokePath(id)))).toEqual([false, false]);
    expect(await stages(waves)).toEqual(["queued", "queued"]);
    expect(git(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads/p-first", "refs/heads/p-second").split("\n")).toEqual(["p-first", "p-second"]);
  });

  test("a task added while act runs stops removeAll before the first wave is gone", async () => {
    const { waves } = await queuedWaves();
    const refused = await failure(
      withUnstartedWaves(waves, undefined, async (removeAll) => {
        await appendWaveEvent(waves[1]!, { kind: "tasks", tasks: [taskEntry("a")] });
        await removeAll();
      }),
    );
    expect(refused.code).toBe("refused");
    expect(await stages(waves)).toEqual(["queued", "queued"]);
  });

  test("a central branch with commits the target lacks is kept", async () => {
    const { repo, waves } = await queuedWaves();
    git(repo, "update-ref", "refs/heads/p-first", git(repo, "commit-tree", "p^{tree}", "-p", "p", "-m", "feat: own work"));
    await withUnstartedWaves(waves, undefined, (removeAll) => removeAll());
    expect(await listWaves({ scope: "all" })).toEqual([]);
    expect(git(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads/p-first", "refs/heads/p-second")).toBe("p-first");
  });

  test("two calls on the same waves in opposite order both run, one after the other", async () => {
    const { waves } = await queuedWaves();
    let runningCount = 0;
    const act = async (): Promise<number> => {
      const count = ++runningCount;
      await Bun.sleep(50);
      runningCount -= 1;
      return count;
    };
    const calls = [waves, waves.toReversed()].map((ids) => withUnstartedWaves(ids, undefined, act));
    expect(await Promise.all(calls)).toEqual([1, 1]);
  });
});

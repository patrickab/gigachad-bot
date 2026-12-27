/**
 * Two plans joined by a link between their goals, end to end (`scenario-kit.ts`): real git, runners and `pi`; the model
 * scripted, also as the waves' orchestrators. Outcome only.
 * - The script holds one agent per step until the test saw the state before it, so the order comes from the links alone
 * - The dependent's landing is woken by the sweep of due plans: the wake after the other landing skips a live runner
 */
import { expect } from "bun:test";
import { readFileSync } from "node:fs";
import type { WaveFile } from "../wave/wave-record.ts";
import { listWaves } from "../wave/wave-store.ts";
import { readPlanState } from "../plan/plan-state.ts";
import { isPlanLanded } from "../plan/plan-store.ts";
import { scenario, verdict, write, type Case, type Script } from "./scenario-kit.ts";

const UPSTREAM = "feat: add shared";
const SLOW = "feat: add slow";
const DEPENDENT = "feat: extend shared";
/** The file each wave's one task writes: the dependent changes the lines its upstream added. */
const CHANGES: Record<string, { path: string; content: string }> = {
  [UPSTREAM]: { path: "shared.txt", content: "one\n" },
  [SLOW]: { path: "slow.txt", content: "slow\n" },
  [DEPENDENT]: { path: "shared.txt", content: "one, extended\n" },
};
const CLOSING = JSON.stringify({ summary: "one task", plan_complete: false, decisions: [{ key: "one-task", decision: "one task", reason: "one file" }] });
/** What a later turn ends with, which passes on a sync or a handoff. */
const RELAYED = JSON.stringify({ done: "nothing to pass on" });

const dependentQueued = Promise.withResolvers<void>();
const dependentBuilt = Promise.withResolvers<void>();
const dependentMerged = Promise.withResolvers<void>();

const orchestrate: Script = ({ prompt }) => {
  if (prompt.includes("Write its changelog entry")) return "- The file is there";
  const briefPath = prompt.match(/its brief is in (\S+),/)?.[1];
  if (briefPath === undefined) return RELAYED;
  const title = readFileSync(briefPath, "utf8").match(/^# Wave \S+: (.+)$/m)![1];
  return [{ name: "factory", args: { action: "waves.add", tasks: [{ key: "x", title, request: `BUILD ${title}` }] } }];
};

const script: Script = async (call) => {
  const { role, prompt } = call;
  if (role === "orchestrator") return orchestrate(call);
  if (role === "reviewer") {
    if (prompt.includes(`Review the wave "${UPSTREAM}"`)) await dependentBuilt.promise;
    return verdict();
  }
  const title = prompt.match(/BUILD (.+)/)?.[1];
  if (title === undefined) return undefined;
  if (title === UPSTREAM) await dependentQueued.promise;
  if (title === SLOW) await dependentMerged.promise;
  const { path, content } = CHANGES[title]!;
  return [write(path, content)];
};

const addRecord = async (c: Case, record: "plan" | "specification", data: Record<string, unknown>): Promise<string> =>
  (await c.act("brainstorm.call", { record, op: "add", data })).item.id;

const addGoal = (c: Case, planName: string, title: string, after: string[] = []): Promise<string> =>
  addRecord(c, "specification", { plan_name: planName, title, today: [], requirements: [title], constraints: [], after });

async function waveOf(c: Case, title: string): Promise<WaveFile> {
  const wave = (await listWaves({ repo: c.repo })).find(({ declaration }) => declaration.title === title);
  if (wave === undefined) throw new Error(`no wave "${title}"`);
  return wave;
}

scenario(
  "S22 a plan linked to a goal of a running plan starts on its built code, merges after it and lands after that plan, each change once",
  script,
  async (c) => {
    await c.act("repos.add");
    await c.act("brainstorm.open");
    const upstreamGoal = await addGoal(c, "first", UPSTREAM);
    await addGoal(c, "first", SLOW);
    await addRecord(c, "plan", { plan_name: "first", approved: "yes" });
    await addGoal(c, "second", DEPENDENT, [upstreamGoal]);
    await addRecord(c, "plan", { plan_name: "second", approved: "yes" });
    const foldOf = async (title: string) => (await waveOf(c, title)).fold;
    expect((await foldOf(DEPENDENT)).stage).toBe("queued");
    dependentQueued.resolve();

    // Starts on the upstream's built code while that is still in review.
    await c.until(async () => (await foldOf(DEPENDENT)).isBuilt);
    expect((await foldOf(UPSTREAM)).merge).toBeNull();
    expect((await foldOf(DEPENDENT)).merge).toBeNull();
    dependentBuilt.resolve();

    // Merges once the upstream did, while the upstream's plan is still at work.
    await c.until(async () => (await foldOf(DEPENDENT)).stage === "merged");
    const mergedAt = async (title: string) => (await foldOf(title)).merge!.at;
    expect((await mergedAt(UPSTREAM)) < (await mergedAt(DEPENDENT))).toBe(true);
    await c.act("plans.start");
    expect(c.git("log", "--format=%s", "main")).toBe("init");
    dependentMerged.resolve();

    const [firstStore, secondStore] = ["repo/first", "repo/second"];
    await c.until(() => isPlanLanded(firstStore));
    await c.until(async () => {
      await c.act("plans.start");
      return isPlanLanded(secondStore);
    });
    const [first, second] = [(await readPlanState(firstStore))!, (await readPlanState(secondStore))!];
    expect([first.landingFailure, second.landingFailure]).toEqual([null, null]);
    const initialCommit = c.git("rev-list", "--max-parents=0", "main");
    expect(c.git("rev-list", "--first-parent", "main").split("\n")).toEqual([second.landed!.commit, first.landed!.commit, initialCommit]);

    // Each wave stands once in the target's history: the commit of its task and the merge into its plan.
    const titles = [UPSTREAM, SLOW, DEPENDENT].sort();
    const waveTitlesOf = (filter: "--merges" | "--no-merges") => c.git("log", filter, "--format=%s", "--grep=^feat: ", "main").split("\n").sort();
    expect([waveTitlesOf("--no-merges"), waveTitlesOf("--merges")]).toEqual([titles, titles]);
    const dependentCommit = c.git("log", "--no-merges", "--format=%H", `--grep=^${DEPENDENT}$`, "main");
    expect(c.git("show", `${dependentCommit}^:shared.txt`)).toBe("one");
    expect(["shared.txt", "slow.txt"].map((path) => c.git("show", `main:${path}`))).toEqual(["one, extended", "slow"]);
    // No wave met a conflict, nor did a fix wave or task have to resolve one.
    const waves = await listWaves({ repo: c.repo });
    const outcomes = waves.map(({ fold }) => [fold.title, fold.stage, fold.conflicts.length, fold.tasks.length]);
    expect(outcomes.sort()).toEqual(titles.map((title) => [title, "merged", 0, 1]));
  },
  { afterTool: ({ role }) => (role === "orchestrator" ? CLOSING : undefined) },
);

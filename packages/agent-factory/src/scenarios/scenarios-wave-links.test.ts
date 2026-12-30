/**
 * Two plans joined by a link between their goals, end to end (`scenario-kit.ts`): real git, runners and `pi`; the model
 * scripted, also as the waves' orchestrators. Outcome only.
 * - The script holds one agent per step until the test saw the state before it, so the order comes from the links alone
 * - The dependent's landing is woken by the sweep of due plans: the wake after the other landing skips a live runner
 */
import { expect } from "bun:test";
import { listWaves } from "../wave/wave-store.ts";
import { readLandedCommit } from "../base/landed-commits.ts";
import { readPlanState } from "../plan/plan-state.ts";
import { isPlanLanded } from "../plan/plan-store.ts";
import { addGoal, addRecord, addsOneTask, CLOSING, isAskedForWaveTexts, isClosingAnswer, orchestratedWaveTitle, scenario, verdict, WAVE_COMMIT_TITLE, WAVE_TEXTS, waveTitled, write, type Script } from "./scenario-kit.ts";

const UPSTREAM = "feat: add shared";
const SLOW = "feat: add slow";
const DEPENDENT = "feat: extend shared";
/** The file each wave's one task writes: the dependent changes the lines its upstream added. */
const CHANGES: Record<string, { path: string; content: string }> = {
  [UPSTREAM]: { path: "shared.txt", content: "one\n" },
  [SLOW]: { path: "slow.txt", content: "slow\n" },
  [DEPENDENT]: { path: "shared.txt", content: "one, extended\n" },
};

const dependentQueued = Promise.withResolvers<void>();
const dependentBuilt = Promise.withResolvers<void>();
const dependentMerged = Promise.withResolvers<void>();

const orchestrate: Script = ({ prompt }) => {
  if (isAskedForWaveTexts(prompt)) return WAVE_TEXTS;
  const title = orchestratedWaveTitle(prompt);
  return title === undefined ? undefined : [addsOneTask(title)];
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

scenario(
  "S22 a plan linked to a goal of a running plan starts on its built code, merges after it and lands after that plan, each change once",
  script,
  async (c) => {
    await c.act("repos.add");
    await c.act("brainstorm.open");
    const upstreamGoal = await addGoal(c, "first", UPSTREAM);
    await addGoal(c, "first", SLOW);
    await addRecord(c, "plan", { plan_name: "first", approved: "yes", commit_title: "feat(first): land the upstream", commit_body: "The dependent lacked its base. The upstream adds it." });
    await addGoal(c, "second", DEPENDENT, [upstreamGoal]);
    await addRecord(c, "plan", { plan_name: "second", approved: "yes", commit_title: "feat(second): land the dependent", commit_body: "The base stood alone. The dependent uses it." });
    const foldOf = async (title: string) => (await waveTitled(c, title)).fold;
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

    // Each goal stands once in the target's plain history, below its plan's merge commit, and no other commit does.
    // Both carry the messages as they were handed over.
    const titles = [UPSTREAM, SLOW, DEPENDENT].sort();
    const messagesOf = (filter: "--merges" | "--no-merges") => c.git("log", filter, "--format=%B%x00", `${initialCommit}..main`).split("\0").map((message) => message.trim()).filter(Boolean);
    const goalMessage = `${WAVE_COMMIT_TITLE}\n\nThe app lacked the file. It is there now.`;
    expect(messagesOf("--no-merges")).toEqual(titles.map(() => goalMessage));
    expect(messagesOf("--merges")).toEqual([
      "feat(second): land the dependent\n\nThe base stood alone. The dependent uses it.",
      "feat(first): land the upstream\n\nThe dependent lacked its base. The upstream adds it.",
    ]);
    // The dependent is the only goal of its plan, so its commit is the one below that plan's merge commit.
    const dependentCommit = `${second.landed!.commit}^2`;
    expect(c.git("show", `${dependentCommit}^:shared.txt`)).toBe("one");
    // Its record names its own wave's commit, not the upstream's, which its wave also brought to its plan.
    const { originals } = (await readLandedCommit(c.repo, c.git("rev-parse", dependentCommit)))!;
    expect(originals.map((original) => c.git("show", `${original}:shared.txt`))).toEqual(["one, extended"]);
    expect(["shared.txt", "slow.txt"].map((path) => c.git("show", `main:${path}`))).toEqual(["one, extended", "slow"]);
    // No wave met a conflict, nor did a fix wave or task have to resolve one.
    const waves = await listWaves({ repo: c.repo });
    const outcomes = waves.map(({ fold }) => [fold.title, fold.stage, fold.conflicts.length, fold.tasks.length]);
    expect(outcomes.sort()).toEqual(titles.map((title) => [title, "merged", 0, 1]));
  },
  { afterTool: ({ role, prompt }) => (role === "orchestrator" && !isClosingAnswer(prompt) ? CLOSING : undefined) },
);

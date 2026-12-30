/**
 * What a plan's landing leaves on its target, end to end (`scenario-kit.ts`, contract landed-history): real git, runners and
 * `pi`; the model scripted, also as the waves' orchestrators. No goal is lost, landed twice or in the way of open work.
 * - `git` shows the target as its readers see it, `factoryGit` as the factory's own commands do
 * - A landing is stopped at an exact point by a git hook that waits (`holdGitAt`), never by timing
 */
import { CODER_DONE } from "agent-definitions/contracts";
import { expect } from "bun:test";
import { existsSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { factoryGit, git } from "../base/base-test-kit.ts";
import { lockHeld, lockHolderPid } from "../base/lock.ts";
import { readLandingIntent, readPlanState } from "../plan/plan-state.ts";
import { isPlanLanded, landingLockPath, unfinishedLanding } from "../plan/plan-store.ts";
import { listWaves } from "../wave/wave-store.ts";
import { addGoal, addRecord, addsOneTask, CLOSING, isAskedForWaveTexts, isClosingAnswer, orchestratedWaveTitle, scenario, verdict, waveTitled, write, type Case, type Script, type Setup } from "./scenario-kit.ts";

/** The one file the task of a goal writes, by the goal's title; `after` holds the writing back. */
type Changes = Record<string, { path: string; content: string; after?: () => Promise<void> }>;

const SETUP: Setup = { afterTool: ({ role, prompt }) => (role === "orchestrator" && !isClosingAnswer(prompt) ? CLOSING : undefined) };
const OUTSIDE = "docs: from outside";

/** The texts of the wave that `prompt` asks for, its commit titled as the wave, so that the target's log tells the goals apart. */
async function waveTexts(prompt: string): Promise<string> {
  const tag = prompt.match(/Wave (\S+) passed its review/)![1];
  const { fold } = (await listWaves()).find((wave) => wave.fold.tag === tag)!;
  return JSON.stringify({ entry: "- The goal is built", summary: "The goal is built", commit: { title: fold.title, body: "The target lacked the change. The goal adds it." } });
}

/** One task per wave that makes the change of its goal; `beforeReview` holds back the approval of what `prompt` asks to review. */
function buildsGoals(changes: Changes, beforeReview: (prompt: string) => Promise<void> = async () => {}): Script {
  return async ({ role, prompt }) => {
    if (role === "orchestrator") {
      if (isAskedForWaveTexts(prompt)) return waveTexts(prompt);
      const title = orchestratedWaveTitle(prompt);
      return title === undefined ? undefined : [addsOneTask(title)];
    }
    if (role === "reviewer") {
      await beforeReview(prompt);
      return verdict();
    }
    const change = changes[prompt.match(/BUILD (.+)/)?.[1] ?? ""];
    if (change === undefined) return undefined;
    await change.after?.();
    return [write(change.path, change.content), { name: CODER_DONE.name, args: { done: "written", changes: [`Writes ${change.path}.`], open_points: [] } }];
  };
}

async function openBrainstorm(c: Case): Promise<void> {
  await c.act("repos.add");
  await c.act("brainstorm.open");
}

const approve = (c: Case, planName: string) =>
  addRecord(c, "plan", { plan_name: planName, approved: "yes", commit_title: `feat(${planName}): land the plan`, commit_body: "The target lacked the goals. The plan adds them." });

/** Waits until the plan `store` landed, waking what is due as the supervisor's sweep does; answers its landing commit. */
async function landed(c: Case, store: string): Promise<string> {
  await c.until(async () => {
    await c.act("plans.start");
    return isPlanLanded(store);
  });
  const plan = (await readPlanState(store))!;
  expect(plan.landingFailure).toBeNull();
  return plan.landed!.commit;
}

function commitOnMain(c: Case, path: string, content: string, message: string): string {
  writeFileSync(join(c.repo, path), content);
  c.git("add", path);
  c.git("commit", "--quiet", "-m", message);
  return c.git("rev-parse", "HEAD");
}

const lines = (text: string): string[] => text.split("\n").filter((line) => line !== "");
/** The titles of the commits that `main` shows since `initial`, merge commits left out, sorted. */
const shownTitles = (c: Case, initial: string): string[] => lines(c.git("log", "--no-merges", "--format=%s", `${initial}..main`)).sort();
const firstParents = (c: Case): string[] => lines(c.git("rev-list", "--first-parent", "main"));
const commitTitled = (c: Case, title: string): string => c.git("log", "--no-merges", "--format=%H", `--grep=^${title}$`, "main");

/** Each goal merged by its one wave of one task: none met a conflict and no fix wave was declared. */
async function expectNoFixes(titles: string[]): Promise<void> {
  const outcomes = (await listWaves()).map(({ fold }) => [fold.title, fold.stage, fold.conflicts.length, fold.tasks.length]);
  expect(outcomes.sort()).toEqual(titles.toSorted().map((title) => [title, "merged", 0, 1]));
}

interface GitHold {
  isReached: () => boolean;
  release: () => void;
}

/**
 * Makes the next git command in the case's repository that changes a ref matching `ref` (a basic regular expression) wait
 * at `state` of its transaction until `release`; `prepared` then ends the command with an error, the ref unchanged.
 */
function holdGitAt(c: Case, state: "prepared" | "committed", ref: string): GitHold {
  const hook = join(c.repo, ".git", "hooks", "reference-transaction");
  const held = join(c.dir, "git-held");
  const script = [
    "#!/bin/sh",
    `test "$1" = ${state} && grep -q ' ${ref}$' || exit 0`,
    `rm '${hook}' && touch '${held}'`,
    `while test -e '${held}'; do sleep 0.05; done`,
    `exit ${state === "prepared" ? 1 : 0}`,
  ];
  writeFileSync(hook, `${script.join("\n")}\n`, { mode: 0o755 });
  return { isReached: () => existsSync(held), release: () => rmSync(held) };
}

/** Kills the process that lands the plan `store` while its git command waits in `hold`, which then ends by itself. */
async function killLanding(c: Case, store: string, hold: GitHold): Promise<void> {
  await c.until(hold.isReached);
  const lock = landingLockPath(store);
  const pid = (await lockHolderPid(lock))!;
  expect(pid).not.toBe(process.pid);
  process.kill(pid, "SIGKILL");
  await c.until(async () => !(await lockHeld(lock)));
  hold.release();
}

const TOP = "feat: change the top";
const BOTTOM = "feat: change the bottom";
const LIST = "top\n1\n2\n3\n4\nbottom\n";
const bothBuilding = Promise.withResolvers<void>();
let buildingCount = 0;
const untilBothBuild = (): Promise<void> => {
  buildingCount += 1;
  if (buildingCount === 2) bothBuilding.resolve();
  return bothBuilding.promise;
};

scenario(
  "S25 two parallel goals of a plan that change the same file land as a commit each, with both changes",
  buildsGoals({
    [TOP]: { path: "list.txt", content: LIST.replace("top", "new top"), after: untilBothBuild },
    [BOTTOM]: { path: "list.txt", content: LIST.replace("bottom", "new bottom"), after: untilBothBuild },
  }),
  async (c) => {
    const initial = commitOnMain(c, "list.txt", LIST, "docs: add the list");
    await openBrainstorm(c);
    await addGoal(c, "first", TOP);
    await addGoal(c, "first", BOTTOM);
    await approve(c, "first");
    const landing = await landed(c, "repo/first");

    const [firstGoal, lastGoal] = lines(c.git("rev-list", "--reverse", "--no-merges", `${initial}..main`));
    expect(shownTitles(c, initial)).toEqual([BOTTOM, TOP].sort());
    expect(c.git("rev-list", "--parents", "-n", "1", landing)).toBe([landing, initial, lastGoal].join(" "));
    expect(c.git("rev-parse", `${lastGoal}^`, `${firstGoal}^`)).toBe([firstGoal, initial].join("\n"));
    const changedLines = (commit: string) => lines(c.git("diff", "-U0", `${commit}^`, commit, "--", "list.txt")).filter((line) => /^\+[^+]/.test(line));
    expect(changedLines(commitTitled(c, TOP))).toEqual(["+new top"]);
    expect(changedLines(commitTitled(c, BOTTOM))).toEqual(["+new bottom"]);
    expect(c.git("show", "main:list.txt")).toBe("new top\n1\n2\n3\n4\nnew bottom");
    // The messages as handed over: the orchestrator's title and sentences above the coders' bullets, then the plan's own.
    const messageOf = (commit: string) => c.git("show", "-s", "--format=%B", commit).trim();
    const goalMessage = (title: string) => `${title}\n\nThe target lacked the change. The goal adds it.\n\n- Writes list.txt.`;
    expect([TOP, BOTTOM].map((title) => messageOf(commitTitled(c, title)))).toEqual([TOP, BOTTOM].map(goalMessage));
    expect(messageOf(landing)).toBe("feat(first): land the plan\n\nThe target lacked the goals. The plan adds them.");
    await expectNoFixes([TOP, BOTTOM]);
  },
  SETUP,
);

const SHARED = "feat: add shared";
const EXTENDED = "feat: extend shared";
const extendedBuilt = Promise.withResolvers<void>();
const targetMovedOn = Promise.withResolvers<void>();

scenario(
  "S26 a wave that holds a goal's original commits and changed its lines merges and lands after that goal's plan landed and the target moved on",
  buildsGoals(
    { [SHARED]: { path: "shared.txt", content: "one\n" }, [EXTENDED]: { path: "shared.txt", content: "one, extended\n" } },
    async (prompt) => {
      if (prompt.includes(`Review the wave "${SHARED}"`)) await extendedBuilt.promise;
      if (prompt.includes(`Review the wave "${EXTENDED}"`)) await targetMovedOn.promise;
    },
  ),
  async (c) => {
    const initial = c.git("rev-parse", "main");
    await openBrainstorm(c);
    const sharedGoal = await addGoal(c, "first", SHARED);
    await addGoal(c, "second", EXTENDED, [sharedGoal]);
    await approve(c, "first");
    await approve(c, "second");
    await c.until(async () => (await waveTitled(c, EXTENDED)).fold.isBuilt);
    const { branch } = (await waveTitled(c, EXTENDED)).declaration;
    const openWork = c.git("rev-parse", branch);
    const originals = c.git("rev-parse", (await waveTitled(c, SHARED)).declaration.branch);
    expect(c.git("merge-base", openWork, originals)).toBe(originals);
    extendedBuilt.resolve();
    const first = await landed(c, "repo/first");
    const outside = commitOnMain(c, "outside.txt", "outside\n", OUTSIDE);

    // The target shows none of the commits the open wave holds; the factory's git knows them as merged.
    expect((await waveTitled(c, EXTENDED)).fold.merge).toBeNull();
    expect(c.git("merge-base", openWork, "main")).toBe(initial);
    expect(factoryGit(c.repo, "merge-base", openWork, "main")).toBe(originals);
    targetMovedOn.resolve();
    const second = await landed(c, "repo/second");

    expect(firstParents(c)).toEqual([second, outside, first, initial]);
    expect(shownTitles(c, initial)).toEqual([SHARED, EXTENDED, OUTSIDE].sort());
    expect(c.git("show", `${commitTitled(c, EXTENDED)}^:shared.txt`)).toBe("one");
    expect(c.git("show", "main:shared.txt")).toBe("one, extended");
    await expectNoFixes([SHARED, EXTENDED]);
  },
  SETUP,
);

const ONE = "feat: add one";
const TWO = "feat: add two";
const ONE_AND_TWO: Changes = { [ONE]: { path: "one.txt", content: "one\n" }, [TWO]: { path: "two.txt", content: "two\n" } };

/** Approves the plan `first` with the goals of `ONE_AND_TWO`; answers the target's commit before it. */
async function approveOneAndTwo(c: Case): Promise<string> {
  await openBrainstorm(c);
  await addGoal(c, "first", ONE);
  await addGoal(c, "first", TWO);
  await approve(c, "first");
  return c.git("rev-parse", "main");
}

/** The plan `first` landed once at `landing` on `onto`: a commit per goal below it, both changes on the target. */
async function expectOneAndTwoLanded(c: Case, landing: string, onto: string): Promise<void> {
  expect(c.git("rev-parse", "main", `${landing}^1`)).toBe([landing, onto].join("\n"));
  expect(shownTitles(c, onto)).toEqual([ONE, TWO].sort());
  expect(["one.txt", "two.txt"].map((path) => c.git("show", `main:${path}`))).toEqual(["one", "two"]);
  expect(c.git("status", "--porcelain")).toBe("");
  await expectNoFixes([ONE, TWO]);
}

scenario(
  "S27 a target that moves while a plan lands holds the outside commit and every goal",
  buildsGoals(ONE_AND_TWO),
  async (c) => {
    const initial = await approveOneAndTwo(c);
    const hold = holdGitAt(c, "committed", "refs/factory/landed/.*");
    await c.until(hold.isReached);
    const outside = commitOnMain(c, "outside.txt", "outside\n", OUTSIDE);
    hold.release();

    const landing = await landed(c, "repo/first");
    await expectOneAndTwoLanded(c, landing, outside);
    expect(firstParents(c)).toEqual([landing, outside, initial]);
    expect(c.git("show", "main:outside.txt")).toBe("outside");
  },
  SETUP,
);

scenario(
  "S28 a landing killed right before the target moved starts again and lands each goal once",
  buildsGoals(ONE_AND_TWO),
  async (c) => {
    const initial = await approveOneAndTwo(c);
    const commitsMade = holdGitAt(c, "committed", "refs/factory/landed/.*");
    await c.until(commitsMade.isReached);
    // After its commits a landing's next ref is ORIG_HEAD, which `git merge` writes before it changes the target or its checkout.
    const aboutToMove = holdGitAt(c, "prepared", "ORIG_HEAD");
    commitsMade.release();
    await killLanding(c, "repo/first", aboutToMove);
    const interrupted = (await readPlanState("repo/first"))!;
    expect(interrupted.landed).toBeNull();
    expect(await readLandingIntent("repo/first")).not.toBeNull();
    expect(c.git("rev-parse", "main")).toBe(initial);

    await expectOneAndTwoLanded(c, await landed(c, "repo/first"), initial);
  },
  SETUP,
);

scenario(
  "S29 a landing killed right after the target moved is finished, not made again",
  buildsGoals(ONE_AND_TWO),
  async (c) => {
    const initial = await approveOneAndTwo(c);
    await killLanding(c, "repo/first", holdGitAt(c, "committed", "refs/heads/main"));
    const moved = c.git("rev-parse", "main");
    const interrupted = (await readPlanState("repo/first"))!;
    expect(interrupted.landed).toBeNull();
    expect((await unfinishedLanding(interrupted))?.commit).toBe(moved);

    expect(await landed(c, "repo/first")).toBe(moved);
    await c.until(async () => (await unfinishedLanding(interrupted)) === null);
    await expectOneAndTwoLanded(c, moved, initial);
  },
  SETUP,
);

const ELSEWHERE = "feat: use one elsewhere";

scenario(
  "S30 a plan in another repository that depends on a landed goal starts and lands",
  buildsGoals({ [ONE]: ONE_AND_TWO[ONE], [ELSEWHERE]: { path: "uses-one.txt", content: "uses one\n" } }),
  async (c) => {
    const otherRepo = await c.addRepo("other");
    await openBrainstorm(c);
    const landedGoal = await addGoal(c, "first", ONE);
    await approve(c, "first");
    await landed(c, "repo/first");

    await addRecord(c, "specification", { plan_name: "second", title: ELSEWHERE, today: [], requirements: [ELSEWHERE], constraints: [], after: [landedGoal], repo: otherRepo });
    await approve(c, "second");
    const landing = await landed(c, "other/second");
    expect(git(otherRepo, "rev-parse", "main")).toBe(landing);
    expect(git(otherRepo, "log", "--no-merges", "--format=%s", "main")).toBe([ELSEWHERE, "init"].join("\n"));
    expect(git(otherRepo, "show", "main:uses-one.txt")).toBe("uses one");
    await expectNoFixes([ONE, ELSEWHERE]);
  },
  SETUP,
);

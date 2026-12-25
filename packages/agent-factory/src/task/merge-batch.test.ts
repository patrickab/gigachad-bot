/** Batches of the merge queue (`merge-batch.ts`) through `mergeTask`, on real temporary repositories with real gate commands. */
import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { DEFAULT_PROTECTED, type FactoryConfig } from "../base/config.ts";
import { taskGit } from "../base/git.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { CommandRunner, type Exec } from "../base/run.ts";
import { pool, type Pool } from "../pool/pool.ts";
import { caseDir, git, makeRepo, until, useCoreFixture } from "./core-test-kit.ts";
import { type QueuedMerge, testBatch } from "./merge-batch.ts";
import type { GateRun } from "./gates.ts";
import { mergeTask, type MergeInput, type MergeOutcome } from "./merge.ts";

useCoreFixture();

const runner = new CommandRunner();
const TIMEOUT_MS = 90_000;
const gateLog = (): string => join(caseDir, "gate.log");
/** The files each gate run saw, one line per run. */
const gateRuns = (): string[] => (existsSync(gateLog()) ? readFileSync(gateLog(), "utf8").trim().split("\n") : []);
const subjects = (repo: string, branch = "main"): string[] => git(repo, "log", "--reverse", "--format=%s", branch).split("\n").slice(1);
const queueOf = (repo: string, target = "main"): Pool<QueuedMerge> =>
  pool<QueuedMerge>({ dir: join(repo, ".git", "factory-merge-pool", "targets", encodeURIComponent(target)), size: 1, pollMs: 10 });

/** Gates that log what they see and fail on a tree with `bad.txt`; `then` runs in between. */
function config(rest: Partial<FactoryConfig> = {}, then = "true"): FactoryConfig {
  const gate = ["sh", "-c", `echo $(ls) >> ${gateLog()}; ${then}; test ! -f bad.txt`];
  return { hooks: { after_create: [], after_merge: [], after_land: [] }, gates: [], merge_gates: [gate], task_gates: [], protected: DEFAULT_PROTECTED, push: false, render_map: false, changelog: false, gates_at_task_merge: true, merge_batch: 4, ...rest };
}

/** Starts a merge whose waits in the queue last until `ahead` ended, not the poll interval. */
type StartMerge = (ahead: Promise<unknown>) => Promise<MergeOutcome>;

const waitingFor = (ahead: Promise<unknown>, exec: Exec): Exec => async (argv, options) => {
  if (argv[0] !== "sleep") return exec(argv, options);
  await ahead;
  return exec(["true"], options);
};

/** A merge of a new branch holding `files` into `target`, ready to start. */
async function change(repo: string, name: string, files: Record<string, string>, rest: Partial<MergeInput> = {}, target = "main"): Promise<StartMerge> {
  const root = join(caseDir, `wt-${name}`);
  git(repo, "worktree", "add", "--quiet", "-b", name, root, target);
  // Before the first commit: it reads the branch point.
  const task = { title: name, request: "", settings: { branch: target, maxRounds: 3 }, ...(await taskGit(runner.run, root, target)) };
  for (const [path, text] of Object.entries(files)) writeFileSync(join(root, path), text);
  if (rest.asIs) {
    git(root, "add", "-A");
    git(root, "commit", "--quiet", "-m", name);
  }
  const recordAs = { kind: "merge" as const, wave: null, plan: null, task: null, taskId: null };
  return (ahead) => mergeTask({ recordAs, cleanup: runner.cleanup, root, round: 1, task, config: config(), intent: () => undefined, ...rest, exec: waitingFor(ahead, rest.exec ?? runner.run) });
}

/** Starts `merges` in order behind a held slot of `target`'s queue, then lets them go: how each ended. */
async function runQueued(repo: string, merges: StartMerge[], target = "main"): Promise<string[]> {
  const queue = queueOf(repo, target);
  const slot = (await queue.holdFree())!;
  const freed = Promise.withResolvers<void>();
  const running: Promise<MergeOutcome>[] = [];
  for (const merge of merges) {
    running.push(merge(running.at(-1) ?? freed.promise));
    await until(async () => (await queue.look()).length === running.length);
  }
  await queue.release(slot);
  freed.resolve();
  return (await Promise.all(running)).map(({ result }) => result.kind);
}

describe("a batch of the merge queue", () => {
  test("lands every merge as its own commit in order, on one gate run of them all", async () => {
    const repo = makeRepo();
    const merges = await Promise.all(["one", "two", "three"].map((name) => change(repo, name, { [`${name}.txt`]: name })));

    expect(await runQueued(repo, merges)).toEqual(["merged", "merged", "merged"]);

    expect(gateRuns()).toEqual(["a.txt factory.yaml one.txt three.txt two.txt"]);
    expect(subjects(repo)).toEqual(["one", "two", "three"]);
  }, TIMEOUT_MS);

  test("merge_batch: 1 gives every merge its own run", async () => {
    const repo = makeRepo();
    const merges = await Promise.all(["one", "two"].map((name) => change(repo, name, { [`${name}.txt`]: name }, { config: config({ merge_batch: 1 }) })));

    expect(await runQueued(repo, merges)).toEqual(["merged", "merged"]);

    expect(gateRuns()).toHaveLength(2);
  }, TIMEOUT_MS);

  test("that fails lands all but the culprit, each tested alone and no second batch tried", async () => {
    const repo = makeRepo();
    const merges = [await change(repo, "one", { "one.txt": "1" }), await change(repo, "bad", { "bad.txt": "x" }), await change(repo, "three", { "three.txt": "3" })];

    expect(await runQueued(repo, merges)).toEqual(["merged", "gate_failed", "merged"]);

    // A failing step runs twice: the batch, one, bad, three.
    expect(gateRuns()).toHaveLength(2 + 1 + 2 + 1);
    expect(subjects(repo)).toEqual(["one", "three"]);
    const { gates } = await readRunFacts("all");
    expect(gates.map(({ kind, merges, passed }) => [kind, merges, passed])).toEqual([["merge_batch", 3, false], ["merge", undefined, true], ["merge", undefined, false], ["merge", undefined, true]]);
  }, TIMEOUT_MS);

  test("leaves out a merge that conflicts, which goes back to its coder", async () => {
    const repo = makeRepo();
    const merges = [await change(repo, "one", { "a.txt": "one\n" }), await change(repo, "clash", { "a.txt": "clash\n" }), await change(repo, "three", { "three.txt": "3" })];

    expect(await runQueued(repo, merges)).toEqual(["merged", "conflict", "merged"]);

    expect(gateRuns()).toHaveLength(1);
    expect(subjects(repo)).toEqual(["one", "three"]);
  }, TIMEOUT_MS);

  test("goes on without a waiting merge whose branch is gone, and without a verdict it cannot write", async () => {
    const repo = makeRepo();
    await change(repo, "two", { "two.txt": "2" }, { asIs: true });
    const queued = (branch: string): QueuedMerge => ({ id: branch, branch, gates: "same", dropped: [] });
    const passed: GateRun = { verdict: "passed", steps: [], failing: null };
    const ran: number[] = [];
    // A file where the queue's folder should be: no verdict can be written into it.
    const queueDir = join(repo, "a.txt");
    const run = await testBatch({
      exec: runner.run, root: repo, queueDir, self: queued("main"), head: git(repo, "rev-parse", "main"),
      waiting: [queued("vanished"), queued("two")], size: 4, status: () => undefined,
      run: async (_stack, merges) => (ran.push(merges), passed),
    });
    expect([run, ran]).toEqual([passed, [2]]);
  }, TIMEOUT_MS);

  test("holds merges into one target with the same gates only", async () => {
    const repo = makeRepo();
    git(repo, "branch", "release/next");
    const other = config({}, "echo other >/dev/null");
    const intoMain = [await change(repo, "one", { "one.txt": "1" }), await change(repo, "two", { "two.txt": "2" }), await change(repo, "three", { "three.txt": "3" }, { config: other })];
    const intoRelease = [await change(repo, "four", { "four.txt": "4" }, {}, "release/next")];

    const ended = await Promise.all([runQueued(repo, intoMain), runQueued(repo, intoRelease, "release/next")]);

    expect(ended.flat()).toEqual(Array(4).fill("merged"));
    expect(gateRuns().sort()).toEqual(["a.txt factory.yaml four.txt", "a.txt factory.yaml one.txt three.txt two.txt", "a.txt factory.yaml one.txt two.txt"]);
    expect(subjects(repo)).toEqual(["one", "two", "three"]);
    expect(subjects(repo, "release/next")).toEqual(["four"]);
  }, TIMEOUT_MS);

  test("counts for nobody once the target moved to files it did not hold", async () => {
    const repo = makeRepo();
    // A commit past the queue, during the first gate run.
    const move = `test -f ${join(caseDir, "moved")} || { touch ${join(caseDir, "moved")}; echo m > ${repo}/moved.txt; git -C ${repo} add moved.txt; git -C ${repo} commit -qm moved; }`;
    const merges = await Promise.all(["one", "two"].map((name) => change(repo, name, { [`${name}.txt`]: name }, { config: config({}, move) })));

    expect(await runQueued(repo, merges)).toEqual(["merged", "merged"]);

    expect(subjects(repo)).toEqual(["moved", "one", "two"]);
    expect(gateRuns().at(-1)).toBe("a.txt factory.yaml moved.txt one.txt two.txt");
  }, TIMEOUT_MS);

  test("counts for landings that write the changelog and the map and drop their acceptance tests", async () => {
    const repo = makeRepo();
    const landing = (name: string) =>
      change(repo, name, { [`${name}.txt`]: name, [`${name}.acceptance.txt`]: "" }, {
        config: config({ render_map: true, changelog: true }),
        asIs: true,
        acceptanceTests: [`${name}.acceptance.txt`],
        renderFailed: (reason) => { throw new Error(reason); },
        changelog: [{ title: name, text: `- ${name}`, origin: "Factory task" }],
      });

    expect(await runQueued(repo, [await landing("one"), await landing("two"), await landing("three")])).toEqual(["merged", "merged", "merged"]);

    expect(gateRuns()).toHaveLength(1);
    expect(git(repo, "ls-files").split("\n").filter((path) => !path.startsWith(".docs/"))).toEqual(["CHANGELOG.md", "a.txt", "factory.yaml", "one.txt", "three.txt", "two.txt"]);
  }, TIMEOUT_MS);

  test("cancelled with the merge that tests it says nothing about the others", async () => {
    const repo = makeRepo();
    const cancelled = new CommandRunner();
    const hang = config({}, `test -f ${join(caseDir, "once")} || { touch ${join(caseDir, "once")}; sleep 60; }`);
    const merges = [await change(repo, "one", { "one.txt": "1" }, { config: hang, exec: cancelled.run, stop: () => existsSync(join(caseDir, "once")) }), await change(repo, "two", { "two.txt": "2" }, { config: hang }), await change(repo, "three", { "three.txt": "3" }, { config: hang })];

    const ended = runQueued(repo, merges);
    await until(() => existsSync(join(caseDir, "once")));
    cancelled.cancel();

    expect((await ended).slice(1)).toEqual(["merged", "merged"]);
    expect(subjects(repo)).toEqual(["two", "three"]);
    expect(gateRuns().at(-1)).toBe("a.txt factory.yaml three.txt two.txt");
  }, TIMEOUT_MS);
});

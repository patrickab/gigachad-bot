/** Gate proofs (`proof.ts`) over real git repos: what a proof runs and records, which commits need none, whom its end wakes. */
import { describe, expect, setSystemTime, test } from "bun:test";
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../core.ts";
import { git, until } from "../base/base-test-kit.ts";
import { approvedPlanStore, caseDir, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { makeCentral, recordProof, type RecordedProofEnd } from "./central-test-kit.ts";
import { proofsDir, proofsOfCommit, proofView, proveCentral, targetGate, type ProofView } from "./proof.ts";
import { worktreePath } from "../base/git.ts";
import { namespaceNotices } from "../actions/namespaces.ts";
import type { WaveView } from "../answers.ts";
import { appendPlanEvent, readPlanState } from "../plan/plan-state.ts";
import { landedCommits } from "../plan/sync-facts.ts";
import { appendWaveEvent, createWave, readWave } from "../wave/wave-store.ts";
import { commit as commitFile, declaration } from "../wave/wave-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";

const runners = useInProcessRunners();
useCoreFixture();

const ORIGIN = "session-of-the-supervisor";

/** A repo on `main` whose `factory.yaml` holds `yaml`. */
function repoWith(yaml: string): string {
  const repo = makeRepo();
  writeFileSync(join(repo, "factory.yaml"), yaml);
  git(repo, "commit", "--quiet", "-am", "gates");
  return repo;
}

/** Records that the merge of the wave `id` produced `to`. */
async function recordMerge(id: string, to: string): Promise<void> {
  await appendWaveEvent(id, { at: new Date().toISOString(), kind: "merge", from: "base", to });
}

/** Runs `work` with the clock of this process two days back: past the time a final wave counts as recent. */
async function twoDaysAgo<Result>(work: () => Promise<Result>): Promise<Result> {
  setSystemTime(new Date(Date.now() - 2 * 24 * 60 * 60 * 1000));
  try {
    return await work();
  } finally {
    setSystemTime();
  }
}

/** A wave of the plan store `plan` that merged `to` into the plan's central branch `target` and ended. */
async function mergedPlanWave(repo: string, plan: string, target: string, to: string): Promise<void> {
  const id = crypto.randomUUID();
  await createWave(declaration(id, { repo, plan, target }));
  await recordMerge(id, to);
  await appendWaveEvent(id, { kind: "stage", stage: "merged", reason: null });
}

const proofCount = () => (existsSync(proofsDir()) ? readdirSync(proofsDir()).filter((name) => name.endsWith(".jsonl")).length : 0);

type WaitAnswer = { proofs: ProofView[]; attention: string[]; timedOut: boolean };

/** Starts a proof of `repo`'s main and waits until it ends. */
async function prove(repo: string): Promise<{ started: ProofView; answer: WaitAnswer; proof: ProofView }> {
  const { proof: started } = (await callAction("gates.prove", {}, { cwd: repo, origin: ORIGIN })) as { proof: ProofView };
  const answer = (await callAction("tasks.wait", { ids: [started.id.slice(0, 8)], timeoutMs: 60_000 })) as WaitAnswer;
  return { started, answer, proof: await proofView(started.id) };
}

/** The worktree of the proof is gone, from the disk and from git. */
function expectWorktreeGone(repo: string, proof: ProofView): void {
  expect(existsSync(worktreePath(repo, `proof-${proof.id.slice(0, 8)}`))).toBe(false);
  expect(git(repo, "worktree", "list", "--porcelain").split("\n").filter((line) => line.startsWith("worktree "))).toHaveLength(1);
}

describe("gates.prove", () => {
  test("passed: after_create runs in a fresh worktree of the tip, every merge gate passes, without FACTORY_BASE or FACTORY_CHANGED", async () => {
    // The one proof here in a runner process of its own, as in production.
    runners.isolated();
    const repo = repoWith(
      [
        "hooks:",
        "  after_create:",
        '    - [sh, -c, "echo installed > hooked.txt"]',
        "merge_gates:",
        "  - [test, -f, hooked.txt]",
        '  - [sh, -c, "test -z \\"${FACTORY_BASE+set}${FACTORY_CHANGED+set}\\""]',
        "",
      ].join("\n"),
    );
    const { started, answer, proof } = await prove(repo);
    expect(started.commit).toBe(git(repo, "rev-parse", "main"));
    expect([answer.timedOut, answer.attention]).toEqual([false, []]);
    expect(proof).toMatchObject({ state: "passed", flaky: [], failing: null, interrupted: false, origin: ORIGIN });
    expect(proof.steps.map((step) => [step.command.split(" ")[0], step.passed])).toEqual([
      ["test", true],
      ["sh", true],
    ]);
    expectWorktreeGone(repo, proof);
    expect(namespaceNotices({ gates: [proof] }).map((notice) => [notice.key, notice.origin])).toEqual([[`proof:${proof.id}:passed`, ORIGIN]]);
  });

  test("failing: a step that fails twice stops the proof, needs attention, keeps its output in a log", async () => {
    const repo = repoWith(['merge_gates:', '  - [sh, -c, "echo the suite is broken; exit 1"]', "  - [touch, never-run]", ""].join("\n"));
    const { answer, proof } = await prove(repo);
    expect(answer.attention).toEqual([proof.id]);
    expect([proof.state, proof.failing?.cause]).toEqual(["failing", "gate"]);
    expect(proof.steps).toHaveLength(1);
    expect(readFileSync(proof.failing?.log ?? "", "utf8")).toContain("the suite is broken");
    expectWorktreeGone(repo, proof);
    const [notice] = namespaceNotices({ gates: [proof] });
    expect(notice.key).toBe(`proof:${proof.id}:failing`);
    const log = proof.failing!.log!;
    expect(notice.text).toContain(log);
    expect(notice.text.replaceAll(log, "")).not.toContain(caseDir);
  });

  test.each([
    ["a gate that ends with the exit code of a broken environment", "merge_gates: [[sh, -c, 'exit 75']]\n"],
    ["a failing after_create hook", "hooks: {after_create: [['false']]}\nmerge_gates: [['true']]\n"],
  ])("failing for its environment: %s", async (_case, yaml) => {
    const { proof } = await prove(repoWith(yaml));
    expect([proof.state, proof.failing?.cause]).toEqual(["failing", "environment"]);
  });
});

test("waves.start on an unproven tip builds at once: a failing proof blocks it before any task starts, waves.retry proves the fixed tip", async () => {
  // The proof runs until the started wave was seen: a failing one blocks it within milliseconds.
  const released = join(caseDir, "proof-released");
  const repo = repoWith(`merge_gates:\n  - [sh, -c, "until test -e ${released}; do sleep 0.05; done; test -f fixed"]\n`);
  await callAction("repos.add", {}, { cwd: repo });
  const params = { tag: "proof/w1", title: "feat: wave", request: "r", tasks: [{ key: "a", title: "feat: a", request: "do a" }] };
  const { wave } = (await callAction("waves.start", params, { cwd: repo, origin: ORIGIN })) as { wave: WaveView };
  expect(wave.stage).toBe("building");
  writeFileSync(released, "");
  await callAction("tasks.wait", { wave: wave.id, timeoutMs: 60_000 });
  const { wave: blocked } = (await callAction("waves.get", { id: wave.id })) as { wave: WaveView };
  expect([blocked.stage, blocked.reason, blocked.tasks[0]?.taskId]).toEqual(["blocked", "gates", null]);
  const failedProof = (await readWave(wave.id)).fold.proof;

  writeFileSync(join(repo, "fixed"), "");
  git(repo, "add", "fixed");
  git(repo, "commit", "--quiet", "-m", "fix");
  const tip = git(repo, "rev-parse", "main");
  await callAction("waves.retry", { id: wave.id });
  await until(async () => (await readWave(wave.id)).fold.tasks[0]?.started === true, 60_000);

  const { fold } = await readWave(wave.id);
  expect(fold.proof).toBeDefined();
  expect(fold.proof).not.toBe(failedProof);
  expect(await proofView(fold.proof as string)).toMatchObject({ commit: tip, state: "passed" });
  expect(git(repo, "rev-parse", fold.branch)).toBe(tip);
});

test("callers that need the same commit proven at the same moment share one proof", async () => {
  const repo = repoWith('merge_gates:\n  - ["sleep", "1"]\n');
  const commit = git(repo, "rev-parse", "main");
  const ids = await Promise.all([1, 2, 3].map(() => proveCentral(repo, "main", commit, null, process.env)));
  expect(new Set(ids).size).toBe(1);
  expect(await proofsOfCommit(repo, commit)).toHaveLength(1);
  await until(async () => (await proofView(ids[0]!)).state === "passed");
  expect(await proveCentral(repo, "main", commit, null, process.env)).toBe(ids[0]!);
}, 30_000);

const RED_GATES = 'merge_gates:\n  - [sh, -c, "exit 1"]\n';

test("targetGate: a failing commit stays failing without a new proof, also when a wave's merge produced it", async () => {
  const repo = repoWith(RED_GATES);
  const commit = git(repo, "rev-parse", "main");
  const started = await targetGate(repo, "main", commit, null, process.env, landedCommits);
  if (started.state !== "pending") throw new Error(`expected a pending proof, got ${started.state}`);
  await until(async () => (await proofView(started.proof)).state === "failing", 60_000);
  const failing = { state: "failing", proof: started.proof, step: "sh -c exit 1" } as const;

  expect(await targetGate(repo, "main", commit, null, process.env, landedCommits)).toEqual(failing);
  await recordMerge((await makeCentral("wave", repo)).id, commit);
  expect(await targetGate(repo, "main", commit, null, process.env, landedCommits)).toEqual(failing);
  expect(proofCount()).toBe(1);
});

test("targetGate: a plan's landed commit is green without a proof", async () => {
  const repo = repoWith(RED_GATES);
  const commit = git(repo, "rev-parse", "main");
  const plan = await makeCentral("plan", repo);
  await appendPlanEvent(plan.id, { kind: "landed", target: "main", commit });
  const planWave = "50000000-0000-4000-8000-000000000001";
  await createWave(declaration(planWave, { repo, plan: plan.id }));
  await recordMerge(planWave, "a-commit-of-the-central-branch");

  expect(await targetGate(repo, "main", commit, null, process.env, landedCommits)).toEqual({ state: "green" });
  expect(proofCount()).toBe(0);
});

test("a wave's merge commit is green without a proof", async () => {
  const repo = repoWith(RED_GATES);
  const commit = git(repo, "rev-parse", "main");
  await recordMerge((await makeCentral("wave", repo)).id, commit);

  expect(await targetGate(repo, "main", commit, null, process.env, landedCommits)).toEqual({ state: "green" });
  expect(await proveCentral(repo, "main", commit, null, process.env, landedCommits)).toBeNull();
  expect(proofCount()).toBe(0);
});

describe("proveCentral of a commit with recorded proofs, oldest first", () => {
  /** `answered`: the state of the recorded proof answered; null when a new one starts. */
  type Case = { recorded: RecordedProofEnd[]; answered: "failing" | "passed" | null; answeredOnRequest: "passed" | null };
  const cases: Case[] = [
    { recorded: [], answered: null, answeredOnRequest: null },
    { recorded: ["gate"], answered: "failing", answeredOnRequest: null },
    { recorded: ["environment"], answered: null, answeredOnRequest: null },
    { recorded: ["interrupted"], answered: null, answeredOnRequest: null },
    { recorded: ["environment", "gate"], answered: "failing", answeredOnRequest: null },
    { recorded: ["gate", "environment"], answered: null, answeredOnRequest: null },
    { recorded: ["gate", "interrupted"], answered: "failing", answeredOnRequest: null },
    { recorded: ["gate", "passed"], answered: "passed", answeredOnRequest: "passed" },
    { recorded: ["passed", "gate"], answered: "passed", answeredOnRequest: "passed" },
  ];
  const runs = cases.flatMap(({ recorded, answered, answeredOnRequest }) => [
    { recorded, provesRedAgain: false, expected: answered },
    { recorded, provesRedAgain: true, expected: answeredOnRequest },
  ]);
  test.each(runs)("$recorded, requested $provesRedAgain: answers $expected", async ({ recorded, provesRedAgain, expected }) => {
    const repo = repoWith('merge_gates:\n  - ["true"]\n');
    const commit = git(repo, "rev-parse", "main");
    const recordedIds: string[] = [];
    for (const [index, end] of recorded.entries()) {
      setSystemTime(new Date(Date.now() - (recorded.length - index) * 60_000));
      recordedIds.push(await recordProof(repo, commit, end));
      setSystemTime();
    }

    const id = (await proveCentral(repo, "main", commit, null, process.env, { provesRedAgain }))!;
    expect(recordedIds.includes(id) ? (await proofView(id)).state : null).toBe(expected);
    expect(proofCount()).toBe(recorded.length + (expected === null ? 1 : 0));
  });

  test("gates.prove proves a red commit anew", async () => {
    const repo = repoWith('merge_gates:\n  - ["true"]\n');
    const red = await recordProof(repo, git(repo, "rev-parse", "main"), "gate");
    const { proof } = await prove(repo);
    expect(proof.id).not.toBe(red);
    expect(proof.state).toBe("passed");
  });

  test("a wave's merge commit that a gate failed since is red, a plan's landed one stays green", async () => {
    const repo = repoWith('merge_gates:\n  - ["true"]\n');
    const commit = git(repo, "rev-parse", "main");
    const red = await recordProof(repo, commit, "gate");
    const always = async () => true;
    expect(await proveCentral(repo, "main", commit, null, process.env, { isWaveMerge: always })).toBe(red);
    expect(await proveCentral(repo, "main", commit, null, process.env, { isPlanLanding: always })).toBeNull();
  });
});

describe("proveCentral", () => {
  const { isWaveMerge } = landedCommits;
  const cases = [
    { produced: "a plan's landing", handed: "both lookups", lookups: landedCommits, isProven: false },
    { produced: "a wave's merge", handed: "both lookups", lookups: landedCommits, isProven: false },
    { produced: "neither", handed: "both lookups", lookups: landedCommits, isProven: true },
    { produced: "a wave's merge", handed: "the wave-merge lookup", lookups: { isWaveMerge }, isProven: false },
    { produced: "a plan's landing", handed: "the wave-merge lookup", lookups: { isWaveMerge }, isProven: true },
    { produced: "a wave's merge", handed: "no lookup", lookups: {}, isProven: true },
    { produced: "a plan's landing", handed: "no lookup", lookups: {}, isProven: true },
  ];
  test.each(cases)("commit of $produced, $handed handed: proven $isProven", async ({ produced, lookups, isProven }) => {
    const repo = repoWith('merge_gates:\n  - ["true"]\n');
    const commit = git(repo, "rev-parse", "main");
    const plan = await makeCentral("plan", repo);
    await mergedPlanWave(repo, plan.id, plan.branch, produced === "a wave's merge" ? commit : "another-commit");
    await appendPlanEvent(plan.id, { kind: "landed", target: "main", commit: produced === "a plan's landing" ? commit : "another-commit" });

    const proof = await proveCentral(repo, "main", commit, null, process.env, lookups);
    expect([proof !== null, proofCount()]).toEqual([isProven, isProven ? 1 : 0]);
    if (proof !== null) await until(async () => (await proofView(proof)).state === "passed");
  });
});

describe("a plan whose waves all ended two days ago", () => {
  test("the passing proof of its central branch wakes an ended wave, which lands the plan", async () => {
    const repo = repoWith('merge_gates:\n  - ["true"]\n');
    const { plan } = await approvedPlanStore(repo);
    commitFile(plan.worktree, "planned.txt", "planned\n", "feat: planned");
    await twoDaysAgo(() => mergedPlanWave(repo, plan.plan, plan.branch, "an-earlier-tip"));

    expect(await callAction("plans.finish", { plan: plan.plan }, { cwd: repo })).toHaveProperty("proof");
    await until(async () => (await readPlanState(plan.plan))!.landed !== null);
    expect(git(repo, "show", "main:planned.txt")).toBe("planned");
  }, 60_000);

  test("the commit its wave merged is green without a proof", async () => {
    const repo = repoWith(RED_GATES);
    const commit = git(repo, "rev-parse", "main");
    const plan = await makeCentral("plan", repo);
    await twoDaysAgo(() => mergedPlanWave(repo, plan.id, plan.branch, commit));

    expect(await targetGate(repo, plan.branch, commit, null, process.env, landedCommits)).toEqual({ state: "green" });
    expect(proofCount()).toBe(0);
  });

  test("the commit it landed is green without a proof", async () => {
    const repo = repoWith(RED_GATES);
    const commit = git(repo, "rev-parse", "main");
    const plan = await makeCentral("plan", repo);
    await twoDaysAgo(() => mergedPlanWave(repo, plan.id, plan.branch, "a-commit-of-the-central-branch"));
    await appendPlanEvent(plan.id, { kind: "landed", target: "main", commit });

    expect(await targetGate(repo, "main", commit, null, process.env, landedCommits)).toEqual({ state: "green" });
    expect(proofCount()).toBe(0);
  });
});

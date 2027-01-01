/**
 * Declaring a wave and adding its tasks (`wave-declare.ts`), over the fixture of `core-test-kit.ts`. A test of what a
 * declaration records runs on stand-in runners (`stand-in-runners-test-kit.ts`) and starts the wave's tasks itself; one of
 * what the wave's runner does with it runs that runner in the test process.
 */
import { describe, expect, setSystemTime, spyOn } from "bun:test";
import { chmodSync, existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { waveCard } from "../views/cards.ts";
import { callAction } from "../core.ts";
import type { TaskView } from "../answers.ts";
import { caseTests, expectError, failure, git, until } from "../base/base-test-kit.ts";
import { approvedPlanStore, startPlanStore, caseDir, makeRepo, recordById, reviewGate, spec, TAG, taskOf, useCoreFixture, waveId, writeRestingTask } from "../task/core-test-kit.ts";
import { getWave, registeredRepo, startWave } from "../actions/actions-test-kit.ts";
import { listTasks, taskStart } from "../task/tasks.ts";
import { installStandInRunners } from "./stand-in-runners-test-kit.ts";
import { proofsOfCommit } from "../central-worktree/central.ts";
import { recordProof } from "../central-worktree/central-test-kit.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { createPlanStore, WAVE_PLAN_STEPS } from "../plan/plan-store.ts";
import { addGoal, beforePlanRecordsLock, editGoal } from "./wave-test-kit.ts";
import { declareWave, requireWaveTitle } from "./wave-declare.ts";
import { startWaveTasks } from "./wave-task-start.ts";
import { useInProcessAgents } from "./in-process-agents-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { liveWaveRunners, stopWaveRunners, wavePokePath, appendWaveEvent, listWaves, readWave, RECENT_WAVES_MS } from "./wave-store.ts";
import type { State, WaveView } from "../answers.ts";
import { FactoryError } from "../base/util.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { factoryHome } from "../base/home.ts";

useInProcessAgents();
const runners = useInProcessRunners();
useCoreFixture();

const test = caseTests();

/** `registeredRepo` whose waves and tasks run on stand-in runners. */
async function standInRepo(): Promise<string> {
  runners.isolated();
  installStandInRunners();
  return registeredRepo();
}

/** Records the wave's pending task `key` as started before and resting in `state`, without a runner. */
async function recordRestingTask(id: string, key: string, state: State): Promise<void> {
  const { fold } = await readWave(id);
  const taskId = fold.tasks.find((task) => task.key === key)!.id;
  const { sessionId } = await writeRestingTask(fold.repo, state, { id: taskId, wave: id });
  await appendWaveEvent(id, { kind: "task", key, taskId, sessionId });
}

describe("waves", () => {
  test("a wave declared without an origin is accepted and its card says it reports to nobody", async () => {
    const repo = await standInRepo();
    const params = { tag: TAG, title: "feat: Wave one", request: "r", tasks: [{ key: "a", title: "feat: A", request: "do a" }] };
    const { wave } = (await callAction("waves.start", params, { cwd: repo })) as { wave: WaveView };
    expect(wave.origin).toBeNull();
    expect(waveCard(wave, "started").rows?.map((row) => row.text)?.join("\n")).toContain("reports to nobody");
  });

  test("a wave start records its inputs without storing their text", async () => {
    const repo = await standInRepo();
    const wave = await startWave(repo, [spec("a")]);
    try {
      const facts = await readRunFacts({ wave: wave.id });
      expect(facts.coveredWaves).toEqual([wave.id]);
      const [fact] = facts.waves;
      const { fold } = await readWave(wave.id);
      expect(fact).toMatchObject({ wave: wave.id, repo: fold.repo, base: fold.base, plan: null });
      expect(existsSync(join(factoryHome(), "run-facts", "texts"))).toBe(false);
    } finally {
      await stopWaveRunners(wave.id);
    }
  });

  test("a task added while the wave orchestrates starts at once, the wave still orchestrating", async () => {
    mkdirSync(join(caseDir, "stores"));
    Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores"), FACTORY_FAKE_REVIEW_GATE: reviewGate() });
    const repo = await registeredRepo();
    const { plan: store } = await startPlanStore(repo);
    const wave = await startWave(repo, undefined, { goal: "deliver a thing", plan: store });
    await callAction("waves.add", { id: wave.id, tasks: [spec("a")] });
    await until(async () => taskOf(await getWave(wave.id), "a").taskId !== null);
    expect((await getWave(wave.id)).stage).toBe("orchestrating");
  });

  test("a wave names the plan's specifications it serves; specifications without a plan, an unknown id or a plan without a plan record are refused", async () => {
    mkdirSync(join(caseDir, "stores"));
    Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores") });
    const repo = await standInRepo();
    const specification = (id: string) => ({ title: `feat: ${id}`, requirements: [`${id} works`] });
    const { plan: { plan }, specificationIds: [a, b] } = await approvedPlanStore(repo, [specification("a"), specification("b")]);
    const { plan: planWithoutRecord } = await startPlanStore(repo);
    const refused: [Record<string, unknown>, "invalid" | "not_found"][] = [
      [{ specifications: [a] }, "invalid"],
      [{ plan, specifications: ["nope"] }, "invalid"],
      [{ plan: planWithoutRecord, specifications: [a] }, "not_found"],
    ];
    for (const [extra, code] of refused) {
      await expectError(startWave(repo, [spec("a")], { tag: "factory/refused", ...extra }), code);
      expect((await listWaves({ repo })).some((wave) => wave.declaration.tag === "factory/refused")).toBe(false);
    }
    const wave = await startWave(repo, [spec("a")], { plan, specifications: [a, b, a] });
    expect((await getWave(wave.id)).specifications).toEqual([a, b]);
  });

  test("waves.start refuses a goal that left the plan before the lock is taken, and leaves no wave and no branch", async () => {
    mkdirSync(join(caseDir, "stores"));
    Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores") });
    const repo = await standInRepo();
    const { plan: { plan }, specificationIds: [goal] } = await approvedPlanStore(repo, [{ title: "feat: a", requirements: ["a works"] }]);
    const branches = git(repo, "branch", "--list");
    const asked = beforePlanRecordsLock(() => editGoal(repo, goal!, { plan_name: "other" }));
    try {
      await expectError(startWave(repo, [spec("a")], { plan, specifications: [goal] }), "invalid");
    } finally {
      asked.restore();
    }
    expect(await listWaves({ repo })).toEqual([]);
    expect(git(repo, "branch", "--list")).toBe(branches);
  });

  test("waves.add to a rejected wave returns it to building; after may name existing keys", async () => {
    const repo = await standInRepo();
    const wave = await startWave(repo, [spec("a")]);
    await stopWaveRunners(wave.id);
    await recordRestingTask(wave.id, "a", "blocked");
    await appendWaveEvent(wave.id, { kind: "stage", stage: "blocked", reason: "rejected" });
    expect((await getWave(wave.id)).stage).toBe("blocked");
    const added = ((await callAction("waves.add", { id: wave.id.slice(0, 8), tasks: [spec("fix", ["a"]), spec("more")] })) as { wave: WaveView }).wave;
    expect(added.stage).toBe("building");
    expect(taskOf(added, "fix").state).toBe("pending");
    expect(added.counts).toEqual({ total: 3, done: 0 });
    // The poke started a runner again; what it finds to start is the task that waits for none.
    expect(await liveWaveRunners(wave.id)).toHaveLength(1);
    expect(await startWaveTasks(wave.id)).toEqual(["more"]);
    await expectError(callAction("waves.add", { id: wave.id, tasks: [spec("a")] }), "invalid");
    await appendWaveEvent(wave.id, { kind: "stage", stage: "merged", reason: null });
    await expectError(callAction("waves.add", { id: wave.id, tasks: [spec("late")] }), "refused");
    await expectError(callAction("waves.add", { id: "ffffffff", tasks: [spec("late")] }), "not_found");
  });

  test("a task may name a file a done task of the wave named", async () => {
    const repo = await standInRepo();
    const wave = await startWave(repo, [{ ...spec("a"), files: ["src/x.ts"] }]);
    await recordRestingTask(wave.id, "a", "done");
    await callAction("waves.add", { id: wave.id, tasks: [{ ...spec("b"), files: ["src/x.ts"] }] });
    expect(taskOf(await getWave(wave.id), "b").after).toEqual([]);
  });

  test("waves.add with replaces cancels the replaced blocked task and every after points at the new one, which keeps the order of the tasks on one file", async () => {
    const repo = await registeredRepo();
    const wave = await startWave(repo, [{ ...spec("a"), files: ["src/x.ts"] }, { ...spec("c", ["a"]), files: ["src/x.ts"] }]);
    await until(async () => taskOf(await getWave(wave.id), "a").state === "blocked");
    await callAction("waves.add", { id: wave.id, tasks: [{ ...spec("b"), files: ["src/x.ts"], replaces: "a" }] });
    expect(taskOf(await getWave(wave.id), "c").after).toEqual(["b"]);
    await until(async () => taskOf(await getWave(wave.id), "a").state === "cancelled");
  });

  test("a pending task behind a cancelled one waits for its replacement after waves.add with replaces", async () => {
    const repo = await standInRepo();
    const wave = await startWave(repo, [spec("a"), spec("b", ["a"]), spec("c", ["b"]), spec("x"), spec("y", ["x"])]);
    await recordRestingTask(wave.id, "a", "cancelled");
    await recordRestingTask(wave.id, "x", "cancelled");
    await callAction("waves.add", { id: wave.id, tasks: [{ ...spec("a2"), replaces: "a" }] });
    const { tasks } = await getWave(wave.id);
    expect(tasks.map((task) => [task.key, task.state, task.after])).toEqual([
      ["a", "cancelled", []],
      ["b", "pending", ["a2"]],
      ["c", "pending", ["b"]],
      ["x", "cancelled", []],
      // Its predecessor was cancelled and not replaced: it can never start.
      ["y", "cancelled", ["x"]],
      ["a2", "pending", []],
    ]);
    // b would wait for a3, which waits for c, which waits for b.
    await expectError(callAction("waves.add", { id: wave.id, tasks: [{ ...spec("a3", ["c"]), replaces: "a2" }] }), "invalid");
  });

  test("waves.add names every overlapping pair in one refusal", async () => {
    const repo = await standInRepo();
    const wave = await startWave(repo, [spec("a")]);
    const tasks = [
      { ...spec("y-one"), files: ["src/y.ts"] },
      { ...spec("y-two"), files: ["src/y.ts"] },
      { ...spec("z-one"), files: ["src/z.ts"] },
      { ...spec("z-two"), files: ["src/z.ts"] },
    ];
    const error = await callAction("waves.add", { id: wave.id, tasks }).catch((caught: unknown) => caught as FactoryError);
    expect(error).toBeInstanceOf(FactoryError);
    expect((error as FactoryError).code).toBe("refused");
    for (const key of ["y-one", "y-two", "z-one", "z-two"]) expect((error as FactoryError).message).toContain(key);
  });

  test("a wave's small task runs its coder on the small model, its neighbour and the reviewer on the big one", async () => {
    const repo = await standInRepo();
    const models = { small: "c/d", big: "a/b" };
    const wave = await startWave(repo, [{ ...spec("cheap"), model: "small" }, spec("other")], { overrides: { models } });
    expect(taskOf(wave, "cheap").model).toBe("small");
    expect(taskOf(wave, "other").model).toBeUndefined();
    const settingsOf = async (key: string) => {
      const { agents } = (await callAction("tasks.get", { id: taskOf(await getWave(wave.id), key).taskId })) as TaskView;
      return agents && agents.coder.model;
    };
    await startWaveTasks(wave.id);
    expect(await settingsOf("cheap")).toBe("c/d");
    expect(await settingsOf("other")).toBe("a/b");
    expect((await readWave(wave.id)).declaration.overrides.models).toMatchObject(models);
  });

  test("a wave without a goal needs a commit title, one with a goal the conventional form alone", async () => {
    const tooLong = `feat: ${"a".repeat(72)}`;
    const check = (title: string, goal?: string) => () => requireWaveTitle("waves.start", title, goal);
    const invalid = expect.objectContaining({ code: "invalid" });
    expect(check("feat: a")).not.toThrow();
    expect(check(tooLong)).toThrow(invalid);
    expect(check(tooLong, "G")).not.toThrow();
    expect(check("Add a thing", "G")).toThrow(invalid);
  });

  test("one validation error per check of waves.start (the specs' own: waves.test), and none leaves a branch or a wave", async () => {
    const repo = await registeredRepo();
    const start = (params: Record<string, unknown>, cwd = repo) =>
      callAction("waves.start", { tag: TAG, title: "feat: t", request: "r", tasks: [spec("a")], ...params }, { cwd });
    await expectError(callAction("waves.start", { title: "feat: t", request: "r", tasks: [spec("a")] }, { cwd: repo }), "invalid");
    await expectError(start({ tag: "a//b" }), "invalid");
    await expectError(start({ title: " " }), "invalid");
    await expectError(start({ title: "add a thing" }), "invalid");
    await expectError(start({ title: `feat: ${"a".repeat(72)}` }), "invalid");
    await expectError(start({ plan: "" }), "invalid");
    await expectError(start({ tasks: [] }), "invalid");
    await expectError(start({ thinking: "max" }), "invalid");
    await expectError(start({ overrides: { maxRounds: 0 } }), "invalid");
    await expectError(start({ overrides: { models: { big: "x/y" } } }), "refused");
    const unregistered = makeRepo(true, "other");
    await expectError(start({}, unregistered), "not_found");
    const bare = makeRepo(false, "bare");
    await callAction("repos.add", {}, { cwd: bare });
    await expectError(start({}, bare), "refused");
    expect(git(repo, "branch", "--list", "main-*")).toBe("");
    expect(await listWaves()).toEqual([]);
    expect(await listTasks()).toEqual([]);
    await expectError(callAction("waves.get", { id: "nothing" }), "not_found");
  });

  test("waves.start without a plan targets the branch checked out in the caller's cwd", async () => {
    const repo = await standInRepo();
    const side = join(caseDir, "side");
    git(repo, "worktree", "add", "--quiet", "-b", "side", side);
    const unconfigured = join(caseDir, "unconfigured");
    git(repo, "worktree", "add", "--quiet", "-b", "unconfigured", unconfigured);
    git(unconfigured, "rm", "--quiet", "factory.yaml");
    git(unconfigured, "commit", "--quiet", "-m", "drop the config");
    const start = (cwd: string) => callAction("waves.start", { tag: TAG, title: "feat: t", request: "r", tasks: [spec("a")] }, { cwd });
    const { wave } = (await start(side)) as { wave: WaveView };
    try {
      const { declaration } = await readWave(wave.id);
      expect([declaration.target, declaration.branch]).toEqual(["side", `side-${TAG.replaceAll("/", "-")}`]);
      await expectError(start(unconfigured), "refused");
    } finally {
      await stopWaveRunners(wave.id);
    }
  });

  test("a wave stores the thinking level it is declared with", async () => {
    const repo = await standInRepo();
    const low = await startWave(repo, [spec("a")], { tag: `${TAG}-low`, thinking: "low" });
    const unset = await startWave(repo, [spec("a")], { tag: `${TAG}-unset` });
    try {
      expect((await getWave(low.id)).thinking).toBe("low");
      expect("thinking" in (await getWave(unset.id))).toBe(false);
    } finally {
      await Promise.all([stopWaveRunners(low.id), stopWaveRunners(unset.id)]);
    }
  });

  test("a structured task's coder starts with its rendering, and waves.get answers the same text", async () => {
    const repo = await standInRepo();
    const unitTest = { file: "src/a.test.ts", kind: "lasting", proves: "a answers when it runs" };
    const structured = { key: "a", title: "feat: Task a", change: "Build the a module", contracts: [{ name: "api", fact: "shape" }], files: ["src/a.ts"], tests: [unitTest] };
    const started = await startWave(repo, [structured]);
    await startWaveTasks(started.id);
    const task = taskOf(await getWave(started.id), "a") as WaveView["tasks"][number] & Record<string, unknown>;
    expect(typeof task.request).toBe("string");
    expect(task.request).toContain("Build the a module");
    expect(task.request).toContain("src/a.test.ts");
    expect("change" in task || "tests" in task).toBe(false);
    const record = await recordById(task.taskId);
    const startPayload = JSON.parse((await taskStart(record)).slice("/factory start ".length)) as { request: string };
    expect(startPayload.request).toBe(task.request as string);
  });

  test("a wave declared two days after another merged can name it in after", async () => {
    const repo = await standInRepo();
    const merged = await startWave(repo, [spec("a")]);
    await stopWaveRunners(merged.id);
    setSystemTime(new Date(Date.now() - 2 * RECENT_WAVES_MS));
    try {
      await appendWaveEvent(merged.id, { kind: "stage", stage: "merged", reason: null });
    } finally {
      setSystemTime();
    }
    for (const [tag, name] of [["factory/by-id", merged.id], ["factory/by-tag", merged.tag]]) {
      expect((await startWave(repo, [spec("b")], { tag, after: [name] })).after).toEqual([merged.id]);
    }
  });

  test("waves.start of a goal that links to another queues the wave, without a proof, and its record names no upstreams", async () => {
    const repo = await standInRepo();
    const plan = await createPlanStore(repo, "p", repo, undefined);
    await (await openBrainstorm(repo)).logs.plan.add({ plan_name: "p", approved: "no" }, "user");
    const goal = await addGoal(repo, "p", [await addGoal(repo, "p")]);
    const wave = await startWave(repo, [spec("a")], { plan: plan.plan, specifications: [goal] });
    const { declaration, fold } = await readWave(wave.id);
    expect([fold.stage, fold.started, fold.after]).toEqual(["queued", false, []]);
    expect(declaration.after).toBeUndefined();
    expect(declaration.proof).toBeUndefined();
  });

  test("waves.start with a goal on a tip recorded red is blocked at once naming that failure, before its orchestrator plans, without a second proof", async () => {
    const repo = await standInRepo();
    writeFileSync(join(repo, "factory.yaml"), 'merge_gates:\n  - ["true"]\n');
    git(repo, "commit", "--quiet", "-am", "chore: gates");
    const { plan } = await approvedPlanStore(repo);
    const tip = git(repo, "rev-parse", plan.branch);
    await recordProof(repo, tip, "gate");
    const wave = await startWave(repo, undefined, { plan: plan.plan, goal: "g" });
    expect([wave.stage, wave.reason]).toEqual(["blocked", "gates"]);
    expect(wave.detail).toContain("recorded failure");
    expect(await proofsOfCommit(repo, tip)).toHaveLength(1);
  });

  test("waves.start that fails midway (its runner does not start) leaves no branch and no record behind", async () => {
    const repo = await standInRepo();
    const id = waveId(2, 6) as `${string}-${string}-${string}-${string}-${string}`;
    // The poke's marker cannot be written: a directory lies where it goes.
    mkdirSync(wavePokePath(id), { recursive: true });
    const uuid = spyOn(crypto, "randomUUID").mockReturnValue(id);
    try {
      await expectError(startWave(repo, [spec("a")]), "failed");
    } finally {
      uuid.mockRestore();
    }
    expect(git(repo, "branch", "--format=%(refname:short)")).toBe("main");
    expect(await listWaves()).toEqual([]);
    expect(existsSync(wavePokePath(id))).toBe(false);
    expect(await listTasks()).toEqual([]);
    // Nothing of it is in the way of the next declaration.
    const again = await startWave(repo, [spec("a")]);
    expect(again.branch).toBe("main-factory-w1");
  });

  test("a waves.start that fails midway and whose undo fails too answers the first error and names what is left", async () => {
    const repo = await standInRepo();
    const id = waveId(2, 8) as `${string}-${string}-${string}-${string}-${string}`;
    // The poke fails on a directory where its marker goes; the undo cannot remove what that directory keeps.
    const kept = join(wavePokePath(id), "kept");
    mkdirSync(join(kept, "file"), { recursive: true });
    chmodSync(kept, 0o500);
    // git refuses to delete the wave's branch.
    const hook = '#!/bin/sh\n[ "$1" = prepared ] || exit 0\nwhile read -r old new ref; do\n  case "$new $ref" in *[1-9a-f]*" "*) ;; *" refs/heads/main-factory-w1") exit 1 ;; esac\ndone\n';
    writeFileSync(join(repo, ".git", "hooks", "reference-transaction"), hook, { mode: 0o755 });
    const uuid = spyOn(crypto, "randomUUID").mockReturnValue(id);
    try {
      const { code, message } = await failure(startWave(repo, [spec("a")]));

      expect(code).toBe("failed");
      expect(message).toMatch(new RegExp(`^.*EISDIR.*left over: .*${id}.*left over: .*main-factory-w1`));
      expect(await listWaves()).toEqual([]);
    } finally {
      uuid.mockRestore();
      chmodSync(kept, 0o700);
    }
  });
});

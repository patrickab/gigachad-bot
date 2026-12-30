/**
 * Scouts (`scouts.ts`) through the core's actions: who a scout belongs to, how it queues, joins, ends and is recorded.
 * A test about a scout's own run starts a real one as a thread of the fake Pi engine; the others start idle ones
 * (`scout-test-kit.ts`).
 */
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction, type TaskView } from "../core.ts";
import { commitSettings, git, until } from "../base/base-test-kit.ts";
import { fakeRecord, ID_1, ID_2, makeRepo, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { cancelScout, cancelScouts, planScouts, readScout, recordScoutState, scoutDir, scoutDirs, scoutLockPath, scoutTier, scoutView, sendScout, writeScoutDeclaration, type ScoutDeclaration, type ScoutView } from "./scouts.ts";
import type { AgentLaunch, Tier } from "../answers.ts";
import { snapshotCommit } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { FactoryError } from "../base/util.ts";
import { readDirectories } from "memory-store/repo-map";
import { acquireSlot, type SlotLease, type SlotOwner } from "../pool/pi-slots.ts";
import { lookReadingFolders } from "../pool/reading-folders.ts";
import { createWave } from "../wave/wave-store.ts";
import { declaration as waveDeclaration } from "../wave/wave-test-kit.ts";
import { recordAgentLaunch, type AgentCaller } from "./agent-runs.ts";
import { reportScout, startIdleScouts } from "./scout-test-kit.ts";
import type { SubagentTaskParams, SubagentType } from "./subagents.ts";
import { signalRunner } from "../base/spawn.ts";
import { writeTask } from "../task/tasks.ts";
import { saveDeadTaskWork } from "../task/prepare-branch.ts";
import { useFakePiModels, useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";
import { busyUntilAborted, callServerTool, fakePiPrompt, toolCall } from "../../../harness-bridge/test/support/fakePi.ts";

// Registered before the fixture's hooks, so it runs while the case's agent dir is still set: every scout of the case ends.
afterEach(async () => {
  for (const dir of await scoutDirs()) await cancelScout(dir);
});
const agents = useInProcessAgents();
useCoreFixture();
let startRealScouts = () => {};
const useIdleScouts = () => (startRealScouts = startIdleScouts());
afterEach(() => startRealScouts());

/** The map's store of `makeRepo()`. */
const MAP_STORE = "repo";
const PLAN = "repo/one";
const OTHER_PLAN = "repo/two";
const WRITES = ["src"];

/** From now on the scouts of `repo` that run are threads of the fake Pi engine. */
function runScoutsAsThreads(repo: string): void {
  agents.isolated();
  useFakePiModels(repo);
}

/** A concern whose thread scout writes the overviews of `directories`, then reports. */
function writingConcern(...directories: string[]): string {
  const writes = directories.map((directory) => callServerTool("factory", "map_write", { directory, summary: `OVERVIEW ${directory}`, description: `OVERVIEW ${directory}` }));
  return fakePiPrompt(writes.join(""), callServerTool("factory", "submit_report", { report: "RESULT\nwritten" }));
}

/** A concern whose thread scout makes one tool call and stays in its turn until it is cancelled. */
const heldConcern = () => fakePiPrompt(toolCall({ name: "bash", input: { command: "ls" }, output: "" }), busyUntilAborted());

/** A pi-slot of `repo` at its HEAD, leased by `owner` for this test process. */
async function leaseSlot(repo: string, owner: SlotOwner): Promise<SlotLease> {
  const lease = await acquireSlot({ repo, checkout: { commit: git(repo, "rev-parse", "HEAD") }, owner, stop: () => false, saveDeadHolderWork: saveDeadTaskWork });
  if (lease === null) throw new Error("the pi-slot was not leased");
  return lease;
}

async function scouts(): Promise<ScoutView[]> {
  return Promise.all((await scoutDirs()).map((dir) => scoutView(dir)));
}

describe("scouts.start", () => {
  test("a waited scout returns its report, run on the small model", async () => {
    useIdleScouts();
    const repo = makeRepo();
    await callAction("repos.add", { repo });
    commitSettings(repo, { models: { small: "a/b" } });
    const waited = start({ type: "scout", task: "how a.txt is made", params: { questions: ["who writes it?"], writes: ["src"], wait: true } }, repo, "session-1");
    await until(async () => (await scoutDirs()).length === 1);
    await reportScout((await scoutDirs())[0], "KEY FACTS\n- a.txt:1 holds a");
    const result = await waited;
    expect(result.timedOut).toBe(false);
    expect(result.scout).toMatchObject({ state: "done", caller: { kind: "session", id: "session-1" }, concern: "how a.txt is made", questions: ["who writes it?"], mapStore: MAP_STORE, agent: { tier: "small", model: "a/b", thinking: null } });
    expect(result.scout.report).toContain("KEY FACTS\n- a.txt:1 holds a");
  });
  test("the scout's view records the tier picked and the model it resolved to", async () => {
    useIdleScouts();
    const repo = makeRepo();
    await callAction("repos.add", { repo });
    commitSettings(repo, { models: { mini: "c/d" } });
    const waveId = ID_1;
    await createWave(waveDeclaration(waveId, { repo, plan: null, base: git(repo, "rev-parse", "main"), origin: null, overrides: { roles: { scout: "big" }, models: { big: "a/b" } } }));
    const cases: [string, Record<string, unknown>, string | undefined, AgentLaunch][] = [
      ["the supervisor asks for mini", { tier: "mini" }, undefined, { tier: "mini", model: "c/d", thinking: null }],
      ["a wave's orchestrator asks for none: the overrides' scout tier", {}, waveId, { tier: "big", model: "a/b", thinking: null }],
    ];
    for (const [, extra, orchestratedWave, expected] of cases) {
      const lease = orchestratedWave === undefined ? undefined : await leaseSlot(repo, { kind: "wave", id: orchestratedWave });
      try {
        const cwd = lease?.slot.dir ?? repo;
        const result = (await callAction("scouts.start", { type: "scout", task: `c ${expected.tier}`, params: { writes: ["src"] }, ...extra }, { cwd, origin: "session-1" })) as { scout: ScoutView };
        expect(result.scout.agent).toEqual(expected);
      } finally {
        await lease?.release();
      }
    }
  });

  test("a scout stores the length it is given, normal by default; an unknown length is refused", async () => {
    useIdleScouts();
    const repo = makeRepo();
    const start = (task: string, params: Record<string, unknown>) => callAction("scouts.start", { type: "scout", task, params }, { cwd: repo, origin: "session-1" }) as Promise<{ scout: ScoutView }>;
    expect((await start("a", {})).scout.length).toBe("normal");
    expect((await start("b", { length: "brief" })).scout.length).toBe("brief");
    expect((await start("c", { length: "full" })).scout.length).toBe("full");
    await expect(start("d", { length: "huge" })).rejects.toMatchObject({ code: "invalid" });
  });

  test.each<[string, object, string, string[]]>([
    ["an unknown type", { type: "painter", task: "a" }, "invalid", ["type", "scout", "explainer"]],
    ["no type", { task: "a" }, "invalid", ["type"]],
    ["an empty task", { type: "scout", task: " " }, "invalid", ["task"]],
    ["no task", { type: "scout" }, "invalid", ["task"]],
    ["a parameter of another type", { type: "explainer", task: "a", params: { length: "brief" } }, "invalid", ["params.length", "questions, wait, repo"]],
    ["a parameter of no type", { type: "scout", task: "a", params: { depth: 1 } }, "invalid", ["params.depth", "questions, length, form, writes, wait, repo"]],
    ["a blank form", { type: "scout", task: "a", params: { form: "  \n " } }, "invalid", ["params.form"]],
    ["an unknown length", { type: "scout", task: "a", params: { length: "huge" } }, "invalid", ["params.length", "brief", "normal", "full"]],
    ["questions that are no list", { type: "scout", task: "a", params: { questions: "why?" } }, "invalid", ["params.questions", "array"]],
    ["params that are no object", { type: "scout", task: "a", params: "brief" }, "invalid", ["params", "object"]],
    ["an unknown tier", { type: "scout", task: "a", tier: "huge" }, "invalid", ["tier", "mini", "small", "big"]],
    ["a tier for an explainer", { type: "explainer", task: "a", tier: "mini" }, "refused", ["tier"]],
    ["the parameters of older releases", { concern: "a", writes: ["src"] }, "invalid", ["concern", "type, task, tier, params"]],
  ])("%s is refused, the message naming what is wrong and what is accepted", async (_name, call, code, named) => {
    const error = await start(call, makeRepo(), "session-1").then(() => null, (caught: FactoryError) => caught);
    expect(error).toMatchObject({ code });
    for (const part of named) expect(error!.message).toContain(part);
    expect(await scoutDirs()).toEqual([]);
  });

  test("a tier given by a factory agent is refused, the message naming it", async () => {
    const repo = makeRepo();
    const lease = await leaseSlot(repo, { kind: "wave", id: ID_1 });
    try {
      await expect(start({ type: "scout", task: "a", tier: "mini" }, lease.slot.dir)).rejects.toMatchObject({ code: "refused", message: expect.stringContaining("tier") });
    } finally {
      await lease.release();
    }
  });

  test("only the supervisor picks a scout's tier, mini, small or big; a factory agent's scout runs on the scout role's", () => {
    const cases: [AgentCaller["kind"], unknown, Tier | undefined | null][] = [
      ["session", undefined, undefined],
      ["session", "mini", "mini"],
      ["session", "small", "small"],
      ["session", "big", "big"],
      ["session", "huge", null],
      ["task", undefined, undefined],
      ["task", "mini", null],
      ["wave", "mini", null],
      ["plan", "small", null],
    ];
    for (const [caller, tier, picked] of cases) {
      if (picked === null) expect(() => scoutTier(caller, tier, "scout")).toThrow(FactoryError);
      else expect(scoutTier(caller, tier, "scout")).toBe(picked);
    }
  });

  test("an explainer runs on the repository's tier for that role, big by default, and joins no plain scout", async () => {
    useIdleScouts();
    const repo = makeRepo();
    await callAction("repos.add", { repo });
    commitSettings(repo, { models: { big: "a/b", huge: "c/d" } });
    const startAs = (task: string, extra: Record<string, unknown>) => start({ type: "scout", task, ...extra }, repo, "session-1");

    const plain = await startAs("one concern", {});
    const explainer = await startAs("one concern", { type: "explainer" });
    expect(explainer.joined).toBe(false);
    expect(explainer.scout.id).not.toBe(plain.scout.id);
    expect(explainer.scout).toMatchObject({ role: "explainer", agent: { tier: "big", model: "a/b" } });
    expect((await startAs("one concern", { type: "explainer" })).joined).toBe(true);
    await expect(startAs("other", { type: "explainer", tier: "mini" })).rejects.toMatchObject({ code: "refused" });

    commitSettings(repo, { models: { huge: "c/d" }, roles: { explainer: "huge" } });
    expect((await startAs("another concern", { type: "explainer" })).scout.agent).toMatchObject({ tier: "huge", model: "c/d" });
  });

  test("an unknown answer is refused and starts nothing; a running scout is joined only with the same answer", async () => {
    useIdleScouts();
    const repo = makeRepo();
    const startWith = (answer?: string) => start({ type: "scout", task: "one concern", answer }, repo, "session-1");

    await expect(startWith("no_such_contract")).rejects.toMatchObject({ code: "invalid", message: expect.stringContaining("no_such_contract") });
    expect(await scoutDirs()).toEqual([]);

    const named = await startWith("code_findings");
    expect((await startWith("code_findings")).joined).toBe(true);
    const others = [await startWith("architect_done"), await startWith()];
    expect(others.map(({ joined }) => joined)).toEqual([false, false]);
    expect(new Set([named, ...others].map(({ scout }) => scout.id)).size).toBe(3);
  });

  test("a running scout is joined only with the same report form", async () => {
    useIdleScouts();
    const repo = makeRepo();
    const startWith = (form?: string) => start({ type: "scout", task: "one concern", params: { form } }, repo, "session-1");

    const formed = await startWith("one word");
    expect((await startWith("one word")).joined).toBe(true);
    const others = [await startWith("a list"), await startWith()];
    expect(others.map(({ joined }) => joined)).toEqual([false, false]);
    expect(new Set([formed, ...others].map(({ scout }) => scout.id)).size).toBe(3);
  });

  test("a scout sees its caller's folder as it is and changes nothing but the overviews of its writes", async () => {
    const repo = makeRepo();
    runScoutsAsThreads(repo);
    // The overview it must not write is of a directory that exists.
    mkdirSync(join(repo, "src"));
    writeFileSync(join(repo, "src", "b.txt"), "b\n");
    git(repo, "add", "src");
    git(repo, "commit", "--quiet", "-m", "src");
    writeFileSync(join(repo, "staged.txt"), "staged\n");
    git(repo, "add", "staged.txt");
    writeFileSync(join(repo, "a.txt"), "a changed\n");
    writeFileSync(join(repo, "new.txt"), "new\n");
    const callerState = () => ({ head: git(repo, "rev-parse", "HEAD"), branch: git(repo, "branch", "--show-current"), status: git(repo, "status", "--porcelain"), staged: git(repo, "diff", "--cached") });
    const before = callerState();
    const { scout } = (await callAction("scouts.start", { type: "scout", task: writingConcern(".", "src"), params: { writes: ["./"], wait: true } }, { cwd: repo, origin: "s" })) as { scout: ScoutView };
    const [dir] = await scoutDirs();
    const { commit } = (await readScout(dir)).declaration;
    const { directories } = await readDirectories(repo, { store: MAP_STORE, commit });
    expect(directories.find((directory) => directory.path === "")?.overview).toMatchObject({ parts: { summary: "OVERVIEW .", description: "OVERVIEW ." }, author: { role: "scout", id: scout.id }, stale: [] });
    expect(scout.writes).toEqual([""]);
    expect(scout.written).toEqual([""]);
    // The released reading folder still holds what the scout saw.
    const [{ slot }] = (await lookReadingFolders()).slots;
    expect(["a.txt", "new.txt"].map((file) => readFileSync(join(slot.dir, file), "utf8"))).toEqual(["a changed\n", "new\n"]);
    expect(git(repo, "ls-tree", "--name-only", commit).split("\n")).toEqual(["a.txt", "factory.yaml", "src", "staged.txt"]);
    expect(git(repo, "show", `${commit}:a.txt`)).toBe("a changed");
    expect(callerState()).toEqual(before);
    await until(() => git(repo, "for-each-ref", "refs/factory/scouts") === "");
  });

  /** Commits `src/a.ts` in `folder`, then changes its header, stages a new file and leaves another one untracked. */
  function changeSource(folder: string): void {
    mkdirSync(join(folder, "src"));
    writeFileSync(join(folder, "src/a.ts"), "/** Old header. */\n");
    git(folder, "add", "-A");
    git(folder, "commit", "-qm", "src");
    writeFileSync(join(folder, "src/a.ts"), "/** New header. */\n");
    writeFileSync(join(folder, "src/staged.ts"), "/** Staged file. */\n");
    git(folder, "add", "src/staged.ts");
    writeFileSync(join(folder, "src/untracked.ts"), "/** Untracked file. */\n");
  }

  test("an overview a session's scout writes is not stale in the working tree with a header change, a staged and an untracked file", async () => {
    const repo = makeRepo();
    runScoutsAsThreads(repo);
    changeSource(repo);
    await start({ type: "scout", task: writingConcern("src"), params: { writes: ["src"], wait: true } }, repo, "s");
    const { directories } = await readDirectories(repo, { store: MAP_STORE });
    expect(directories.find(({ path }) => path === "src")?.overview).toMatchObject({ stale: [] });
  });

  test("a session's scout works at a commit that lists a file deleted only on disk, not one removed with git rm", async () => {
    useIdleScouts();
    const repo = makeRepo();
    writeFileSync(join(repo, "deleted.txt"), "d\n");
    writeFileSync(join(repo, "removed.txt"), "r\n");
    git(repo, "add", "-A");
    git(repo, "commit", "-qm", "two files");
    rmSync(join(repo, "deleted.txt"));
    git(repo, "rm", "--quiet", "removed.txt");
    await start({ type: "scout", task: "a", params: { writes: ["src"] } }, repo, "s");
    const { commit } = (await readScout((await scoutDirs())[0])).declaration;
    expect(git(repo, "ls-tree", "--name-only", commit).split("\n")).toEqual(["a.txt", "deleted.txt", "factory.yaml"]);
  });

  test("a scout sent for a named commit explores that commit, whatever the folder holds", async () => {
    const repo = makeRepo();
    runScoutsAsThreads(repo);
    const named = git(repo, "rev-parse", "HEAD");
    writeFileSync(join(repo, "a.txt"), "a later\n");
    git(repo, "commit", "-qam", "later");
    writeFileSync(join(repo, "new.txt"), "new\n");
    const { dir } = await sendScout({ type: "scout", task: writingConcern("."), params: { writes: ["."] }, caller: { kind: "wave", id: ID_1 }, plan: null, repo, waveOverrides: null, dir: repo, commit: named });
    await until(async () => (await readScout(dir)).fold.state === "done", 30_000);

    expect((await readScout(dir)).declaration.commit).toBe(named);
    const [{ slot }] = (await lookReadingFolders()).slots;
    expect(readFileSync(join(slot.dir, "a.txt"), "utf8")).toBe("a\n");
    expect(existsSync(join(slot.dir, "new.txt"))).toBe(false);
  }, 40_000);

  test("an overview a task's scout writes is not stale at the full snapshot of the task's folder, its untracked file included", async () => {
    const repo = makeRepo();
    runScoutsAsThreads(repo);
    await writeTask(fakeRecord(ID_1, repo));
    const lease = await leaseSlot(repo, { kind: "task", id: ID_1 });
    try {
      const folder = lease.slot.dir;
      changeSource(folder);
      await start({ type: "scout", task: writingConcern("src"), params: { writes: ["src"], wait: true } }, folder);
      const commit = await snapshotCommit(runCommand, folder, "the task's own check");
      const { directories } = await readDirectories(folder, { store: MAP_STORE, commit });
      expect(directories.find((directory) => directory.path === "src")?.overview).toMatchObject({ stale: [] });
    } finally {
      await lease.release();
    }
  });

  test("a fifth scout of a caller queues until one of the four ends", async () => {
    const repo = makeRepo();
    runScoutsAsThreads(repo);
    const startOfS = (task: string) => start({ type: "scout", task, params: { writes: WRITES } }, repo, "s");
    // The queue counts records and locks: idle scouts take the four places.
    useIdleScouts();
    for (let n = 0; n < 4; n += 1) await recordScoutState(await dirOf((await startOfS(`c${n}`)).scout.id), "running");
    startRealScouts();
    await startOfS("c4");
    // Another caller's scout does not wait for this one's: it runs while the fifth of "s", started before it, queues.
    const otherConcern = heldConcern();
    await callAction("scouts.start", { type: "scout", task: otherConcern, params: { writes: WRITES } }, { cwd: repo, origin: "t" });
    await until(async () => (await scouts()).find((scout) => scout.concern === otherConcern)?.state === "running");
    const all = (await scouts()).filter((scout) => scout.concern !== otherConcern);
    expect(all.map((scout) => scout.state).sort()).toEqual(["queued", "running", "running", "running", "running"]);
    const running = all.find((scout) => scout.state === "running") as ScoutView;
    const dir = (await scoutDirs({ kind: "session", id: "s" })).find((path) => path.endsWith(running.id)) as string;
    await cancelScout(dir);
    const queued = all.find((scout) => scout.state === "queued") as ScoutView;
    await until(async () => ((await callAction("scouts.get", { id: queued.id })) as { scout: ScoutView }).scout.state === "running");
  });

});

describe("scouting cost", () => {
  test("a killed scout's cost stays in its task's sum, and cancelling the task's scouts ends them", async () => {
    const repo = makeRepo();
    runScoutsAsThreads(repo);
    const record = { ...fakeRecord(ID_1, repo), plan: PLAN };
    await writeTask(record);
    const folder = (await leaseSlot(repo, { kind: "task", id: record.id })).slot.dir;
    writeSession(record, [{ type: "message", message: { role: "assistant", content: [], usage: { input: 1, output: 1, cost: { total: 1 } } } }]);
    const { scout } = (await callAction("scouts.start", { type: "scout", task: heldConcern(), params: { writes: WRITES } }, { cwd: folder })) as { scout: ScoutView };
    expect(scout.caller).toEqual({ kind: "task", id: ID_1 });
    expect(scout).toMatchObject({ mapStore: MAP_STORE, plan: PLAN });
    const [dir] = await scoutDirs({ kind: "task", id: ID_1 });
    // The fake model has no price: its tokens show what the scout used.
    await until(async () => ((await scoutView(dir)).usage?.output ?? 0) > 0);
    const scoutOutput = (await scoutView(dir)).usage!.output;
    signalRunner(Number(readFileSync(scoutLockPath(dir), "utf8").split(" ")[0]), "SIGKILL");
    await until(async () => ((await callAction("scouts.get", { id: scout.id })) as { scout: ScoutView }).scout.interrupted);
    const task = (await callAction("tasks.get", { id: ID_1 })) as TaskView;
    expect(task.usage?.output).toBe(1 + scoutOutput);

    const second = ((await callAction("scouts.start", { type: "scout", task: heldConcern(), params: { writes: WRITES } }, { cwd: folder })) as { scout: ScoutView }).scout;
    await until(async () => ((await callAction("scouts.get", { id: second.id })) as { scout: ScoutView }).scout.state === "running");
    await cancelScouts({ kind: "task", id: ID_1 });
    const cancelled = ((await callAction("scouts.get", { id: second.id })) as { scout: ScoutView }).scout;
    expect(cancelled).toMatchObject({ state: "cancelled", running: false });
  });
});

type StartAnswer = { scout: ScoutView; timedOut: boolean; joined: boolean };

/** A task of each plan, each in a pi-slot of one repository: the slots' folders. */
async function tasksOfPlans(repo: string, plans: string[]): Promise<string[]> {
  const folders: string[] = [];
  for (const [index, plan] of plans.entries()) {
    const record = { ...fakeRecord([ID_1, ID_2][index], repo), plan };
    await writeTask(record);
    folders.push((await leaseSlot(repo, { kind: "task", id: record.id })).slot.dir);
  }
  return folders;
}

const start = async (params: object, cwd: string, origin?: string) => (await callAction("scouts.start", params, { cwd, origin })) as StartAnswer;
const dirOf = async (id: string) => (await scoutDirs()).find((dir) => dir.endsWith(id)) as string;

describe("shared scouts of a repository", () => {
  test("a running scout's concern is joined by every caller of its repository, not by another repository's", async () => {
    useIdleScouts();
    const repo = makeRepo();
    const [first, second] = await tasksOfPlans(repo, [PLAN, OTHER_PLAN]);
    const own = await start({ type: "scout", task: "How  the map\nis written", params: { questions: ["where?"], writes: ["src"] } }, first);
    expect(own.joined).toBe(false);
    await recordScoutState(await dirOf(own.scout.id), "running");

    const joined = await start({ type: "scout", task: "how the map is written", params: { questions: ["when?"], writes: ["map/a/c"] } }, second);
    expect(joined).toMatchObject({ joined: true, scout: { id: own.scout.id, caller: { kind: "task", id: ID_1 }, questions: ["where?"], writes: ["src"] } });
    const session = await start({ type: "scout", task: "how the map is written", params: { writes: WRITES } }, repo, "session-1");
    expect(session).toMatchObject({ joined: true, scout: { id: own.scout.id } });
    expect(await scoutDirs()).toHaveLength(1);

    const elsewhere = await start({ type: "scout", task: "how the map is written", params: { writes: WRITES } }, makeRepo(true, "other"), "session-1");
    expect(elsewhere.joined).toBe(false);
    expect(elsewhere.scout.mapStore).toBe("other");
  });

  test("planScouts lists the plan's scouts oldest first, with their state and report", async () => {
    useIdleScouts();
    const repo = makeRepo();
    const [first, second] = await tasksOfPlans(repo, [PLAN, OTHER_PLAN]);
    const reported = await start({ type: "scout", task: "a", params: { questions: ["q1"], writes: WRITES } }, first);
    await reportScout(await dirOf(reported.scout.id), "RESULT");
    const held = await start({ type: "scout", task: "b", params: { questions: ["q2"], writes: WRITES } }, first);
    await recordScoutState(await dirOf(held.scout.id), "running");
    await start({ type: "scout", task: "c", params: { writes: WRITES } }, second);
    await start({ type: "scout", task: "d", params: { writes: WRITES } }, repo, "session-1");

    const listed = await planScouts(PLAN);
    expect(listed).toMatchObject([
      { id: reported.scout.id, caller: { kind: "task", id: ID_1 }, concern: "a", questions: ["q1"], state: "done" },
      { id: held.scout.id, caller: { kind: "task", id: ID_1 }, concern: "b", questions: ["q2"], state: "running", reportPath: null },
    ]);
    expect(listed[0].reportPath).not.toBeNull();
  });

  test("scouts.start with cwd inside a leased pi-slot is a scout of the slot's owner", async () => {
    useIdleScouts();
    const repo = makeRepo();
    await writeTask({ ...fakeRecord(ID_2, repo), plan: PLAN, wave: "W2" });
    const owners: SlotOwner[] = [{ kind: "wave", id: ID_1 }, { kind: "plan", id: OTHER_PLAN }, { kind: "task", id: ID_2 }];
    const leases: SlotLease[] = [];
    try {
      for (const owner of owners) leases.push(await leaseSlot(repo, owner));
      const callers = [];
      for (const [index, lease] of leases.entries()) {
        const cwd = index === 0 ? join(lease.slot.dir, "sub") : lease.slot.dir;
        mkdirSync(cwd, { recursive: true });
        const { scout } = (await callAction("scouts.start", { type: "scout", task: `owner ${index}`, params: { writes: WRITES } }, { cwd, origin: "session-1" })) as { scout: ScoutView };
        callers.push({ caller: scout.caller, plan: scout.plan });
      }
      expect(callers).toEqual([
        { caller: { kind: "wave", id: ID_1 }, plan: null },
        { caller: { kind: "plan", id: OTHER_PLAN }, plan: OTHER_PLAN },
        { caller: { kind: "task", id: ID_2 }, plan: PLAN },
      ]);
    } finally {
      for (const lease of leases) await lease.release();
    }
  });
});

describe("scout records", () => {
  const declaration = (changes: Partial<ScoutDeclaration>): ScoutDeclaration => ({
    id: crypto.randomUUID(),
    role: "scout",
    caller: { kind: "session", id: null },
    repo: "/r",
    cwd: "/r/w",
    concern: "how a works",
    params: { questions: [], writes: ["src"], length: "normal" },
    mapStore: "map",
    answerContract: null,
    plan: null,
    commit: "c",
    agent: { tier: "small", model: "a/b", thinking: null },
    createdAt: "2026-01-01T00:00:00.000Z",
    ...changes,
  });

  test.each([
    ["nulls", declaration({})],
    ["set values", declaration({ caller: { kind: "plan", id: "repo/one" }, plan: "repo/one", agent: { tier: "big", model: "p/m", thinking: null }, params: { questions: ["why?", "how?"], writes: ["src", "src/pi"], length: "full" } })],
    ["a report form", declaration({ params: { questions: [], writes: [], length: "normal", form: "one word:\nyes or no" } })],
  ])("a declaration with %s reads back the same, queued", async (_name, written) => {
    const dir = scoutDir(written.caller, written.id);
    await writeScoutDeclaration(dir, written);
    const { declaration: read, fold } = await readScout(dir);
    expect(read).toEqual(written);
    expect(fold.state).toBe("queued");
  });
  test("a done scout whose report cannot be read says so and names the file", async () => {
    const written = declaration({});
    const dir = scoutDir(written.caller, written.id);
    await writeScoutDeclaration(dir, written);
    mkdirSync(join(dir, "report.md"));
    await recordScoutState(dir, "done");

    expect(await scoutView(dir)).toMatchObject({ state: "done", report: null, reportPath: join(dir, "report.md"), error: expect.stringContaining("report cannot be read") });
  });

  test("a declaration stored without a role reads as scout", async () => {
    const written = declaration({});
    const dir = scoutDir(written.caller, written.id);
    await writeScoutDeclaration(dir, written);
    const path = join(dir, "scout.jsonl");
    writeFileSync(path, readFileSync(path, "utf8").replace('"role":"scout",', ""));

    expect(readFileSync(path, "utf8")).not.toContain('"role"');
    expect((await readScout(dir)).declaration.role).toBe("scout");
  });

  test("a declaration stored without an answer reads as one without", async () => {
    const written = declaration({});
    const dir = scoutDir(written.caller, written.id);
    await writeScoutDeclaration(dir, written);
    const path = join(dir, "scout.jsonl");
    writeFileSync(path, readFileSync(path, "utf8").replace('"answer_contract":null,', ""));

    expect(readFileSync(path, "utf8")).not.toContain("answer_contract");
    expect((await readScout(dir)).declaration.answerContract).toBeNull();
  });

  test.each<[SubagentType, SubagentTaskParams]>([
    ["scout", { questions: ["why?", "how?"], writes: ["src"], length: "brief" }],
    ["explainer", { questions: ["why?"] }],
    ["scout", {}],
  ])("a record with the columns of older releases gives the view of one with params: %s %j", async (role, params) => {
    const written = { ...declaration({ role }), params };
    const dir = scoutDir(written.caller, written.id);
    await writeScoutDeclaration(dir, written);
    const view = await scoutView(dir);
    expect(view).toMatchObject({ role, questions: [], writes: [], length: "normal", ...params });

    const path = join(dir, "scout.jsonl");
    const line = JSON.parse(readFileSync(path, "utf8"));
    const { params: _params, ...columns } = line.data;
    const olderColumns = { ...columns, questions: [], writes: [], length: "normal", ...params };
    writeFileSync(path, `${JSON.stringify({ ...line, data: olderColumns })}\n`);
    expect(await scoutView(dir)).toEqual(view);
  });

  test("planScouts names only the plan's scouts, one without a runner as interrupted, a report path only for a done scout with a report", async () => {
    const store = async (minute: number, changes: Partial<ScoutDeclaration>) => {
      const stored = declaration({ plan: PLAN, createdAt: `2026-01-01T00:0${minute}:00.000Z`, ...changes });
      const dir = scoutDir(stored.caller, stored.id);
      await writeScoutDeclaration(dir, stored);
      await recordScoutState(dir, "running");
      return { id: stored.id, dir, reportPath: join(dir, "report.md") };
    };
    const interrupted = await store(4, {});
    const failed = await store(3, {});
    const unreported = await store(2, {});
    const reported = await store(1, { caller: { kind: "plan", id: PLAN } });
    const elsewhere = [await store(0, { plan: OTHER_PLAN }), await store(0, { plan: null })];
    for (const { reportPath } of [interrupted, failed, reported, ...elsewhere]) writeFileSync(reportPath, "found\n");
    await recordScoutState(failed.dir, "failed", "broke");
    for (const { dir } of [unreported, reported]) await recordScoutState(dir, "done");

    const listed = await planScouts(PLAN);
    expect(listed.map(({ id, state, reportPath }) => ({ id, state, reportPath }))).toEqual([
      { id: reported.id, state: "done", reportPath: reported.reportPath },
      { id: unreported.id, state: "done", reportPath: null },
      { id: failed.id, state: "failed", reportPath: null },
      { id: interrupted.id, state: "interrupted", reportPath: null },
    ]);
  });

  test("a runner's late done keeps a cancel, its usage is recorded", async () => {
    const written = declaration({});
    const dir = scoutDir(written.caller, written.id);
    await writeScoutDeclaration(dir, written);
    await recordScoutState(dir, "running");
    const { runningSince } = await scoutView(dir);
    await recordScoutState(dir, "cancelled");
    const { endedAt } = await scoutView(dir);
    await recordScoutState(dir, "done");
    const call = { type: "message", message: { role: "assistant", content: [], usage: { input: 3, output: 2, cacheRead: 1, cacheWrite: 0, cost: { total: 0.5 } } } };
    mkdirSync(join(dir, "session"), { recursive: true });
    writeFileSync(join(dir, "session", "0_scout.jsonl"), `${JSON.stringify(call)}\n`);
    await recordAgentLaunch({ handle: `scout:${written.id}`, role: "scout", caller: written.caller, session: { dir: join(dir, "session"), id: "scout" }, at: written.createdAt });

    const view = await scoutView(dir);
    expect(view.state).toBe("cancelled");
    expect(endedAt).not.toBeNull();
    expect([view.endedAt, view.runningSince]).toEqual([endedAt, runningSince]);
    expect(runningSince).not.toBeNull();
    expect(view.usage).toEqual({ input: 3, output: 2, cacheRead: 1, cacheWrite: 0, cost: 0.5 });
  });
});

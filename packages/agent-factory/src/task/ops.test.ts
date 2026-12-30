/**
 * The task operations of `ops.ts` over a fake `OpsDeps`: each expected failure is `{ ok: false }`, each operation has
 * one success. Commands that need git run real git in throwaway repos in a temp dir. The task's signal is tested through
 * the task session of a Pi process (`pi/task-session.ts`) with a fake `pi` that writes the session file as Pi does.
 */
import { afterAll, beforeEach, describe, expect, test } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, renameSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { readDirectories, writeOverview } from "memory-store/repo-map";
import { snapshotCommit } from "../base/git.ts";
import { loadTaskFiles } from "../base/config.ts";
import { landHooksDir, type LandHook } from "./land-hook.ts";
import { applyReviewed, askSupervisor, cancelTask, endRound, finishMerge, openRun, newTaskSession, pipelineSteps, record, resumeAnswered, resumeTask, routeMessage, startTask, type CoderMessage, type OpsDeps } from "./ops.ts";
import { CommandRunner, runCommand, timedOut } from "../base/run.ts";
import { runRound } from "./pipeline.ts";
import { readAgentContexts, recordContext } from "../agents/agent-contexts.ts";
import { createTaskSession } from "../pi/task-session.ts";
import { taskChangedPath, writeTask, type TaskRecord } from "./tasks.ts";
import { readLandedCommit } from "../base/landed-commits.ts";
import { assignAgentValues, copyRepoTemplate, git, GIT_ENV, restoreEnv, until } from "../base/base-test-kit.ts";
import { TASK_AGENTS } from "./core-test-kit.ts";
import { readScout, scoutDir, writeScoutDeclaration } from "../agents/scouts.ts";
import type { Settings, State } from "../answers.ts";
import { type Task } from "./state.ts";
import type { TaskAgents } from "../answers.ts";
import type { Reads } from "agent-definitions/contracts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { useInProcessPools } from "../wave/in-process-agents-test-kit.ts";
import { readMapUse } from "../agents/map-use.ts";
import { readToolFailures } from "../agents/tool-failures.ts";

const savedEnv = { ...process.env };
afterAll(() => restoreEnv(savedEnv));
Object.assign(process.env, GIT_ENV);

const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-ops-test-")));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

const settings: Settings = { branch: "main", maxRounds: 3 };
const payload = (overrides: Partial<Settings> = {}, agents: TaskAgents = TASK_AGENTS, reads?: Reads) =>
  JSON.stringify({ request: "Add task.txt", title: "Add task file", settings: { ...settings, ...overrides }, agents, reads });

let counter = 0;
/** The running case's plain folder. */
let dir: string;
/** The running case's repo, in the cases that make one (`createRepo`). */
let repo: string;

beforeEach(() => {
  counter += 1;
  dir = join(scratch, `dir-${counter}`);
  mkdirSync(dir);
});

/** Makes `repo`: on `main`, with one commit holding `factory.yaml`. */
function createRepo(): void {
  repo = join(scratch, `repo-${counter}`);
  copyRepoTemplate(repo, "ops.test.ts", (template) => {
    writeFileSync(join(template, "factory.yaml"), "gates: []\n");
    git(template, "add", "-A");
    git(template, "commit", "--quiet", "-m", "base");
  });
}

function addTaskWorktree(): string {
  const worktree = join(scratch, `wt-${counter}`);
  git(repo, "worktree", "add", "--quiet", "-b", "task", worktree, "main");
  return worktree;
}

/** An `OpsDeps` in `cwd` that records what Pi would get. */
function fake(cwd: string) {
  const entries: { customType: string; data: any }[] = [];
  const userMessages: string[] = [];
  const coderMessages: { message: CoderMessage; triggerTurn: boolean }[] = [];
  const flags = { idle: true, aborts: 0, modelAvailable: true };
  const deps: OpsDeps = {
    session: newTaskSession(),
    cwd,
    appendEntry: (customType, data) => entries.push({ customType, data }),
    sendUserMessage: (text) => userMessages.push(text),
    sendMessage: (message, { triggerTurn }) => coderMessages.push({ message, triggerTurn }),
    setStatus: () => undefined,
    isIdle: () => flags.idle,
    abort: () => {
      flags.aborts += 1;
    },
    setModel: async () => flags.modelAvailable,
    hasPendingMessages: () => false,
    sessionId: () => "ops-test",
    contextSession: () => ({ dir: join(scratch, `sessions-${counter}`), id: "ops-test" }),
    taskRecord: async () => undefined,
    wave: async () => null,
    retitle: async () => undefined,
  };
  const states = () => entries.filter((entry) => entry.customType === "factory-state").map((entry) => `${entry.data.state}/${entry.data.reason}`);
  /** Puts a task in `state` into the session, as its entries would. */
  const holdTask = (state: State) => {
    const task: Task = { title: "t", request: "r", settings, agents: TASK_AGENTS, branch: "task", mainBranch: "main", baseSha: "0".repeat(40) };
    record(deps, "factory-task", task);
    record(deps, "factory-state", { state, round: 1, reason: "test" });
  };
  return { deps, entries, userMessages, coderMessages, flags, states, holdTask };
}

describe("startTask", () => {
  beforeEach(createRepo);

  test("expected failures are results and write nothing", async () => {
    const held = fake(dir);
    held.holdTask("running");
    expect(await startTask(held.deps, payload())).toMatchObject({ ok: false });
    const busy = fake(dir);
    busy.flags.idle = false;
    expect(await startTask(busy.deps, payload())).toMatchObject({ ok: false });
    const invalid = fake(dir);
    expect(await startTask(invalid.deps, "{not json")).toMatchObject({ ok: false });
    expect(await startTask(fake(dir).deps, payload())).toMatchObject({ ok: false });
    expect(await startTask(fake(repo).deps, payload())).toMatchObject({ ok: false });
    const noModel = fake(addTaskWorktree());
    noModel.flags.modelAvailable = false;
    expect(await startTask(noModel.deps, payload({}, { ...TASK_AGENTS, coder: { ...TASK_AGENTS.coder, model: "nobody/nothing" } }))).toMatchObject({ ok: false });
    expect([...busy.entries, ...invalid.entries, ...noModel.entries, ...noModel.userMessages]).toEqual([]);
    expect(noModel.deps.session.starting).toBe(false);
  });

  test("records the repo's coder role prompt and the first message as parts of the session's launch", async () => {
    mkdirSync(join(repo, ".factory", "agents"), { recursive: true });
    writeFileSync(join(repo, ".factory", "agents", "coder.md"), "ROLE PROMPT\n");
    git(repo, "add", "-A");
    git(repo, "commit", "--quiet", "-m", "coder role");
    const pi = fake(addTaskWorktree());
    const session = pi.deps.contextSession();
    await recordContext(session, { type: "launch", at: new Date().toISOString(), role: "coder", parts: [] });

    expect(await startTask(pi.deps, payload())).toEqual({ ok: true });

    const [launch] = await readAgentContexts(session);
    const rolePart = launch!.parts[0]!;
    expect(rolePart).toMatchObject({ name: "factory_role", stable: true });
    expect(rolePart.text).toContain("ROLE PROMPT");
    const firstParts = launch!.parts.slice(1);
    expect(firstParts.every((part) => !part.stable)).toBe(true);
    expect(firstParts.map((part) => part.text).join("\n\n")).toBe(pi.userMessages[0]!);
  });

  test("a coder's delivered views are recorded with its task as run; with an unreadable task record the coder still starts and the failure is reported", async () => {
    const start = async (session: string, taskRecord: OpsDeps["taskRecord"]) => {
      const worktree = join(scratch, `wt-${counter}-${session}`);
      git(repo, "worktree", "add", "--quiet", "-b", session, worktree, "main");
      const pi = fake(worktree);
      pi.deps.sessionId = () => session;
      pi.deps.taskRecord = taskRecord;
      expect(await startTask(pi.deps, payload({}, TASK_AGENTS, [{ path: "factory.yaml" }]))).toEqual({ ok: true });
      expect(pi.userMessages).toHaveLength(1);
    };
    const deliveriesOf = async (session: string) => (await readMapUse(null)).filter((use) => use.session === session);

    await start("readable", async () => ({ id: "task-1" }) as TaskRecord);
    await start("unreadable", async () => {
      throw new Error("broken task record");
    });

    const recorded = await deliveriesOf("readable");
    expect(recorded.length).toBeGreaterThan(0);
    expect(recorded).toEqual(recorded.map(() => expect.objectContaining({ kind: "delivered", role: "coder", run: "task-1" })));
    expect(await deliveriesOf("unreadable")).toEqual([]);
    expect(await readToolFailures(null)).toContainEqual(expect.objectContaining({ tool: "map-use", action: "delivered", error: "broken task record" }));
  });
});

describe("the main checkout check", () => {
  beforeEach(createRepo);

  test("reports the paths that changed since the task's start, not those dirty before it nor the worktree's own", async () => {
    writeFileSync(join(repo, "tracked.txt"), "base\n");
    git(repo, "add", "-A");
    git(repo, "commit", "--quiet", "-m", "tracked file");
    const worktree = addTaskWorktree();
    writeFileSync(join(repo, "factory.yaml"), "gates: []\n# edited by the user\n");
    writeFileSync(join(repo, "user-notes.txt"), "untracked before\n");
    const pi = fake(worktree);
    expect(await startTask(pi.deps, payload())).toEqual({ ok: true });
    const steps = pipelineSteps(pi.deps, pi.deps.session.snapshot!.task, await pi.deps.session.files!, false);
    expect(await steps.mainCheckoutChanges()).toEqual([]);

    writeFileSync(join(worktree, "task.txt"), "work\n");
    writeFileSync(join(repo, "tracked.txt"), "misplaced work\n");
    writeFileSync(join(repo, "misplaced.txt"), "misplaced work\n");

    expect((await steps.mainCheckoutChanges()).sort()).toEqual(["misplaced.txt", "tracked.txt"]);
  });
});

describe("the header check", () => {
  beforeEach(createRepo);

  test("stores and logs the overview of a renamed folder also after the task had its header round", async () => {
    mkdirSync(join(repo, "src"));
    writeFileSync(join(repo, "src", "a.ts"), "/** A. */\nexport const a = 1;\n");
    git(repo, "add", "src");
    git(repo, "commit", "--quiet", "-m", "sources");
    const store = basename(repo);
    await writeOverview({ store, repositoryDir: repo, directory: "src", base: null, author: { role: "coder", id: "earlier" }, parts: { summary: "The sources." } });
    const worktree = addTaskWorktree();
    renameSync(join(worktree, "src"), join(worktree, "moved"));
    const pi = fake(worktree);
    pi.deps.sessionId = () => "header-check";
    pi.deps.taskRecord = async () => ({ id: "task-1", plan: null }) as TaskRecord;
    pi.holdTask("running");
    record(pi.deps, "factory-round", { round: 2, trigger: "map" });

    const steps = pipelineSteps(pi.deps, pi.deps.session.snapshot!.task, await loadTaskFiles(runCommand, repo, "main"), false);
    expect(await steps.headerlessFiles(["moved/a.ts"])).toEqual([]);

    const commit = await snapshotCommit(runCommand, worktree, "after the check");
    const { directories } = await readDirectories(worktree, { store, commit });
    const moved = directories.find((directory) => directory.path === "moved")?.overview;
    expect(moved).toBeDefined();
    expect(moved?.carriedFrom).toBeUndefined();
    const logged = (await readMapUse(null)).filter((use) => use.session === "header-check");
    expect(logged).toEqual([expect.objectContaining({ kind: "write", directory: "moved", outcome: "confirm" })]);
  });
});

describe("an invalid factory.yaml", () => {
  beforeEach(createRepo);

  test("a run does not open on defaults: the task blocks as infra", async () => {
    writeFileSync(join(repo, "factory.yaml"), "task_gate: []\n");
    git(repo, "commit", "--quiet", "-am", "typo");
    const worktree = addTaskWorktree();
    const pi = fake(worktree);
    pi.holdTask("blocked");
    const opening = await openRun(pi.deps, pi.deps.session.snapshot!);
    expect(opening.failed).toStartWith("infra:");
  });
});

describe("the merge step", () => {
  beforeEach(createRepo);

  test("a merge refusal (the task's wave is under review) fails the merge before anything: no commit, the target unmoved", async () => {
    const worktree = addTaskWorktree();
    const pi = fake(worktree);
    pi.holdTask("merging");
    writeFileSync(join(worktree, "task.txt"), "work\n");
    let asked = 0;
    pi.deps.wave = async () => {
      asked += 1;
      return { id: "w", mergeRefusal: "its wave is reviewing", testFiles: [], key: null, plan: null, pointIds: [], rejectedFindingIds: [] };
    };
    const main = git(repo, "rev-parse", "main");
    const files = await loadTaskFiles(new CommandRunner().run, worktree, main);
    const outcome = await pipelineSteps(pi.deps, pi.deps.session.snapshot!.task, files, false).merge(files.config);
    expect([asked, outcome]).toEqual([1, { gates: [], result: { kind: "failed", merge: { ok: false, commit: null, error: "its wave is reviewing", depsSynced: false } } }]);
    expect([git(repo, "rev-parse", "main"), git(worktree, "rev-parse", "HEAD"), git(worktree, "status", "--porcelain")]).toEqual([main, main, "?? task.txt"]);
  });

  /**
   * A repo whose gates log their list, `FACTORY_BASE` and the lines of `FACTORY_CHANGED` to a file outside it, `own` with `FACTORY_OWN_TESTS`; a task
   * with work, and `main` moved on after the task branched. Runs one round and the merge; returns what each ran, the
   * commit the task branched from, `main` before the merge and the merge's outcome.
   */
  async function gatedMerge(wave: string | null, factoryYamlExtra = "") {
    const log = join(scratch, `gates-${counter}.log`);
    const changed = `\$(tr "\\n" , < \${FACTORY_CHANGED:-/dev/null})`;
    const line = (name: string) => `  - [sh, -c, 'echo "${name} \${FACTORY_BASE:-unset} ${changed}\${FACTORY_OWN_TESTS:+ own}" >> ${log}']\n`;
    writeFileSync(join(repo, "factory.yaml"), `gates:\n${line("gates")}task_gates:\n${line("task_gates")}merge_gates:\n${line("merge_gates")}${factoryYamlExtra}`);
    git(repo, "commit", "--quiet", "-am", "logging gates");
    const branchPoint = git(repo, "rev-parse", "main");
    const worktree = addTaskWorktree();
    writeFileSync(join(repo, "other.txt"), "other\n");
    git(repo, "add", "-A");
    git(repo, "commit", "--quiet", "-m", "main moved");
    const main = git(repo, "rev-parse", "main");
    const pi = fake(worktree);
    pi.holdTask("running");
    pi.deps.wave = async () => (wave === null ? null : { id: wave, mergeRefusal: null, testFiles: [], key: null, plan: null, pointIds: [], rejectedFindingIds: [] });
    writeFileSync(join(worktree, "task.txt"), "work\n");
    const files = await loadTaskFiles(new CommandRunner().run, worktree, main);
    const steps = pipelineSteps(pi.deps, pi.deps.session.snapshot!.task, files, false);
    await runRound(pi.deps.session.snapshot!, steps);
    const ranInRound = readFileSync(log, "utf8").trim().split("\n");
    rmSync(log);
    const outcome = await steps.merge(files.config);
    return { ranInRound, ranAtMerge: readFileSync(log, "utf8").trim().split("\n"), branchPoint, main, outcome };
  }

  test.each([
    ["a wave's task", "30000000-0000-4000-8000-000000000001", " own"],
    ["a task outside a wave", null, ""],
  ])("%s: its round runs gates and its merge gates and task_gates, each with FACTORY_BASE and FACTORY_CHANGED, a wave's asked for its own tests; merge_gates not", async (_name, wave, own) => {
    const { ranInRound, ranAtMerge, branchPoint, main, outcome } = await gatedMerge(wave);
    expect(ranInRound).toEqual([`gates ${branchPoint} task.txt,`]);
    expect(outcome.result.kind).toBe("merged");
    expect(ranAtMerge).toEqual([`gates ${main} task.txt,${own}`, `task_gates ${main} task.txt,${own}`]);
    expect(outcome.gates.map((gate) => gate.phase)).toEqual(["merge_gates", "merge_gates"]);
  });

  test.each([
    ["a wave's task merges on task_gates only", "30000000-0000-4000-8000-000000000002", ["task_gates"]],
    ["a task outside a wave keeps gates at its merge", null, ["gates", "task_gates"]],
  ])("gates_at_task_merge: false, %s; its round still runs gates", async (_name, wave, mergeGates) => {
    const { ranInRound, ranAtMerge, branchPoint, main, outcome } = await gatedMerge(wave, "gates_at_task_merge: false\n");
    expect(ranInRound).toEqual([`gates ${branchPoint} task.txt,`]);
    expect(outcome.result.kind).toBe("merged");
    expect(ranAtMerge).toEqual(mergeGates.map((name) => `${name} ${main} task.txt,${wave === null ? "" : " own"}`));
  });
});

describe("hooks.after_land at a task's merge", () => {
  beforeEach(createRepo);

  /** A task with work in a repo whose `factory.yaml` has an after_land hook, merged in or outside `wave`; the declarations of its repo's hooks. */
  async function mergeWithLandHook(wave: string | null, taskRecord?: OpsDeps["taskRecord"]) {
    writeFileSync(join(repo, "factory.yaml"), 'hooks:\n  after_land:\n    - ["true"]\n');
    git(repo, "commit", "--quiet", "-am", "land hook");
    const worktree = addTaskWorktree();
    const pi = fake(worktree);
    pi.holdTask("merging");
    if (taskRecord) pi.deps.taskRecord = taskRecord;
    pi.deps.wave = async () => (wave === null ? null : { id: wave, mergeRefusal: null, testFiles: [], key: null, plan: null, pointIds: [], rejectedFindingIds: [] });
    pi.deps.session.files = loadTaskFiles(new CommandRunner().run, worktree, git(repo, "rev-parse", "main"));
    writeFileSync(join(worktree, "task.txt"), "work\n");
    await finishMerge(pi.deps, pi.deps.session.snapshot!);
    const names = existsSync(landHooksDir()) ? readdirSync(landHooksDir()) : [];
    const hooks = names
      .filter((name) => name.endsWith(".json"))
      .map((name) => ({ id: name.slice(0, -".json".length), hook: JSON.parse(readFileSync(join(landHooksDir(), name), "utf8")) as LandHook }))
      .filter(({ hook }) => hook.repo === repo);
    // The hook's runner leaves no process behind once it wrote its exit code.
    for (const { id } of hooks) await until(() => existsSync(join(landHooksDir(), `${id}.exit`)));
    const { state, reason } = pi.deps.session.snapshot!;
    return { state, reason, hooks: hooks.map(({ hook }) => hook) };
  }

  test("a lone task whose merge lands starts one hook with its branch and commit and no plan", async () => {
    const { state, hooks } = await mergeWithLandHook(null);
    expect(state).toBe("done");
    expect(hooks).toHaveLength(1);
    expect(hooks[0]).toMatchObject({ branch: "main", commit: git(repo, "rev-parse", "main"), plan: null });
  });

  test("a lone task's landing records its task and session as the coder", async () => {
    const taskRecord = { id: "lone-task", sessionId: "lone-session", origin: null } as TaskRecord;
    await mergeWithLandHook(null, async () => taskRecord);
    expect(await readLandedCommit(repo, git(repo, "rev-parse", "main"))).toMatchObject({ kind: "task", target: "main", coders: [{ task: "lone-task", session: "lone-session" }] });
  });

  test("a lone task whose landed commit cannot be recorded ends done, saying why", async () => {
    // In an agent dir of this test's own: the folder where the record's file belongs.
    const agentDir = process.env.PI_CODING_AGENT_DIR;
    process.env.PI_CODING_AGENT_DIR = join(dir, "agent");
    try {
      mkdirSync(join(dir, "agent", "factory", "landed-commits.jsonl"), { recursive: true });
      const { state, reason } = await mergeWithLandHook(null);
      expect(state).toBe("done");
      expect(reason).toContain("is not recorded");
    } finally {
      process.env.PI_CODING_AGENT_DIR = agentDir;
    }
  });

  test("a lone task whose record cannot be read is still published, naming no session, and says why", async () => {
    // Read for the merge's run facts too: only the read after the landing fails.
    const { state, reason, hooks } = await mergeWithLandHook(null, async () => {
      if (git(repo, "ls-tree", "main", "task.txt") === "") return undefined;
      throw new Error("damaged record");
    });
    expect(state).toBe("done");
    expect(reason).toContain("damaged record");
    expect(hooks).toMatchObject([{ origin: null }]);
  });

  test("a wave's task merge starts none", async () => {
    const { state, hooks } = await mergeWithLandHook("30000000-0000-4000-8000-000000000002");
    expect(state).toBe("done");
    expect(hooks).toEqual([]);
  });

  test("with gates_at_task_merge: false a lone task's push merged with another host's landing still passes `gates`", async () => {
    writeFileSync(join(repo, "factory.yaml"), "gates_at_task_merge: false\ngates:\n  - [sh, -c, 'test ! -e theirs.txt']\ntask_gates: [['true']]\n");
    git(repo, "commit", "--quiet", "-am", "gates");
    const remote = join(scratch, `remote-${counter}.git`);
    const other = join(scratch, `other-host-${counter}`);
    git(repo, "clone", "--quiet", "--bare", repo, remote);
    git(repo, "remote", "add", "origin", remote);
    git(repo, "fetch", "--quiet", "origin");
    git(repo, "branch", "--quiet", "--set-upstream-to=origin/main", "main");
    git(repo, "clone", "--quiet", remote, other);
    writeFileSync(join(other, "theirs.txt"), "theirs\n");
    git(other, "add", "-A");
    git(other, "commit", "--quiet", "-m", "landed elsewhere");
    git(other, "push", "--quiet", "origin", "main");
    // A commit the upstream lacks: the merge leaves the other landing to the push.
    git(repo, "commit", "--quiet", "--allow-empty", "-m", "made offline");
    const worktree = addTaskWorktree();
    const pi = fake(worktree);
    pi.holdTask("merging");
    pi.deps.session.files = loadTaskFiles(new CommandRunner().run, worktree, git(repo, "rev-parse", "main"));
    writeFileSync(join(worktree, "task.txt"), "work\n");

    await finishMerge(pi.deps, pi.deps.session.snapshot!);

    expect(pi.deps.session.snapshot?.state).toBe("done");
    expect(pi.entries.find((entry) => entry.customType === "factory-push")?.data.line).toContain("fails on both landings together");
    expect(git(remote, "rev-parse", "main")).toBe(git(other, "rev-parse", "main"));
  });

  test("a lone task that was pushed but whose hook cannot start ends done, saying why, its push recorded", async () => {
    const remote = join(scratch, `remote-${counter}.git`);
    git(repo, "init", "--quiet", "--bare", "--initial-branch", "main", remote);
    git(repo, "remote", "add", "origin", remote);
    git(repo, "push", "--quiet", "--set-upstream", "origin", "main");
    // A file where the hooks' directory belongs, in an agent dir of this test's own.
    const agentDir = process.env.PI_CODING_AGENT_DIR;
    process.env.PI_CODING_AGENT_DIR = join(dir, "agent");
    try {
      mkdirSync(join(dir, "agent", "factory"), { recursive: true });
      writeFileSync(landHooksDir(), "");
      writeFileSync(join(repo, "factory.yaml"), 'hooks:\n  after_land:\n    - ["true"]\n');
      git(repo, "commit", "--quiet", "-am", "land hook");
      const worktree = addTaskWorktree();
      const pi = fake(worktree);
      pi.holdTask("merging");
      pi.deps.session.files = loadTaskFiles(new CommandRunner().run, worktree, git(repo, "rev-parse", "main"));
      writeFileSync(join(worktree, "task.txt"), "work\n");

      await finishMerge(pi.deps, pi.deps.session.snapshot!);

      expect(pi.deps.session.snapshot?.state).toBe("done");
      expect(pi.deps.session.snapshot?.reason).toContain("hooks.after_land did not start");
      expect(pi.entries.filter((entry) => entry.customType === "factory-push")).toHaveLength(1);
      expect(git(remote, "rev-parse", "main")).toBe(git(repo, "rev-parse", "main"));
    } finally {
      process.env.PI_CODING_AGENT_DIR = agentDir;
    }
  });
});

describe("resumeTask of a task the session went down under while merging", () => {
  beforeEach(createRepo);

  /** The final state of a `merging` task resumed with a merge intent for the commit `intentCommit` picks in its worktree. */
  async function resumedMerge(intentCommit: (worktree: string) => string): Promise<string | undefined> {
    const worktree = addTaskWorktree();
    const pi = fake(worktree);
    pi.holdTask("merging");
    record(pi.deps, "factory-merge-intent", { commit: intentCommit(worktree), before: git(repo, "rev-parse", "main") });
    await resumeTask(pi.deps, pi.deps.session.snapshot!);
    return pi.states().at(-1);
  }

  test("an intent commit git cannot resolve blocks the task as infra with git's error, not as a merge that did not land", async () => {
    const unknownCommit = "f".repeat(40);
    const state = await resumedMerge(() => unknownCommit);
    expect(state).toStartWith(`blocked/infra: git merge-base --is-ancestor ${unknownCommit}`);
  });

  /** Commits work in `worktree` as the merge does before it moves the target. */
  const taskCommit = (worktree: string) => {
    writeFileSync(join(worktree, "task.txt"), "work\n");
    git(worktree, "add", "-A");
    git(worktree, "commit", "--quiet", "-m", "task work");
    return git(worktree, "rev-parse", "HEAD");
  };

  test("an intent commit that is not on the target ends blocked/interrupted", async () => {
    expect(await resumedMerge(taskCommit)).toBe("blocked/interrupted");
  });

  test("a leftover rebase that cannot be aborted ends blocked/interrupted and says it is still open", async () => {
    const worktree = addTaskWorktree();
    taskCommit(worktree);
    writeFileSync(join(repo, "task.txt"), "theirs\n");
    git(repo, "add", "-A");
    git(repo, "commit", "--quiet", "-m", "a conflicting landing");
    expect(() => git(worktree, "rebase", "--quiet", "main")).toThrow();
    // A locked index makes `git rebase --abort` fail.
    writeFileSync(join(git(worktree, "rev-parse", "--absolute-git-dir"), "index.lock"), "");
    const pi = fake(worktree);
    pi.holdTask("merging");

    await resumeTask(pi.deps, pi.deps.session.snapshot!);

    expect(pi.states().at(-1)).toStartWith(`blocked/interrupted; left over: a rebase still open in ${worktree}: git rebase --abort`);
  });

  test("an intent commit that landed is recorded as the task's merge, also with the target moved on, and starts no coder", async () => {
    const worktree = addTaskWorktree();
    const pi = fake(worktree);
    pi.holdTask("merging");
    const before = git(repo, "rev-parse", "main");
    const commit = taskCommit(worktree);
    record(pi.deps, "factory-merge-intent", { commit, before });
    git(repo, "merge", "--quiet", "--ff-only", commit);
    git(repo, "commit", "--quiet", "--allow-empty", "-m", "a later landing");

    await resumeTask(pi.deps, pi.deps.session.snapshot!);

    expect(pi.states()).toEqual(["merging/test", "done/merged"]);
    expect(pi.entries.filter((entry) => entry.customType === "factory-merge").map((entry) => entry.data)).toEqual([{ ok: true, commit, error: null, depsSynced: false }]);
    expect([...pi.userMessages, ...pi.coderMessages]).toEqual([]);
  });
});

describe("an unexpected error blocks the task with its text", () => {
  test("while a round ends: neither running nor merging", async () => {
    // No git repository: the first git command of the round's end fails.
    const pi = fake(dir);
    pi.holdTask("running");

    const result = await endRound(pi.deps, pi.deps.session.snapshot!, null);

    expect(result.entries).toEqual([expect.objectContaining({ customType: "factory-state", data: { state: "blocked", round: 1, reason: expect.stringMatching(/^pipeline_error: .*not a git repository/s) } })]);
    expect(result.continue).toBe(false);
  });

  test("while a merge finishes: nothing is merged and no coder starts", async () => {
    createRepo();
    const worktree = addTaskWorktree();
    writeFileSync(join(worktree, "task.txt"), "work\n");
    const main = git(repo, "rev-parse", "main");
    const pi = fake(worktree);
    pi.holdTask("merging");
    pi.deps.wave = async () => Promise.reject(new Error("the wave's log is unreadable"));

    await finishMerge(pi.deps, pi.deps.session.snapshot!);

    expect(pi.states()).toEqual(["merging/test", "blocked/pipeline_error: the wave's log is unreadable"]);
    expect(pi.entries.map((entry) => entry.customType)).not.toContain("factory-merge");
    expect(git(repo, "rev-parse", "main")).toBe(main);
    expect([...pi.userMessages, ...pi.coderMessages]).toEqual([]);
  });
});

describe("askSupervisor and resumeAnswered", () => {
  test("a question rests the task in waiting_answer; the answer runs the same round without a round entry", () => {
    const pi = fake(dir);
    pi.holdTask("running");
    record(pi.deps, "factory-round", { round: 1, trigger: "start" });
    askSupervisor(pi.deps, pi.deps.session.snapshot!, "Which table?");
    expect(pi.entries.slice(3)).toEqual([
      { customType: "factory-question", data: { text: "Which table?" } },
      { customType: "factory-state", data: { state: "waiting_answer", round: 1, reason: "question" } },
    ]);
    expect(pi.deps.session.snapshot).toMatchObject({ state: "waiting_answer", question: "Which table?" });
    resumeAnswered(pi.deps, pi.deps.session.snapshot!);
    expect(pi.entries.slice(5)).toEqual([{ customType: "factory-state", data: { state: "running", round: 1, reason: "answer" } }]);
    expect(pi.deps.session.snapshot).toMatchObject({ state: "running", round: 1, runFirstRound: 1 });
  });
});

describe("the task's signal in a Pi process", () => {
  useInProcessPools();
  beforeEach(createRepo);

  const TASK_ID = "abc10000-0000-4000-8000-000000000001";

  /** The task session of a factory pi in `cwd`. Each write to its session file removes the task's marker: one that exists was written after the last entry. */
  function piProcess(cwd: string) {
    const sessionPath = join(scratch, `pi-${counter}.jsonl`);
    const branch: { type: string; customType?: string; data?: any }[] = [];
    const tools = new Map<string, any>();
    const append = (entry: (typeof branch)[number]) => {
      rmSync(taskChangedPath(TASK_ID), { force: true });
      branch.push(entry);
      appendFileSync(sessionPath, `${JSON.stringify(entry)}\n`);
    };
    const pi = {
      registerTool: (tool: { name: string }) => tools.set(tool.name, tool),
      appendEntry: (customType: string, data: unknown) => append({ type: "custom", customType, data }),
      sendUserMessage: () => undefined,
      sendMessage: () => undefined,
      setModel: async () => true,
    };
    const ctx = {
      cwd,
      isIdle: () => true,
      hasPendingMessages: () => false,
      ui: {
        setStatus: () => undefined,
        notify: (text: string) => {
          throw new Error(text);
        },
      },
      modelRegistry: { find: (provider: string, id: string) => ({ provider, id }), hasConfiguredAuth: () => true },
      sessionManager: { getSessionId: () => `session-${TASK_ID}`, getSessionFile: () => sessionPath, getBranch: () => branch, getEntries: () => branch },
    };
    return {
      session: createTaskSession(pi as never, () => undefined),
      ctx: ctx as never,
      append,
      answer: (text: string) => append({ type: "message", message: { role: "assistant", content: [{ type: "text", text }] } } as never),
      call: (name: string, params: unknown) => tools.get(name).execute("call", params, undefined, undefined, ctx),
      lastState: () => branch.findLast((entry) => entry.customType === "factory-state")?.data.state as State,
    };
  }

  test("every recorded state, question, timeout and result moves the task's marker once it can be read in the log, a message does not", async () => {
    const savedHome = process.env.PI_CODING_AGENT_DIR;
    process.env.PI_CODING_AGENT_DIR = join(scratch, `agent-${counter}`);
    const unassign = assignAgentValues({ [AGENT_VALUE.taskSession]: "1", [AGENT_VALUE.agentRole]: "coder", [AGENT_VALUE.taskId]: TASK_ID });
    try {
      await writeTask({ id: TASK_ID, repo, branch: "task", title: "Add task file", sessionId: `session-${TASK_ID}`, sessionDir: scratch, createdAt: "2026-01-01T00:00:00.000Z", tag: "t", plan: null, wave: null, origin: null });
      const worktree = addTaskWorktree();
      const { session, ctx, append, answer, call, lastState } = piProcess(worktree);
      const isSignalled = () => existsSync(taskChangedPath(TASK_ID));
      const message = async () => {
        await session.input({ text: "a message" } as never, ctx);
        await session.beforeAgentStart({ messageType: "user", systemPromptOptions: { sections: {} } } as never, ctx);
      };
      /** Pi writes the entries of a turn's end after the handler that returned them. */
      const endTurn = async (outcome = "completed") => {
        const { entries = [] } = (await session.beforeSettle({ outcome, entries: [] } as never, ctx)) ?? {};
        for (const entry of entries) append(entry as never);
        expect(isSignalled()).toBe(false);
      };

      await session.sessionStart(ctx);
      await session.command(`start ${payload()}`, ctx);
      expect([lastState(), isSignalled()]).toEqual(["running", true]);

      answer("I look at the code.");
      expect(isSignalled()).toBe(false);

      answer("I ask.");
      timedOut("the review", 1000);
      expect(isSignalled()).toBe(true);

      await call("factory_message", { action: "ask", to: "supervisor", message: "Which table?" });
      await session.beforeSettle({ outcome: "completed", entries: [] } as never, ctx);
      expect([lastState(), isSignalled()]).toEqual(["waiting_answer", true]);

      answer("I stop.");
      await message();
      expect([lastState(), isSignalled()]).toEqual(["running", true]);

      await endTurn("error");
      expect(lastState()).toBe("blocked");
      await session.settled({ aborted: false } as never, ctx);
      expect(isSignalled()).toBe(true);

      await message();
      writeFileSync(join(worktree, "task.txt"), "work\n");
      await call("coder_done", { done: "task.txt is there", title: "feat: add the task file", changes: ["task.txt is new"], open_points: [] });
      await endTurn();
      expect(lastState()).toBe("merging");
      await session.settled({ aborted: false } as never, ctx);
      expect(isSignalled()).toBe(true);

      await until(() => lastState() === "done");
      expect([git(repo, "show", "main:task.txt"), isSignalled()]).toEqual(["work", true]);
      await session.shutdown();
    } finally {
      unassign();
      if (savedHome === undefined) delete process.env.PI_CODING_AGENT_DIR;
      else process.env.PI_CODING_AGENT_DIR = savedHome;
    }
  });
});

describe("cancelTask", () => {
  test("an idle task ends cancelled, a busy one is aborted", async () => {
    const idle = fake(dir);
    idle.holdTask("blocked");
    expect(await cancelTask(idle.deps, idle.deps.session.snapshot!)).toEqual({ ok: true });
    expect(idle.states().at(-1)).toBe("cancelled/cancelled");
    expect(idle.deps.session.runner.cancelled).toBe(false);
    const busy = fake(dir);
    busy.holdTask("running");
    busy.flags.idle = false;
    expect(await cancelTask(busy.deps, busy.deps.session.snapshot!)).toEqual({ ok: true });
    expect(busy.flags.aborts).toBe(1);
    expect(busy.states()).toEqual(["running/test"]);
  });

  test("ends the task's scouts", async () => {
    const savedHome = process.env.PI_CODING_AGENT_DIR;
    process.env.PI_CODING_AGENT_DIR = join(scratch, `agent-${counter}`);
    try {
      const caller = { kind: "task", id: crypto.randomUUID() } as const;
      const id = crypto.randomUUID();
      const scout = scoutDir(caller, id);
      await writeScoutDeclaration(scout, { id, role: "scout", answerContract: null, caller, repo: dir, cwd: dir, concern: "how a works", params: { questions: [], writes: ["src"], length: "normal" }, mapStore: "map", plan: null, commit: "c", agent: { tier: "small", model: "a/b", thinking: null }, createdAt: new Date().toISOString() });
      const pi = fake(dir);
      pi.holdTask("blocked");
      pi.deps.taskRecord = async () => ({ id: caller.id }) as TaskRecord;

      expect(await cancelTask(pi.deps, pi.deps.session.snapshot!)).toEqual({ ok: true });

      expect((await readScout(scout)).fold.state).toBe("cancelled");
    } finally {
      if (savedHome === undefined) delete process.env.PI_CODING_AGENT_DIR;
      else process.env.PI_CODING_AGENT_DIR = savedHome;
    }
  });
});

describe("applyReviewed", () => {
  const review = (severities: ("critical" | "high" | "medium")[]) => {
    const findings = severities.map((severity) => ({ file: "task.txt", line: 1, severity, text: `${severity} problem` }));
    return { round: 1, status: "ok", approved: severities.every((severity) => severity === "medium"), findings, model: null, sessionFile: null, usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, cost: 0.1 }, wallMs: 1 };
  };
  const command = (severities: ("critical" | "high" | "medium")[], round = 1) => JSON.stringify({ round, review: review(severities) });

  test("a verdict for another round, or a task not reviewing, changes nothing: delivered twice is applied once", async () => {
    const pi = fake(dir);
    pi.holdTask("reviewing");
    record(pi.deps, "factory-round", { round: 1, trigger: "start" });
    expect(await applyReviewed(pi.deps, pi.deps.session.snapshot!, command(["high"], 2))).toEqual({ ok: false, error: "the task is not reviewing round 2" });
    expect(await applyReviewed(pi.deps, pi.deps.session.snapshot!, command(["high"]))).toEqual({ ok: true });
    expect(await applyReviewed(pi.deps, pi.deps.session.snapshot!, command(["high"]))).toEqual({ ok: false, error: "the task is not reviewing round 1" });
    expect(pi.states()).toEqual(["reviewing/test", "running/review"]);
    expect(await applyReviewed(pi.deps, pi.deps.session.snapshot!, "{bad")).toMatchObject({ ok: false });
  });
});

describe("routeMessage", () => {
  beforeEach(createRepo);

  const WAVE = "30000000-0000-4000-8000-000000000003";

  /** A task in `state` on a worktree based on `main`; `factoryYaml` replaces its committed `factory.yaml`. */
  function taskIn(state: State, factoryYaml?: string) {
    if (factoryYaml !== undefined) {
      writeFileSync(join(repo, "factory.yaml"), factoryYaml);
      git(repo, "commit", "--quiet", "-am", "factory.yaml");
    }
    const pi = fake(addTaskWorktree());
    const task: Task = { title: "t", request: "r", settings, agents: TASK_AGENTS, branch: "task", mainBranch: "main", baseSha: git(repo, "rev-parse", "main") };
    record(pi.deps, "factory-task", task);
    record(pi.deps, "factory-state", { state, round: 1, reason: "test" });
    return pi;
  }

  test.each([
    ["merging is refused", "merging", WAVE, undefined, { kind: "merging" }, []],
    ["waiting_answer resumes the round", "waiting_answer", WAVE, undefined, { kind: "answer" }, []],
    ["a running task takes the message into its round", "running", WAVE, undefined, { kind: "into_round" }, []],
    ["a done task of a wave is refused", "done", WAVE, undefined, { kind: "done" }, []],
    ["a done task outside a wave opens a run", "done", null, undefined, { kind: "opens", opening: {} }, []],
    ["a blocked task opens a run", "blocked", WAVE, undefined, { kind: "opens", opening: {} }, []],
    ["a failed opening leaves the task blocked with its reason", "blocked", null, "task_gate: []\n", { kind: "blocked" }, ["blocked/infra:"]],
  ] as const)("%s", async (_name, state, wave, factoryYaml, expected, addedStates) => {
    const pi = taskIn(state, factoryYaml);
    const before = pi.states().length;
    const route = await routeMessage(pi.deps, pi.deps.session.snapshot!, async () => wave);
    expect(route).toMatchObject(expected);
    // `toMatchObject` is a subset match: a `conflict` in the opening would pass it.
    if (route.kind === "opens") expect(route.opening).toEqual({});
    const added = pi.states().slice(before);
    expect(added.length).toBe(addedStates.length);
    addedStates.forEach((prefix, index) => expect(added[index]).toStartWith(prefix));
    if (route.kind === "blocked") expect(`blocked/${route.reason}`).toBe(added[0]!);
  });
});

describe("openRun on a stacked task", () => {
  beforeEach(createRepo);

  test("commits and squashes onto its stack commit and does not rebase it onto the moved target", async () => {
    const tree = git(repo, "rev-parse", "main^{tree}");
    const stack = git(repo, "commit-tree", tree, "-p", "main", "-m", "factory: stack");
    const worktree = join(scratch, `wt-${counter}`);
    git(repo, "worktree", "add", "--quiet", "-b", "task", worktree, stack);
    git(repo, "commit", "--quiet", "--allow-empty", "-m", "target moved");
    writeFileSync(join(worktree, "work.txt"), "work\n");
    const pi = fake(worktree);
    const task: Task = { title: "t", request: "r", settings, agents: TASK_AGENTS, branch: "task", mainBranch: "main", baseSha: stack };
    record(pi.deps, "factory-task", task);
    record(pi.deps, "factory-state", { state: "blocked", round: 1, reason: "test" });

    const opening = await openRun(pi.deps, pi.deps.session.snapshot!);

    expect(opening).toEqual({});
    expect(git(worktree, "rev-parse", "HEAD^")).toBe(stack);
    expect(git(worktree, "diff", "--name-only", stack, "HEAD")).toBe("work.txt");
    expect(git(worktree, "merge-base", "HEAD", "main")).not.toBe(git(repo, "rev-parse", "main"));
  });
});

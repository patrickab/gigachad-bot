/**
 * The landing of a workspace through the actions a client calls, on real repositories with real gates. One case runs the
 * detached land runner, the others run it in this process (`runner-test-kit.ts`); a resumed landing starts from a record
 * written by hand. Where the tool server's socket is, the test listens: no landing of a thread starts a real server, but for the cases
 * whose thread is asked for the message (`runRealAgents`).
 */
import { afterEach, beforeEach, expect, setSystemTime, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { once } from "node:events";
import { createServer, type Server } from "node:net";
import { join } from "node:path";
import { connectPi } from "harness-bridge/pi";
import type { HarnessId, ModelId } from "harness-bridge";
import { fakePiPrompt, outsideReply, reply } from "../../../harness-bridge/test/support/fakePi.ts";
import type { WorkspaceView } from "../answers.ts";
import { callAction } from "../actions/namespaces.ts";
import { deliveryRecordsDir, readDeliveryRecord, toolServerPaths } from "../agents/tool-server.ts";
import { lockHeld } from "../base/lock.ts";
import { factoryHome } from "../base/home.ts";
import { readLandedCommit } from "../base/landed-commits.ts";
import { lookPiSlots } from "../pool/pi-slots.ts";
import { fakePiEngine, git, until } from "../base/base-test-kit.ts";
import { caseDir, useCoreFixture } from "../task/core-test-kit.ts";
import { registeredRepo } from "../actions/actions-test-kit.ts";
import { landHooksOf } from "../task/land-hook.ts";
import { useInProcessRunners } from "./runner-test-kit.ts";
import { landJob, recordLandIntent } from "./workspace-land.ts";
import { reviewJob } from "./workspace-review.ts";
import { findWorkspace, updateWorkspace, type WorkspaceRecord } from "./workspaces.ts";
import { useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";

const agents = useInProcessAgents();
const runners = useInProcessRunners();
useCoreFixture();

const LAND_TIMEOUT_MS = 90_000;
const TEST_TIMEOUT_MS = 120_000;

const PASSING = '[["true"]]';
const FAILING = '[["sh", "-c", "exit 3"]]';

let toolServerListener: Server;

beforeEach(async () => {
  const { dir, socket } = toolServerPaths();
  mkdirSync(dir, { recursive: true });
  toolServerListener = createServer((connection) => connection.end()).listen(socket);
  await once(toolServerListener, "listening");
});

afterEach(() => {
  setSystemTime();
  toolServerListener.close();
});

/** `agents.isolated()`, whose tool server is a real one: it takes the socket back from the listener. */
function runRealAgents(): void {
  toolServerListener.close();
  agents.isolated();
}

type HandedMessage = { title: string; body: string; changelog?: string };

/** Runs `work` with a thread of a real engine that did some work; `answers(answer)` lets it give `answer` when it is asked outside its conversation. */
async function withThread(work: (thread: string, answers: (answer: HandedMessage) => Promise<void>, turnCount: () => Promise<number>) => Promise<void>): Promise<void> {
  runRealAgents();
  const pi = fakePiEngine(caseDir);
  try {
    const { engine: options } = Bun.YAML.parse(pi.agentsYaml()) as { engine: Parameters<typeof connectPi>[0] };
    const engine = await connectPi(options);
    const agent = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
    const { id: thread } = await engine.createSession({ agent, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace: caseDir });
    const answers = async (answer: HandedMessage) => {
      await engine.awaitTurn(await engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(reply("done"), outsideReply(JSON.stringify(answer))) }] }));
    };
    const turnCount = async () => (await engine.transcript(thread)).items.filter((item) => item.type === "user").length;
    await work(thread, answers, turnCount);
  } finally {
    await pi.stop();
  }
}

const open = (repo: string): Promise<WorkspaceView> => callAction("workspaces.open", { repo, title: "add b" });

/** A workspace whose commit message is stored: its landing asks nobody. */
async function openAgreed(repo: string, target = "main"): Promise<WorkspaceView> {
  const { id } = await callAction("workspaces.open", { repo, title: "add b", target });
  return callAction("workspaces.commitMessage", { id, message: "Add b" });
}

const commitCount = (repo: string): number => Number(git(repo, "rev-list", "--count", "main"));

/** The record once the workspace's land job ended: its runner gives the lock up last. */
async function landEnded(id: string): Promise<WorkspaceRecord> {
  await until(async () => !(await lockHeld(landJob.files(id).lock)), LAND_TIMEOUT_MS);
  return findWorkspace(id);
}

async function land(workspace: WorkspaceView): Promise<WorkspaceRecord> {
  const landing = await callAction("workspaces.land", { id: workspace.id });
  expect(landing.state).toBe("landing");
  return landEnded(workspace.id);
}

function commitOnMain(repo: string, file: string, content: string): void {
  writeFileSync(join(repo, file), content);
  git(repo, "add", "-A");
  git(repo, "commit", "-qm", `chore: ${file} on main`);
}

test(
  "open changes land as one commit on the target, the workspace landed and released",
  async () => {
    runners.isolated();
    const repo = await registeredRepo();
    const commitsBefore = commitCount(repo);
    const workspace = await openAgreed(repo);
    const path = workspace.path!;
    writeFileSync(join(path, "c.txt"), "c\n");
    git(path, "add", "c.txt");
    git(path, "commit", "-qm", "wip");
    writeFileSync(join(path, "b.txt"), "b\n");

    const landed = await land(workspace);

    expect(commitCount(repo)).toBe(commitsBefore + 1);
    expect(git(repo, "log", "-1", "--format=%s", "main")).toBe("Add b");
    expect(git(repo, "show", "main:b.txt")).toBe("b");
    expect(git(repo, "show", "main:c.txt")).toBe("c");
    expect(landed).toMatchObject({ state: "landed", path: null, lastLand: { ok: true, commit: git(repo, "rev-parse", "main") } });
    expect(landed.lastLand).not.toHaveProperty("detail");
    expect((await lookPiSlots()).slots.every(({ owner }) => owner === null)).toBe(true);
  },
  TEST_TIMEOUT_MS,
);

const AFTER_LAND_HOOK = 'hooks:\n  after_land: [["true"]]\n';
const hasHookRun = (): boolean => existsSync(join(factoryHome(), "land-hooks"));

test(
  "landing on another branch than the default one leaves that one alone and runs no hooks.after_land",
  async () => {
    const repo = await registeredRepo();
    commitOnMain(repo, "factory.yaml", AFTER_LAND_HOOK);
    git(repo, "branch", "feature");
    const mainTip = git(repo, "rev-parse", "main");
    const workspace = await openAgreed(repo, "feature");
    writeFileSync(join(workspace.path!, "b.txt"), "b\n");

    expect(await land(workspace)).toMatchObject({ state: "landed", lastLand: { ok: true, commit: git(repo, "rev-parse", "feature") } });

    expect(git(repo, "show", "feature:b.txt")).toBe("b");
    expect(git(repo, "rev-parse", "main")).toBe(mainTip);
    expect(hasHookRun()).toBe(false);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a landing whose hook cannot start is landed and its detail names the error",
  async () => {
    const repo = await registeredRepo();
    commitOnMain(repo, "factory.yaml", AFTER_LAND_HOOK);
    const workspace = await openAgreed(repo);
    writeFileSync(join(workspace.path!, "b.txt"), "b\n");
    // A file where the hooks' folder belongs: no hook can be declared.
    writeFileSync(join(factoryHome(), "land-hooks"), "");

    const landed = await land(workspace);

    expect(landed).toMatchObject({ state: "landed", lastLand: { ok: true, commit: git(repo, "rev-parse", "main") } });
    expect(landed.lastLand?.detail).toContain("hooks.after_land did not start");
  },
  TEST_TIMEOUT_MS,
);

test(
  "a landing whose commit cannot be recorded is landed and its detail says so",
  async () => {
    const repo = await registeredRepo();
    const workspace = await openAgreed(repo);
    writeFileSync(join(workspace.path!, "b.txt"), "b\n");
    mkdirSync(join(factoryHome(), "landed-commits.jsonl"), { recursive: true });

    const landed = await land(workspace);

    expect(landed).toMatchObject({ state: "landed", lastLand: { ok: true, commit: git(repo, "rev-parse", "main") } });
    expect(landed.lastLand?.detail).toContain("is not recorded");
  },
  TEST_TIMEOUT_MS,
);

test(
  "a failed hooks.after_land is among the ended hooks of the workspace's thread",
  async () => {
    const thread = "asking-thread";
    const repo = await registeredRepo();
    commitOnMain(repo, "factory.yaml", 'hooks:\n  after_land: [["sh", "-c", "exit 3"]]\n');
    const workspace = await openAgreed(repo);
    await callAction("workspaces.changelog", { id: workspace.id, thread });
    writeFileSync(join(workspace.path!, "b.txt"), "b\n");

    const { lastLand } = await land(workspace);
    if (!lastLand?.ok) throw new Error(`the landing was refused: ${lastLand?.detail}`);
    await until(async () => (await landHooksOf(thread)).ended.length > 0);

    expect((await landHooksOf(thread)).ended).toMatchObject([{ commit: lastLand.commit, exitCode: 3 }]);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a landed workspace of a thread leaves that thread a delivery record, one without a thread none",
  async () => {
    const thread = "asking-thread";
    const repo = await registeredRepo();
    const unasked = await openAgreed(repo);
    writeFileSync(join(unasked.path!, "b.txt"), "b\n");
    expect(await land(unasked)).toMatchObject({ state: "landed" });
    expect(existsSync(deliveryRecordsDir())).toBe(false);

    const asked = await openAgreed(repo);
    await callAction("workspaces.changelog", { id: asked.id, thread });
    writeFileSync(join(asked.path!, "c.txt"), "c\n");
    expect(await land(asked)).toMatchObject({ state: "landed" });
    expect(await readLandedCommit(repo, git(repo, "rev-parse", "main"))).toMatchObject({ kind: "workspace", target: "main", coders: [{ task: null, session: thread }] });

    expect(await readDeliveryRecord(thread)).toMatchObject({ session: thread, pid: process.pid });
  },
  TEST_TIMEOUT_MS,
);

test(
  "a failing gate refuses the landing, the files as before; the stored message survives it and is exactly the landed commit's",
  async () => {
    const message = "Add b, as agreed\n\nCloses\n#12 with prose.\n\n\n- and a bullet";
    const repo = await registeredRepo();
    commitOnMain(repo, "factory.yaml", `gates: [["test", "-f", "fixed.txt"]]\ntask_gates: ${PASSING}\n`);
    const workspace = await open(repo);
    await callAction("workspaces.commitMessage", { id: workspace.id, message });
    writeFileSync(join(workspace.path!, "b.txt"), "b\n");
    const mainBefore = git(repo, "rev-parse", "main");

    const refused = await land(workspace);
    expect(refused).toMatchObject({ state: "open", path: workspace.path, lastLand: { ok: false, reason: "gates" }, commitMessage: message });
    expect(readFileSync(join(workspace.path!, "b.txt"), "utf8")).toBe("b\n");
    expect(git(repo, "rev-parse", "main")).toBe(mainBefore);

    commitOnMain(repo, "other.txt", "main moved\n");
    writeFileSync(join(workspace.path!, "fixed.txt"), "fixed\n");
    const landed = await land(workspace);

    expect(landed).toMatchObject({ state: "landed", lastLand: { ok: true }, costs: [] });
    expect(git(repo, "log", "-1", "--format=%B", "main")).toBe(message);
  },
  TEST_TIMEOUT_MS,
);

test(
  "the agent's changelog entry lands in CHANGELOG.md under the commit's title; hooks.after_land runs",
  async () => {
    const repo = await registeredRepo();
    commitOnMain(repo, "factory.yaml", `changelog: true\n${AFTER_LAND_HOOK}`);
    const workspace = await open(repo);
    await callAction("workspaces.commitMessage", { id: workspace.id, message: "Add b" });
    await callAction("workspaces.changelog", { id: workspace.id, text: "- You can read b" });
    writeFileSync(join(workspace.path!, "b.txt"), "b\n");

    expect(await land(workspace)).toMatchObject({ state: "landed", costs: [] });

    expect(git(repo, "show", "main:CHANGELOG.md")).toContain("## Add b\n\n*Interactive session*\n\n- You can read b");
    expect(hasHookRun()).toBe(true);
    const { markdown } = await callAction("repos.changelog", { repo });
    expect(markdown).toContain(`*Interactive session · \`${git(repo, "rev-parse", "main").slice(0, 8)}\`*`);

    await updateWorkspace(workspace.id, (record) => ({ ...record, thread: "thread-b" }));
    const { landings } = await callAction("repos.landings", { origins: ["thread-b"] });
    expect(landings).toEqual([{ at: expect.any(String), repo, title: "Add b", text: "- You can read b", commit: git(repo, "rev-parse", "main"), wave: null }]);
    expect(await callAction("repos.landings", { origins: ["another-thread"] })).toEqual({ landings: [] });
  },
  TEST_TIMEOUT_MS,
);

const THREAD_MESSAGE = { title: "feat(b): let users read b", body: "Nobody could read b. It is a file now.\n\n- b is new", changelog: "- You can now read b" };
const LONG_IDLE_MS = 24 * 3_600_000;

test(
  "without a stored message the thread that did the work gives it with its entry, a day after its last turn too, and its conversation stays as it was",
  async () => {
    const repo = await registeredRepo();
    commitOnMain(repo, "factory.yaml", "changelog: true\n");
    await withThread(async (thread, answers, turnCount) => {
      const workspace = await open(repo);
      await answers(THREAD_MESSAGE);
      const turnsBefore = await turnCount();
      await callAction("workspaces.changelog", { id: workspace.id, thread });
      writeFileSync(join(workspace.path!, "b.txt"), "b\n");
      setSystemTime(Date.now() + LONG_IDLE_MS);

      expect(await land(workspace)).toMatchObject({ state: "landed", costs: [{ role: "thread" }] });

      expect(git(repo, "log", "-1", "--format=%B", "main")).toBe(`${THREAD_MESSAGE.title}\n\n${THREAD_MESSAGE.body}`);
      expect(git(repo, "show", "main:CHANGELOG.md")).toContain(`## ${THREAD_MESSAGE.title}\n\n*Interactive session*\n\n${THREAD_MESSAGE.changelog}`);
      expect(await turnCount()).toBe(turnsBefore);
    });
  },
  TEST_TIMEOUT_MS,
);

test.each([
  { name: "a thread at work lately gives the entry a stored message lacks", idleMs: 0, entry: THREAD_MESSAGE.changelog },
  { name: "a thread idle for long is not asked for an entry alone: the stored message's body stands in", idleMs: LONG_IDLE_MS, entry: "- b, as agreed" },
])(
  "$name",
  async ({ idleMs, entry }) => {
    const repo = await registeredRepo();
    commitOnMain(repo, "factory.yaml", "changelog: true\n");
    await withThread(async (thread, answers) => {
      const workspace = await open(repo);
      await answers(THREAD_MESSAGE);
      await callAction("workspaces.changelog", { id: workspace.id, thread });
      await callAction("workspaces.commitMessage", { id: workspace.id, message: "Add b\n\n- b, as agreed" });
      writeFileSync(join(workspace.path!, "b.txt"), "b\n");
      setSystemTime(Date.now() + idleMs);

      expect(await land(workspace)).toMatchObject({ state: "landed" });

      expect(git(repo, "show", "main:CHANGELOG.md")).toContain(`## Add b\n\n*Interactive session*\n\n${entry}`);
    });
  },
  TEST_TIMEOUT_MS,
);

/** The landing of open work was refused for its missing message, with the way out and nothing committed. */
async function expectNoMessageRefusal(repo: string, workspace: WorkspaceView): Promise<void> {
  const [mainBefore, branchBefore] = [git(repo, "rev-parse", "main"), git(repo, "rev-parse", workspace.branch)];
  writeFileSync(join(workspace.path!, "b.txt"), "b\n");

  expect(await land(workspace)).toMatchObject({ state: "open", lastLand: { ok: false, reason: "message", detail: expect.stringContaining("workspaces.commitMessage") } });

  expect([git(repo, "rev-parse", "main"), git(repo, "rev-parse", workspace.branch)]).toEqual([mainBefore, branchBefore]);
  expect(readFileSync(join(workspace.path!, "b.txt"), "utf8")).toBe("b\n");
}

test(
  "without a stored message and a thread the landing is refused with the way out, nothing committed; the message stored, it lands",
  async () => {
    const repo = await registeredRepo();
    const workspace = await open(repo);

    await expectNoMessageRefusal(repo, workspace);

    await callAction("workspaces.commitMessage", { id: workspace.id, message: "Add b" });
    expect(await land(workspace)).toMatchObject({ state: "landed" });
  },
  TEST_TIMEOUT_MS,
);

test(
  "a thread's answer no commit may carry counts as none",
  async () => {
    const repo = await registeredRepo();
    await withThread(async (thread, answers) => {
      const workspace = await open(repo);
      await answers({ ...THREAD_MESSAGE, title: `feat(b): ${"x".repeat(80)}` });
      await callAction("workspaces.changelog", { id: workspace.id, thread });

      await expectNoMessageRefusal(repo, workspace);
    });
  },
  TEST_TIMEOUT_MS,
);

const refusals: [string, "empty" | "conflict", (repo: string, path: string) => Record<string, string>][] = [
  ["no change", "empty", () => ({})],
  ["a change conflicting with the target", "conflict", (repo, path) => {
    writeFileSync(join(path, "a.txt"), "mine\n");
    commitOnMain(repo, "a.txt", "theirs\n");
    return { "a.txt": "mine\n" };
  }],
];

test.each(refusals)(
  "%s is refused %s, the worktree's files as before and the workspace open",
  async (_case, reason, change) => {
    const repo = await registeredRepo();
    const workspace = await openAgreed(repo);
    const files = change(repo, workspace.path!);
    const mainBefore = git(repo, "rev-parse", "main");

    const refused = await land(workspace);

    expect(refused).toMatchObject({ state: "open", path: workspace.path, lastLand: { ok: false, reason } });
    for (const [file, content] of Object.entries(files)) expect(readFileSync(join(workspace.path!, file), "utf8")).toBe(content);
    expect(git(repo, "rev-parse", "main")).toBe(mainBefore);
  },
  TEST_TIMEOUT_MS,
);

test(
  "an uncommitted change to a protected path refuses the landing by name; committed, it lands with the rest",
  async () => {
    const repo = await registeredRepo();
    const workspace = await openAgreed(repo);
    const path = workspace.path!;
    const protectedFile = ".factory/agents/coder.md";
    mkdirSync(join(path, ".factory", "agents"), { recursive: true });
    writeFileSync(join(path, protectedFile), "be brief\n");
    writeFileSync(join(path, "b.txt"), "b\n");
    const mainBefore = git(repo, "rev-parse", "main");

    const refused = await land(workspace);

    expect(refused).toMatchObject({ state: "open", path, lastLand: { ok: false, reason: "failed", detail: expect.stringContaining(protectedFile) } });
    expect(git(repo, "rev-parse", "main")).toBe(mainBefore);
    expect(readFileSync(join(path, protectedFile), "utf8")).toBe("be brief\n");

    git(path, "add", protectedFile);
    git(path, "commit", "-qm", "wip");
    expect(await land(workspace)).toMatchObject({ state: "landed", lastLand: { ok: true } });
    expect(git(repo, "show", `main:${protectedFile}`)).toBe("be brief");
    expect(git(repo, "show", "main:b.txt")).toBe("b");
  },
  TEST_TIMEOUT_MS,
);

test(
  "an edit made while the workspace lands is kept on its branch, and the answer names that branch",
  async () => {
    const repo = await registeredRepo();
    // The merge's gate runs after the work was committed: what it writes stands for an edit made meanwhile.
    commitOnMain(repo, "factory.yaml", 'gates: []\ntask_gates: [["sh", "-c", "echo late > late.txt"]]\ngates_at_task_merge: false\n');
    const workspace = await openAgreed(repo);
    writeFileSync(join(workspace.path!, "b.txt"), "b\n");

    const landed = await land(workspace);

    const commit = git(repo, "rev-parse", "main");
    expect(landed).toMatchObject({ state: "landed", path: null, lastLand: { ok: true, commit, detail: expect.stringContaining(workspace.branch) } });
    expect(git(repo, "diff", "--name-only", commit, workspace.branch)).toBe("late.txt");
    expect(git(repo, "show", `${workspace.branch}:late.txt`)).toBe("late");
  },
  TEST_TIMEOUT_MS,
);

test(
  "a file a gate repairs lands repaired, though that gate fails: gates_at_task_merge false",
  async () => {
    const repo = await registeredRepo();
    // The repair fails its step too: what is left to fix by hand refuses nothing.
    commitOnMain(repo, "factory.yaml", 'gates: [["sh", "-c", "echo repaired > b.txt; exit 3"]]\ntask_gates: [["grep", "-q", "repaired", "b.txt"]]\ngates_at_task_merge: false\n');
    const workspace = await openAgreed(repo);
    writeFileSync(join(workspace.path!, "b.txt"), "broken\n");

    const landed = await land(workspace);

    expect(landed).toMatchObject({ state: "landed", lastLand: { ok: true } });
    expect(git(repo, "show", "main:b.txt")).toBe("repaired");
  },
  TEST_TIMEOUT_MS,
);

test(
  "without gates a landing goes ahead of a merge at its gates, which brings it in and lands on top",
  async () => {
    const repo = await registeredRepo();
    const [atGates, opened] = [join(factoryHome(), "at-gates"), join(factoryHome(), "opened")];
    commitOnMain(repo, "factory.yaml", `gates: []\ntask_gates: [["sh", "-c", "echo >> ${atGates}; until [ -e ${opened} ]; do sleep 0.1; done"]]\n`);
    const [slow, urgent] = [await openAgreed(repo), await openAgreed(repo)];
    writeFileSync(join(slow.path!, "slow.txt"), "slow\n");
    writeFileSync(join(urgent.path!, "urgent.txt"), "urgent\n");
    await callAction("workspaces.land", { id: slow.id });
    await until(async () => existsSync(atGates), LAND_TIMEOUT_MS);

    await callAction("workspaces.land", { id: urgent.id, skipGates: true });
    const landed = await landEnded(urgent.id);
    const slowMeanwhile = (await findWorkspace(slow.id)).state;
    writeFileSync(opened, "");
    const slowLanded = await landEnded(slow.id);

    expect(landed).toMatchObject({ state: "landed", lastLand: { ok: true } });
    expect(slowMeanwhile).toBe("landing");
    expect(slowLanded).toMatchObject({ state: "landed", lastLand: { ok: true, commit: git(repo, "rev-parse", "main") } });
    expect(git(repo, "show", "main:urgent.txt")).toBe("urgent");
    // Its gates ran again on the moved target.
    expect(readFileSync(atGates, "utf8")).toBe("\n\n");
  },
  TEST_TIMEOUT_MS,
);

test.each([
  ["task_gates", `gates: ${PASSING}\ntask_gates: ${FAILING}\n`],
  ["gates and no task_gates", `gates: ${FAILING}\n`],
])(
  "gates_at_task_merge false, failing %s: the landing is refused",
  async (_case, gatesYaml) => {
    const repo = await registeredRepo();
    commitOnMain(repo, "factory.yaml", `${gatesYaml}gates_at_task_merge: false\n`);
    const workspace = await openAgreed(repo);
    writeFileSync(join(workspace.path!, "b.txt"), "b\n");

    expect(await land(workspace)).toMatchObject({ state: "open", lastLand: { ok: false, reason: "gates" } });
  },
  TEST_TIMEOUT_MS,
);

test(
  "a workspace whose sync's conflict markers are left is refused conflict and stays in conflict, its files as before",
  async () => {
    const repo = await registeredRepo();
    const workspace = await open(repo);
    const marked = "<<<<<<< ours\nmine\n=======\ntheirs\n>>>>>>> main\n";
    writeFileSync(join(workspace.path!, "a.txt"), marked);
    const conflict = { files: ["a.txt"], target: git(repo, "rev-parse", "main") };
    await updateWorkspace(workspace.id, (record) => ({ ...record, state: "conflict", conflict }));

    const refused = await land(workspace);

    expect(refused).toMatchObject({ state: "conflict", conflict, lastLand: { ok: false, reason: "conflict" } });
    expect(readFileSync(join(workspace.path!, "a.txt"), "utf8")).toBe(marked);
    expect(git(workspace.path!, "rev-parse", "HEAD")).toBe(conflict.target);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a land resumed after its job died, the target already at its intended commit, ends landed without a second commit",
  async () => {
    const repo = await registeredRepo();
    const workspace = await open(repo);
    const path = workspace.path!;
    writeFileSync(join(path, "b.txt"), "b\n");
    git(path, "add", "b.txt");
    git(path, "commit", "-qm", "feat: add b");
    const before = git(repo, "rev-parse", "main");
    const commit = git(path, "rev-parse", "HEAD");
    git(repo, "merge", "-q", "--ff-only", commit);
    await updateWorkspace(workspace.id, (record) => ({ ...record, state: "landing" }));
    await recordLandIntent(workspace.id, { commit, before });

    await callAction("workspaces.get", { id: workspace.id });
    const landed = await landEnded(workspace.id);

    expect(landed).toMatchObject({ state: "landed", path: null, lastLand: { ok: true, commit } });
    expect(commitCount(repo)).toBe(2);
    expect(git(repo, "rev-parse", "main")).toBe(commit);
  },
  TEST_TIMEOUT_MS,
);

test("a sandbox's reads resume no interrupted land or review", async () => {
  process.env.FACTORY_SANDBOX_ENV = "";
  const repo = await registeredRepo();
  const [landing, reviewing] = [await open(repo), await open(repo)];
  await updateWorkspace(landing.id, (record) => ({ ...record, state: "landing" }));
  await updateWorkspace(reviewing.id, (record) => ({ ...record, state: "reviewing", review: { state: "running" } }));

  await callAction("workspaces.list", { repo });
  await callAction("workspaces.get", { id: landing.id });
  await callAction("workspaces.get", { id: reviewing.id });

  // A runner's log is created as it is spawned.
  expect([landJob.files(landing.id).log, reviewJob.files(reviewing.id).log].filter(existsSync)).toEqual([]);
});

test(
  "a land resumed whose finishing throws after the target holds the intent's commit stays landing: not refused, its intent kept",
  async () => {
    const repo = await registeredRepo();
    const workspace = await open(repo);
    const path = workspace.path!;
    writeFileSync(join(path, "b.txt"), "b\n");
    git(path, "add", "b.txt");
    git(path, "commit", "-qm", "feat: add b");
    const commit = git(path, "rev-parse", "HEAD");
    git(repo, "merge", "-q", "--ff-only", commit);
    await updateWorkspace(workspace.id, (record) => ({ ...record, state: "landing" }));
    // A `before` the repository does not hold: the resume's read of the files at it throws.
    await recordLandIntent(workspace.id, { commit, before: "0".repeat(40) });

    await callAction("workspaces.get", { id: workspace.id });
    const ended = await landEnded(workspace.id);

    expect(ended).toMatchObject({ state: "landing", lastLand: null });
    expect(existsSync(join(factoryHome(), "workspace-lands", `${workspace.id}.intent.json`))).toBe(true);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a land that failed for another reason than its markers keeps the conflict of a workspace in conflict",
  async () => {
    const repo = await registeredRepo();
    const workspace = await open(repo);
    const conflict = { files: ["a.txt"], target: "main" };
    await updateWorkspace(workspace.id, (record) => ({ ...record, state: "conflict", conflict, path: join(workspace.path!, "missing") }));

    const failed = await land(workspace);

    expect(failed).toMatchObject({ state: "conflict", conflict, lastLand: { ok: false, reason: "failed" } });
  },
  TEST_TIMEOUT_MS,
);

test(
  "another host's landing during the gates is taken in and the gates run again on top of it",
  async () => {
    const repo = await registeredRepo();
    const elsewhere = mkdtempSync(join(tmpdir(), "factory-other-host-"));
    const [remote, other, runs] = ["remote.git", "other", "gate-runs"].map((name) => join(elsewhere, name));
    // The first run is the repairing one, before the commit. The other host lands during the second, the landing's own gates.
    const gate = `if [ -e theirs.txt ]; then echo with >> ${runs}; else echo without >> ${runs}; fi; [ $(wc -l < ${runs}) -ne 2 ] || git -C ${other} push -q origin main`;
    commitOnMain(repo, "factory.yaml", `push: true\ngates: [["sh", "-c", ${JSON.stringify(gate)}]]\nmerge_gates: []\n`);
    git(repo, "clone", "-q", "--bare", ".", remote);
    git(repo, "remote", "add", "origin", remote);
    git(repo, "fetch", "-q", "origin");
    git(repo, "branch", "-q", "--set-upstream-to=origin/main", "main");
    git(repo, "clone", "-q", remote, other);
    commitOnMain(other, "theirs.txt", "theirs\n");
    const workspace = await openAgreed(repo);
    writeFileSync(join(workspace.path!, "b.txt"), "b\n");

    expect(await land(workspace)).toMatchObject({ state: "landed", lastLand: { ok: true } });

    expect(readFileSync(runs, "utf8")).toBe("without\nwithout\nwith\n");
    expect(git(repo, "show", "main:theirs.txt")).toBe("theirs");
    expect(git(repo, "show", "main:b.txt")).toBe("b");
  },
  TEST_TIMEOUT_MS,
);

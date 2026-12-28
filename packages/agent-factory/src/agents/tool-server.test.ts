/**
 * The tool server (`tool-server.ts`, `tool-server-runner.ts`) on the Pi engine with harness-bridge's fake native Pi, a
 * factory home of the file's own and harness-bridge's MCP test client.
 */
import { afterAll, beforeAll, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { cp, mkdir, mkdtemp, readFile, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Engine, HarnessId, ModelId, SessionId } from "harness-bridge";
import { PLANNER_DONE } from "agent-definitions/contracts";
import { agentActions, factoryToolDescription, factoryToolParameters } from "../actions/factory-tool.ts";
import { connectPi } from "harness-bridge/pi";
import { fakePiNativeCommand } from "../../../harness-bridge/test/support/fakePi.ts";
import { stopService } from "../../../harness-bridge/src/pi/client.ts";
import { callMcpTool, initializeMcp, listMcpTools, type McpHttpEntry } from "../../../harness-bridge/test/support/mcpClient.ts";
import { connectEngine } from "../base/engine.ts";
import { agentConfigPath } from "../base/settings.ts";
import { ownFactoryRoot } from "../base/release-roots.ts";
import { releasesDir } from "../base/home.ts";
import { fakePiEngine, until, type FakePiEngine } from "../base/base-test-kit.ts";
import { stopToolServer, TASK_ENTRY, writeSession } from "../task/core-test-kit.ts";
import { writeTask, type TaskRecord } from "../task/tasks.ts";
import { openQuestions, pendingMessages, pendingPosts, pointClientAt, postMessage, type PoolQuestion } from "./message-client.ts";
import { openHandOver, readHandOver } from "./hand-over.ts";
import { openMessageHost } from "./message-host.ts";
import type { PoolKindName } from "./messages.ts";
import { bindGrant, deliveryRecordPath, issueGrant, recordDelivery, revokeGrant, revokeSession, supervisorBindingPath, threadRecordPath, toolServerFor, toolServerPaths, type DeliveryRecord, type SupervisorBinding, type ThreadRecord } from "./tool-server.ts";

const ENGINE_START_TIMEOUT_MS = 60_000;
const WAKE_TIMEOUT_MS = 60_000;
const RELEASE_TEST_TIMEOUT_MS = 90_000;
const EMPTY_AGENT = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

let pi: FakePiEngine;
let engine: Engine;
let root: string;
let workspace: string;
const previousAgentDir = process.env.PI_CODING_AGENT_DIR;

async function writeThreadRecord(session: string, record: Omit<ThreadRecord, "systemPrompt" | "startedAt" | "workspace">): Promise<void> {
  await mkdir(join(threadRecordPath(session), ".."), { recursive: true });
  await writeFile(threadRecordPath(session), JSON.stringify({ ...record, systemPrompt: "", startedAt: 0, workspace }));
}

/** An MCP entry of a grant for `tools`, bound to `session`. */
async function boundEntry(role: string, tools: string[], session: string): Promise<McpHttpEntry> {
  const grant = { role, tools };
  const server = await toolServerFor(grant);
  const issued = server.issue(grant);
  await issued.bind(session as SessionId);
  const { url, headers } = issued.mcpServer as { url: string; headers: Record<string, string> };
  const entry = { url, headers };
  await initializeMcp(entry);
  return entry;
}

const serverPid = async () => (await readFile(toolServerPaths().lock, "utf8")).split(" ")[0]!;
const serverCommandLine = async () => (await readFile(`/proc/${await serverPid()}/cmdline`, "utf8")).split("\0");

/** A second release of the factory: a copy of this package, made once. */
async function otherRelease(): Promise<string> {
  const release = join(root, "other-release");
  if (existsSync(release)) return release;
  await cp(ownFactoryRoot, release, { recursive: true });
  await symlink(join(ownFactoryRoot, "..", "..", "node_modules"), join(release, "node_modules"));
  return release;
}

const currentLink = () => join(releasesDir(), "current");

async function makeCurrent(release: string): Promise<void> {
  await mkdir(releasesDir(), { recursive: true });
  await symlink(release, currentLink());
}

/** A blocked task whose origin is `origin`: a notice its supervisor is woken with. `digits`: the 8 its id starts with. */
async function blockedTaskOf(origin: string, digits: string): Promise<TaskRecord> {
  const record: TaskRecord = {
    id: `${digits}-0000-4000-8000-000000000000`,
    repo: join(root, "repo"),
    branch: "task-1",
    title: "task 1",
    sessionId: `session-blocked-${digits}`,
    sessionDir: join(process.env.PI_CODING_AGENT_DIR!, "factory", "sessions", "repo"),
    createdAt: "2026-01-01T00:00:00.000Z",
    tag: "team/a",
    plan: null,
    wave: null,
    start: "",
    origin,
  };
  const blocked = { type: "custom", customType: "factory-state", data: { state: "blocked", round: 1, reason: "gates_failed" }, timestamp: "2026-01-01T00:01:00.000Z" };
  writeSession(record, [TASK_ENTRY, blocked]);
  await writeTask(record);
  return record;
}

beforeAll(async () => {
  root = await realpath(await mkdtemp(join(tmpdir(), "tool-server-test-")));
  workspace = join(root, "workspace");
  await mkdir(workspace);
  process.env.PI_CODING_AGENT_DIR = join(root, "agent");
  await mkdir(join(root, "agent", "factory"), { recursive: true });
  pi = fakePiEngine(root);
  await writeFile(agentConfigPath(), pi.agentsYaml());
  engine = (await connectEngine(() => {}))!;
}, ENGINE_START_TIMEOUT_MS);

afterAll(async () => {
  await stopToolServer();
  await engine?.close();
  await pi?.stop();
  process.env.PI_CODING_AGENT_DIR = previousAgentDir;
  await rm(root, { recursive: true, force: true });
});

/** Prints the workspace the call runs in and the `GIT_DIR` it got. */
const PRINT_CWD_AND_VALUE = { args: ["rev-parse", "--show-toplevel", "--git-dir"] };
const echo = (word: string) => ({ args: ["rev-parse", "--sq-quote", word] });

test("a bound grant lists its tools and runs them with the thread record's values, also after a restart", async () => {
  const gitDir = join(root, "values-repo", ".git");
  await Bun.spawn(["git", "init", "--quiet", join(gitDir, "..")]).exited;
  await writeThreadRecord("session-scout", { role: "scout", values: { GIT_DIR: gitDir } });
  const entry = await boundEntry("scout", ["git", "map_read"], "session-scout");
  const printed = { text: `${workspace}\n${gitDir}\n`, isError: false };

  const listed = await listMcpTools(entry);
  expect(listed.map((tool) => tool.name).sort()).toEqual(["git", "map_read"]);
  expect(await callMcpTool(entry, "git", PRINT_CWD_AND_VALUE)).toEqual(printed);

  await stopToolServer();
  await toolServerFor({ role: "scout", tools: [] });
  expect(await callMcpTool(entry, "git", PRINT_CWD_AND_VALUE)).toEqual(printed);
});

test("a bound supervisor grant revoked by id answers 401, and the binding goes with the session's last token", async () => {
  const session = (await engine.createSession({ agent: EMPTY_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
  const boundSupervisorGrant = async () => {
    const { grant, mcpServer } = await issueGrant({ role: "supervisor", tools: ["factory"] });
    await bindGrant(grant, session);
    const { url, headers } = mcpServer as { url: string; headers: Record<string, string> };
    return { grant, entry: { url, headers } };
  };
  const statusOf = async ({ url, headers }: McpHttpEntry) => (await fetch(url, { method: "POST", headers, body: "{}" })).status;
  const earlier = await boundSupervisorGrant();
  const later = await boundSupervisorGrant();

  await revokeGrant(later.grant);

  expect(await statusOf(later.entry)).toBe(401);
  await initializeMcp(earlier.entry);
  expect((await listMcpTools(earlier.entry)).map((tool) => tool.name)).toEqual(["factory"]);
  expect(existsSync(supervisorBindingPath(session))).toBe(true);

  await revokeGrant(earlier.grant);

  expect(await statusOf(earlier.entry)).toBe(401);
  expect(existsSync(supervisorBindingPath(session))).toBe(false);
});

test("a coder's thread is listed its own factory actions and an orchestrator's thread its own", async () => {
  for (const role of ["coder", "orchestrator"] as const) {
    const entry = await boundEntry(role, ["factory"], `session-listing-${role}`);
    const actions = agentActions(role);

    expect<unknown>(await listMcpTools(entry)).toEqual([{ name: "factory", description: factoryToolDescription(actions), inputSchema: factoryToolParameters(actions) }]);
  }
});

test("a thread that an older release granted factory_message still calls the message tool by that name", async () => {
  const entry = await boundEntry("scout", ["factory_message"], "session-of-older-release");
  expect((await callMcpTool(entry, "factory_message", { action: "list" })).text).toContain("You are in no pool");
});

test("two threads of one role are each listed report_finding with the categories of their own record", async () => {
  for (const name of ["style", "speed"]) {
    const session = `session-finding-${name}`;
    await writeThreadRecord(session, { role: "scout", values: {}, findingCategories: { [name]: "What belongs here." } });
    const [listed] = await listMcpTools(await boundEntry("scout", ["report_finding"], session));
    expect(listed).toMatchObject({ name: "report_finding", inputSchema: { properties: { category: { enum: [name] } } } });
  }
});

test("a planner's thread is listed its hand-over tool as it was started with it, and its call is stored with its session", async () => {
  const older = { ...PLANNER_DONE, description: "The older one" };
  const done = { summary: "one link less", proposals: [], goal_conflicts: [] };
  const session = { dir: join(root, "planner-session"), id: "run-1" };
  await writeThreadRecord("session-planner", { role: "planner", values: {}, session, contracts: [older] });
  await openHandOver(session, { contract: older, expect: "required" });
  const entry = await boundEntry("planner", [older.name], "session-planner");

  const listed = (await listMcpTools(entry)).find(({ name }) => name === older.name);
  expect(listed).toMatchObject({ description: older.description, inputSchema: older.schema });
  await callMcpTool(entry, older.name, done);
  expect(await readHandOver(session, PLANNER_DONE)).toMatchObject({ kind: "accepted", value: done });
});

test("two dependent calls of one thread sent together take effect in order while another thread's call does not wait", async () => {
  const launchRoot = join(root, "recording-release");
  const effects = join(root, "call-effects");
  // Holds the first call open: a running call is waited for, so the other thread's call takes any time it needs.
  const gate = join(root, "first-call-gate");
  await mkdir(join(launchRoot, "src"), { recursive: true });
  await writeFile(
    join(launchRoot, "src", "agent-call.ts"),
    `import { appendFileSync, existsSync } from "node:fs";
const { call } = await Bun.stdin.json();
while (call === "first" && !existsSync("${gate}")) await Bun.sleep(10);
appendFileSync("${effects}", call + "\\n");
console.log(JSON.stringify({ text: "done", isError: false }));`,
  );
  const orchestratorThread = async (session: string) => {
    await writeThreadRecord(session, { role: "orchestrator", values: {}, factoryRoot: launchRoot });
    return boundEntry("orchestrator", ["contract_write", "factory"], session);
  };
  // A JSON-RPC request with an id of the test's choice: the ids are the order the model wrote the calls in.
  const post = async ({ url, headers }: McpHttpEntry, id: number, method: string, params: object) => {
    const response = await fetch(url, {
      method: "POST",
      headers: { ...headers, "Content-Type": "application/json", Accept: "application/json, text/event-stream" },
      body: JSON.stringify({ jsonrpc: "2.0", id, method, params }),
    });
    return response.text();
  };
  const call = (entry: McpHttpEntry, id: number, tool: string, name: string) => post(entry, id, "tools/call", { name: tool, arguments: { call: name } });
  const effectsSoFar = async () => (await readFile(effects, "utf8")).trim().split("\n");
  const entry = await orchestratorThread("session-ordered");
  const other = await orchestratorThread("session-other");
  await post(entry, 1, "initialize", { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "test", version: "1" } });

  // The later call arrives first.
  const second = call(entry, 3, "factory", "second");
  await Bun.sleep(200);
  const first = call(entry, 2, "contract_write", "first");
  await callMcpTool(other, "factory", { call: "other" });
  expect(await effectsSoFar()).toEqual(["other"]);
  await writeFile(gate, "");
  await Promise.all([first, second]);

  expect(await effectsSoFar()).toEqual(["other", "first", "second"]);
});

test(
  "an engine session whose own Pi process is gone is woken through the engine",
  async () => {
    const session = (await engine.createSession({ agent: EMPTY_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
    const task = await blockedTaskOf(session, "0000cafe");
    await toolServerFor({ role: "scout", tools: [] });
    await writeFile(deliveryRecordPath(session), JSON.stringify({ session, pid: process.pid, start: "ended" } satisfies DeliveryRecord));
    await until(async () => JSON.stringify((await engine.transcript(session)).items).includes(task.id.slice(0, 8)), WAKE_TIMEOUT_MS);
  },
  WAKE_TIMEOUT_MS + 30_000,
);

test(
  "without the engine key the tool server uses only a service that already runs, starts at most once while there is none, and survives the service's restart",
  async () => {
    const configuredAgentDir = process.env.PI_CODING_AGENT_DIR;
    const agentDir = join(root, "agent-without-engine-key");
    const stateDir = join(agentDir, "harness-bridge");
    const startDefaultService = () => connectPi({ piCommand: fakePiNativeCommand() });
    process.env.PI_CODING_AGENT_DIR = agentDir;
    await mkdir(toolServerPaths().dir, { recursive: true });
    try {
      expect(await recordDelivery("waiting").then(() => "started", () => "failed")).toBe("failed");
      const failedStartLog = await readFile(toolServerPaths().log, "utf8");
      await recordDelivery("waiting");
      expect(await readFile(toolServerPaths().log, "utf8")).toBe(failedStartLog);
      expect(existsSync(join(stateDir, "service.log"))).toBe(false);

      const firstService = await startDefaultService();
      const session = (await firstService.createSession({ agent: EMPTY_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
      const transcriptHolds = async (service: Engine, task: TaskRecord) => JSON.stringify((await service.transcript(session)).items).includes(task.id.slice(0, 8));
      // Recorded and blocked before the tool server starts.
      const waiting = await blockedTaskOf(session, "0000face");
      await writeFile(deliveryRecordPath(session), JSON.stringify({ session, pid: process.pid, start: "ended" } satisfies DeliveryRecord));
      const { mcpServer } = await issueGrant({ role: "supervisor", tools: ["factory"] });
      await until(() => transcriptHolds(firstService, waiting), WAKE_TIMEOUT_MS);
      const unbound = mcpServer as McpHttpEntry;
      expect((await fetch(unbound.url, { method: "POST", headers: { ...unbound.headers, "Content-Type": "application/json" }, body: "{}" })).status).toBe(401);

      await firstService.close();
      await stopService(stateDir);
      const secondService = await startDefaultService();
      const later = await blockedTaskOf(session, "0000fade");
      await until(() => transcriptHolds(secondService, later), WAKE_TIMEOUT_MS);
      await secondService.close();
    } finally {
      await stopToolServer();
      await stopService(stateDir);
      process.env.PI_CODING_AGENT_DIR = configuredAgentDir;
    }
  },
  2 * WAKE_TIMEOUT_MS + 30_000,
);

test(
  "a server of another release is replaced on the next use by the current one, losing no running call, bound token or issued grant",
  async () => {
    await stopToolServer();
    const release = await otherRelease();
    await makeCurrent(release);
    await writeThreadRecord("session-kept", { role: "scout", values: {} });
    const entry = await boundEntry("scout", ["git"], "session-kept");
    const outdatedPid = await serverPid();
    expect(await serverCommandLine()).toContain(join(release, "src/agents/tool-server-runner.ts"));

    // The running call: a launching release of its own, whose agent-call answers once the test lets it.
    const launchRoot = join(root, "waiting-release");
    const started = join(root, "call-started");
    const finish = join(root, "call-finish");
    await mkdir(join(launchRoot, "src"), { recursive: true });
    await writeFile(
      join(launchRoot, "src", "agent-call.ts"),
      `import { existsSync, writeFileSync } from "node:fs";
writeFileSync("${started}", "");
while (!existsSync("${finish}")) await Bun.sleep(50);
console.log(JSON.stringify({ text: "done", isError: false }));`,
    );
    await writeThreadRecord("session-waiting", { role: "scout", values: {}, factoryRoot: launchRoot });
    const waitingEntry = await boundEntry("scout", ["git"], "session-waiting");
    const running = callMcpTool(waitingEntry, "git", {});
    await until(async () => existsSync(started), WAKE_TIMEOUT_MS);
    const issued = await issueGrant({ role: "scout", tools: ["git"] });
    await rm(currentLink());
    await makeCurrent(ownFactoryRoot);
    const nextUse = revokeSession("session-nobody");
    // The retiring server waits for the grant: give it the time to be retiring when the bind arrives.
    await Bun.sleep(500);
    await bindGrant(issued.grant, "session-kept");
    await nextUse;

    expect(await serverPid()).not.toBe(outdatedPid);
    expect(await serverCommandLine()).toContain(join(ownFactoryRoot, "src/agents/tool-server-runner.ts"));
    const justIssued = issued.mcpServer as McpHttpEntry;
    await initializeMcp(justIssued);
    for (const kept of [entry, justIssued]) {
      expect(await callMcpTool(kept, "git", echo("kept"))).toEqual({ text: " 'kept'\n", isError: false });
    }
    await writeFile(finish, "");
    expect(await running).toEqual({ text: "done", isError: false });
    await rm(currentLink());
  },
  RELEASE_TEST_TIMEOUT_MS,
);

test(
  "a message with Unicode line separators reaches the tool server and comes back whole",
  async () => {
    const text = "one\u2028two\u2029three\nfour";
    const recipient = "post:nobody/separators";
    const stored = await postMessage({ kind: "question", pool: "unserved/separators", from: "post:nobody/sender", to: recipient, text, default: null });
    expect(stored.text).toBe(text);
    expect(await openQuestions(recipient)).toEqual([stored as PoolQuestion]);
  },
  RELEASE_TEST_TIMEOUT_MS,
);

test(
  "a message posted while the tool server retires for its successor is stored once and is pending at the successor",
  async () => {
    await stopToolServer();
    await makeCurrent(await otherRelease());
    const entry = await boundEntry("scout", ["intercom"], "session-without-pool");
    const supervisorGrant = await issueGrant({ role: "supervisor", tools: ["intercom"] });
    const outdatedPid = await serverPid();
    // No kind serves the pool: its messages are neither delivered nor sent back.
    const recipient = "post:nobody/retiring";
    const post = (text: string) => postMessage({ kind: "message", pool: "unserved/retiring", from: "post:nobody/sender", to: recipient, text });
    const texts = ["before"];
    await post("before");

    await rm(currentLink());
    await makeCurrent(ownFactoryRoot);
    let isRetired = false;
    const retired = revokeSession("session-nobody").finally(() => (isRetired = true));
    const posted: Promise<unknown>[] = [];
    const toolCalls: ReturnType<typeof callMcpTool>[] = [];
    const postMeanwhile = async () => {
      const text = `message ${texts.length}`;
      texts.push(text);
      posted.push(post(text));
      toolCalls.push(callMcpTool(entry, "intercom", { action: "list" }));
      await Bun.sleep(20);
    };
    // The issued grant holds the retiring server up until it is revoked.
    while (texts.length < 10) await postMeanwhile();
    await revokeGrant(supervisorGrant.grant);
    while (!isRetired) await postMeanwhile();
    await Promise.all([retired, ...posted]);

    expect(await serverPid()).not.toBe(outdatedPid);
    expect(await pendingPosts()).toContain(recipient);
    for (const { text } of await Promise.all(toolCalls)) expect(text).toContain("You are in no pool");

    await stopToolServer();
    const kind = {
      name: "unserved" as PoolKindName,
      seatsOf: async () => [],
      members: async () => [],
      standing: async () => ({ state: "member" as const }),
    };
    const host = await openMessageHost({ kinds: [kind], engine, stateDir: toolServerPaths().dir });
    pointClientAt(host);
    try {
      const pending = await pendingMessages(recipient);
      expect(pending.map(({ message }) => message.text).sort()).toEqual(texts.sort());
    } finally {
      pointClientAt(null);
      await host.close();
      await rm(currentLink());
    }
  },
  RELEASE_TEST_TIMEOUT_MS,
);

test(
  "a client of an older release does not replace a newer server",
  async () => {
    await stopToolServer();
    await makeCurrent(join(root, "other-release"));
    await revokeSession("session-nobody");
    const newerPid = await serverPid();
    expect(await serverCommandLine()).toContain(join(root, "other-release", "src/agents/tool-server-runner.ts"));

    // This process is not of the current release, which the server is.
    await revokeSession("session-nobody");
    expect(await serverPid()).toBe(newerPid);
    await rm(currentLink());
    await stopToolServer();
  },
  RELEASE_TEST_TIMEOUT_MS,
);

test("a thread record's factoryRoot decides whose agent-call runs; a root that is gone falls back to the server's", async () => {
  const launchRoot = join(root, "launch-release");
  await mkdir(join(launchRoot, "src"), { recursive: true });
  await writeFile(join(launchRoot, "src", "agent-call.ts"), `console.log(JSON.stringify({ text: "launch release", isError: false }));`);
  await writeThreadRecord("session-launched", { role: "scout", values: {}, factoryRoot: launchRoot });
  const entry = await boundEntry("scout", ["git"], "session-launched");

  expect(await callMcpTool(entry, "git", echo("own"))).toEqual({ text: "launch release", isError: false });
  await rm(launchRoot, { recursive: true });
  expect(await callMcpTool(entry, "git", echo("own"))).toEqual({ text: " 'own'\n", isError: false });
});

test.each([
  ["a session without a thread record", "session-unrecorded", "map_read"],
  ["a tool outside the record's role", "session-architect", "git"],
])("%s answers isError", async (_case, session, tool) => {
  await writeThreadRecord("session-architect", { role: "architect", values: {} });
  const entry = await boundEntry("architect", [tool], session);
  // The git call's arguments; map_read takes none.
  const input: Parameters<typeof callMcpTool>[2] = tool === "git" ? { args: ["status"] } : {};
  expect((await callMcpTool(entry, tool, input)).isError).toBe(true);
});

test(
  "a supervisor bound with its engine session reads that session's workspace and is woken through it; binding, token and revoke go by its session",
  async () => {
    const supervisorWorkspace = join(root, "supervisor");
    await mkdir(supervisorWorkspace);
    const engineSession = (await engine.createSession({ agent: EMPTY_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace: supervisorWorkspace })).id;
    const session = "gigachad-thread-1";

    const issued = await issueGrant({ role: "supervisor", tools: ["factory"] });
    await bindGrant(issued.grant, session, engineSession);
    const binding = JSON.parse(await readFile(supervisorBindingPath(session), "utf8")) as SupervisorBinding;
    expect(binding).toMatchObject({ session, engineSession, workspace: (await engine.getSession(engineSession)).workspace });
    expect(existsSync(supervisorBindingPath(engineSession))).toBe(false);

    const entry = issued.mcpServer as McpHttpEntry;
    await initializeMcp(entry);
    expect((await callMcpTool(entry, "factory", { action: "help" })).isError).toBe(false);

    const task = await blockedTaskOf(session, "0000beef");
    const isWokenThroughEngineSession = async () => JSON.stringify((await engine.transcript(engineSession)).items).includes(task.id.slice(0, 8));
    await until(isWokenThroughEngineSession, WAKE_TIMEOUT_MS);

    await revokeSession(session);
    expect(existsSync(supervisorBindingPath(session))).toBe(false);
    const afterRevoke = await fetch(entry.url, { method: "POST", headers: { ...entry.headers, "Content-Type": "application/json" }, body: "{}" });
    expect(afterRevoke.status).toBe(401);
  },
  WAKE_TIMEOUT_MS + 30_000,
);

test("stopping the tool server passes over a lock whose server is gone", async () => {
  await stopToolServer();
  const ended = Bun.spawn(["true"]);
  await ended.exited;
  const { lock } = toolServerPaths();
  await mkdir(join(lock, ".."), { recursive: true });
  await writeFile(lock, `${ended.pid} 1\n`);
  try {
    await stopToolServer();
  } finally {
    await rm(lock, { force: true });
  }
}, 15_000);

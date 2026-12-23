/**
 * The tool server (`tool-server.ts`, `tool-server-runner.ts`) on the Pi engine with harness-bridge's fake native Pi, a
 * factory home of the file's own and harness-bridge's MCP test client.
 */
import { afterAll, beforeAll, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Engine, HarnessId, ModelId, SessionId } from "harness-bridge";
import { callMcpTool, initializeMcp, listMcpTools, type McpHttpEntry } from "../../../harness-bridge/test/support/mcpClient.ts";
import { connectEngine } from "../base/engine.ts";
import { lockHeld } from "../base/lock.ts";
import { agentConfigPath } from "../base/settings.ts";
import { stopProcesses } from "../base/spawn.ts";
import { fakePiEngine, TASK_ENTRY, until, writeSession, type FakePiEngine } from "../task/core-test-kit.ts";
import { writeTask, type TaskRecord } from "../task/tasks.ts";
import { bindGrant, issueGrant, revokeSession, supervisorBindingPath, threadRecordPath, toolServerFor, toolServerPaths, type SupervisorBinding, type ThreadRecord } from "./tool-server.ts";

const ENGINE_START_TIMEOUT_MS = 60_000;
const WAKE_TIMEOUT_MS = 60_000;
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

async function stopToolServer(): Promise<void> {
  const { lock } = toolServerPaths();
  const pid = Number((await readFile(lock, "utf8").catch(() => "")).split(" ")[0]);
  await stopProcesses(async () => ((await lockHeld(lock)) ? [pid] : []), "the tool server");
}

/** A blocked task whose origin is `origin`: a notice its supervisor is woken with. */
async function blockedTaskOf(origin: string): Promise<TaskRecord> {
  const record: TaskRecord = {
    id: "0000beef-0000-4000-8000-000000000000",
    repo: join(root, "repo"),
    branch: "task-1",
    title: "task 1",
    sessionId: "session-blocked",
    sessionDir: join(root, "agent", "factory", "sessions", "repo"),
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
  await writeFile(agentConfigPath(), pi.agentsYaml({ agents: false }));
  engine = (await connectEngine(() => {}))!;
}, ENGINE_START_TIMEOUT_MS);

afterAll(async () => {
  await stopToolServer();
  await engine?.close();
  await pi?.stop();
  process.env.PI_CODING_AGENT_DIR = previousAgentDir;
  await rm(root, { recursive: true, force: true });
});

const PRINT_VALUE_AND_CWD = { command: 'printf "%s %s" "$FACTORY_SCOUT_ID" "$PWD"' };

test("a bound grant lists its tools and runs them with the thread record's values, also after a restart", async () => {
  await writeThreadRecord("session-scout", { role: "scout", values: { FACTORY_SCOUT_ID: "scout-7" } });
  const entry = await boundEntry("scout", ["bash", "git"], "session-scout");

  const listed = await listMcpTools(entry);
  expect(listed.map((tool) => tool.name).sort()).toEqual(["bash", "git"]);
  expect(await callMcpTool(entry, "bash", PRINT_VALUE_AND_CWD)).toEqual({ text: `scout-7 ${workspace}`, isError: false });

  await stopToolServer();
  await toolServerFor({ role: "scout", tools: [] });
  expect(await callMcpTool(entry, "bash", PRINT_VALUE_AND_CWD)).toEqual({ text: `scout-7 ${workspace}`, isError: false });
});

test.each([
  ["a session without a thread record", "session-unrecorded", "bash"],
  ["a tool outside the record's role", "session-architect", "git"],
])("%s answers isError", async (_case, session, tool) => {
  await writeThreadRecord("session-architect", { role: "architect", values: {} });
  const entry = await boundEntry("architect", [tool], session);
  const input = tool === "git" ? { args: ["status"] } : PRINT_VALUE_AND_CWD;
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

    const task = await blockedTaskOf(session);
    const isWokenThroughEngineSession = async () => JSON.stringify((await engine.transcript(engineSession)).items).includes(task.id.slice(0, 8));
    await until(isWokenThroughEngineSession, WAKE_TIMEOUT_MS);

    await revokeSession(session);
    expect(existsSync(supervisorBindingPath(session))).toBe(false);
    const afterRevoke = await fetch(entry.url, { method: "POST", headers: { ...entry.headers, "Content-Type": "application/json" }, body: "{}" });
    expect(afterRevoke.status).toBe(401);
  },
  WAKE_TIMEOUT_MS + 30_000,
);

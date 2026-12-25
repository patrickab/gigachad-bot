/**
 * Factory grants of supervisor threads with an alias (contract factory-pi-engine) and of deleted threads: a fake
 * `factory` CLI recording each call, the bound grant record in a temp folder. A moved thread's Pi session id differs
 * from its thread id.
 */
import { afterEach, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { EngineError, type McpServer, type SessionId } from "harness-bridge";
import { createFactoryGrants, type FactoryCli } from "./factoryGrants.ts";

const THREAD = "thread-old-id" as SessionId;
const PI_SESSION = "pi-session-1" as SessionId;
const TOOLS = ["tasks.list"];
const ENTRY: McpServer = { name: "factory", url: "http://127.0.0.1:7/mcp", headers: { Authorization: "Bearer factory-token" } };

const folders: string[] = [];

afterEach(() => {
  for (const folder of folders.splice(0)) rmSync(folder, { recursive: true, force: true });
});

/** Factory grants over a fake CLI, recording in a temp file that holds `recorded` at first. */
function world(recorded: unknown[] = []) {
  const folder = mkdtempSync(join(tmpdir(), "factory-grants-"));
  folders.push(folder);
  const recordPath = join(folder, "factory-grants.json");
  writeFileSync(recordPath, JSON.stringify(recorded));
  const calls: { action: string; params: Record<string, unknown> }[] = [];
  const failingActions = new Set<string>();
  const cli: FactoryCli = async (action, params) => {
    calls.push({ action, params });
    if (failingActions.has(action)) throw new EngineError("unavailable", `${action} failed`);
    return action === "grants.issue" ? { grant: "grant-1", mcpServer: ENTRY } : null;
  };
  const grants = createFactoryGrants(cli, recordPath);
  const restarted = () => createFactoryGrants(cli, recordPath);
  const record = () => JSON.parse(readFileSync(recordPath, "utf8")) as Record<string, unknown>[];
  const bindCalls = () => calls.filter((call) => call.action === "grants.bind").map((call) => call.params);
  const revokeCalls = () => calls.filter((call) => call.action === "grants.revoke").map((call) => call.params);
  return { grants, restarted, record, bindCalls, revokeCalls, failingActions };
}

test("a thread served by another Pi session binds and records its engineSession", async () => {
  const { grants, record, bindCalls } = world();

  await (await grants.issue({ role: "supervisor", tools: TOOLS })).bind(THREAD, PI_SESSION);

  expect(bindCalls()).toEqual([{ grant: "grant-1", session: THREAD, engineSession: PI_SESSION }]);
  expect(record()).toEqual([{ grant: "grant-1", session: THREAD, engineSession: PI_SESSION, tools: TOOLS, mcpServer: ENTRY }]);
  expect(await grants.latestBound(THREAD, PI_SESSION)).toEqual({ mcpServer: ENTRY, tools: TOOLS });
});

test("a thread whose ids are equal binds and records without engineSession", async () => {
  for (const engineSession of [THREAD, undefined]) {
    const { grants, record, bindCalls } = world();

    await (await grants.issue({ role: "supervisor", tools: TOOLS })).bind(THREAD, engineSession);

    expect(bindCalls()).toEqual([{ grant: "grant-1", session: THREAD }]);
    expect(record()).toEqual([{ grant: "grant-1", session: THREAD, tools: TOOLS, mcpServer: ENTRY }]);
    expect(await grants.latestBound(THREAD, engineSession)).toEqual({ mcpServer: ENTRY, tools: TOOLS });
  }
});

test("a grant whose revocation failed on deletion stays recorded and is revoked at the next deletion, also after a restart", async () => {
  const other = "thread-other" as SessionId;
  const grantOf = (session: SessionId) => ({ grant: `grant-${session}`, session, tools: TOOLS, mcpServer: ENTRY });
  const living = grantOf("thread-living" as SessionId);
  const { grants, restarted, record, revokeCalls, failingActions } = world([grantOf(THREAD), grantOf(other), living]);

  failingActions.add("grants.revoke");
  await grants.revokeSession(THREAD);
  expect(record().map(({ session }) => session)).toEqual([THREAD, other, living.session]);

  failingActions.clear();
  await restarted().revokeSession(other);
  expect(revokeCalls()).toEqual([{ session: THREAD }, { session: other }, { session: THREAD }]);
  expect(record()).toEqual([living]);
});

test("a moved thread's grant recorded without engineSession is not its latest bound grant", async () => {
  const recordedBefore = { grant: "grant-before", session: THREAD, tools: TOOLS, mcpServer: ENTRY };
  const { grants } = world([recordedBefore]);

  expect(await grants.latestBound(THREAD, PI_SESSION)).toBeUndefined();
});

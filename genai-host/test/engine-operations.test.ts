/** The engine bridge's session deletion and factory grants, and the factory command that issues them. */
import { expect, test } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { EngineError, type Engine } from "harness-bridge";
import type { RunningToolServer } from "harness-bridge/tools";
import { callFactoryCli, createFactoryGrants, type FactoryCli } from "../src/engine/factoryGrants.ts";
import { createEngineBridge } from "../src/engine/index.ts";
import { callBridge, fakeFactoryCommand, missingFactoryCommand, temporaryFolder } from "./support/fixtures.ts";
import { NO_RECORDS } from "./support/toolServer.ts";

type Call = { method: string; args: unknown[] };

test("the tool host learns a session once deleteSession succeeded, and nothing when it failed", async () => {
  const deleted: string[] = [];
  async function deleteSession(isRefused: boolean): Promise<number> {
    const engine = sessionEngine([], isRefused ? "deleteSession" : undefined);
    const bridge = createEngineBridge({ connect: async () => engine });
    bridge.serveTools({ server: recordingToolServer([]), sessionDeleted: (session) => void deleted.push(session) }, { records: NO_RECORDS });
    return (await callBridge(bridge, "deleteSession", ["session-1"])).status;
  }

  expect({ status: await deleteSession(true), deleted }).toEqual({ status: 409, deleted: [] });
  expect({ status: await deleteSession(false), deleted }).toEqual({ status: 200, deleted: ["session-1"] });
});

test("the tool host learns an archived session, not an unarchived one", async () => {
  const archived: string[] = [];
  const engine = { archive: async () => undefined, close: async () => undefined } as unknown as Engine;
  const bridge = createEngineBridge({ connect: async () => engine });
  bridge.serveTools({ server: recordingToolServer([]), sessionArchived: (session) => void archived.push(session) }, { records: NO_RECORDS });

  await callBridge(bridge, "archive", ["session-1", false]);
  expect(archived).toEqual([]);
  await callBridge(bridge, "archive", ["session-1", true]);
  expect(archived).toEqual(["session-1"]);
});

type FactoryCall = { action: string; params: Record<string, unknown> };

const SESSION = { id: "session-7", model: "m" };
const FACTORY_ENTRY = { name: "factory", url: "http://127.0.0.1:1/mcp", headers: { Authorization: "Bearer t" } };
const GIGACHAD_ENTRY = { name: "gigachad", url: "http://127.0.0.1:2/mcp" };

function roleFile(name: string, serverTools?: string): string {
  const serverToolsBlock = serverTools === undefined ? "" : `serverTools:\n  ${serverTools}\n`;
  return `---\nname: ${name}\ndefaults:\n  harness: pi-bare\n  model: m\ntools: [read]\n${serverToolsBlock}---\nYou work.`;
}

const ROLE_FILES: Record<string, string> = {
  "supervisor.role.md": roleFile("supervisor", "factory: [factory, brainstorm]"),
  "both.role.md": roleFile("both", "gigachad: [terminal]\n  factory: [factory]"),
  "plain.role.md": roleFile("plain"),
  "stranger.role.md": roleFile("stranger", "other: [tool]"),
};

/** A factory CLI that records each call, answers `grants.issue` with a grant and fails `failingAction`. */
function recordingFactory(calls: FactoryCall[], failingAction?: string): FactoryCli {
  return async (action, params) => {
    calls.push({ action, params });
    if (action === failingAction) throw new EngineError("unavailable", `${action} failed`);
    return action === "grants.issue" ? { grant: "grant-1", mcpServer: FACTORY_ENTRY } : null;
  };
}

/** An engine starting and deleting `SESSION`; `failingMethod` refuses `conflict`. */
function sessionEngine(calls: Call[], failingMethod?: string): Engine {
  const answer = (method: string, result: unknown) => async (...args: unknown[]) => {
    calls.push({ method, args });
    if (method === failingMethod) throw new EngineError("conflict", `${method} refused`);
    return result;
  };
  const methods = { createSession: answer("createSession", SESSION), deleteSession: answer("deleteSession", undefined) };
  return { ...methods, close: async () => undefined } as unknown as Engine;
}

/** A tool server named gigachad that records the roles it issued grants for; nothing listens. */
function recordingToolServer(issuedRoles: string[]): RunningToolServer {
  const grant = { mcpServer: GIGACHAD_ENTRY, bind: async () => {}, revoke: async () => {} };
  const issue = ({ role }: { role: string }) => (issuedRoles.push(role), grant);
  return { name: "gigachad", url: "http://127.0.0.1:2", issue, latestGrant: () => undefined, revoke: async () => {}, wake: async () => {}, status: () => {}, notice: () => {}, close: async () => {} } as unknown as RunningToolServer;
}

function startGrantBridge(options: { failingAction?: string; failingMethod?: string } = {}) {
  const rolesDirectory = temporaryFolder();
  for (const [name, content] of Object.entries(ROLE_FILES)) writeFileSync(join(rolesDirectory, name), content);
  const factoryCalls: FactoryCall[] = [];
  const engineCalls: Call[] = [];
  const gigachadIssues: string[] = [];
  const factoryGrants = createFactoryGrants(recordingFactory(factoryCalls, options.failingAction));
  const connect = async () => sessionEngine(engineCalls, options.failingMethod);
  const bridge = createEngineBridge({ connect, rolesDirectory, globalPlaceFile: null, factoryGrants });
  bridge.serveTools({ server: recordingToolServer(gigachadIssues) }, { records: NO_RECORDS });
  const call = async (method: string, args: unknown[]) => {
    const response = await callBridge(bridge, method, args);
    return { status: response.status, body: (await response.json()) as { result?: unknown; error?: { code: string } } };
  };
  return { factoryCalls, engineCalls, gigachadIssues, call, workspace: rolesDirectory };
}

test("a factory role's thread gets its grant issued before the start and bound to the new session", async () => {
  const { factoryCalls, engineCalls, call, workspace } = startGrantBridge();

  const started = await call("createSession", [{ role: "supervisor", workspace }]);

  expect(started.status).toBe(200);
  expect(factoryCalls).toEqual([
    { action: "grants.issue", params: { role: "supervisor", tools: ["factory", "brainstorm"] } },
    { action: "grants.bind", params: { grant: "grant-1", session: "session-7" } },
  ]);
  const agent = (engineCalls[0]!.args[0] as { agent: { mcpServers: unknown[] } }).agent;
  expect(agent.mcpServers).toEqual([FACTORY_ENTRY]);
});

test("a failed start revokes the issued factory grant", async () => {
  const { factoryCalls, call, workspace } = startGrantBridge({ failingMethod: "createSession" });

  const started = await call("createSession", [{ role: "supervisor", workspace }]);

  expect(started.status).toBe(409);
  expect(factoryCalls.slice(1)).toEqual([{ action: "grants.revoke", params: { grant: "grant-1" } }]);
});

test("a failing bind revokes the issued grant, deletes the new session and fails the start", async () => {
  const { factoryCalls, engineCalls, call, workspace } = startGrantBridge({ failingAction: "grants.bind" });

  const started = await call("createSession", [{ role: "supervisor", workspace }]);

  expect({ status: started.status, code: started.body.error?.code }).toEqual({ status: 503, code: "unavailable" });
  expect(factoryCalls.slice(2)).toEqual([{ action: "grants.revoke", params: { grant: "grant-1" } }]);
  expect(engineCalls.slice(1)).toEqual([{ method: "deleteSession", args: ["session-7"] }]);
});

test("a failed issue fails the start: no session is created and no gigachad grant issued", async () => {
  const { factoryCalls, engineCalls, gigachadIssues, call, workspace } = startGrantBridge({ failingAction: "grants.issue" });

  const started = await call("createSession", [{ role: "both", workspace }]);

  expect({ status: started.status, code: started.body.error?.code }).toEqual({ status: 503, code: "unavailable" });
  expect({ engineCalls, gigachadIssues, factoryActions: factoryCalls.map(({ action }) => action) }).toEqual({
    engineCalls: [],
    gigachadIssues: [],
    factoryActions: ["grants.issue"],
  });
});

test("deleting a granted thread revokes its session once; deleting any other thread runs no CLI", async () => {
  const { factoryCalls, call, workspace } = startGrantBridge();
  await call("createSession", [{ role: "supervisor", workspace }]);
  factoryCalls.length = 0;

  await call("deleteSession", ["session-7"]);
  await call("deleteSession", ["session-7"]);
  await call("deleteSession", ["session-other"]);

  expect(factoryCalls).toEqual([{ action: "grants.revoke", params: { session: "session-7" } }]);
});

test("a role without serverTools.factory never runs the factory CLI", async () => {
  const { factoryCalls, gigachadIssues, call, workspace } = startGrantBridge();

  const started = await call("createSession", [{ role: "plain", workspace }]);
  await call("deleteSession", ["session-7"]);

  expect({ status: started.status, factoryCalls, gigachadIssues }).toEqual({ status: 200, factoryCalls: [], gigachadIssues: [] });
});

test("a role naming a server other than gigachad or factory is refused invalid_input", async () => {
  const { factoryCalls, engineCalls, call, workspace } = startGrantBridge();

  const started = await call("createSession", [{ role: "stranger", workspace }]);

  expect({ status: started.status, code: started.body.error?.code }).toEqual({ status: 400, code: "invalid_input" });
  expect({ factoryCalls, engineCalls }).toEqual({ factoryCalls: [], engineCalls: [] });
});

test("the factory CLI runs as `<action> <json> --call` and answers its result", async () => {
  const calledArguments = fakeFactoryCommand({ result: { ok: true } });

  const result = await callFactoryCli("grants.bind", { grant: "g", session: "s" });

  expect(result).toEqual({ ok: true });
  expect(await calledArguments()).toEqual(["grants.bind", '{"grant":"g","session":"s"}', "--call"]);
});

test("a factory CLI refusal or failure becomes the EngineError the caller sees", async () => {
  const cases = [
    { stdout: '{"error":{"code":"invalid","message":"bad"}}', exitCode: 2, expected: "invalid_input" },
    { stdout: '{"error":{"code":"failed","message":"broke"}}', exitCode: 1, expected: "unavailable" },
    { stdout: "not json", exitCode: 1, expected: "unavailable" },
    { stdout: '{"result":null}', exitCode: 1, expected: "unavailable" },
  ];
  for (const { stdout, exitCode, expected } of cases) {
    fakeFactoryCommand(stdout, exitCode);
    const error = await callFactoryCli("grants.issue", {}).catch((caught: unknown) => caught);
    expect({ stdout, code: error instanceof EngineError ? error.code : String(error) }).toEqual({ stdout, code: expected });
  }

  missingFactoryCommand();
  const missing = await callFactoryCli("grants.issue", {}).catch((caught: unknown) => caught);
  expect(missing instanceof EngineError ? missing.code : String(missing)).toBe("unavailable");
});

/**
 * The model switch, commands, keyed messages, dialogs, thread deletion, pending messages, turn removal, the context breakdown and a
 * thread's usage reach the engine through `POST /engine/call` (contract engine-host-api), over a fake `Engine` in place
 * of the Pi engine: no capability placeholder answers them, and an engine lacking one (an outdated harness-bridge
 * install) is a server fault. The pin having them is checked by the types gate through the bridge's `keyof Engine`
 * method list.
 *
 * Factory grants (contract thread-supervisor, section 3): with the `factory` CLI replaced by a recording runner, or by a
 * stub script through `AGENT_FACTORY_CLI`, thread starts, imports and deletions issue, bind and revoke its grants.
 */
import { afterEach, expect, test } from "bun:test";
import type { Server } from "bun";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { EngineError, type Engine } from "harness-bridge";
import type { RunningToolServer } from "harness-bridge/tools";
import { callFactoryCli, createFactoryGrants, type FactoryCli } from "../src/engine/factoryGrants.ts";
import { createEngineBridge, type EngineBridge } from "../src/engine/index.ts";

type Call = { method: string; args: unknown[] };

const OPERATIONS: { method: string; args: unknown[]; answer: unknown }[] = [
  { method: "setModel", args: ["session-1", { model: "m2", thinking: "high" }], answer: { id: "session-1", model: "m2" } },
  { method: "commands", args: ["session-1"], answer: [{ name: "compact", description: "Compact", source: "builtin" }] },
  { method: "runCommand", args: ["session-1", { name: "compact", args: "" }], answer: "turn-2" },
  { method: "sendOnce", args: ["session-1", { message: [{ type: "text", text: "hi" }], key: "message-1" }], answer: { turn: "turn-3", isRepeat: true } },
  { method: "sentTurn", args: ["session-1", "message-1"], answer: "turn-3" },
  { method: "pendingDialogs", args: ["session-1"], answer: [{ requestId: "dialog-1", kind: "confirm" }] },
  { method: "answerDialog", args: ["dialog-1", { confirmed: true }], answer: null },
  { method: "deleteSession", args: ["session-1"], answer: null },
  { method: "requireDeletable", args: ["session-1"], answer: null },
  { method: "pendingMessages", args: ["session-1"], answer: [{ id: "m-1", delivery: "queue", text: "next", at: "2025-01-01T00:00:00Z" }] },
  { method: "removeTurn", args: ["session-1", "turn-2", { dryRun: true, restoreFiles: false }], answer: ["turn-2", "turn-3"] },
  {
    method: "contextBreakdown",
    args: ["session-1"],
    answer: {
      usedTokens: 1200,
      windowTokens: 200000,
      systemPrompt: { tokens: 300, estimated: false },
      contextFiles: [{ path: "AGENTS.md", tokens: 100, estimated: true }],
      builtinTools: { tokens: 400, estimated: false },
      mcpServers: [{ name: "gigachad", tokens: 200, estimated: true }],
      conversation: { tokens: 200, estimated: false },
    },
  },
  {
    method: "sessionUsage",
    args: ["session-1"],
    answer: { inputTokens: 10, outputTokens: 20, cacheReadTokens: 30, cacheWriteTokens: 40, costUsd: null },
  },
];

let server: Server<undefined> | undefined;
const temporaryFolders: string[] = [];
const savedFactoryCli = process.env.AGENT_FACTORY_CLI;

afterEach(() => {
  server?.stop(true);
  server = undefined;
  for (const folder of temporaryFolders.splice(0)) rmSync(folder, { recursive: true, force: true });
  if (savedFactoryCli === undefined) delete process.env.AGENT_FACTORY_CLI;
  else process.env.AGENT_FACTORY_CLI = savedFactoryCli;
});

function temporaryFolder(): string {
  const folder = mkdtempSync(join(tmpdir(), "engine-factory-grants-"));
  temporaryFolders.push(folder);
  return folder;
}

/** An engine whose operations, all but `missing`, record their calls and answer as `OPERATIONS` says. */
function fakeEngine(calls: Call[], missing?: string): Engine {
  const present = OPERATIONS.filter(({ method }) => method !== missing);
  const methods = present.map(({ method, answer }) => [
    method,
    async (...args: unknown[]) => {
      calls.push({ method, args });
      return answer ?? undefined;
    },
  ]);
  return { ...Object.fromEntries(methods), close: async () => undefined } as unknown as Engine;
}

function serveBridge(calls: Call[], missing?: string, deleted: string[] = []): string {
  const bridge = createEngineBridge({ connect: async () => fakeEngine(calls, missing) });
  bridge.onSessionDeleted((session) => deleted.push(session));
  return serve(bridge);
}

function serve(bridge: EngineBridge): string {
  server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(request) {
      return (await bridge.handle(request, new URL(request.url))) ?? new Response("not found", { status: 404 });
    },
    // Bun's default answer to a thrown error, without the stack trace `bun test` reports as a failure.
    error: () => new Response("internal error", { status: 500 }),
  });
  return `http://127.0.0.1:${server.port}`;
}

test("each operation reaches the engine with its arguments and answers the engine's result", async () => {
  const calls: Call[] = [];
  const address = serveBridge(calls);

  for (const { method, args, answer } of OPERATIONS) {
    const response = await fetch(`${address}/engine/call`, { method: "POST", body: JSON.stringify({ method, args }) });
    expect({ method, status: response.status, body: await response.json() }).toEqual({ method, status: 200, body: { result: answer } });
  }

  expect(calls).toEqual(OPERATIONS.map(({ method, args }) => ({ method, args })));
});

test("the deletion listener learns a session once deleteSession succeeded, and nothing when it failed", async () => {
  const deleted: string[] = [];
  const failing = serveBridge([], "deleteSession", deleted);
  const failed = await fetch(`${failing}/engine/call`, { method: "POST", body: JSON.stringify({ method: "deleteSession", args: ["session-1"] }) });
  expect({ status: failed.status, deleted }).toEqual({ status: 500, deleted: [] });
  server?.stop(true);

  const address = serveBridge([], undefined, deleted);
  const response = await fetch(`${address}/engine/call`, { method: "POST", body: JSON.stringify({ method: "deleteSession", args: ["session-1"] }) });

  expect({ status: response.status, deleted }).toEqual({ status: 200, deleted: ["session-1"] });
});

// --- Factory grants ---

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
  return { name: "gigachad", url: "http://127.0.0.1:2", issue, revoke: async () => {}, wake: async () => {}, status: () => {}, notice: () => {}, close: async () => {} } as unknown as RunningToolServer;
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
  bridge.serveTools(recordingToolServer(gigachadIssues));
  const address = serve(bridge);
  const call = async (method: string, args: unknown[]) => {
    const response = await fetch(`${address}/engine/call`, { method: "POST", body: JSON.stringify({ method, args }) });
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

/** Point `AGENT_FACTORY_CLI` at a script printing `stdout` and exiting `exitCode`, its arguments saved to `args.txt`. */
function stubFactoryCli(stdout: string, exitCode: number): string {
  const folder = temporaryFolder();
  const script = join(folder, "factory");
  writeFileSync(script, `#!/bin/sh\nprintf '%s\\n' "$@" > '${folder}/args.txt'\nprintf '%s\\n' '${stdout}'\nexit ${exitCode}\n`);
  chmodSync(script, 0o755);
  process.env.AGENT_FACTORY_CLI = script;
  return folder;
}

test("the factory CLI runs as `<action> <json> --call` and answers its result", async () => {
  const folder = stubFactoryCli('{"result":{"ok":true}}', 0);

  const result = await callFactoryCli("grants.bind", { grant: "g", session: "s" });

  expect(result).toEqual({ ok: true });
  expect(await Bun.file(join(folder, "args.txt")).text()).toBe('grants.bind\n{"grant":"g","session":"s"}\n--call\n');
});

test("a factory CLI refusal or failure becomes the EngineError the caller sees", async () => {
  const cases = [
    { stdout: '{"error":{"code":"invalid","message":"bad"}}', exitCode: 2, expected: "invalid_input" },
    { stdout: '{"error":{"code":"failed","message":"broke"}}', exitCode: 1, expected: "unavailable" },
    { stdout: "not json", exitCode: 1, expected: "unavailable" },
    { stdout: '{"result":null}', exitCode: 1, expected: "unavailable" },
  ];
  for (const { stdout, exitCode, expected } of cases) {
    stubFactoryCli(stdout, exitCode);
    const error = await callFactoryCli("grants.issue", {}).catch((caught: unknown) => caught);
    expect({ stdout, code: error instanceof EngineError ? error.code : String(error) }).toEqual({ stdout, code: expected });
  }

  process.env.AGENT_FACTORY_CLI = join(temporaryFolder(), "missing-factory");
  const missing = await callFactoryCli("grants.issue", {}).catch((caught: unknown) => caught);
  expect(missing instanceof EngineError ? missing.code : String(missing)).toBe("unavailable");
});

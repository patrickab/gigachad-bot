/**
 * Turn-start refresh (`threadSetup.ts`) through the engine bridge's `send`, for a thread with a backend record and no
 * stored config version yet (so each first send rebuilds): a fake engine, a fake fork route that stores what it is sent
 * where the fork keeps it, a fake tool server, factory CLI and record store, role files and token state in a temp
 * folder, no global place file. The stored definition a thread starts with is harness-bridge's own translation, so the
 * reproduction in `forkDefinition.ts` is checked against it. Versions, adoption and models: `test/threadConfig.test.ts`.
 */
import { afterEach, expect, test } from "bun:test";
import type { Server } from "bun";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Engine, HarnessId, McpServer, SessionId } from "harness-bridge";
import type { ToolGrant, ToolServer } from "harness-bridge/tools";
// harness-bridge does not export its translation; the test reaches into the pinned source to guard the reproduction
import { translateDefinition } from "../../../node_modules/harness-bridge/src/t3/agentDefinition.ts";
import { createFactoryGrants, type FactoryCli } from "./factoryGrants.ts";
import { forkDefinitionStore, type ForkDefinition } from "./forkDefinition.ts";
import { createEngineBridge } from "./index.ts";
import { placeSetup, resolveThreadPlace, type ThreadConfig } from "./roleDefinition.ts";

const THREAD = "thread-1";
const HARNESS = "pi-bare" as HarnessId;
const OLD_TOKEN = "old-token";

let forkServer: Server<undefined> | undefined;
const folders: string[] = [];

afterEach(() => {
  forkServer?.stop(true);
  forkServer = undefined;
  for (const folder of folders.splice(0)) rmSync(folder, { recursive: true, force: true });
});

type RoleOptions = { extensions?: string[]; gigachadTools?: string[]; factoryTools?: string[] };

function roleFile({ extensions = ["/extensions/one.ts"], gigachadTools = ["terminal"], factoryTools }: RoleOptions = {}): string {
  const factoryLine = factoryTools ? `\n  factory: [${factoryTools.join(", ")}]` : "";
  return `---
name: worker
defaults:
  harness: pi-bare
  model: m
tools: [read, browser]
serverTools:
  gigachad: [${gigachadTools.join(", ")}]${factoryLine}
contextFiles:
  - role:guide.md
harness:
  pi-bare:
    extensions: [${extensions.join(", ")}]
---
You work.`;
}

function gigachadEntry(token: string): McpServer {
  return { name: "gigachad", url: "http://127.0.0.1:9/mcp", headers: { Authorization: `Bearer ${token}` } };
}

/** A temp world: roles, workspace, stored definitions, token state, a fork route and fakes, wired into a bridge. */
function world(options: { role?: string; tokens?: { session: string; tools: string[] }[]; hasRecord?: boolean } = {}) {
  const folder = mkdtempSync(join(tmpdir(), "thread-setup-"));
  folders.push(folder);
  const [rolesDirectory, workspace, definitionsDirectory] = ["roles", "workspace", "definitions"].map((name) => join(folder, name));
  for (const directory of [rolesDirectory!, workspace!, definitionsDirectory!]) mkdirSync(directory);
  writeFileSync(join(rolesDirectory!, "guide.md"), "guide");
  writeFileSync(join(workspace!, "AGENTS.md"), "rules");
  const writeRole = (content: string) => writeFileSync(join(rolesDirectory!, "worker.role.md"), content);
  writeRole(options.role ?? roleFile());
  const tokenStatePath = join(folder, "tool-server.json");
  const tokens = options.tokens ?? [{ session: THREAD, tools: ["terminal"] }];
  const tokenState = tokens.map(({ session, tools }) => ({ token: OLD_TOKEN, session, role: "worker", tools }));
  writeFileSync(tokenStatePath, JSON.stringify(tokenState));

  const storedPath = join(definitionsDirectory!, `${createHash("sha256").update(THREAD).digest("hex")}.json`);
  const puts: ForkDefinition[] = [];
  forkServer = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(request) {
      const body = (await request.json()) as ForkDefinition;
      puts.push(body);
      writeFileSync(storedPath, JSON.stringify(body));
      return new Response(null, { status: 204 });
    },
  });
  const definitions = forkDefinitionStore({ url: `http://127.0.0.1:${forkServer.port}`, readToken: async () => "engine-token", directory: definitionsDirectory! });

  const issues: { role: string; tools: readonly string[] }[] = [];
  const binds: string[] = [];
  const revokes: string[] = [];
  const notices: { session: string; text: string }[] = [];
  const grantOf = (mcpServer: McpServer): ToolGrant => ({
    mcpServer,
    bind: async (session) => void binds.push(`${mcpServer.name}:${session}`),
    revoke: async () => void revokes.push(mcpServer.name),
  });
  const toolServer = {
    name: "gigachad",
    url: "http://127.0.0.1:9",
    issue: (grant: { role: string; tools: readonly string[] }) => (issues.push(grant), grantOf(gigachadEntry(`fresh-${issues.length}`))),
    revoke: async (session: SessionId) => void revokes.push(`session:${session}`),
    notice: (session: SessionId, notice: { text: string }) => void notices.push({ session, text: notice.text }),
  } as unknown as ToolServer;

  const factoryCalls: string[] = [];
  const factoryCli: FactoryCli = async (action) => {
    factoryCalls.push(action);
    if (action !== "grants.issue") return null;
    const mcpServer = { name: "factory", url: "http://127.0.0.1:7/mcp", headers: { Authorization: `Bearer factory-${factoryCalls.length}` } };
    return { grant: `grant-${factoryCalls.length}`, mcpServer };
  };
  const factoryGrants = createFactoryGrants(factoryCli, join(folder, "factory-grants.json"));

  const engineCalls: string[] = [];
  const engine = {
    getSession: async (id: string) => (
      engineCalls.push("getSession"), { id, harness: HARNESS, model: "m", thinking: null, status: "idle", workspace }
    ),
    send: async () => (engineCalls.push("send"), "turn-1"),
  } as unknown as Engine;
  const record: ThreadConfig = { role: "worker", deviations: {} };
  const records = {
    threadConfig: async (threadId: string) => (threadId === THREAD && options.hasRecord !== false ? record : undefined),
    createThreadConfig: async () => true,
  };
  const places = { rolesDirectory: rolesDirectory!, globalPlaceFile: null };
  const bridge = createEngineBridge({ connect: async () => engine, ...places, factoryGrants });
  bridge.serveTools(toolServer, { tokenStatePath, records, definitions });

  /** The definition `createSession` would have stored for the role as it is now, with `grantEntries`. */
  async function createdDefinition(grantEntries: McpServer[]): Promise<ForkDefinition> {
    const setup = await placeSetup(await resolveThreadPlace(workspace!, "worker", {}, places), toolServer);
    return translateDefinition(HARNESS, { ...setup.agent, mcpServers: [...setup.agent.mcpServers, ...grantEntries] });
  }
  /** Store `definition` as the fork does: re-encoded, here with its MCP entries reordered. */
  function store(definition: ForkDefinition): void {
    writeFileSync(storedPath, JSON.stringify({ ...definition, mcpServers: definition.mcpServers.toReversed() }));
  }
  async function send(): Promise<number> {
    const body = JSON.stringify({ method: "send", args: [THREAD, { message: [{ type: "text", text: "hi" }] }] });
    const url = new URL("http://pi-host/engine/call");
    const response = await bridge.handle(new Request(url, { method: "POST", body }), url);
    return response!.status;
  }
  const stored = () => JSON.parse(readFileSync(storedPath, "utf8")) as ForkDefinition;

  return { writeRole, createdDefinition, store, stored, send, puts, issues, binds, revokes, notices, factoryCalls, engineCalls };
}

test("an unchanged role writes nothing and issues no grant", async () => {
  const thread = world();
  thread.store(await thread.createdDefinition([gigachadEntry(OLD_TOKEN)]));

  expect(await thread.send()).toBe(200);

  expect(thread.puts).toEqual([]);
  expect(thread.issues).toEqual([]);
  expect(thread.notices).toEqual([]);
  expect(thread.engineCalls).toEqual(["getSession", "send"]);
});

test("a changed role writes its new definition, keeping the stored MCP entries", async () => {
  const thread = world();
  thread.store(await thread.createdDefinition([gigachadEntry(OLD_TOKEN)]));
  thread.writeRole(roleFile({ extensions: ["/extensions/one.ts", "/extensions/two.ts"] }));

  await thread.send();

  expect(thread.puts).toEqual([await thread.createdDefinition([gigachadEntry(OLD_TOKEN)])]);
  expect(thread.puts[0]!.extras).toEqual({ pi: { extensions: ["/extensions/one.ts", "/extensions/two.ts"] } });
  expect(thread.issues).toEqual([]);
});

test("a role whose gigachad tools changed gets a fresh bound grant in place of the old entry", async () => {
  const thread = world();
  thread.store(await thread.createdDefinition([gigachadEntry(OLD_TOKEN)]));
  thread.writeRole(roleFile({ gigachadTools: ["terminal", "web_search"] }));

  await thread.send();

  expect(thread.issues).toEqual([{ role: "worker", tools: ["terminal", "web_search"] }]);
  expect(thread.binds).toEqual([`gigachad:${THREAD}`]);
  expect(thread.puts.map((body) => body.mcpServers)).toEqual([[gigachadEntry("fresh-1"), { name: "browser", url: "t3://browser" }]]);
  expect(thread.revokes).toEqual([]);
});

test("a factory grant of unknown tools is replaced once, then kept", async () => {
  const oldFactoryEntry = { name: "factory", url: "http://127.0.0.1:7/mcp", headers: { Authorization: "Bearer before" } };
  const thread = world({ role: roleFile({ factoryTools: ["tasks.list"] }) });
  thread.store(await thread.createdDefinition([gigachadEntry(OLD_TOKEN), oldFactoryEntry]));

  await thread.send();
  await thread.send();

  expect(thread.factoryCalls).toEqual(["grants.issue", "grants.bind"]);
  expect(thread.puts).toHaveLength(1);
  expect(thread.stored().mcpServers.map((entry) => entry.name)).toEqual(["gigachad", "factory", "browser"]);
  expect(thread.stored().mcpServers[0]).toEqual(gigachadEntry(OLD_TOKEN));
});

test("a thread without record or role token is left untouched", async () => {
  const thread = world({ tokens: [{ session: "other-thread", tools: ["terminal"] }], hasRecord: false });

  expect(await thread.send()).toBe(200);

  expect(thread.engineCalls).toEqual(["send"]);
  expect(thread.puts).toEqual([]);
  expect(thread.notices).toEqual([]);
});

test("a role that cannot be built writes nothing, notices once and lets each send through", async () => {
  const thread = world({ role: "---\nname: worker\ntools: [teleport]\n---\n" });

  expect(await thread.send()).toBe(200);
  expect(await thread.send()).toBe(200);

  expect(thread.puts).toEqual([]);
  expect(thread.notices.map((notice) => notice.session)).toEqual([THREAD]);
  expect(thread.engineCalls.filter((call) => call === "send")).toHaveLength(2);
});

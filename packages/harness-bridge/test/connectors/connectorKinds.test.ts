import { afterEach, expect, setSystemTime, spyOn, test } from "bun:test";
import {
  connectorKinds,
  EngineError,
  isSameConnectorName,
  SignInRefused,
  type AgentId,
  type Connector,
  type ConnectorLogins,
  type ConnectorSource,
  type HarnessId,
  type Json,
  type LayerRef,
  type SignInInteraction,
} from "../../src/index";

const CONTEXT = { ref: { id: "own:tester" as AgentId, version: null }, harness: "test-harness" as HarnessId, sources: [] };
const UNREACHABLE_URL = "http://127.0.0.1:9/mcp";
const NO_INTERACTION = {} as SignInInteraction;
const stops: (() => unknown)[] = [];

afterEach(async () => {
  setSystemTime();
  await Promise.all(stops.splice(0).map((stop) => stop()));
});

function connector(name: string, fields: Partial<Connector> = {}): Connector {
  return {
    name,
    label: name.toUpperCase(),
    description: "",
    connection: { type: "http", url: UNREACHABLE_URL },
    signIn: { type: "key", header: "Authorization", prefix: "Bearer " },
    ...fields,
  };
}

/** `earlier`: superseded connectors by version. */
function memorySource(current: Connector[], earlier: Record<string, Connector> = {}): ConnectorSource {
  return {
    listConnectors: async () => current,
    async findConnector({ name, version }) {
      const candidates = version === undefined ? current : [earlier[version]].filter((found) => found !== undefined);
      return candidates.find((candidate) => isSameConnectorName(candidate.name, name)) ?? null;
    },
  };
}

/** `states`: by address or command, everything else signed out. */
function memoryLogins(states: Record<string, "signed_in" | "expired"> = {}): ConnectorLogins & { calls: string[] } {
  const calls: string[] = [];
  const addressOf = ({ connection }: Connector) => (connection.type === "http" ? connection.url : connection.command);
  return {
    calls,
    state: async (asked) => states[addressOf(asked)] ?? "signed_out",
    signIn: async (asked) => void calls.push(`in ${addressOf(asked)}`),
    signOut: async (asked) => void calls.push(`out ${addressOf(asked)}`),
  };
}

type ServerKind = "open" | "login for everything" | "login for tools" | "broken" | "silent";

function startServer(kind: ServerKind): { url: string; connects(): number } {
  let connects = 0;
  const unauthorized = () => new Response("private refusal", { status: 401 });
  const server = Bun.serve({
    port: 0,
    hostname: "127.0.0.1",
    async fetch(request) {
      if (request.method !== "POST") return new Response(null, { status: 405 });
      const { id, method } = (await request.json()) as { id?: number; method: string };
      if (method === "initialize") connects += 1;
      if (kind === "silent") return new Promise<Response>(() => {});
      if (kind === "broken") return new Response("no MCP here");
      if (kind === "login for everything") return unauthorized();
      if (kind === "login for tools" && method === "tools/list") return unauthorized();
      if (id === undefined) return new Response(null, { status: 202 });
      const greeting = { protocolVersion: "2025-06-18", capabilities: { tools: {} }, serverInfo: { name: "s", version: "1" } };
      return Response.json({ jsonrpc: "2.0", id, result: method === "initialize" ? greeting : { tools: [] } });
    },
  });
  stops.push(() => server.stop(true));
  return { url: `http://127.0.0.1:${server.port}/mcp`, connects: () => connects };
}

function browserConnector(name: string, url: string): Connector {
  return connector(name, { connection: { type: "http", url }, signIn: { type: "browser" } });
}

function applyRefs(refs: LayerRef[], sources: ConnectorSource[], logins = memoryLogins()) {
  return connectorKinds({ sources, logins }).layerKind.apply(refs as Json, CONTEXT);
}

test("a named connector becomes a server found on demand, with its sign-in and description", async () => {
  const notion = connector("notion", { description: "Reads pages", connection: { type: "http", url: "https://notion.test/mcp" } });
  const local = connector("local", { connection: { type: "stdio", command: "serve", args: ["-x"] }, signIn: { type: "none" } });
  const logins = memoryLogins({ "https://notion.test/mcp": "signed_in" });

  expect(await applyRefs([{ name: "notion" }, { name: "local" }], [memorySource([notion, local])], logins)).toEqual({
    layer: {
      mcpServers: [
        { name: "notion", url: "https://notion.test/mcp", isOnDemand: true, description: "Reads pages", signIn: { type: "key", header: "Authorization", prefix: "Bearer " } },
        { name: "local", command: "serve", args: ["-x"], isOnDemand: true },
      ],
    },
    issues: [],
  });
});

test("an unknown, a signed out and an expired connector are issues and leave the thread without a server", async () => {
  const expired = connector("ended", { connection: { type: "http", url: "https://ended.test" } });
  const sources = [memorySource([connector("my_out"), expired])];
  const refs = [{ name: "nobody" }, { name: "my-out" }, { name: "ended" }];
  const { layer, issues } = await applyRefs(refs, sources, memoryLogins({ "https://ended.test": "expired" }));

  expect(layer.mcpServers).toEqual([]);
  expect(issues).toMatchObject([
    { kind: "missing", layer: "connectors", name: "nobody" },
    { kind: "sign_in", login: "connector:my_out" },
    { kind: "sign_in", login: "connector:ended", text: expect.stringContaining("expired") },
  ]);
});

test("a login that fails with an EngineError withholds its connector alone and is logged", async () => {
  const readable = connector("fine", { connection: { type: "http", url: "https://fine.test" } });
  const damaged = connector("damaged", { connection: { type: "http", url: "https://damaged.test" } });
  const logins = memoryLogins({ "https://fine.test": "signed_in" });
  const readState = logins.state;
  logins.state = async (asked) => {
    if (asked.name === "damaged") throw new EngineError("unavailable", "mcp-auth.json is damaged");
    return readState(asked);
  };
  const logged = spyOn(console, "error").mockImplementation(() => {});
  stops.push(() => logged.mockRestore());
  const { layerKind, loginKind } = connectorKinds({ sources: [memorySource([readable, damaged])], logins });

  const { layer, issues } = await layerKind.apply([{ name: "fine" }, { name: "damaged" }], CONTEXT);

  expect(layer.mcpServers).toMatchObject([{ name: "fine" }]);
  expect(issues).toMatchObject([{ kind: "missing", name: "damaged" }]);
  expect(await loginKind.list()).toMatchObject([{ state: "signed_in" }, { state: "signed_out", canSignOut: false }]);
  expect(logged).toHaveBeenCalled();
});

test("any other error of a login is thrown", async () => {
  const logins = memoryLogins();
  logins.state = async () => {
    throw new TypeError("a programming error");
  };
  const { layerKind, loginKind } = connectorKinds({ sources: [memorySource([connector("wiki")])], logins });

  await expect(layerKind.apply([{ name: "wiki" }], CONTEXT)).rejects.toBeInstanceOf(TypeError);
  await expect(loginKind.list()).rejects.toBeInstanceOf(TypeError);
});

test("the first source that has a name wins for the layer and the login", async () => {
  const first = connector("mail_box", { signIn: { type: "none" }, connection: { type: "http", url: "https://first.test" } });
  const second = connector("mail-box", { connection: { type: "http", url: "https://second.test" } });
  const { layerKind, loginKind } = connectorKinds({
    sources: [memorySource([first]), memorySource([second])],
    logins: memoryLogins(),
  });

  const { layer } = await layerKind.apply([{ name: "mail-box" }], CONTEXT);
  expect(layer.mcpServers).toMatchObject([{ name: "mail_box", url: "https://first.test" }]);
  expect(await loginKind.list()).toEqual([]);
});

test("an agent fixed to an older version uses the current login only while the connection is the same", async () => {
  const current = connector("wiki", { connection: { type: "http", url: "https://new.test" } });
  const renamed = { ...current, label: "Old name" };
  const moved = connector("wiki", { connection: { type: "http", url: "https://old.test" } });
  const sources = [memorySource([current], { v1: moved, v2: renamed })];
  const logins = memoryLogins({ "https://new.test": "signed_in" });

  expect((await applyRefs([{ name: "wiki", version: "v2" }], sources, logins)).issues).toEqual([]);
  const { layer, issues } = await applyRefs([{ name: "wiki", version: "v1" }], sources, logins);
  expect(layer.mcpServers).toEqual([]);
  expect(issues).toMatchObject([{ kind: "missing", text: expect.stringContaining("earlier version") }]);
});

test.each<[string, Json, number]>([
  ["names and versions", [{ name: "a" }, { name: "b", version: "1" }], 0],
  ["none", [], 0],
  ["one name written two ways", [{ name: "my-mail" }, { name: "my_mail" }], 1],
  ["no list", "notion", 1],
  ["an entry without a name", [{ version: "1" }], 1],
])("parsing %s", (_title, value, problemCount) => {
  const { layerKind } = connectorKinds({ sources: [], logins: memoryLogins() });
  const problems: string[] = [];
  layerKind.parse(value, problems);
  expect(problems).toHaveLength(problemCount);
});

test("logins are the connectors with a sign-in, by their state", async () => {
  const signedIn = connector("in", { connection: { type: "http", url: "https://in.test" } });
  const expired = connector("ended", { connection: { type: "http", url: "https://ended.test" } });
  const free = connector("free", { signIn: { type: "none" } });
  const { loginKind } = connectorKinds({
    sources: [memorySource([signedIn, expired, connector("out"), free])],
    logins: memoryLogins({ "https://in.test": "signed_in", "https://ended.test": "expired" }),
  });

  expect(await loginKind.list()).toMatchObject([
    { id: "connector:in", label: "IN", state: "signed_in", canSignOut: true, methods: [{ method: "key" }] },
    { id: "connector:ended", state: "expired", canSignOut: true },
    { id: "connector:out", state: "signed_out", canSignOut: false },
  ]);
});

test("signing in and out reaches the current connector, and no unknown one", async () => {
  const logins = memoryLogins();
  const { loginKind } = connectorKinds({ sources: [memorySource([connector("wiki")])], logins });

  await loginKind.signIn("wiki", "key", NO_INTERACTION);
  await loginKind.signOut("wiki");
  await loginKind.signOut("nobody");
  expect(logins.calls).toEqual([`in ${UNREACHABLE_URL}`, `out ${UNREACHABLE_URL}`]);
  await expect(loginKind.signIn("nobody", "key", NO_INTERACTION)).rejects.toBeInstanceOf(SignInRefused);
});

test("an open server stored as browser counts as signed in and is asked once for many callers", async () => {
  const server = startServer("open");
  const { layerKind, loginKind } = connectorKinds({
    sources: [memorySource([browserConnector("open", server.url)])],
    logins: memoryLogins(),
  });

  const applied = await Promise.all([1, 2, 3].map(() => layerKind.apply([{ name: "open" }], CONTEXT)));
  expect(applied.map(({ layer }) => layer.mcpServers?.length)).toEqual([1, 1, 1]);
  expect(await loginKind.list()).toMatchObject([{ state: "signed_in", canSignOut: false }]);
  expect(server.connects()).toBe(1);
});

test.each<[ServerKind, number]>([
  ["login for everything", 1],
  ["login for tools", 1],
  ["broken", 2],
])("a server with %s counts as signed out and is asked %d time(s) within two minutes", async (kind, connects) => {
  const server = startServer(kind);
  const { loginKind } = connectorKinds({
    sources: [memorySource([browserConnector("closed", server.url)])],
    logins: memoryLogins(),
  });

  expect(await loginKind.list()).toMatchObject([{ state: "signed_out", canSignOut: false }]);
  await loginKind.list();
  expect(server.connects()).toBe(1);
  setSystemTime(Date.now() + 61_000);
  await loginKind.list();
  expect(server.connects()).toBe(connects);
});

test("a server that does not answer holds a resolution up for 2 seconds at most", async () => {
  const server = startServer("silent");
  const startedAt = performance.now();
  const { issues } = await applyRefs([{ name: "slow" }], [memorySource([browserConnector("slow", server.url)])]);

  expect(performance.now() - startedAt).toBeLessThan(3_000);
  expect(issues).toMatchObject([{ kind: "sign_in", login: "connector:slow" }]);
});

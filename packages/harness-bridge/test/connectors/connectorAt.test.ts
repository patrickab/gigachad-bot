// `connectorAt` against local servers: which sign-in it finds behind an address, what it calls the connector, and that it
// gives up on addresses without an MCP server.
import { afterEach, expect, spyOn, test } from "bun:test";
import { connectorAt, parseConnector, type ConnectorSignIn } from "../../src/index";

const CLOCK_SPEEDUP = 10;
const KEY_SIGN_IN: ConnectorSignIn = { type: "key", header: "Authorization", prefix: "Bearer " };
const RESOURCE = "/.well-known/oauth-protected-resource/mcp";
const SERVICE = "/.well-known/oauth-authorization-server";
const stops: (() => unknown)[] = [];

afterEach(async () => {
  await Promise.all(stops.splice(0).map((stop) => stop()));
});

type Reply = Response | Promise<Response>;
/** What the server answers by path; every other path is a 404. */
type Paths = Record<string, (request: Request, origin: string) => Reply>;

function startServer(paths: Paths): string {
  const server = Bun.serve({
    port: 0,
    hostname: "127.0.0.1",
    fetch(request) {
      const { pathname, origin } = new URL(request.url);
      return paths[pathname]?.(request, origin) ?? new Response("nothing here", { status: 404 });
    },
  });
  stops.push(() => server.stop(true));
  return `http://127.0.0.1:${server.port}/mcp`;
}

/** An MCP server without a login; `refusedMethod` answers 401. */
function mcp(serverInfo: object, refusedMethod?: string): Paths[string] {
  return async (request) => {
    if (request.method !== "POST") return new Response(null, { status: 405 });
    const { id, method } = (await request.json()) as { id?: number; method: string };
    if (method === refusedMethod) return new Response(null, { status: 401 });
    if (id === undefined) return new Response(null, { status: 202 });
    const greeting = { protocolVersion: "2025-06-18", capabilities: { tools: {} }, serverInfo: { version: "1", ...serverInfo } };
    return Response.json({ jsonrpc: "2.0", id, result: method === "initialize" ? greeting : { tools: [] } });
  };
}

function refusal(headers: Record<string, string> = {}): Paths[string] {
  return () => new Response("refused", { status: 401, headers });
}

function authorizationServer(fields: object): Paths[string] {
  return (_request, origin) =>
    Response.json({
      issuer: origin,
      authorization_endpoint: `${origin}/authorize`,
      token_endpoint: `${origin}/token`,
      response_types_supported: ["code"],
      ...fields,
    });
}

const protectedResource: Paths[string] = (_request, origin) =>
  Response.json({ resource: `${origin}/mcp`, resource_name: "Notes MCP", authorization_servers: [origin] });
const htmlPage = () => new Response("<html></html>", { headers: { "content-type": "text/html" } });
const silence = () => new Promise<Response>(() => {});
const REGISTRATION = { registration_endpoint: "https://auth.test/register" };
const CLIENT_DOCUMENT = { client_id_metadata_document_supported: true };

/** Lets the time limits pass faster, keeping their order. */
function speedUpTimeLimits(): void {
  const timeout = AbortSignal.timeout.bind(AbortSignal);
  const spy = spyOn(AbortSignal, "timeout").mockImplementation((ms) => timeout(ms / CLOCK_SPEEDUP));
  stops.push(() => spy.mockRestore());
}

test("an open server becomes a connector without a sign-in, described by the server", async () => {
  const url = startServer({ "/mcp": mcp({ name: "notes-server", title: "Notes", description: "Reads\n your notes." }) });

  const connector = await connectorAt({ url });

  expect(connector).toEqual({
    name: "127-0-0-1",
    label: "Notes",
    description: "Reads your notes.",
    connection: { type: "http", url },
    signIn: { type: "none" },
  });
  expect(parseConnector(connector)).toEqual(connector);
});

const signIns: [string, Paths, ConnectorSignIn][] = [
  [
    "browser, the service registers apps",
    { "/mcp": refusal(), [RESOURCE]: protectedResource, [SERVICE]: authorizationServer(REGISTRATION) },
    { type: "browser" },
  ],
  [
    "browser, announced by the server's own origin only",
    { "/mcp": refusal(), [SERVICE]: authorizationServer(REGISTRATION) },
    { type: "browser" },
  ],
  [
    "browser, the login is asked for at the tool list",
    { "/mcp": mcp({ name: "notes" }, "tools/list"), [RESOURCE]: protectedResource, [SERVICE]: authorizationServer(REGISTRATION) },
    { type: "browser" },
  ],
  [
    "browser, the metadata lies where the refusal says",
    {
      "/mcp": (_request, origin) =>
        new Response(null, { status: 401, headers: { "www-authenticate": `Bearer resource_metadata="${origin}/elsewhere"` } }),
      "/elsewhere": protectedResource,
      [SERVICE]: authorizationServer(REGISTRATION),
    },
    { type: "browser" },
  ],
  [
    "browser, the service takes a client metadata document",
    {
      "/mcp": refusal(),
      [RESOURCE]: protectedResource,
      [SERVICE]: authorizationServer({ ...CLIENT_DOCUMENT, token_endpoint_auth_methods_supported: ["none"] }),
    },
    { type: "browser" },
  ],
  [
    "browser with an own client, the document is for clients with a secret only",
    { "/mcp": refusal(), [RESOURCE]: protectedResource, [SERVICE]: authorizationServer(CLIENT_DOCUMENT) },
    { type: "browser", ownClient: {} },
  ],
  [
    "browser with an own client, the service registers no apps",
    { "/mcp": refusal(), [RESOURCE]: protectedResource, [SERVICE]: authorizationServer({}) },
    { type: "browser", ownClient: {} },
  ],
  ["key", { "/mcp": refusal({ "www-authenticate": "Bearer" }) }, KEY_SIGN_IN],
  ["key, the host answers every other path with a page", { "/mcp": refusal(), [RESOURCE]: htmlPage, [SERVICE]: htmlPage }, KEY_SIGN_IN],
];

test.each(signIns)("finds the sign-in: %s", async (_case, paths, signIn) => {
  const connector = await connectorAt({ url: startServer(paths) });
  expect(connector.signIn).toEqual(signIn);
});

test("a server that refuses everything is called what its sign-in metadata says, and named as asked", async () => {
  const url = startServer({ "/mcp": refusal(), [RESOURCE]: protectedResource, [SERVICE]: authorizationServer(REGISTRATION) });
  expect(await connectorAt({ url, name: "my_notes" })).toMatchObject({ name: "my_notes", label: "Notes MCP" });
});

test("without words of the server, name and label come from the address", async () => {
  const { port } = new URL(startServer({ "/mcp": refusal() }));
  expect(await connectorAt({ url: `http://localhost:${port}/mcp` })).toMatchObject({ name: "localhost", label: "Localhost" });
});

const unavailable: [string, Paths][] = [
  ["a web page", { "/mcp": htmlPage }],
  ["a web page behind a password", { "/mcp": refusal({ "www-authenticate": 'Basic realm="intern"' }) }],
  ["a web page behind a login page", { "/mcp": refusal({ "content-type": "text/html" }) }],
  ["a server that never answers", { "/mcp": silence }],
  ["a server whose sign-in never answers", { "/mcp": refusal(), [RESOURCE]: silence }],
  ["a server whose sign-in service is broken", { "/mcp": refusal(), [RESOURCE]: protectedResource }],
];

test.each(unavailable)("is unavailable: %s", async (_case, paths) => {
  speedUpTimeLimits();
  await expect(connectorAt({ url: startServer(paths) })).rejects.toMatchObject({ code: "unavailable" });
});

test.each([
  ["no address", { url: "notes" }],
  ["no http(s) address", { url: "ftp://notes.test/mcp" }],
  ["an address with a password", { url: "https://me:secret@notes.test/mcp" }],
  ["a bad name", { url: "https://notes.test/mcp", name: "my notes" }],
])("refuses %s", async (_case, input) => {
  await expect(connectorAt(input)).rejects.toMatchObject({ code: "invalid_input" });
});

test("the caller's abort ends the question", async () => {
  const url = startServer({ "/mcp": refusal(), [RESOURCE]: silence });
  const reason = new Error("not wanted any more");
  const caller = new AbortController();
  const asked = connectorAt({ url }, caller.signal);
  caller.abort(reason);
  await expect(asked).rejects.toBe(reason);
});

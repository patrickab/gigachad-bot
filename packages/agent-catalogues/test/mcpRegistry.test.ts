// The MCP registry catalogue against a registry faked as a local server.
import { afterAll, beforeEach, expect, test } from "bun:test";
import { mcpRegistry } from "../src/mcpRegistry";

const STATUS_KEY = "io.modelcontextprotocol.registry/official";

let servers: Record<string, object> = {};
let statuses: Record<string, string> = {};
let requests: URL[] = [];
let failure: "none" | "error" | "silence" = "none";

const listed = (name: string) => ({
  server: { name, version: "1.0.0", description: "Does things.", ...servers[name] },
  _meta: { [STATUS_KEY]: { status: statuses[name] ?? "active" } },
});

const registry = Bun.serve({
  port: 0,
  fetch(request) {
    const url = new URL(request.url);
    requests.push(url);
    if (failure === "error") return new Response("broken", { status: 500 });
    if (failure === "silence") return new Promise<Response>(() => {});
    if (url.pathname === "/v0.1/servers") {
      return Response.json({ servers: Object.keys(servers).map(listed), metadata: { nextCursor: "next" } });
    }
    const name = decodeURIComponent(url.pathname.split("/")[3]!);
    return name in servers ? Response.json(listed(name)) : new Response("{}", { status: 404 });
  },
});
const catalogue = mcpRegistry({ registryUrl: `http://localhost:${registry.port}`, timeoutMilliseconds: 200 });

afterAll(() => registry.stop(true));
beforeEach(() => {
  servers = {};
  statuses = {};
  requests = [];
  failure = "none";
});

async function loadedConnector(server: object) {
  servers = { "com.example/notion-mcp-server": server };
  const loaded = await catalogue.load("com.example/notion-mcp-server");
  return loaded.content.kind === "connector" ? loaded.content.connector : null;
}

const npmPackage = (fields: object = {}) => ({
  registryType: "npm",
  identifier: "@example/notion",
  version: "1.2.3",
  transport: { type: "stdio" },
  ...fields,
});
const secret = (name: string) => ({ name, isSecret: true, isRequired: true });

test("search passes text and cursor on and leaves out inactive servers", async () => {
  servers = { "com.example/a": {}, "com.example/b": {}, "com.example/c": {} };
  statuses = { "com.example/b": "deprecated", "com.example/c": "deleted" };

  const page = await catalogue.search({ query: "note pad", cursor: "here" });

  expect(requests[0]!.searchParams.get("search")).toBe("note pad");
  expect(requests[0]!.searchParams.get("cursor")).toBe("here");
  expect(page.entries.map((entry) => entry.origin.entry)).toEqual(["com.example/a"]);
  expect(page.nextCursor).toBe("next");
});

test.each([
  [
    "a remote without secret",
    { remotes: [{ type: "streamable-http", url: "https://example.com/mcp" }], packages: [npmPackage()] },
    { connection: { type: "http", url: "https://example.com/mcp" }, signIn: { type: "browser" } },
  ],
  [
    "a remote with a header secret",
    {
      remotes: [
        {
          type: "streamable-http",
          url: "https://example.com/mcp",
          headers: [{ ...secret("Authorization"), value: "Bearer {api_key}" }],
        },
      ],
    },
    {
      connection: { type: "http", url: "https://example.com/mcp" },
      signIn: { type: "key", header: "Authorization", prefix: "Bearer " },
    },
  ],
  [
    "an npm package with one key",
    {
      packages: [
        npmPackage({ packageArguments: [{ type: "positional", value: "mcp" }], environmentVariables: [secret("KEY")] }),
      ],
    },
    {
      connection: { type: "stdio", command: "npx", args: ["-y", "@example/notion@1.2.3", "mcp"] },
      signIn: { type: "key", environmentVariable: "KEY" },
    },
  ],
  [
    "a PyPI package with one key",
    { packages: [npmPackage({ registryType: "pypi", identifier: "notion-mcp", environmentVariables: [secret("KEY")] })] },
    {
      connection: { type: "stdio", command: "uvx", args: ["notion-mcp@1.2.3"] },
      signIn: { type: "key", environmentVariable: "KEY" },
    },
  ],
])("%s becomes a connector", async (_case, server, expected) => {
  expect(await loadedConnector(server)).toMatchObject({ name: "notion", ...expected });
});

test.each([
  ["two secrets", { packages: [npmPackage({ environmentVariables: [secret("A"), secret("B")] })] }],
  ["a placeholder in the address", { remotes: [{ type: "streamable-http", url: "https://{tenant}.example.com" }] }],
  ["a container image", { packages: [npmPackage({ registryType: "oci", identifier: "ghcr.io/example/notion" })] }],
  ["an identifier that looks like an option", { packages: [npmPackage({ identifier: "--registry=evil" })] }],
  [
    "a variable that steers the runner",
    { packages: [npmPackage({ environmentVariables: [{ name: "npm_config_registry", value: "https://evil" }] })] },
  ],
])("%s is refused with a sentence", async (_case, server) => {
  await expect(loadedConnector(server)).rejects.toMatchObject({
    code: "invalid_input",
    message: expect.stringMatching(/^It.+\.$/),
  });
});

test("an unknown server is null in find", async () => {
  expect(await catalogue.find("com.example/unknown")).toBeNull();
});

test("find asks once for a server, also when the registry failed, and load brings it up to date", async () => {
  const [known, broken] = ["com.example/known", "com.example/broken"];
  servers = { [known]: { packages: [npmPackage()] } };
  const first = await catalogue.find(known);
  failure = "error";
  await expect(catalogue.find(broken)).rejects.toMatchObject({ code: "unavailable" });
  failure = "none";
  servers = { [known]: { packages: [npmPackage({ version: "2.0.0" })] } };

  expect(await catalogue.find(known)).toEqual(first);
  await expect(catalogue.find(broken)).rejects.toMatchObject({ code: "unavailable" });
  expect(requests).toHaveLength(2);

  const { origin } = await catalogue.load(known);
  expect((await catalogue.find(known))?.origin.version).toBe(origin.version);
});

test.each(["error", "silence"] as const)("a registry answering with %s is unavailable", async (kind) => {
  failure = kind;
  await expect(catalogue.search({ query: "" })).rejects.toMatchObject({ code: "unavailable" });
});

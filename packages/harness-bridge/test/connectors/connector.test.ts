// `parseConnector` and `sameConnection` of `src/connectors/connector.ts`, through the package entry.
import { describe, expect, test } from "bun:test";
import { EngineError, parseConnector, sameConnection, type Connector } from "../../src/index";

const HTTP = { type: "http", url: "https://mcp.example.com/mcp" };
const STDIO = { type: "stdio", command: "npx", args: ["some-server"] };
const NOTION = { name: "notion", label: "Notion", description: "", connection: HTTP, signIn: { type: "none" } };

function refusal(value: unknown): string {
  try {
    parseConnector(value);
  } catch (error) {
    if (error instanceof EngineError && error.code === "invalid_input") return error.message;
    throw error;
  }
  throw new Error(`Accepted: ${JSON.stringify(value)}`);
}

describe("parseConnector accepts", () => {
  test.each([
    ["http without sign-in", HTTP, { type: "none" }],
    ["http with headers", { ...HTTP, headers: { "x-region": "eu" } }, { type: "none" }],
    ["stdio with env", { ...STDIO, env: { REGION: "eu" } }, { type: "none" }],
    ["a key in a header", HTTP, { type: "key", header: "Authorization", prefix: "Bearer " }],
    ["a key in a header without prefix", HTTP, { type: "key", header: "x-api-key", prefix: "" }],
    ["a key in the environment", STDIO, { type: "key", environmentVariable: "API_KEY" }],
    ["a browser sign-in", HTTP, { type: "browser" }],
    ["a browser sign-in with scopes and own client", HTTP, { type: "browser", scopes: ["read"], ownClient: { callbackPort: 8765 } }],
    ["a browser sign-in with any callback port", HTTP, { type: "browser", ownClient: {} }],
  ])("%s", (_, connection, signIn) => {
    const connector = { ...NOTION, connection, signIn };
    expect(parseConnector(connector)).toEqual(connector as Connector);
  });
});

describe("parseConnector refuses", () => {
  test.each([
    ["a bad name", { name: "my/server" }, "name"],
    ["an sse connection", { connection: { type: "sse", url: HTTP.url } }, "sse"],
    ["an address that is not http", { connection: { type: "http", url: "ftp://example.com" } }, "url"],
    ["headers that are not text", { connection: { ...HTTP, headers: { retries: 3 } } }, "headers"],
    ["a browser sign-in on stdio", { connection: STDIO, signIn: { type: "browser" } }, "browser"],
    ["a header key on stdio", { connection: STDIO, signIn: { type: "key", header: "x", prefix: "" } }, "header"],
    ["an environment key on http", { signIn: { type: "key", environmentVariable: "KEY" } }, "environmentVariable"],
    ["a key with both places", { signIn: { type: "key", header: "x", prefix: "", environmentVariable: "KEY" } }, "environmentVariable"],
    ["an unknown sign-in", { signIn: { type: "password" } }, "signIn"],
  ])("%s", (_, change, named) => {
    expect(refusal({ ...NOTION, ...change })).toContain(named);
  });

  test("naming every problem", () => {
    const message = refusal({ name: "a b", connection: { type: "stdio" }, signIn: { type: "browser" } });
    for (const named of ["name", "label", "description", "command", "args", "browser"]) {
      expect(message).toContain(named);
    }
  });

  test("what is no object", () => {
    expect(() => parseConnector(null)).toThrow(EngineError);
  });
});

test("sameConnection compares the connection alone", () => {
  const notion = parseConnector(NOTION);
  const renamed = parseConnector({ ...NOTION, name: "other", label: "Other", signIn: { type: "browser" } });
  const emptyHeaders = parseConnector({ ...NOTION, connection: { ...HTTP, headers: {} } });
  const withHeader = parseConnector({ ...NOTION, connection: { ...HTTP, headers: { "x-region": "eu" } } });

  expect(sameConnection(notion, renamed)).toBe(true);
  expect(sameConnection(notion, emptyHeaders)).toBe(true);
  expect(sameConnection(notion, withHeader)).toBe(false);
});

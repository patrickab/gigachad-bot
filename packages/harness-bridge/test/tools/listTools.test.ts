// listMcpToolSizes against a real tool-kit server: the tools a grant allows, each sized by its definition, and null for
// an address that is not an HTTP MCP server.
import { afterAll, expect, test } from "bun:test";

import type { SessionId } from "harness-bridge";

import { createToolServer, type Tool, type ToolServer } from "../../src/tools";
import { listMcpToolSizes } from "../../src/tools/listTools";
import { FakeEngine } from "../support/fakeEngine";

function tool(name: string, description: string): Tool {
  return { name, description, inputSchema: { type: "object", properties: {} }, async call() { return { text: "ok" }; } };
}

const servers: ToolServer[] = [];
afterAll(async () => {
  await Promise.all(servers.map((server) => server.close()));
});

test("lists the granted tools, each sized by its name, description and input schema", async () => {
  const server = await createToolServer({
    name: "sizes",
    engine: new FakeEngine([]),
    tools: [tool("short", "a"), tool("long", "b".repeat(400)), tool("hidden", "not granted")],
  });
  servers.push(server);
  const grant = server.issue({ role: "worker", tools: ["short", "long"] });
  await grant.bind("session-1" as SessionId);
  if (!("url" in grant.mcpServer)) throw new Error("A grant's MCP entry is an HTTP entry");

  const sizes = await listMcpToolSizes(grant.mcpServer);

  expect(sizes?.map((size) => size.name).sort()).toEqual(["long", "short"]);
  const characters = Object.fromEntries((sizes ?? []).map((size) => [size.name, size.characters]));
  expect(characters.long! - characters.short!).toBe(399 + "long".length - "short".length);
});

test("an address that is not HTTP gives null", async () => {
  expect(await listMcpToolSizes({ url: "t3://browser" })).toBeNull();
});

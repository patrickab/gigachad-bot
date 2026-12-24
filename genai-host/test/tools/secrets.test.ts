/** `request_secret` and `list_secrets` through the MCP endpoint, over a fake SecretStore. */
import { afterEach, expect, test } from "bun:test";
import { secretTools } from "../../src/tools/secrets.ts";
import { fakeToolDeps, startToolServer, type TestToolServer, type ToolDepsOverrides } from "../support/toolServer.ts";

let running: TestToolServer | undefined;
afterEach(async () => {
  await running?.close();
  running = undefined;
});

async function serve(secrets: NonNullable<ToolDepsOverrides["secrets"]>, role = "worker"): Promise<TestToolServer> {
  running = await startToolServer({ tools: secretTools(fakeToolDeps({ secrets })), role });
  return running;
}

const REQUEST = { name: "GITHUB_TOKEN", purpose: "push" };

test("an answered request returns the handle and how to use it", async () => {
  const server = await serve({ request: async () => ({ handle: "req-42" }) });
  const result = await server.callTool("request_secret", REQUEST);
  expect(result.isError).toBe(false);
  expect(result.text).toContain("req-42");
  expect(result.text).toContain("secrets");
});

test("a declined request says so", async () => {
  const server = await serve({ request: async () => ({ declined: true }) });
  const result = await server.callTool("request_secret", REQUEST);
  expect(result.isError).toBe(true);
  expect(result.text).toContain("declined");
});

test("a session that is no gigachad thread gets an unavailable error", async () => {
  const server = await serve({
    request: async () => {
      throw new Error("not a gigachad thread");
    },
  });
  const result = await server.callTool("request_secret", REQUEST);
  expect(result.isError).toBe(true);
  expect(result.text).toContain("not available");
});

test("list_secrets returns the calling role's names only", async () => {
  const server = await serve({ allowedNames: async (role) => (role === "worker" ? ["A_KEY", "B_KEY"] : ["OTHER"]) });
  const result = await server.callTool("list_secrets");
  expect(result.text.split("\n")).toEqual(["A_KEY", "B_KEY"]);
});

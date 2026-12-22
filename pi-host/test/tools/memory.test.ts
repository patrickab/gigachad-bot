/** The user memory tools through the MCP endpoint, on a temp memory-store root (`MEMORY_STORE_ROOT`). */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { callUserMemoryTool, readTopic, USER_MEMORY_TOOLS } from "memory-store/user-memory";
import { memoryTools } from "../../src/tools/memory.ts";
import { fakeToolDeps, startToolServer, TEST_SESSION, type TestToolServer } from "../support/toolServer.ts";

// Budget of the four definitions as served (contract user-memory-wiring, "MCP tools").
const TOOL_DEFINITIONS_BUDGET_CHARACTERS = 2000;

let running: TestToolServer | undefined;
let root: string;
let savedRoot: string | undefined;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "user-memory-tools-"));
  savedRoot = process.env.MEMORY_STORE_ROOT;
  process.env.MEMORY_STORE_ROOT = root;
});

afterEach(async () => {
  await running?.close();
  running = undefined;
  if (savedRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedRoot;
  await rm(root, { recursive: true, force: true });
});

async function serve(): Promise<TestToolServer> {
  running = await startToolServer({ tools: memoryTools(fakeToolDeps()) });
  return running;
}

test("the four tool definitions are served unchanged and within the budget", async () => {
  const listed = await (await serve()).listTools();
  expect(listed).toEqual(USER_MEMORY_TOOLS.map(({ name, description, inputSchema }) => ({ name, description, inputSchema })));
  expect(JSON.stringify(listed).length).toBeLessThanOrEqual(TOOL_DEFINITIONS_BUDGET_CHARACTERS);
});

test("memory_remember stores the fact with the calling thread as actor", async () => {
  const server = await serve();
  const result = await server.callTool("memory_remember", { fact: "Favourite colour is teal", why: "user said so" });
  expect(result.isError).toBe(false);
  const inbox = await readTopic("inbox", { root });
  expect(inbox.facts.map(({ text, by }) => ({ text, by }))).toEqual([{ text: "Favourite colour is teal", by: `thread:${TEST_SESSION}` }]);
});

test("a bad call answers isError with the plugin's text", async () => {
  const server = await serve();
  const badArguments = { why: "no fact given" };
  const result = await server.callTool("memory_remember", badArguments);
  const pluginAnswer = await callUserMemoryTool("memory_remember", badArguments, { root, actor: `thread:${TEST_SESSION}` });
  expect(pluginAnswer.isError).toBe(true);
  expect(result).toEqual(pluginAnswer);
});

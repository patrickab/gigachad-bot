/**
 * The Memory window's genai-host routes (`memory/routes.ts`) on a temp root: answers are the plugin's own, edits are
 * recorded as actor `user`, and a `UserMemoryError` answers `{code, message}` with the contract's status.
 */
import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Server } from "bun";
import { EngineError } from "harness-bridge";
import { readTopic, topicTree } from "memory-store/user-memory";
import { createEngineBridge } from "../src/engine/index.ts";
import { startServer } from "../src/server.ts";

const TOKENS = { full: "full-token", gateway: "gateway-token" };

let root: string;
let server: Server<unknown>;
let previousRoot: string | undefined;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "genai-host-memory-"));
  // The routes pass no root, as in production: the library's default follows MEMORY_STORE_ROOT.
  previousRoot = process.env.MEMORY_STORE_ROOT;
  process.env.MEMORY_STORE_ROOT = root;
  const engine = createEngineBridge({ connect: async () => Promise.reject(new EngineError("unavailable", "no engine")) });
  server = startServer({ hostname: "127.0.0.1", port: 0, tokens: TOKENS, health: { ok: true, piVersion: "0" }, engine }) as Server<unknown>;
});

afterAll(async () => {
  server.stop(true);
  if (previousRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = previousRoot;
  await rm(root, { recursive: true, force: true });
});

async function call(path: string, body?: unknown, token = TOKENS.full): Promise<{ status: number; body: unknown }> {
  const response = await fetch(`http://127.0.0.1:${server.port}${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
    body: body === undefined ? undefined : typeof body === "string" ? body : JSON.stringify(body),
  });
  return { status: response.status, body: await response.json().catch(() => undefined) };
}

test("the routes answer the plugin's edit results, tree and topic unchanged, and record edits as actor user", async () => {
  const edits = [
    { op: "create", topic: "coding", descriptor: "How the user codes" },
    { op: "create", topic: "coding/python", descriptor: "Python habits" },
    { op: "add", topic: "coding/python", text: "Prefers uv", why: "user said so" },
  ];

  const edited = await call("/memory/edit", { edits });
  const duplicate = await call("/memory/edit", { edits: [{ op: "create", topic: "coding", descriptor: "again" }] });
  const tree = await call("/memory/tree");
  const subtree = await call("/memory/tree?path=coding");
  const topic = await call("/memory/topic?path=coding/python");

  expect(edited.status).toBe(200);
  const results = (edited.body as { results: { ok: boolean; code?: string }[] }).results;
  expect(results.map((result) => result.ok)).toEqual([true, true, true]);
  expect(duplicate.status).toBe(200);
  expect((duplicate.body as { results: { code?: string }[] }).results[0]?.code).toBe("exists");
  expect(tree).toEqual({ status: 200, body: await topicTree(undefined, { root }) });
  expect(subtree).toEqual({ status: 200, body: await topicTree("coding", { root }) });
  const stored = await readTopic("coding/python", { root });
  expect(topic).toEqual({ status: 200, body: stored });
  expect(stored.facts.map((fact) => [fact.text, fact.by, fact.why])).toEqual([["Prefers uv", "user", "user said so"]]);
});

test("a UserMemoryError answers {code, message} with the contract's status", async () => {
  await call("/memory/edit", { edits: [{ op: "create", topic: "broken", descriptor: "Broken on disk" }] });
  await writeFile(join(root, "user", "broken.jsonl"), "not json\n");

  const cases: [string, unknown, number, string][] = [
    ["/memory/topic?path=missing", undefined, 404, "not_found"],
    ["/memory/tree?path=missing", undefined, 404, "not_found"],
    ["/memory/topic", undefined, 400, "invalid"],
    ["/memory/edit", { edits: "not a list" }, 400, "invalid"],
    ["/memory/edit", "not json", 400, "invalid"],
    ["/memory/topic?path=broken", undefined, 500, "corrupt"],
  ];
  for (const [path, body, status, code] of cases) {
    const answer = await call(path, body);
    expect({ path, status: answer.status, code: (answer.body as { code?: string })?.code }).toEqual({ path, status, code });
    expect(typeof (answer.body as { message?: unknown }).message).toBe("string");
  }
});

test("the routes need the full token", async () => {
  expect((await call("/memory/tree", undefined, TOKENS.gateway)).status).toBe(401);
});

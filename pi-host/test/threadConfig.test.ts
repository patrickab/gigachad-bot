/**
 * Contract thread-config through the engine bridge: a role thread's start, the turn-start refresh before `send` and
 * `POST /engine/resolve`. Over a fake engine, the backend's record routes faked over HTTP and read through pi-host's
 * backend client, a fork definition store in memory, a fixture role and a temp git repository whose default branch
 * `main` holds the project place file. No global place file.
 */
import { afterEach, expect, test } from "bun:test";
import type { Server } from "bun";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Engine, SessionId, SessionSummary } from "harness-bridge";
import type { ToolServer } from "harness-bridge/tools";
import { forkDefinition, type ForkDefinition, type ForkDefinitionStore } from "../src/engine/forkDefinition.ts";
import { createEngineBridge } from "../src/engine/index.ts";
import type { ThreadConfig } from "../src/engine/roleDefinition.ts";
import { createBackendClient } from "../src/tools/backend.ts";

const THREAD = "thread-1" as SessionId;
const ROLE_MODEL = "anthropic/role-model";
const CONFIG_ROUTE = /^\/api\/internal\/tools\/threads\/([^/]+)\/config$/;
const WORKER_ROLE = `---
name: worker
defaults:
  harness: pi-bare
  model: ${ROLE_MODEL}
  thinking: medium
tools: [read]
---
You work.`;

const servers: Server<undefined>[] = [];
const folders: string[] = [];

afterEach(() => {
  for (const server of servers.splice(0)) server.stop(true);
  for (const folder of folders.splice(0)) rmSync(folder, { recursive: true, force: true });
});

function placeFile(prompt: string): string {
  return `---\ntools: [bash]\n---\n${prompt}\n`;
}

function git(directory: string, ...args: string[]): void {
  const identity = ["-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"];
  const result = Bun.spawnSync(["git", ...identity, "-C", directory, ...args], { stderr: "pipe" });
  if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")} failed: ${result.stderr.toString()}`);
}

/** The backend's record routes over `records`, every POST body kept in `posts`. */
function fakeBackend(records: Map<string, ThreadConfig>, posts: ThreadConfig[]): string {
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(request) {
      const threadId = CONFIG_ROUTE.exec(new URL(request.url).pathname)?.[1];
      if (threadId === undefined) return new Response("not found", { status: 404 });
      const record = records.get(threadId);
      if (request.method === "GET") return record ? Response.json(record) : Response.json({ detail: "no record" }, { status: 404 });
      if (record) return Response.json({ detail: "exists" }, { status: 409 });
      const created = (await request.json()) as ThreadConfig;
      posts.push(created);
      records.set(threadId, created);
      return Response.json(created, { status: 201 });
    },
  });
  servers.push(server as Server<undefined>);
  return `http://127.0.0.1:${server.port}`;
}

/** A temp world: roles, a repository with a committed project place file, fakes, wired into a bridge. */
function world(options: { tokenRoles?: string[] } = {}) {
  const folder = mkdtempSync(join(tmpdir(), "thread-config-"));
  folders.push(folder);
  const rolesDirectory = join(folder, "roles");
  const repository = join(folder, "repository");
  const projectPlaceFile = join(repository, ".agents", "place.md");
  mkdirSync(rolesDirectory);
  mkdirSync(join(repository, ".agents"), { recursive: true });
  writeFileSync(join(rolesDirectory, "worker.role.md"), WORKER_ROLE);
  writeFileSync(join(rolesDirectory, "claude-worker.role.md"), WORKER_ROLE.replace("name: worker", "name: claude-worker").replace("harness: pi-bare", "harness: claude-bare"));
  writeFileSync(projectPlaceFile, placeFile("Project v1"));
  git(repository, "init", "--quiet", "-b", "main");
  git(repository, "add", ".");
  git(repository, "commit", "--quiet", "-m", "project place");

  const tokenStatePath = join(folder, "tool-server.json");
  const tokens = (options.tokenRoles ?? []).map((role, index) => ({ token: `token-${index}`, session: THREAD, role, tools: ["terminal"] }));
  writeFileSync(tokenStatePath, JSON.stringify(tokens));

  const records = new Map<string, ThreadConfig>();
  const posts: ThreadConfig[] = [];
  const backend = createBackendClient("pi-host-token", fakeBackend(records, posts));

  /** Every definition the fork stored: at a thread's start and by the refresh. */
  const storedBodies: ForkDefinition[] = [];
  const stored = new Map<string, ForkDefinition>();
  const definitions: ForkDefinitionStore = {
    read: async (threadId) => stored.get(threadId),
    write: async (threadId, body) => {
      storedBodies.push(body);
      stored.set(threadId, body);
    },
  };

  const summary = {
    id: THREAD,
    harness: "pi-bare",
    model: "anthropic/current",
    thinking: "low",
    workspace: repository,
    status: "idle",
  } as unknown as SessionSummary & { status: string };
  const engineCalls: { method: string; args: unknown[] }[] = [];
  const engine = {
    async createSession(input: { model: string; thinking?: string; agent: Parameters<typeof forkDefinition>[1] }) {
      engineCalls.push({ method: "createSession", args: [input] });
      Object.assign(summary, { model: input.model, thinking: input.thinking ?? null });
      await definitions.write(THREAD, await forkDefinition(summary.harness, input.agent));
      return { ...summary };
    },
    async getSession() {
      engineCalls.push({ method: "getSession", args: [] });
      return { ...summary };
    },
    async setModel(id: string, change: { model: string; thinking?: string }) {
      engineCalls.push({ method: "setModel", args: [id, change] });
      Object.assign(summary, change);
      return { ...summary };
    },
    async importNative(input: { agent: Parameters<typeof forkDefinition>[1] }) {
      engineCalls.push({ method: "importNative", args: [input] });
      await definitions.write(THREAD, await forkDefinition(summary.harness, input.agent));
      return { ...summary };
    },
    async send() {
      engineCalls.push({ method: "send", args: [] });
      return "turn-1";
    },
  } as unknown as Engine;

  const notices: string[] = [];
  const toolServer = { name: "gigachad", notice: (_session: string, notice: { text: string }) => void notices.push(notice.text) } as unknown as ToolServer;
  const bridge = createEngineBridge({ connect: async () => engine, rolesDirectory, globalPlaceFile: null, pinnedModel: undefined });
  bridge.serveTools(toolServer, { tokenStatePath, records: backend, definitions });

  async function post(path: string, body: unknown): Promise<Response> {
    const url = new URL(`http://pi-host${path}`);
    return (await bridge.handle(new Request(url, { method: "POST", body: JSON.stringify(body) }), url))!;
  }
  /** Start the thread with `role` and `deviations`, its record created as the backend does. */
  async function create(deviations: ThreadConfig["deviations"] = {}): Promise<void> {
    const response = await post("/engine/call", { method: "createSession", args: [{ role: "worker", workspace: repository, deviations }] });
    expect(response.status).toBe(200);
    records.set(THREAD, { role: "worker", deviations });
  }
  async function send(): Promise<void> {
    const response = await post("/engine/call", { method: "send", args: [THREAD, { message: [{ type: "text", text: "hi" }] }] });
    expect(response.status).toBe(200);
  }
  const callsOf = (method: string) => engineCalls.filter((call) => call.method === method).map((call) => call.args);

  return { repository, projectPlaceFile, summary, records, posts, storedBodies, notices, create, send, post, callsOf };
}

test("a thread created then sent to twice has its definition written once, at its start, and no model change", async () => {
  const thread = world();

  await thread.create();
  await thread.send();
  await thread.send();

  expect(thread.storedBodies).toHaveLength(1);
  expect(thread.callsOf("setModel")).toEqual([]);
  expect(thread.notices).toEqual([]);
});

test("an uncommitted edit, or one committed on another branch in another worktree, changes nothing at the next send", async () => {
  const thread = world();
  await thread.create();

  writeFileSync(thread.projectPlaceFile, placeFile("Uncommitted"));
  await thread.send();
  const otherWorktree = join(thread.repository, "..", "other-worktree");
  git(thread.repository, "worktree", "add", "--quiet", "-b", "other", otherWorktree);
  writeFileSync(join(otherWorktree, ".agents", "place.md"), placeFile("Other branch"));
  git(otherWorktree, "commit", "--quiet", "-am", "other place");
  await thread.send();

  expect(thread.storedBodies).toHaveLength(1);
  expect(thread.storedBodies[0]!.systemPrompt).toContain("Project v1");
});

test("an edit committed to the default branch applies at the next send, then its version is stored", async () => {
  const thread = world();
  await thread.create();

  writeFileSync(thread.projectPlaceFile, placeFile("Project v2"));
  git(thread.repository, "commit", "--quiet", "-am", "place v2");
  await thread.send();
  await thread.send();

  expect(thread.storedBodies.map((body) => body.systemPrompt)).toEqual([expect.stringContaining("Project v1"), expect.stringContaining("Project v2")]);
});

test("a model switched outside the record is kept while the place version is unchanged", async () => {
  const thread = world();
  await thread.create();

  thread.summary.model = "anthropic/switched" as SessionSummary["model"];
  await thread.send();
  await thread.send();

  expect(thread.callsOf("setModel")).toEqual([]);
});

test("an import with a role resolves on the import's harness, whatever harness its place defaults to", async () => {
  const thread = world();
  const sessionFile = join(thread.repository, "session.jsonl");
  writeFileSync(sessionFile, `${JSON.stringify({ type: "session", cwd: thread.repository })}\n`);

  const imported = await thread.post("/engine/call", { method: "importNative", args: [{ path: sessionFile, harness: "pi-bare", role: "claude-worker" }] });

  expect(imported.status).toBe(200);
  expect(thread.storedBodies).toHaveLength(1);
  // Pi's own tool names: the definition was built for pi-bare, not claude-bare
  expect(thread.storedBodies[0]!.tools).toEqual(["read", "bash"]);
});

test("a running thread is not refreshed", async () => {
  const thread = world();
  await thread.create();
  writeFileSync(thread.projectPlaceFile, placeFile("Project v2"));
  git(thread.repository, "commit", "--quiet", "-am", "place v2");
  thread.summary.status = "running";

  await thread.send();

  expect(thread.storedBodies).toHaveLength(1);
  expect(thread.callsOf("setModel")).toEqual([]);
});

test("a thread without record but with a bound token is adopted with its token's role and its current model", async () => {
  const thread = world({ tokenRoles: ["worker"] });

  await thread.send();

  const adopted = { role: "worker", deviations: { harness: "pi-bare", model: "anthropic/current", thinking: "low" } };
  expect(thread.posts).toEqual([adopted]);
  expect(thread.storedBodies).toHaveLength(1);
  expect(thread.callsOf("setModel")).toEqual([]);
});

test("a thread without record or token is left untouched", async () => {
  const thread = world();

  await thread.send();

  expect({ posts: thread.posts, stored: thread.storedBodies, getSession: thread.callsOf("getSession") }).toEqual({ posts: [], stored: [], getSession: [] });
});

test("a deviation model wins over the role default, at the start and when the record changes", async () => {
  const thread = world();

  await thread.create({ model: "anthropic/deviated" });
  thread.records.set(THREAD, { role: "worker", deviations: { model: "anthropic/changed" } });
  await thread.send();

  expect(thread.callsOf("createSession").map(([input]) => (input as { model: string }).model)).toEqual(["anthropic/deviated"]);
  expect(thread.callsOf("setModel")).toEqual([[THREAD, { model: "anthropic/changed", thinking: "medium" }]]);
});

test("the resolve route answers the place with provenance naming the project file; a place error is invalid_input", async () => {
  const thread = world();

  const resolved = await thread.post("/engine/resolve", { workspace: thread.repository, role: "worker" });
  const missingRole = await thread.post("/engine/resolve", { workspace: thread.repository, role: "missing" });
  const unknownDeviation = await thread.post("/engine/resolve", { workspace: thread.repository, role: "worker", deviations: { color: "red" } });

  const body = (await resolved.json()) as { model: string; thinking: string; provenance: { field: string; from: Record<string, string> }[] };
  expect({ status: resolved.status, model: body.model, thinking: body.thinking }).toEqual({ status: 200, model: ROLE_MODEL, thinking: "medium" });
  expect(body.provenance).toContainEqual({ field: "systemPrompt", from: { place: "project", path: thread.projectPlaceFile, commit: expect.any(String) } });
  expect(missingRole.status).toBe(400);
  expect(await missingRole.json()).toMatchObject({ error: { code: "invalid_input", message: expect.stringContaining("missing.role.md") } });
  expect(unknownDeviation.status).toBe(400);
});

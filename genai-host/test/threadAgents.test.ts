/**
 * Threads with an agent (contract agent-definition) through the engine bridge: the listing, `POST /engine/resolve`, the
 * start and the turn-start refresh. Over a fake engine and tool server, a base role, the owner's agent, prompt and skill
 * files and the library in a temp folder, and the backend's record route faked over HTTP. No global place file, no
 * project place file.
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { openLibrary, type AgentDefinition, type Engine, type SessionId } from "harness-bridge";
import type { RunningToolServer } from "harness-bridge/tools";
import { createEngineBridge } from "../src/engine/index.ts";
import type { ThreadConfig } from "../src/engine/roleDefinition.ts";
import { backendThreadRecords } from "../src/engine/threadSetup.ts";
import { createBackendRequest } from "../src/tools/backend.ts";

const THREAD = "thread-1" as SessionId;
const REVIEWER = { id: "own:reviewer", version: null, name: "Reviewer" };
const REVIEWER_FILE = `---
name: Reviewer
description: Reads a change
prompts: [core]
tools: [read, web_search, unknown_tool]
skills: [de-slop, missing-skill]
---
Look at the diff first.
`;
const REVIEWER_ISSUES = [
  expect.objectContaining({ kind: "unapplied", field: "tools", text: expect.stringContaining("unknown_tool") }),
  expect.objectContaining({ kind: "missing", layer: "skills", name: "missing-skill" }),
];

let folder: string;
let cleanups: (() => void)[];

beforeEach(() => {
  folder = mkdtempSync(join(tmpdir(), "thread-agents-"));
  const hostAgentDir = process.env.PI_CODING_AGENT_DIR;
  process.env.PI_CODING_AGENT_DIR = join(folder, "pi");
  cleanups = [
    () => rmSync(folder, { recursive: true, force: true }),
    () => {
      if (hostAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
      else process.env.PI_CODING_AGENT_DIR = hostAgentDir;
    },
  ];
});

afterEach(() => cleanups.forEach((cleanUp) => cleanUp()));

/** Write `text` to `path` in the temp folder; answers its absolute path. */
function file(path: string, text: string): string {
  const absolutePath = join(folder, path);
  mkdirSync(dirname(absolutePath), { recursive: true });
  writeFileSync(absolutePath, text);
  return absolutePath;
}

function skill(name: string): string {
  return dirname(file(`skills/${name}/SKILL.md`, `---\nname: ${name}\ndescription: About ${name}\n---\n`));
}

/** The backend's record route over `records`. */
function fakeBackend(records: Map<string, ThreadConfig>): string {
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch(request) {
      const threadId = /^\/api\/internal\/tools\/threads\/([^/]+)\/config$/.exec(new URL(request.url).pathname)?.[1];
      const record = records.get(threadId ?? "");
      return record ? Response.json(record) : Response.json({ detail: "no record" }, { status: 404 });
    },
  });
  cleanups.push(() => void server.stop(true));
  return `http://127.0.0.1:${server.port}`;
}

function world() {
  const workspace = dirname(file("workspace/README.md", ""));
  const promptPath = file("prompts/core.md", "Core v1");
  const agentPath = file("agents/reviewer.md", REVIEWER_FILE);
  const skillPath = skill("de-slop");
  file("pi/AGENTS.md", "Global instructions");
  const library = openLibrary({ directory: join(folder, "library") });
  const baseRole = [
    "---",
    "name: coding",
    "defaults: {harness: pi-bare, model: anthropic/role-model}",
    "tools: [bash, edit]",
    `skills: [${skill("base-skill")}]`,
    "contextFiles: ['role:../pi/AGENTS.md']",
    "serverTools: {gigachad: [terminal, browser]}",
    "---",
    "Base prompt",
  ];
  file("roles/coding.role.md", baseRole.join("\n"));

  /** Every definition the engine received, at the start and by the refresh. */
  const definitions: AgentDefinition[] = [];
  const summary = { id: THREAD, harness: "pi-bare", model: "anthropic/role-model", thinking: null, workspace, status: "idle" };
  let sentTurns = 0;
  /** The models the engine's harness lists; undefined while the engine is unreachable. */
  let offeredModels: { id: string }[] | undefined;
  const engine = {
    harnesses: async () => {
      if (offeredModels === undefined) throw new Error("the engine is unreachable");
      return [{ models: offeredModels }];
    },
    createSession: async ({ agent }: { agent: AgentDefinition }) => {
      definitions.push(agent);
      return summary;
    },
    setAgent: async (_session: string, agent: AgentDefinition) => void definitions.push(agent),
    getSession: async () => summary,
    send: async () => `turn-${(sentTurns += 1)}`,
  } as unknown as Engine;

  const issuedTools: (readonly string[])[] = [];
  const notices: string[] = [];
  const mcpServer = { name: "gigachad", url: "http://127.0.0.1:2/mcp" };
  const toolServer = {
    name: "gigachad",
    toolNames: ["terminal", "browser", "web_search"],
    issue: ({ tools }: { tools: readonly string[] }) => {
      issuedTools.push(tools);
      return { mcpServer, bind: async () => undefined, revoke: async () => undefined };
    },
    latestGrant: () => issuedTools.length > 0 && { role: "coding", tools: issuedTools.at(-1), mcpServer },
    notice: (_session: string, notice: { text: string }) => void notices.push(notice.text),
  } as unknown as RunningToolServer;

  const bridge = createEngineBridge({
    connect: async () => engine,
    rolesDirectory: join(folder, "roles"),
    agentsDirectory: join(folder, "agents"),
    promptsDirectory: join(folder, "prompts"),
    skillLibrary: join(folder, "skills"),
    installed: library,
    globalPlaceFile: null,
    pinnedModel: undefined,
  });
  const records = new Map<string, ThreadConfig>();
  bridge.serveTools(toolServer, { records: backendThreadRecords(createBackendRequest("token", fakeBackend(records))) });

  async function request(path: string, body?: unknown): Promise<{ status: number; body: any }> {
    const url = new URL(`http://genai-host${path}`);
    const init = body === undefined ? {} : { method: "POST", body: JSON.stringify(body) };
    const response = (await bridge.handle(new Request(url, init), url))!;
    return { status: response.status, body: await response.json() };
  }
  const create = (agent: unknown, role: string | null = "coding") =>
    request("/engine/call", { method: "createSession", args: [{ role, workspace, harness: role === null ? "pi-bare" : undefined, agent }] });
  const resolve = (agent: unknown) => request("/engine/resolve", { workspace, role: "coding", agent });
  /** Start the thread as the reviewer, its record stored as the backend does. */
  async function startReviewer(): Promise<void> {
    expect((await create(REVIEWER)).status).toBe(200);
    records.set(THREAD, { role: "coding", deviations: {}, agent: REVIEWER });
  }
  /** Install a Claude plugin of one agent file and one skill. */
  function installBundle() {
    const bundle = dirname(file("download/.claude-plugin/plugin.json", JSON.stringify({ name: "pr-review", description: "Reviews pull requests" })));
    file("download/agents/pr-review.md", "---\nname: pr-review\ndescription: Reviews\ncolor: red\n---\nReview the pull request.");
    file("download/skills/checklist/SKILL.md", "---\nname: checklist\ndescription: What to check\n---\n");
    const origin = { catalogue: "plugins", entry: "pr-review", version: "commit-1", label: "acme/plugins", url: null };
    return library.install({ kind: "agent", path: dirname(bundle) }, origin);
  }
  async function send(): Promise<void> {
    const sent = await request("/engine/call", { method: "send", args: [THREAD, { message: [{ type: "text", text: "hi" }] }] });
    expect(sent.status).toBe(200);
  }
  const offerModels = (ids: string[]) => void (offeredModels = ids.map((id) => ({ id })));
  return { library, installBundle, agentPath, promptPath, skillPath, definitions, issuedTools, notices, sentTurns: () => sentTurns, offerModels, request, create, resolve, startReviewer, send };
}

test("a thread starts with exactly its agent's tools, skill and prompts, and its text as system prompt", async () => {
  const thread = world();

  await thread.startReviewer();

  expect(thread.definitions).toEqual([
    expect.objectContaining({
      systemPrompt: "Look at the diff first.",
      tools: ["read"],
      skills: [{ name: "de-slop", path: thread.skillPath }],
      contextFiles: [{ path: thread.promptPath }],
    }),
  ]);
  expect(thread.issuedTools).toEqual([["web_search"]]);
});

test("the listing and the resolve route answer the agent with its issues", async () => {
  const thread = world();

  const listed = await thread.request("/engine/agents");
  const resolved = await thread.resolve({ id: REVIEWER.id });
  const withoutAgent = await thread.resolve(null);

  expect(listed.body).toEqual([{ ...REVIEWER, description: "Reads a change", source: "own", origin: null, issues: REVIEWER_ISSUES }]);
  expect(resolved.body).toMatchObject({ agent: REVIEWER, issues: REVIEWER_ISSUES, serverTools: { gigachad: ["web_search"] } });
  expect(resolved.body.layers).toContainEqual({ place: "agent", id: REVIEWER.id, version: null });
  expect(withoutAgent.body).toMatchObject({ agent: null, issues: [], serverTools: { gigachad: ["terminal", "browser"] } });
});

test("an installed bundle is listed, starts a thread and stays the same for it after its removal", async () => {
  const thread = world();
  const item = await thread.installBundle();
  const unappliedColor = expect.objectContaining({ kind: "unapplied", field: "color" });

  const listed = await thread.request("/engine/agents");
  const installed = listed.body.find((agent: { id: string }) => agent.id === item.agent);
  const agent = { id: installed.id, version: installed.version, name: installed.name };
  const resolved = await thread.resolve(agent);
  expect((await thread.create(agent)).status).toBe(200);
  await thread.library.remove(item.id);
  const resolvedAfterRemoval = await thread.resolve(agent);

  expect(installed).toMatchObject({ source: "library", origin: "acme/plugins", issues: [unappliedColor] });
  expect(thread.definitions).toEqual([
    expect.objectContaining({
      systemPrompt: "Review the pull request.",
      skills: [{ name: "checklist", path: expect.stringContaining(join(folder, "library")) }],
    }),
  ]);
  expect(resolved.status).toBe(200);
  expect(resolvedAfterRemoval.body).toEqual(resolved.body);
});

test("an agent naming a model family is listed also without an engine, and resolves to the harness's model", async () => {
  const thread = world();
  file("agents/reviewer.md", REVIEWER_FILE.replace("prompts:", "model: sonnet\nprompts:"));
  const missingModel = expect.objectContaining({ kind: "missing", layer: "model", name: "sonnet" });

  const unreachable = await thread.request("/engine/agents");
  thread.offerModels(["anthropic/claude-sonnet-5"]);
  const resolved = await thread.resolve({ id: REVIEWER.id });

  expect(unreachable.body).toEqual([expect.objectContaining({ id: REVIEWER.id, issues: expect.arrayContaining([missingModel]) })]);
  expect(resolved.body).toMatchObject({ model: "anthropic/claude-sonnet-5", issues: REVIEWER_ISSUES });
});

test("an edited prompt applies at the next send, an unchanged agent changes nothing", async () => {
  const thread = world();
  await thread.startReviewer();

  await thread.send();
  expect(thread.definitions).toHaveLength(1);
  writeFileSync(thread.promptPath, "Core v2");
  await thread.send();
  await thread.send();

  expect(thread.definitions).toHaveLength(2);
  expect(thread.issuedTools).toHaveLength(1);
  expect(thread.notices).toEqual([]);
});

test("a deleted agent file leaves the thread's setup, raises one notice and stops no turn", async () => {
  const thread = world();
  await thread.startReviewer();

  rmSync(thread.agentPath);
  await thread.send();
  await thread.send();

  expect(thread.definitions).toHaveLength(1);
  expect(thread.notices).toHaveLength(1);
  expect(thread.sentTurns()).toBe(2);
});

test("an agent that cannot be used is refused with its reason and creates no session", async () => {
  const thread = world();
  file("agents/broken.md", "---\nname: Broken\n---\nText");
  file("agents/promptless.md", "---\nname: Promptless\ndescription: Names a missing prompt\nprompts: [gone]\n---\n");
  const unknown = { status: 404, body: { error: { code: "not_found" } } };
  const invalid = (reason: string) => ({ status: 400, body: { error: { code: "invalid_input", message: expect.stringContaining(reason) } } });
  const cases = [
    { agent: { id: "own:nobody" }, refusal: unknown },
    { agent: { id: "own:nobody", version: "v1" }, refusal: unknown },
    { agent: { id: "own:broken" }, refusal: invalid("description") },
    { agent: { id: "own:promptless" }, refusal: invalid("gone") },
    { agent: "own:reviewer", refusal: invalid("agent must be") },
  ];

  for (const { agent, refusal } of cases) {
    expect(await thread.resolve(agent)).toMatchObject(refusal);
    expect(await thread.create(agent)).toMatchObject(refusal);
  }
  expect(await thread.create(REVIEWER, null)).toMatchObject(invalid("takes no agent"));
  expect(thread.definitions).toEqual([]);
  expect(thread.issuedTools).toEqual([]);
});

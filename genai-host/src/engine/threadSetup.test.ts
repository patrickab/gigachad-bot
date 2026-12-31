/** The refresh of a thread's setup before a turn, through the engine bridge's `send`. */
import { expect, test } from "bun:test";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { EngineError, type AgentDefinition, type Engine, type HarnessId, type McpServer, type SessionId } from "harness-bridge";
import type { RunningToolServer, ToolGrant } from "harness-bridge/tools";
import { callBridge, setEnvironment, temporaryFolder } from "../../test/support/fixtures.ts";
import { createPreviewPin } from "../gateway/previewModel.ts";
import { createFactoryGrants, type FactoryCli } from "./factoryGrants.ts";
import { createEngineBridge } from "./index.ts";
import { placeSetup, resolveThreadPlace, type ThreadConfig } from "./roleDefinition.ts";
import { configVersionStore } from "./threadSetup.ts";

const THREAD = "thread-1" as SessionId;
const HARNESS = "pi-bare" as HarnessId;
const OLD_TOKEN = "old-token";
const TOOL_SERVER_URL = "http://127.0.0.1:9";

type RoleOptions = { extensions?: string[]; gigachadTools?: string[]; factoryTools?: string[]; thinking?: string; skills?: string[]; agentDirCopies?: string[] };

function roleFile(options: RoleOptions = {}): string {
  const { extensions = ["/extensions/one.ts"], gigachadTools = ["terminal"], factoryTools, thinking } = options;
  const { skills = [], agentDirCopies } = options;
  const copiesLine = agentDirCopies ? `\n    agentDirCopies: [${agentDirCopies.join(", ")}]` : "";
  const factoryLine = factoryTools ? `\n  factory: [${factoryTools.join(", ")}]` : "";
  return `---
name: worker
defaults:
  harness: pi-bare
  model: m${thinking ? `\n  thinking: ${thinking}` : ""}
tools: [read, browser]
serverTools:
  gigachad: [${gigachadTools.join(", ")}]${factoryLine}
skills: [${skills.join(", ")}]
contextFiles:
  - role:guide.md
harness:
  pi-bare:
    extensions: [${extensions.join(", ")}]${copiesLine}
---
You work.`;
}

function gigachadEntry(token: string): McpServer {
  return { name: "gigachad", url: `${TOOL_SERVER_URL}/mcp`, headers: { Authorization: `Bearer ${token}` } };
}

function factoryEntry(token: string): McpServer {
  return { name: "factory", url: "http://127.0.0.1:7/mcp", headers: { Authorization: `Bearer ${token}` } };
}

type WorldOptions = {
  role?: string;
  /** Default: one on `terminal` bound to the thread. */
  boundGrant?: { session: string; tools: string[] };
  hasRecord?: boolean;
  factoryRecord?: unknown[];
  /** Default: the thread's own id. */
  piSession?: string;
  pin?: { model: string; thinkingLevels: string[] };
};

function world(options: WorldOptions = {}) {
  const folder = temporaryFolder();
  const [rolesDirectory, workspace] = ["roles", "workspace"].map((name) => join(folder, name)) as [string, string];
  for (const directory of [rolesDirectory, workspace]) mkdirSync(directory);
  writeFileSync(join(rolesDirectory, "guide.md"), "guide");
  writeFileSync(join(workspace, "AGENTS.md"), "rules");
  const writeRole = (content: string) => writeFileSync(join(rolesDirectory, "worker.role.md"), content);
  writeRole(options.role ?? roleFile());
  const boundGrant = options.boundGrant ?? { session: THREAD, tools: ["terminal"] };
  const factoryRecordPath = join(folder, "factory-grants.json");
  writeFileSync(factoryRecordPath, JSON.stringify(options.factoryRecord ?? []));

  const issues: { role: string; tools: readonly string[] }[] = [];
  const binds: string[] = [];
  const revokes: string[] = [];
  const notices: { session: string; text: string }[] = [];
  const grantOf = (mcpServer: McpServer): ToolGrant => ({
    mcpServer,
    bind: async (session) => void binds.push(`${mcpServer.name}:${session}`),
    revoke: async () => void revokes.push(mcpServer.name),
  });
  const toolServer = {
    name: "gigachad",
    url: TOOL_SERVER_URL,
    issue: (grant: { role: string; tools: readonly string[] }) => (issues.push(grant), grantOf(gigachadEntry(`fresh-${issues.length}`))),
    latestGrant: (session: SessionId) =>
      session === boundGrant.session ? { role: "worker", tools: boundGrant.tools, mcpServer: gigachadEntry(OLD_TOKEN) } : undefined,
    revoke: async (session: SessionId) => void revokes.push(`session:${session}`),
    notice: (session: SessionId, notice: { text: string }) => void notices.push({ session, text: notice.text }),
  } as unknown as RunningToolServer;

  const factoryCalls: string[] = [];
  const factoryBinds: Record<string, unknown>[] = [];
  const factoryRevokes: Record<string, unknown>[] = [];
  let revocationFailure: EngineError | undefined;
  const factoryCli: FactoryCli = async (action, params) => {
    factoryCalls.push(action);
    if (action === "grants.revoke") {
      factoryRevokes.push(params);
      if (revocationFailure) throw revocationFailure;
    }
    if (action === "grants.bind") factoryBinds.push(params);
    if (action !== "grants.issue") return null;
    return { grant: `grant-${factoryCalls.length}`, mcpServer: factoryEntry(`factory-${factoryCalls.length}`) };
  };
  const factoryGrants = createFactoryGrants(factoryCli, factoryRecordPath);

  const engineCalls: string[] = [];
  const agents: AgentDefinition[] = [];
  let setAgentFailure: EngineError | undefined;
  const modelChanges: { model?: string; thinking?: string }[] = [];
  const current: { model: string; thinking: string | null } = { model: "m", thinking: null };
  const engine = {
    getSession: async (id: string) => (
      engineCalls.push("getSession"),
      { id, harnessSessionId: options.piSession ?? id, harness: HARNESS, ...current, status: "idle", workspace }
    ),
    send: async () => (engineCalls.push("send"), "turn-1"),
    setAgent: async (_id: SessionId, agent: AgentDefinition) => {
      engineCalls.push("setAgent");
      if (setAgentFailure) throw setAgentFailure;
      agents.push(agent);
    },
    harnesses: async () => [{ id: HARNESS, models: options.pin ? [{ id: options.pin.model, thinkingLevels: options.pin.thinkingLevels }] : [] }],
    setModel: async (_id: SessionId, change: { model?: string; thinking?: string }) => {
      modelChanges.push(change);
      Object.assign(current, change);
    },
  } as unknown as Engine;
  const record: ThreadConfig = { role: "worker", deviations: {} };
  let pluginLookup = async () => false;
  const records = {
    threadConfig: async (threadId: string) => (threadId === THREAD && options.hasRecord !== false ? record : undefined),
    createThreadConfig: async () => true,
    hasPlugins: () => pluginLookup(),
  };
  const places = { rolesDirectory, globalPlaceFile: null };
  const configVersions = configVersionStore();
  const bridge = createEngineBridge({ connect: async () => engine, ...places, factoryGrants, configVersions, previewPin: options.pin ? createPreviewPin(options.pin.model) : null });
  bridge.serveTools({ server: toolServer }, { records });

  async function resolvedPlace() {
    return resolveThreadPlace(workspace, "worker", {}, places);
  }
  async function resolvedAgent(grantEntries: McpServer[]): Promise<AgentDefinition> {
    const setup = await placeSetup(await resolvedPlace(), toolServer);
    return { ...setup.agent, mcpServers: [...setup.agent.mcpServers, ...grantEntries] };
  }
  /** As a thread start does. */
  async function markApplied(): Promise<void> {
    await configVersions.set(THREAD, (await resolvedPlace()).version);
  }
  /** Forgets the CLI calls the binding made. */
  async function bindFactoryGrant(tools: string[]): Promise<McpServer> {
    const grant = await factoryGrants.issue({ role: "worker", tools });
    await grant.bind(THREAD);
    factoryCalls.splice(0);
    return grant.mcpServer;
  }
  async function send(): Promise<number> {
    return (await callBridge(bridge, "send", [THREAD, { message: [{ type: "text", text: "hi" }] }])).status;
  }
  const failSetAgent = (error: EngineError | undefined) => void (setAgentFailure = error);
  const answerPluginLookup = (lookup: () => Promise<boolean>) => void (pluginLookup = lookup);
  const appliedVersion = () => configVersions.get(THREAD);
  const failRevocation = (error: EngineError) => void (revocationFailure = error);
  const latestFactoryEntry = async () => (await factoryGrants.latestBound(THREAD))?.mcpServer;

  return {
    writeRole, resolvedAgent, markApplied, bindFactoryGrant, send, failSetAgent, answerPluginLookup, appliedVersion,
    failRevocation, latestFactoryEntry,
    agents, modelChanges, issues, binds, revokes, notices, factoryCalls, factoryBinds, factoryRevokes, engineCalls,
  };
}

test("a failed plugin lookup leaves the thread's definition and version, and the next refresh applies as usual", async () => {
  const thread = world();
  const gigachadTools = ["terminal", "plugin_list"];
  thread.writeRole(roleFile({ gigachadTools }));
  await thread.markApplied();
  const versionBefore = await thread.appliedVersion();
  thread.writeRole(roleFile({ gigachadTools, extensions: ["/extensions/two.ts"] }));
  thread.answerPluginLookup(async () => {
    throw new Error("the backend does not answer");
  });

  expect(await thread.send()).toBe(200);

  expect(thread.agents).toEqual([]);
  expect(await thread.appliedVersion()).toBe(versionBefore);

  thread.answerPluginLookup(async () => true);
  await thread.send();

  expect(thread.issues).toEqual([{ role: "worker", tools: gigachadTools }]);
  expect(thread.agents.map((agent) => agent.extras)).toEqual([{ extensions: ["/extensions/two.ts"] }]);
  expect(await thread.appliedVersion()).not.toBe(versionBefore);
});

test("an unchanged config version calls nothing but the send", async () => {
  const thread = world();
  await thread.markApplied();

  expect(await thread.send()).toBe(200);

  expect(thread.engineCalls).toEqual(["getSession", "send"]);
  expect(thread.issues).toEqual([]);
  expect(thread.notices).toEqual([]);
});

async function threadWithAgentDir() {
  const agentDir = temporaryFolder();
  setEnvironment("PI_CODING_AGENT_DIR", agentDir);
  const copiedDirectory = join(agentDir, "prune");
  const writeCopies = (names: string[], content: string) => {
    rmSync(copiedDirectory, { recursive: true, force: true });
    mkdirSync(copiedDirectory);
    for (const name of names) writeFileSync(join(copiedDirectory, name), content);
  };
  const skillsDirectory = join(agentDir, "skills");
  const removeSkill = (name: string) => rmSync(join(skillsDirectory, name), { recursive: true });
  const addSkill = (name: string) => {
    mkdirSync(join(skillsDirectory, name), { recursive: true });
    writeFileSync(join(skillsDirectory, name, "SKILL.md"), name);
  };
  writeCopies(["a.json", "b.json"], "old");
  addSkill("one");
  const thread = world({ role: roleFile({ skills: [skillsDirectory], agentDirCopies: ["prune"] }) });
  await thread.markApplied();
  return { ...thread, writeCopies, addSkill, removeSkill };
}

test("a changed copied file reaches the thread before its next turn, once", async () => {
  const thread = await threadWithAgentDir();
  thread.writeCopies(["a.json", "b.json"], "new");

  await thread.send();
  await thread.send();

  const copiedFiles = thread.agents.map((agent) => (agent.extras as Record<string, unknown>).agentDirFiles);
  expect(copiedFiles).toEqual([{ "prune/a.json": "new", "prune/b.json": "new" }]);
});

test("an added and a removed personal skill each reach the thread before its next turn", async () => {
  const thread = await threadWithAgentDir();

  thread.addSkill("two");
  await thread.send();
  thread.removeSkill("one");
  await thread.send();

  const skillNames = thread.agents.map((agent) => agent.skills.map((skill) => skill.name).toSorted());
  expect(skillNames).toEqual([["one", "two"], ["two"]]);
});

test("the same copied files and skills refresh nothing, also when rewritten in another order", async () => {
  const thread = await threadWithAgentDir();

  await thread.send();
  thread.writeCopies(["b.json", "a.json"], "old");
  await thread.send();

  expect(thread.agents).toEqual([]);
});

test("a changed version applies the resolved definition through setAgent, keeping the bound gigachad and factory grants", async () => {
  const thread = world({ role: roleFile({ factoryTools: ["tasks.list"] }) });
  const boundFactoryEntry = await thread.bindFactoryGrant(["tasks.list"]);
  await thread.markApplied();
  thread.writeRole(roleFile({ extensions: ["/extensions/one.ts", "/extensions/two.ts"], factoryTools: ["tasks.list"] }));

  await thread.send();
  await thread.send();

  expect(thread.agents).toEqual([await thread.resolvedAgent([gigachadEntry(OLD_TOKEN), boundFactoryEntry])]);
  expect(thread.agents[0]!.extras).toEqual({ extensions: ["/extensions/one.ts", "/extensions/two.ts"] });
  expect(thread.issues).toEqual([]);
  expect(thread.factoryCalls).toEqual([]);
  expect(thread.engineCalls).toEqual(["getSession", "setAgent", "send", "getSession", "send"]);
});

test("a role whose gigachad tools changed gets a fresh bound grant in place of the old entry", async () => {
  const thread = world();
  thread.writeRole(roleFile({ gigachadTools: ["terminal", "web_search"] }));

  await thread.send();

  expect(thread.issues).toEqual([{ role: "worker", tools: ["terminal", "web_search"] }]);
  expect(thread.binds).toEqual([`gigachad:${THREAD}`]);
  expect(thread.agents).toEqual([await thread.resolvedAgent([gigachadEntry("fresh-1")])]);
  expect(thread.revokes).toEqual([]);
});

test("a factory grant recorded without its entry is replaced once, then kept", async () => {
  const recordedBefore = { grant: "grant-before", session: THREAD, entry: "hash-before", tools: ["tasks.list"] };
  const thread = world({ role: roleFile({ factoryTools: ["tasks.list"] }), factoryRecord: [recordedBefore] });

  await thread.send();
  await thread.markApplied();
  thread.writeRole(roleFile({ extensions: ["/extensions/two.ts"], factoryTools: ["tasks.list"] }));
  await thread.send();

  expect(thread.factoryCalls).toEqual(["grants.issue", "grants.bind"]);
  const expectedEntries = [gigachadEntry(OLD_TOKEN), factoryEntry("factory-1")];
  expect(thread.agents.map((agent) => agent.mcpServers.map((entry) => entry.name))).toEqual([["gigachad", "factory"], ["gigachad", "factory"]]);
  expect(thread.agents[1]).toEqual(await thread.resolvedAgent(expectedEntries));
  expect(thread.revokes).toEqual([]);
});

test("a moved thread's factory grant recorded without its Pi session is replaced by one bound with it", async () => {
  const piSession = "pi-session-1";
  const recordedBefore = { grant: "grant-before", session: THREAD, tools: ["tasks.list"], mcpServer: factoryEntry("before") };
  const thread = world({ role: roleFile({ factoryTools: ["tasks.list"] }), factoryRecord: [recordedBefore], piSession });

  await thread.send();

  expect(thread.factoryBinds).toEqual([{ grant: "grant-1", session: THREAD, engineSession: piSession }]);
  expect(thread.agents).toEqual([await thread.resolvedAgent([gigachadEntry(OLD_TOKEN), factoryEntry("factory-1")])]);
});

test("under a model pin a changed version applies the pinned model's nearest level, and no model change when that is the thread's", async () => {
  const pin = { model: "mistral/nano", thinkingLevels: ["off", "high"] };
  const thread = world({ role: roleFile({ thinking: "medium" }), pin });

  await thread.send();
  thread.writeRole(roleFile({ thinking: "xhigh" }));
  await thread.send();

  expect(thread.modelChanges).toEqual([{ model: pin.model, thinking: "high" }]);
  expect(thread.agents).toHaveLength(2);
  expect(thread.notices).toEqual([]);
});

test("a thread without record or bound grant is left untouched", async () => {
  const thread = world({ boundGrant: { session: "other-thread", tools: ["terminal"] }, hasRecord: false });

  expect(await thread.send()).toBe(200);

  expect(thread.engineCalls).toEqual(["send"]);
  expect(thread.notices).toEqual([]);
});

test("a setAgent rejection notices once, revokes the fresh grant, stores no version and lets each send through", async () => {
  const thread = world();
  thread.writeRole(roleFile({ gigachadTools: ["terminal", "web_search"] }));
  thread.failSetAgent(new EngineError("invalid_input", "the harness cannot load the definition"));

  expect(await thread.send()).toBe(200);
  expect(await thread.send()).toBe(200);
  thread.failSetAgent(undefined);
  await thread.send();

  expect(thread.engineCalls.filter((call) => call === "setAgent")).toHaveLength(3);
  expect(thread.revokes).toEqual(["gigachad", "gigachad"]);
  expect(thread.notices.map((notice) => notice.session)).toEqual([THREAD]);
  expect(thread.agents).toEqual([await thread.resolvedAgent([gigachadEntry("fresh-3")])]);
});

test.each([
  { revocation: "succeeds", isRevocationFailing: false, latestEntry: undefined },
  { revocation: "fails", isRevocationFailing: true, latestEntry: factoryEntry("factory-1") },
])("a fresh factory grant of a failed setAgent is revoked by id, and when that $revocation it is recorded accordingly", async ({ isRevocationFailing, latestEntry }) => {
  const thread = world({ role: roleFile({ factoryTools: ["tasks.list"] }) });
  thread.failSetAgent(new EngineError("invalid_input", "the harness cannot load the definition"));
  if (isRevocationFailing) thread.failRevocation(new EngineError("unavailable", "the factory CLI timed out"));

  await thread.send();

  expect(thread.factoryRevokes).toEqual([{ grant: "grant-1" }]);
  expect(await thread.latestFactoryEntry()).toEqual(latestEntry);
});

test("a role that cannot be built calls no setAgent, notices once and lets each send through", async () => {
  const thread = world({ role: "---\nname: worker\ntools: [teleport]\n---\n" });

  expect(await thread.send()).toBe(200);
  expect(await thread.send()).toBe(200);

  expect(thread.engineCalls).not.toContain("setAgent");
  expect(thread.notices.map((notice) => notice.session)).toEqual([THREAD]);
  expect(thread.engineCalls.filter((call) => call === "send")).toHaveLength(2);
});

test("a thread that has gigachad's spawn_subagent does not get the factory extension's tool of that name", async () => {
  const limitWith = async (gigachadTools: string[]) => {
    const role = roleFile({ gigachadTools });
    const rolesDirectory = temporaryFolder();
    writeFileSync(join(rolesDirectory, "guide.md"), "Guide");
    writeFileSync(join(rolesDirectory, "worker.role.md"), role);
    const place = await resolveThreadPlace(temporaryFolder(), "worker", {}, { rolesDirectory, globalPlaceFile: null });
    return (await placeSetup(place, { name: "gigachad" } as RunningToolServer)).agent.toolLimit;
  };
  expect(await limitWith(["terminal", "spawn_subagent"])).toEqual({ except: ["spawn_subagent"] });
  expect(await limitWith(["terminal"])).toBeUndefined();
});

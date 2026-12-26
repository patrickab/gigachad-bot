// `createAgentRegistry` over agents held in memory: the layers and issues of each built-in kind, and what is passed in.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { join } from "node:path";
import {
  createAgentRegistry,
  type AgentHarness,
  type AgentId,
  type AgentLayers,
  type AgentRef,
  type AgentRegistryOptions,
  type AgentSource,
  type HarnessId,
  type LayerKind,
  type ModelId,
} from "../../src/index";
import { removeTemporaryDirectories, temporaryDirectory, writeText } from "../support/gitRepository";

const HARNESS: AgentHarness = {
  id: "test-harness" as HarnessId,
  builtinTools: ["read", "grep", "web_search"],
  globalInstructionFiles: () => ["/home/person/AGENTS.md"],
};
const SERVER_TOOLS = { gigachad: ["web_search", "web_fetch", "terminal"] };
const HIDE_ALL_TOOLS = { tools: ["*"], serverTools: { gigachad: ["*"] } };

let promptsDirectory: string;

beforeAll(async () => {
  promptsDirectory = await temporaryDirectory("prompts");
  await writeText(join(promptsDirectory, "core.md"), "Core.");
  await writeText(join(promptsDirectory, "code-quality.md"), "Quality.");
});

afterAll(removeTemporaryDirectories);

/** A source whose agents have the given layers under their names, and whose skills lie under `/skills/<source>/`. */
function memorySource(id: string, agents: Record<string, AgentLayers>, skills: string[] = []): AgentSource {
  const definitions = new Map(
    Object.entries(agents).map(([name, layers]) => [
      `${id}:${name}`,
      { name, description: `Is ${name}`, prompt: "Do it.", layers },
    ]),
  );
  return {
    id,
    listAgents: async () =>
      [...definitions].map(([agentId, agent]) => ({ ref: refOf(agentId), agent, origin: null, issues: [] })),
    readAgent: async (ref) => {
      const agent = definitions.get(ref.id);
      return agent === undefined ? null : { agent, issues: [] };
    },
    findSkill: async ({ name }) => (skills.includes(name) ? { name, path: `/skills/${id}/${name}` } : null),
  };
}

function refOf(id: string): AgentRef {
  return { id: id as AgentId, version: null };
}

/** What the only agent, with these `layers`, adds beside its own prompt. */
async function resolveLayers(layers: AgentLayers, options: Partial<AgentRegistryOptions> = {}) {
  const registry = createAgentRegistry({
    sources: [memorySource("own", { tester: layers }, ["de-slop", "review"])],
    harnesses: [HARNESS],
    serverTools: () => SERVER_TOOLS,
    promptsDirectory,
    ...options,
  });
  const resolved = await registry.resolve(refOf("own:tester"), HARNESS.id);
  const [promptLayer, ...added] = resolved.layers;
  expect(promptLayer).toEqual({ systemPrompt: "Do it." });
  return { added: added as unknown[], issues: resolved.issues };
}

const NO_TOOLS = { tools: [], serverTools: {}, mcpTools: {} };
const TOOL_LISTS: { title: string; names: string[]; layer: object; unapplied?: string }[] = [
  { title: "a built-in tool the harness has", names: ["read"], layer: { tools: ["read"] } },
  { title: "a name both have", names: ["web_search"], layer: { tools: ["web_search"] } },
  {
    title: "a name both have where the harness lacks the built-in",
    names: ["web_fetch"],
    layer: { serverTools: { gigachad: ["web_fetch"] } },
  },
  { title: "a tool of a tool server", names: ["terminal"], layer: { serverTools: { gigachad: ["terminal"] } } },
  {
    title: "tools of a connector",
    names: ["linear/list_issues", "linear/get_issue"],
    layer: { mcpTools: { linear: ["list_issues", "get_issue"] } },
  },
  {
    title: "tools of one connector spelled both ways",
    names: ["mail-box/read_mail", "mail_box/list_mail"],
    layer: { mcpTools: { "mail-box": ["read_mail", "list_mail"] } },
  },
  { title: "an unknown name", names: ["read", "juggle"], layer: { tools: ["read"] }, unapplied: "juggle" },
  { title: "a built-in tool nothing provides", names: ["bash"], layer: {}, unapplied: "bash" },
  { title: "an empty list", names: [], layer: {} },
];

test.each(TOOL_LISTS)("tool list: $title", async ({ names, layer, unapplied }) => {
  const { added, issues } = await resolveLayers({ tools: names });
  expect(added).toEqual([{ ...NO_TOOLS, ...layer, hide: HIDE_ALL_TOOLS }]);
  if (unapplied === undefined) expect(issues).toEqual([]);
  else expect(issues).toEqual([{ kind: "unapplied", field: "tools", text: expect.stringContaining(unapplied) }]);
});

test("named prompts replace the harness's global instructions in the order named", async () => {
  const { added } = await resolveLayers({ prompts: ["core", "code-quality"] });
  expect(added).toEqual([
    {
      contextFiles: [join(promptsDirectory, "core.md"), join(promptsDirectory, "code-quality.md")],
      hide: { contextFiles: ["/home/person/AGENTS.md"] },
    },
  ]);
});

test("without a named prompt the global instructions stay", async () => {
  expect((await resolveLayers({})).added).toEqual([]);
  expect((await resolveLayers({ prompts: [] })).added).toEqual([{}]);
});

test("named skills are the only ones, a missing one is an issue", async () => {
  expect(await resolveLayers({ skills: [] })).toEqual({ added: [{ skills: [], hide: { skills: ["*"] } }], issues: [] });
  expect(await resolveLayers({ skills: [{ name: "de-slop" }, { name: "gone" }] })).toEqual({
    added: [{ skills: ["/skills/own/de-slop"], hide: { skills: ["*"] } }],
    issues: [{ kind: "missing", layer: "skills", name: "gone", text: expect.any(String) }],
  });
});

test("a model id and a thinking level apply, an alias only through `modelOf`", async () => {
  const model = "anthropic/claude" as ModelId;
  expect(await resolveLayers({ model: { id: model }, thinking: "high" })).toEqual({
    added: [{ model }, { thinking: "high" }],
    issues: [],
  });
  const alias = { model: { alias: "sonnet" } };
  expect((await resolveLayers(alias, { modelOf: async () => model })).added).toEqual([{ model }]);
  expect(await resolveLayers(alias)).toEqual({
    added: [{}],
    issues: [{ kind: "missing", layer: "model", name: "sonnet", text: expect.any(String) }],
  });
});

test("a kind nobody registered is an issue", async () => {
  expect(await resolveLayers({ color: "blue" })).toEqual({
    added: [],
    issues: [{ kind: "unapplied", field: "color", text: expect.any(String) }],
  });
});

test("a missing prompt rejects, naming agent and prompt", async () => {
  await expect(resolveLayers({ prompts: ["core", "gone"] })).rejects.toMatchObject({
    code: "invalid",
    path: "own:tester",
    issues: [expect.stringContaining("gone")],
  });
});

test("an invalid agent rejects with every problem", async () => {
  const layers = { tools: "read", thinking: "hard", prompts: ["../secret"] } as unknown as AgentLayers;
  const error = await resolveLayers(layers).catch((caught: unknown) => caught);
  expect(error).toMatchObject({ code: "invalid", path: "own:tester" });
  const fields = (error as { issues: string[] }).issues.map((issue) => issue.split(":")[0]);
  expect(fields).toEqual(["thinking", "prompts", "tools"]);
});

test("an unknown ref rejects `not_found` and has no current version", async () => {
  const registry = createAgentRegistry({ sources: [memorySource("own", {})], harnesses: [HARNESS] });
  for (const id of ["own:nobody", "elsewhere:tester", "tester"]) {
    await expect(registry.resolve(refOf(id), HARNESS.id)).rejects.toMatchObject({ code: "not_found", path: id });
    expect(await registry.current(id as AgentId)).toBeNull();
  }
});

test("an added kind takes effect, a repeated one throws", async () => {
  const connectors: LayerKind = {
    kind: "connectors",
    parse: (value) => value,
    apply: async () => ({ layer: { mcpServers: [{ name: "linear", url: "http://localhost" }] }, issues: [] }),
  };
  expect(await resolveLayers({ connectors: [{ name: "linear" }] }, { kinds: [connectors] })).toEqual({
    added: [{ mcpServers: [{ name: "linear", url: "http://localhost" }] }],
    issues: [],
  });
  const options = { sources: [], harnesses: [HARNESS] };
  expect(() => createAgentRegistry({ ...options, kinds: [connectors, connectors] })).toThrow("connectors");
  expect(() => createAgentRegistry({ ...options, kinds: [{ ...connectors, kind: "tools" }] })).toThrow("tools");
});

test("an added source lists its agents after the first one's and is asked for skills after it", async () => {
  const own = memorySource("own", { zoe: { skills: [{ name: "shared" }, { name: "extra" }] }, adam: {} }, ["shared"]);
  const library = memorySource("library", { bert: {} }, ["shared", "extra"]);
  const installed: AgentRef = { id: "library:bert" as AgentId, version: "7" };
  library.listAgents = async () => [
    { ref: installed, agent: { name: "bert", description: "Is bert", prompt: "Do it.", layers: {} }, origin: "github", issues: [] },
  ];
  const registry = createAgentRegistry({ sources: [own, library], harnesses: [HARNESS] });

  const listed = await registry.list();
  expect(listed.map(({ name, source, origin }) => [name, source, origin])).toEqual([
    ["adam", "own", null],
    ["zoe", "own", null],
    ["bert", "library", "github"],
  ]);
  expect(await registry.current(installed.id)).toEqual(installed);
  const { layers } = await registry.resolve(refOf("own:zoe"), HARNESS.id);
  expect(layers[1]?.skills).toEqual(["/skills/own/shared", "/skills/library/extra"]);
});

test("a broken agent and a broken source are left out of the list", async () => {
  const broken = memorySource("broken", {});
  broken.listAgents = async () => Promise.reject(new Error("unreachable"));
  const own = memorySource("own", { good: { tools: ["juggle"] }, bad: { prompts: ["gone"] } });
  const registry = createAgentRegistry({ sources: [broken, own], harnesses: [HARNESS], promptsDirectory });
  const listed = await registry.list();
  expect(listed.map(({ name, issues }) => [name, issues.length])).toEqual([["good", 1]]);
});

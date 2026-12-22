// Tests the merge of place layers into a definition (contract `places`, "Merge rules" and "Provenance") on `PlaceLayer`
// literals; the only file system use is a temp workspace for the existence of `workspace:` context files.
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { PlaceError, runRole, type BuiltinTool, type HarnessId, type Json, type ModelId, type PlaceSource, type Role } from "../../src/index";
import type { PlaceLayer } from "../../src/places/layer";
import { emptyLayer, flattenLayers, resolveLayers, roleAgentDefinition } from "../../src/places/merge";
import type { ToolServer } from "../../src/tools/types";
import { FakeEngine, fakeHarness } from "../support/fakeEngine";

const PI = "pi-bare" as HarnessId;
const CODEX = "codex" as HarnessId;
const MODEL = "model" as ModelId;

const GLOBAL: PlaceSource = { place: "global", path: "/home/user/.config/agents/place.md" };
const BASE_ROLE: PlaceSource = { place: "role", path: "/roles/base.role.md", name: "base" };
const ROLE: PlaceSource = { place: "role", path: "/roles/coder.role.md", name: "coder" };
const PROJECT: PlaceSource = { place: "project", path: "/repo/.agents/place.md", commit: "c0ffee" };
const THREAD: PlaceSource = { place: "thread" };

function layer(source: PlaceSource, fields: Partial<Omit<PlaceLayer, "source">> = {}): PlaceLayer {
  return { ...emptyLayer(source), ...fields };
}

type Resolved = Awaited<ReturnType<typeof resolveLayers>>;
/** A case that resolves `layers` and compares one part of the result. */
type ReadCase = { name: string; layers: PlaceLayer[]; read: (place: Resolved) => unknown; expected: unknown };

/** The lowest layer: sets harness and model so every case resolves. */
const defaults = layer(GLOBAL, { harness: PI, model: MODEL });

let workspace: string;
beforeEach(async () => {
  workspace = await mkdtemp(join(tmpdir(), "merge-"));
  await writeFile(join(workspace, "AGENTS.md"), "rules");
});
afterEach(async () => {
  await rm(workspace, { recursive: true, force: true });
});

describe("nearest wins", () => {
  const cases: ReadCase[] = [
    {
      name: "harness",
      layers: [defaults, layer(PROJECT, { harness: CODEX }), layer(THREAD)],
      read: (place: Resolved) => place.harness,
      expected: CODEX,
    },
    {
      name: "model",
      layers: [defaults, layer(ROLE, { model: "role-model" as ModelId }), layer(THREAD, { model: "thread-model" as ModelId })],
      read: (place: Resolved) => place.model,
      expected: "thread-model",
    },
    {
      name: "thinking",
      layers: [layer(GLOBAL, { harness: PI, model: MODEL, thinking: "low" }), layer(PROJECT, { thinking: "high" }), layer(THREAD)],
      read: (place: Resolved) => place.thinking,
      expected: "high",
    },
    {
      name: "system prompt, an absent one setting nothing",
      layers: [defaults, layer(ROLE, { systemPrompt: "role prompt" }), layer(PROJECT)],
      read: (place: Resolved) => place.definition.systemPrompt,
      expected: "role prompt",
    },
    {
      name: "a non-list extras key",
      layers: [
        layer(GLOBAL, { harness: PI, model: MODEL, harnessExtras: { [PI]: { idleCommand: "global" } } }),
        layer(PROJECT, { harnessExtras: { [PI]: { idleCommand: "project" } } }),
      ],
      read: (place: Resolved) => place.definition.extras,
      expected: { idleCommand: "project" },
    },
  ];
  test.each(cases)("$name", async ({ layers, read, expected }) => {
    expect(read(await resolveLayers(layers, workspace))).toEqual(expected);
  });

  test("no layer setting a system prompt leaves it empty", async () => {
    const place = await resolveLayers([defaults], workspace);
    expect(place.definition.systemPrompt).toBe("");
  });
});

describe("additive lists", () => {
  const cases: ReadCase[] = [
    {
      name: "tools",
      layers: [layer(GLOBAL, { ...defaults, tools: ["read", "bash"] }), layer(PROJECT, { tools: ["edit", "read"] })],
      read: (place: Resolved) => place.definition.tools,
      expected: ["read", "bash", "edit"],
    },
    {
      name: "MCP servers, one redefined under the same name",
      layers: [
        layer(GLOBAL, {
          ...defaults,
          mcpServers: [
            { name: "memory", command: "old", args: [] },
            { name: "search", url: "http://search" },
          ],
        }),
        layer(PROJECT, { mcpServers: [{ name: "memory", command: "new", args: ["serve"] }] }),
      ],
      read: (place: Resolved) => place.definition.mcpServers,
      expected: [
        { name: "memory", command: "new", args: ["serve"] },
        { name: "search", url: "http://search" },
      ],
    },
    {
      name: "server tools, per server",
      layers: [
        layer(GLOBAL, { ...defaults, serverTools: { memory: ["recall"], factory: ["await_review"] } }),
        layer(PROJECT, { serverTools: { factory: ["status", "await_review"], memory: ["store"] } }),
      ],
      read: (place: Resolved) => place.serverTools,
      expected: { memory: ["recall", "store"], factory: ["await_review", "status"] },
    },
    {
      name: "skills, one redefined under the same name",
      layers: [
        layer(GLOBAL, { ...defaults, skills: [{ name: "review", path: "/global/review" }, { name: "plan", path: "/global/plan" }] }),
        layer(THREAD, { skills: [{ name: "debug", path: "/thread/debug" }, { name: "review", path: "/thread/review" }] }),
      ],
      read: (place: Resolved) => place.definition.skills,
      expected: [
        { name: "review", path: "/thread/review" },
        { name: "plan", path: "/global/plan" },
        { name: "debug", path: "/thread/debug" },
      ],
    },
    {
      name: "an extras list key, items compared with `~` expanded",
      layers: [
        layer(GLOBAL, { ...defaults, harnessExtras: { [PI]: { extensions: ["~/ext/a.ts", "/ext/b.ts"] } } }),
        layer(PROJECT, { harnessExtras: { [PI]: { extensions: ["/ext/c.ts", join(homedir(), "ext/a.ts")] } } }),
      ],
      read: (place: Resolved) => place.definition.extras,
      expected: { extensions: [join(homedir(), "ext/a.ts"), "/ext/b.ts", "/ext/c.ts"] },
    },
  ];
  test.each(cases)("$name keep lower layers first", async ({ layers, read, expected }) => {
    expect(read(await resolveLayers(layers, workspace))).toEqual(expected);
  });
});

describe("hide", () => {
  const cases: { name: string; layers: PlaceLayer[]; expected: BuiltinTool[] }[] = [
    {
      name: "removes an item of a lower layer",
      layers: [layer(GLOBAL, { ...defaults, tools: ["read", "bash"] }), layer(PROJECT, { hide: { tools: ["bash"] } })],
      expected: ["read"],
    },
    {
      name: "keeps an item the hiding layer lists itself",
      layers: [layer(GLOBAL, { ...defaults, tools: ["read"] }), layer(PROJECT, { tools: ["bash"], hide: { tools: ["bash"] } })],
      expected: ["read", "bash"],
    },
    {
      name: "never removes an item of a higher layer",
      layers: [defaults, layer(PROJECT, { hide: { tools: ["bash"] } }), layer(THREAD, { tools: ["bash"] })],
      expected: ["bash"],
    },
    {
      name: "of a name nothing inherited is no error",
      layers: [layer(GLOBAL, { ...defaults, tools: ["read"] }), layer(PROJECT, { hide: { tools: ["web_fetch"] } })],
      expected: ["read"],
    },
    {
      name: "is undone by a higher layer listing the item again",
      layers: [
        layer(GLOBAL, { ...defaults, tools: ["bash", "read"] }),
        layer(PROJECT, { hide: { tools: ["bash"] } }),
        layer(THREAD, { tools: ["bash"] }),
      ],
      expected: ["read", "bash"],
    },
  ];
  test.each(cases)("$name", async ({ layers, expected }) => {
    expect((await resolveLayers(layers, workspace)).definition.tools).toEqual(expected);
  });

  test("an item hidden and listed again higher comes from the higher layer, with no hidden entry", async () => {
    const layers = [
      layer(GLOBAL, { ...defaults, tools: ["bash"] }),
      layer(PROJECT, { hide: { tools: ["bash"] } }),
      layer(THREAD, { tools: ["bash"] }),
    ];
    const toolEntries = (await resolveLayers(layers, workspace)).provenance.filter((entry) => entry.field === "tools");
    expect(toolEntries).toEqual([{ field: "tools", item: "bash", from: THREAD }]);
  });

  test.each([
    { form: "its absolute path", entry: () => join(workspace, "AGENTS.md") },
    { form: "its workspace: form", entry: () => "workspace:AGENTS.md" },
  ])("of context files reaches the global and per-harness lists, a workspace file matched by $form", async ({ entry }) => {
    const layers = [
      layer(GLOBAL, {
        ...defaults,
        contextFiles: [
          { root: "workspace", path: "AGENTS.md" },
          { root: "role", path: "/global/shared.md" },
        ],
        harnessContextFiles: { [PI]: [{ root: "role", path: "/global/pi.md" }] },
      }),
      layer(PROJECT, { hide: { contextFiles: [entry(), "/global/pi.md"] } }),
    ];
    const place = await resolveLayers(layers, workspace);
    expect(place.definition.contextFiles).toEqual([{ path: "/global/shared.md" }]);
  });

  test("a tool server none of whose tools is left is not in serverTools", async () => {
    const layers = [
      layer(GLOBAL, { ...defaults, serverTools: { memory: ["recall", "store"], factory: ["await_review"] } }),
      layer(PROJECT, { hide: { serverTools: { memory: ["recall", "store"] } } }),
    ];
    expect((await resolveLayers(layers, workspace)).serverTools).toEqual({ factory: ["await_review"] });
  });

  test("of an extras list item matches it with `~` expanded", async () => {
    const layers = [
      layer(GLOBAL, { ...defaults, harnessExtras: { [PI]: { extensions: [join(homedir(), "ext/a.ts"), "/ext/b.ts"] } } }),
      layer(PROJECT, { hide: { harness: { [PI]: { extensions: ["~/ext/a.ts"] } } } }),
    ];
    expect((await resolveLayers(layers, workspace)).definition.extras).toEqual({ extensions: ["/ext/b.ts"] });
  });
});

test("context files come per place: global lists then the harness's lists, adjacent role layers as one place", async () => {
  const layers = [
    layer(GLOBAL, { ...defaults, contextFiles: [{ root: "role", path: "/global.md" }] }),
    layer(BASE_ROLE, {
      contextFiles: [{ root: "role", path: "/base.md" }],
      harnessContextFiles: { [PI]: [{ root: "role", path: "/base-pi.md" }], [CODEX]: [{ root: "role", path: "/base-codex.md" }] },
    }),
    layer(ROLE, {
      contextFiles: [{ root: "role", path: "/coder.md" }],
      harnessContextFiles: { [PI]: [{ root: "role", path: "/coder-pi.md" }] },
    }),
    layer(PROJECT, {
      contextFiles: [
        { root: "workspace", path: "AGENTS.md" },
        { root: "workspace", path: "missing.md" },
        { root: "role", path: "/global.md" },
      ],
      harnessContextFiles: { [PI]: [{ root: "role", path: "/project-pi.md" }] },
    }),
  ];
  const place = await resolveLayers(layers, workspace);
  expect(place.definition.contextFiles.map((file) => file.path)).toEqual([
    "/global.md",
    "/base.md",
    "/coder.md",
    "/base-pi.md",
    "/coder-pi.md",
    join(workspace, "AGENTS.md"),
    "/project-pi.md",
  ]);
});

describe("extras", () => {
  test("only the resolved harness's reach the definition", async () => {
    const layers = [
      layer(GLOBAL, { ...defaults, harnessExtras: { [CODEX]: { profile: "codex" } } }),
      layer(PROJECT, { harnessExtras: { [PI]: { extensions: ["/ext/a.ts"] } } }),
    ];
    expect((await resolveLayers(layers, workspace)).definition.extras).toEqual({ extensions: ["/ext/a.ts"] });
    expect((await resolveLayers([...layers, layer(THREAD, { harness: CODEX })], workspace)).definition.extras).toEqual({
      profile: "codex",
    });
  });

  test("a harness no layer has a block for gets none", async () => {
    const layers = [layer(GLOBAL, { ...defaults, harnessExtras: { [CODEX]: { profile: "codex" } } })];
    expect((await resolveLayers(layers, workspace)).definition).not.toHaveProperty("extras");
  });

  const opaqueCases: { name: string; lower: Json; higher: Json }[] = [
    { name: "an opaque block above a mapping", lower: { extensions: ["/ext/a.ts"] }, higher: "opaque" },
    { name: "a mapping above an opaque block", lower: ["opaque"], higher: { extensions: ["/ext/b.ts"] } },
  ];
  test.each(opaqueCases)("$name: the highest block wins whole, without provenance", async ({ lower, higher }) => {
    const layers = [
      layer(GLOBAL, { ...defaults, harnessExtras: { [PI]: lower } }),
      layer(PROJECT, { harnessExtras: { [PI]: higher } }),
    ];
    const place = await resolveLayers(layers, workspace);
    expect(place.definition.extras).toEqual(higher);
    expect(place.provenance.filter((entry) => entry.field.startsWith("extras."))).toEqual([]);
  });
});

test("provenance holds one entry per value and per hidden item", async () => {
  const layers = [
    layer(GLOBAL, {
      harness: PI,
      model: MODEL,
      tools: ["read", "bash"],
      serverTools: { memory: ["recall", "store"] },
      contextFiles: [{ root: "workspace", path: "AGENTS.md" }],
      harnessExtras: { [PI]: { extensions: ["~/ext/a.ts"], idleCommand: "idle" } },
    }),
    layer(ROLE, {
      thinking: "high",
      systemPrompt: "prompt",
      mcpServers: [{ name: "search", url: "http://search" }],
      skills: [{ name: "review", path: "/skills/review" }],
    }),
    layer(PROJECT, {
      tools: ["read"],
      hide: {
        tools: ["bash"],
        serverTools: { memory: ["store"] },
        contextFiles: ["workspace:AGENTS.md"],
        harness: { [PI]: { extensions: ["~/ext/a.ts"] } },
      },
    }),
  ];
  const place = await resolveLayers(layers, workspace);

  expect(place.provenance).toEqual([
    { field: "harness", from: GLOBAL },
    { field: "model", from: GLOBAL },
    { field: "thinking", from: ROLE },
    { field: "systemPrompt", from: ROLE },
    { field: "tools", item: "read", from: PROJECT },
    { field: "tools", item: "bash", from: GLOBAL, hiddenBy: PROJECT },
    { field: "mcpServers", item: "search", from: ROLE },
    { field: "serverTools", item: "memory/recall", from: GLOBAL },
    { field: "serverTools", item: "memory/store", from: GLOBAL, hiddenBy: PROJECT },
    { field: "skills", item: "review", from: ROLE },
    { field: "contextFiles", item: join(workspace, "AGENTS.md"), from: GLOBAL, hiddenBy: PROJECT },
    { field: "extras.extensions", item: join(homedir(), "ext/a.ts"), from: GLOBAL, hiddenBy: PROJECT },
    { field: "extras.idleCommand", from: GLOBAL },
  ]);
});

const unresolvableCases: { name: string; layers: PlaceLayer[]; issue: string }[] = [
  { name: "harness", layers: [layer(GLOBAL, { model: MODEL })], issue: "defaults.harness:" },
  { name: "model", layers: [layer(GLOBAL, { harness: PI })], issue: "defaults.model:" },
];
test.each(unresolvableCases)("no layer setting the $name rejects PlaceError invalid", async ({ layers, issue }) => {
  const error = await resolveLayers(layers, workspace).catch((rejection: unknown) => rejection);

  expect(error).toBeInstanceOf(PlaceError);
  expect(error).toMatchObject({ code: "invalid", path: workspace });
  expect((error as PlaceError).issues.map((text) => text.split(" ")[0])).toEqual([issue]);
});

test("flattenLayers of a chain gives one layer whose hide still applies to a lower layer", async () => {
  const chain = [
    layer(BASE_ROLE, {
      harness: PI,
      model: MODEL,
      tools: ["read", "bash"],
      contextFiles: [{ root: "workspace", path: "AGENTS.md" }],
      hide: { tools: ["web_fetch"] },
    }),
    layer(ROLE, { tools: ["edit"], hide: { tools: ["bash"], contextFiles: ["workspace:AGENTS.md"] } }),
  ];
  const flattened = flattenLayers(chain);

  expect(flattened).toMatchObject({ source: ROLE, harness: PI, tools: ["read", "edit"], contextFiles: [] });
  const global = layer(GLOBAL, { tools: ["web_fetch", "bash", "ls"], contextFiles: [{ root: "workspace", path: "AGENTS.md" }] });
  const place = await resolveLayers([global, flattened], workspace);
  expect(place.definition.tools).toEqual(["ls", "read", "edit"]);
  expect(place.definition.contextFiles).toEqual([]);
});

test("roleAgentDefinition of a Role equals the definition runRole sends for it without grants", async () => {
  const role: Role<string> = {
    name: "coder",
    path: "/roles/coder.role.md",
    defaults: { harness: CODEX, model: MODEL },
    hasHandoff: false,
    systemPrompt: "You write code.",
    tools: ["read", "edit"],
    mcpServers: [{ name: "search", url: "http://search" }],
    skills: [{ name: "review", path: "/skills/review" }],
    contextFiles: [{ root: "workspace", path: "AGENTS.md" }],
    harnessContextFiles: { [PI]: [{ root: "role", path: "/roles/pi.md" }] },
    handoffSchema: null,
    harnessExtras: { [PI]: { extensions: ["/ext/a.ts"] } },
    serverTools: { memory: ["recall"] },
  };
  const memory = {
    name: "memory",
    issue: () => ({
      mcpServer: { name: "memory", url: "http://127.0.0.1:1/memory/mcp" },
      bind: async () => {},
      revoke: async () => {},
    }),
  } as unknown as ToolServer;
  const engine = new FakeEngine([fakeHarness(PI), fakeHarness(CODEX)]);
  await runRole(engine, role, { workspace, task: "t", harness: PI, toolServers: [memory] });

  const sent = engine.createSessionCalls[0]!.agent;
  const definition = await roleAgentDefinition(role, PI, workspace);
  expect({ ...sent, mcpServers: sent.mcpServers.slice(0, -1) }).toEqual(definition);
  expect(definition.contextFiles).toEqual([{ path: join(workspace, "AGENTS.md") }, { path: "/roles/pi.md" }]);
});

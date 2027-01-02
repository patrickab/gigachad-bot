// Which command line, environment and agent dir a session's Pi launch gets, and which agent definitions it refuses.
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { lstat, mkdir, mkdtemp, readFile, readlink, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";

import { EngineError, type AgentDefinition, type Json, type McpServer, type ModelId, type SessionId } from "harness-bridge";

import { validatePiDefinition } from "../../src/pi/definition";
import { buildPiLaunch, sessionLaunchPaths, type PiLaunchInput, engineExtensionPaths } from "../../src/pi/launch";
import { ConnectorRelay } from "../../src/pi/service/connectorRelay";
import { WITHHELD_NAMES_VARIABLE } from "../../src/pi/shellDescriptionExtension";

const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const SESSION_ID = "0198c1f0-7a2b-7c3d-8e4f-001122334455" as SessionId;
const ENGINE_EXTENSION = "/engine/piExtension.ts";
const PI_COMMAND = ["bun", "fakePi.ts"];

let root: string;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-launch-"));
});

afterAll(async () => {
  await rm(root, { recursive: true, force: true });
});

function withExtras(extras: { [key: string]: Json }): AgentDefinition {
  return { ...EMPTY_AGENT, extras: { extensions: [], ...extras } };
}

function withMcpServers(...names: string[]): AgentDefinition {
  return { ...EMPTY_AGENT, mcpServers: names.map((name) => ({ name, url: "http://127.0.0.1:9/mcp" })) };
}

async function rejectionOf(agent: AgentDefinition): Promise<unknown> {
  return validatePiDefinition(agent).then(
    () => undefined,
    (rejection: unknown) => rejection,
  );
}

describe("validation", () => {
  test("each built-in tool Pi lacks rejects unsupported with field tools and harness pi-bare", async () => {
    for (const tool of ["web_fetch", "web_search", "browser"] as const) {
      const rejection = await rejectionOf({ ...EMPTY_AGENT, tools: ["read", tool] });
      expect(rejection, tool).toBeInstanceOf(EngineError);
      expect(rejection, tool).toMatchObject({ code: "unsupported", field: "tools", harness: "pi-bare" });
    }
  });

  test("what Pi cannot apply otherwise rejects invalid_input", async () => {
    const invalidAgents: [label: string, agent: AgentDefinition][] = [
      ["relative context file", { ...EMPTY_AGENT, contextFiles: [{ path: "relative/context.md" }] }],
      ["unreadable context file", { ...EMPTY_AGENT, contextFiles: [{ path: join(root, "missing.md") }] }],
      ["agentDirEntries no list", withExtras({ agentDirEntries: "prompts" })],
      ...["../x", "/abs", "settings.json", "auth.json", "mcp.json", "settings.json/x"].map((entry): [string, AgentDefinition] => [
        `agentDirEntries ${entry}`,
        withExtras({ agentDirEntries: [entry] }),
      ]),
      ...["../x", "/abs", "auth.json", "settings.json", "mcp.json/x"].map((path): [string, AgentDefinition] => [
        `agentDirFiles ${path}`,
        withExtras({ agentDirFiles: { [path]: "" } }),
      ]),
      ["agentDirFiles overlapping an entry", withExtras({ agentDirEntries: ["prompts"], agentDirFiles: { "prompts/a.md": "" } })],
      ["agentDirFiles non-string content", withExtras({ agentDirFiles: { "notes.md": 1 } })],
      ...["packages", "extensions", "skills", "prompts", "themes"].map((key): [string, AgentDefinition] => [
        `settingsKeys ${key}`,
        withExtras({ settingsKeys: ["theme", key] }),
      ]),
      ["agentDirEntries bin", withExtras({ agentDirEntries: ["bin"] })],
      ...["my server", "tools.v2", "", "ümlaut"].map((name): [string, AgentDefinition] => [
        `MCP server name "${name}"`,
        withMcpServers(name),
      ]),
      ["MCP server names differing in - versus _", withMcpServers("my-tools", "my_tools")],
      ["duplicate MCP server names", withMcpServers("tools", "tools")],
    ];
    for (const [label, agent] of invalidAgents) {
      const rejection = await rejectionOf(agent);
      expect(rejection, label).toBeInstanceOf(EngineError);
      expect(rejection, label).toMatchObject({ code: "invalid_input" });
    }
  });

  test("a definition Pi can apply is accepted", async () => {
    const contextFile = join(root, "accepted.md");
    await writeFile(contextFile, "accepted");
    const agent = withExtras({ agentDirEntries: ["prompts"], agentDirFiles: { "notes.md": "" }, settingsKeys: ["theme"] });
    expect(await rejectionOf({ ...agent, tools: ["read", "bash"], contextFiles: [{ path: contextFile }] })).toBeUndefined();
    expect(await rejectionOf(withMcpServers("My-Tools_2", "other-tools"))).toBeUndefined();
  });
});

function valuesOf(args: string[], flag: string): string[] {
  return args.flatMap((argument, index) => (argument === flag && index + 1 < args.length ? [args[index + 1]!] : []));
}

function loadedTools(args: string[]): string[] {
  const toolSelection = valuesOf(args, "--tools").at(-1);
  return toolSelection === undefined ? [] : toolSelection.split(",").map((tool) => tool.replace(/^\+/, ""));
}

type LaunchWorld = { userAgentDir: string; stateDir: string; workspace: string; sessionFile: string; files: string };

async function launchWorld(name: string): Promise<LaunchWorld> {
  const directory = join(root, name);
  const world = {
    userAgentDir: join(directory, "user-agent"),
    stateDir: join(directory, "state"),
    workspace: join(directory, "workspace"),
    sessionFile: join(directory, "user-agent", "sessions", "--workspace--", `${SESSION_ID}.jsonl`),
    files: join(directory, "files"),
  };
  await Promise.all([world.userAgentDir, world.workspace, world.files].map((path) => mkdir(path, { recursive: true })));
  return world;
}

function launchInput(world: LaunchWorld, setup: AgentDefinition | undefined): PiLaunchInput {
  return {
    sessionId: SESSION_ID,
    sessionFile: world.sessionFile,
    workspace: world.workspace,
    model: "anthropic/claude-opus" as ModelId,
    thinking: "high",
    setup,
    userAgentDir: world.userAgentDir,
    stateDir: world.stateDir,
    piCommand: PI_COMMAND,
    extensions: [ENGINE_EXTENSION],
    connectSignedInServer: async (server) => server,
  };
}

async function jsonOf(path: string): Promise<unknown> {
  return JSON.parse(await readFile(path, "utf8"));
}

describe("launch with a setup", () => {
  let world: LaunchWorld;
  let setup: AgentDefinition;

  beforeAll(async () => {
    world = await launchWorld("with-setup");
    await writeFile(join(world.userAgentDir, "auth.json"), "{}");
    await writeFile(join(world.userAgentDir, "settings.json"), JSON.stringify({ theme: "dark", defaultModel: "x" }));
    await mkdir(join(world.userAgentDir, "prompts"));
    await mkdir(join(world.userAgentDir, "bin"));
    await writeFile(join(world.userAgentDir, "prompts", "review.md"), "review");
    await writeFile(join(world.files, "first.md"), "first context");
    await writeFile(join(world.files, 'second "&<.md'), "second context");
    setup = {
      systemPrompt: "You are a test agent.",
      tools: ["read", "bash"],
      skills: [
        { name: "alpha", path: join(world.files, "skills", "alpha") },
        { name: "beta", path: join(world.files, "skills", "beta") },
      ],
      contextFiles: [{ path: join(world.files, "first.md") }, { path: join(world.files, 'second "&<.md') }],
      mcpServers: [
        { name: "local", command: "/bin/server", args: ["--port", "1"], env: { TOKEN: "$HOME!x" } },
        { name: "remote", url: "http://127.0.0.1:9/mcp", headers: { Authorization: "Bearer $abc!" } },
      ],
      extras: {
        extensions: ["/extensions/prune.ts"],
        agentDirEntries: ["prompts", "prompts/review.md", "absent"],
        agentDirFiles: { "context-prune/settings.json": '{"enabled":true}' },
        settingsKeys: ["theme", "notInUserSettings"],
      },
    };
  });

  test("argv carries the session, model, thinking, tools, prompt file, skills and extensions", async () => {
    const launch = await buildPiLaunch(launchInput(world, setup));
    const paths = sessionLaunchPaths(world.stateDir, SESSION_ID);

    expect(launch.command).toBe("bun");
    expect(launch.args[0]).toBe("fakePi.ts");
    expect(launch.cwd).toBe(world.workspace);
    const { [WITHHELD_NAMES_VARIABLE]: _withheldList, ...environment } = launch.env;
    // Compared as a boolean, so a failure prints no environment.
    expect(Bun.deepEquals(environment, { ...process.env })).toBe(true);
    expect(valuesOf(launch.args, "--mode")).toEqual(["rpc"]);
    expect(valuesOf(launch.args, "--session")).toEqual([world.sessionFile]);
    expect(valuesOf(launch.args, "--provider")).toEqual(["anthropic"]);
    expect(valuesOf(launch.args, "--model")).toEqual(["claude-opus"]);
    expect(valuesOf(launch.args, "--thinking")).toEqual(["high"]);
    expect(valuesOf(launch.args, "--agent-dir")).toEqual([paths.agentDir]);
    expect(launch.args).toContain("--no-builtin-tools");
    expect(loadedTools(launch.args)).toEqual(["read", "bash"]);
    expect(valuesOf(launch.args, "--skill")).toEqual(setup.skills.map((skill) => skill.path));
    expect(valuesOf(launch.args, "--extension")).toEqual(["/extensions/prune.ts", "builtin:mcp", ENGINE_EXTENSION]);
    expect(launch.args).toContain("--no-extensions");
    expect(launch.args).not.toContain("--session-dir");

    expect(valuesOf(launch.args, "--system-prompt")).toEqual([paths.systemPromptFile]);
    expect(await readFile(paths.systemPromptFile, "utf8")).toBe(
      [
        "You are a test agent.",
        `<project_instructions path="${join(world.files, "first.md")}">\nfirst context\n</project_instructions>`,
        `<project_instructions path="${join(world.files, "second &quot;&amp;&lt;.md")}">\nsecond context\n</project_instructions>`,
      ].join("\n\n"),
    );
  });

  test("the agent dir holds mcp.json, the linked entries, the written files and exactly the settingsKeys", async () => {
    await buildPiLaunch(launchInput(world, setup));
    const { agentDir } = sessionLaunchPaths(world.stateDir, SESSION_ID);

    expect(await jsonOf(join(agentDir, "mcp.json"))).toEqual({
      mcpServers: {
        local: { command: "/bin/server", args: ["--port", "1"], env: { TOKEN: "$$HOME$!x" }, exposure: "direct" },
        remote: { url: "http://127.0.0.1:9/mcp", headers: { Authorization: "Bearer $$abc$!" }, exposure: "direct" },
      },
    });
    for (const linked of ["auth.json", "bin", "prompts"]) {
      expect((await lstat(join(agentDir, linked))).isSymbolicLink(), linked).toBe(true);
      expect(await readlink(join(agentDir, linked)), linked).toBe(join(world.userAgentDir, linked));
    }
    expect(existsSync(join(agentDir, "absent"))).toBe(false);
    const writtenFile = join(agentDir, "context-prune", "settings.json");
    expect((await lstat(writtenFile)).isFile()).toBe(true);
    expect(await readFile(writtenFile, "utf8")).toBe('{"enabled":true}');
    expect(await jsonOf(join(agentDir, "settings.json"))).toEqual({ theme: "dark" });
  });

  test("a server with `tools` hides all of its other tools", async () => {
    const url = "http://127.0.0.1:9/mcp";
    const agent: AgentDefinition = {
      ...EMPTY_AGENT,
      mcpServers: [
        { name: "narrowed", url, tools: ["list_issues", "get-issue", "*"] },
        { name: "closed", url, tools: [] },
        { name: "open", url },
      ],
    };

    await buildPiLaunch(launchInput(world, agent));

    const { agentDir } = sessionLaunchPaths(world.stateDir, SESSION_ID);
    expect(await jsonOf(join(agentDir, "mcp.json"))).toEqual({
      mcpServers: {
        narrowed: { url, exposure: "hidden", toolExposure: { list_issues: "direct", "get-issue": "direct" } },
        closed: { url, exposure: "hidden", toolExposure: {} },
        open: { url, exposure: "direct" },
      },
    });
  });

  test("a second build after the definition changed leaves nothing of the first", async () => {
    await buildPiLaunch(launchInput(world, setup));
    const changed: AgentDefinition = { ...EMPTY_AGENT, systemPrompt: "Changed.", extras: { extensions: [] } };

    const launch = await buildPiLaunch(launchInput(world, changed));
    const paths = sessionLaunchPaths(world.stateDir, SESSION_ID);

    expect(await readFile(paths.systemPromptFile, "utf8")).toBe("Changed.");
    expect(await jsonOf(join(paths.agentDir, "mcp.json"))).toEqual({ mcpServers: {} });
    for (const removed of ["prompts", "context-prune", "settings.json"]) {
      expect(existsSync(join(paths.agentDir, removed)), removed).toBe(false);
    }
    expect(await readFile(join(world.userAgentDir, "prompts", "review.md"), "utf8")).toBe("review");
    expect(launch.args).toContain("--no-tools");
    expect(launch.args).not.toContain("--tools");
    expect(valuesOf(launch.args, "--skill")).toEqual([]);
    expect(valuesOf(launch.args, "--extension")).toEqual([ENGINE_EXTENSION]);
  });

  test("a definition Pi cannot apply rejects the launch", async () => {
    const rejection = await buildPiLaunch(launchInput(world, { ...EMPTY_AGENT, tools: ["web_fetch"] })).catch(
      (error: unknown) => error,
    );
    expect(rejection).toMatchObject({ code: "unsupported", field: "tools" });
  });
});

test("a session agent dir builds without bin when the user's agent dir has none", async () => {
  const world = await launchWorld("without-bin");

  await buildPiLaunch(launchInput(world, EMPTY_AGENT));

  const { agentDir } = sessionLaunchPaths(world.stateDir, SESSION_ID);
  expect(existsSync(join(agentDir, "mcp.json"))).toBe(true);
  expect(await lstat(join(agentDir, "bin")).catch(() => null)).toBeNull();
});

test("a toolLimit name Pi would read as a modifier is ignored", async () => {
  const world = await launchWorld("tool-limit-modifiers");
  const agent: AgentDefinition = { ...EMPTY_AGENT, tools: ["read"], toolLimit: { only: ["read", "+bash", "-read"] } };

  const launch = await buildPiLaunch(launchInput(world, agent));

  const [allowlist] = valuesOf(launch.args, "--tools");
  expect(allowlist.split(",").filter((name) => /^[+-]/.test(name))).toEqual([]);
});

describe("launch with connectors", () => {
  const LINEAR_URL = "https://linear.example/mcp";
  const linear: McpServer = {
    name: "linear",
    url: LINEAR_URL,
    description: "Issues and projects",
    isOnDemand: true,
    signIn: { type: "browser" },
  };
  const local: McpServer = {
    name: "local",
    command: "/bin/server",
    args: [],
    isOnDemand: true,
    signIn: { type: "key", environmentVariable: "API_KEY" },
  };
  const written: McpServer = { name: "written", url: "http://127.0.0.1:9/mcp" };
  const relay = new ConnectorRelay({
    fetch: () => Promise.reject(new Error("No request is expected")),
    environment: async () => ({ API_KEY: "$key" }),
  });

  afterAll(() => relay.close());

  async function launched(name: string, agent: Partial<AgentDefinition>) {
    const world = await launchWorld(name);
    const input = launchInput(world, { ...EMPTY_AGENT, ...agent });
    const { args } = await buildPiLaunch({ ...input, connectSignedInServer: relay.openSession().connect });
    const mcpConfigFile = join(sessionLaunchPaths(world.stateDir, SESSION_ID).agentDir, "mcp.json");
    return { args, mcpConfigFile, mcpConfig: await jsonOf(mcpConfigFile) };
  }

  test("mcp.json defers a connector, names the relay instead of its server, and leaves a written-out server as it was", async () => {
    const { mcpConfig, mcpConfigFile } = await launched("connectors", { mcpServers: [linear, local, written] });

    expect(mcpConfig).toEqual({
      mcpServers: {
        linear: {
          url: expect.stringMatching(/^http:\/\/127\.0\.0\.1:\d+\/linear$/),
          headers: { Authorization: expect.stringMatching(/^Bearer [0-9a-f]{64}$/) },
          description: "Issues and projects",
          exposure: "deferred",
        },
        local: { command: "/bin/server", args: [], env: { API_KEY: "$$key" }, exposure: "deferred" },
        written: { url: "http://127.0.0.1:9/mcp", exposure: "direct" },
      },
    });
    expect((await lstat(mcpConfigFile)).mode & 0o777).toBe(0o600);
  });

  test("a limited connector exposes only its named tools, on demand", async () => {
    const { mcpConfig } = await launched("limited-connector", { mcpServers: [{ ...linear, tools: ["list_issues"] }] });

    expect(mcpConfig).toMatchObject({
      mcpServers: { linear: { exposure: "hidden", toolExposure: { list_issues: "deferred" } } },
    });
  });

  test("the tool search is there exactly with an on-demand server, also under a toolLimit", async () => {
    const limits: [label: string, limit: Partial<AgentDefinition>][] = [
      ["no-limit", {}],
      ["only", { toolLimit: { only: ["read", "mcp__linear__list_issues"] } }],
      ["except", { toolLimit: { except: ["mcp__linear__list_issues"] } }],
    ];
    for (const [label, limit] of limits) {
      const withConnector = await launched(`search-${label}`, { ...limit, tools: ["read"], mcpServers: [linear] });
      expect(valuesOf(withConnector.args, "--extension"), label).toContain("builtin:tool-search");
      expect(loadedTools(withConnector.args), label).toContain("tool_search");

      const without = await launched(`no-search-${label}`, { ...limit, tools: ["read"], mcpServers: [written] });
      expect(valuesOf(without.args, "--extension"), label).not.toContain("builtin:tool-search");
      expect(loadedTools(without.args), label).not.toContain("tool_search");
    }
  });
});

describe("launch with extras.codemode", () => {
  const CODEMODE_SHAPES: [label: string, agent: AgentDefinition, tools: string[], extensions: string[]][] = [
    ["built-in tools", { ...EMPTY_AGENT, tools: ["read", "bash"] }, ["read", "bash", "codemode"], []],
    ["MCP servers only", withMcpServers("local"), ["codemode"], ["builtin:mcp"]],
    ["no tool source", EMPTY_AGENT, ["codemode"], []],
  ];

  test("on: builtin:codemode loads and +codemode joins the one --tools list", async () => {
    for (const [label, agent, tools, extensions] of CODEMODE_SHAPES) {
      const world = await launchWorld(`codemode-on-${label.replaceAll(" ", "-")}`);

      const launch = await buildPiLaunch(launchInput(world, { ...agent, extras: { extensions: [], codemode: true } }));

      expect(launch.args, label).toContain("--no-builtin-tools");
      expect(launch.args, label).not.toContain("--no-tools");
      expect(valuesOf(launch.args, "--tools"), label).toEqual([tools.map((tool) => `+${tool}`).join(",")]);
      expect(valuesOf(launch.args, "--extension"), label).toEqual([...extensions, "builtin:codemode", ENGINE_EXTENSION]);
    }
  });

  test("absent or false: the argv equals the one without the switch and holds no codemode", async () => {
    for (const [label, agent] of CODEMODE_SHAPES) {
      const world = await launchWorld(`codemode-off-${label.replaceAll(" ", "-")}`);
      const withoutSwitch = await buildPiLaunch(launchInput(world, { ...agent, extras: { extensions: [] } }));

      const withFalse = await buildPiLaunch(launchInput(world, { ...agent, extras: { extensions: [], codemode: false } }));
      const withoutExtras = await buildPiLaunch(launchInput(world, agent));

      expect(withFalse.args, label).toEqual(withoutSwitch.args);
      expect(withoutExtras.args, label).toEqual(withoutSwitch.args);
      expect([...valuesOf(withoutSwitch.args, "--extension"), ...valuesOf(withoutSwitch.args, "--tools")].join(), label).not.toContain("codemode");
    }
  });

  test("a non-boolean switch rejects invalid_input", async () => {
    for (const codemode of ["true", 1, null, [true], {}]) {
      const rejection = await rejectionOf(withExtras({ codemode }));
      expect(rejection, JSON.stringify(codemode)).toBeInstanceOf(EngineError);
      expect(rejection, JSON.stringify(codemode)).toMatchObject({ code: "invalid_input" });
    }
  });
});

describe("launch with extras.withholdsSecrets", () => {
  test("the Pi process keeps the variables its commands are to be kept from", async () => {
    const world = await launchWorld("withholding");
    process.env.MADE_UP_API_KEY = "made-up";
    try {
      const launch = await buildPiLaunch(launchInput(world, withExtras({ withholdsSecrets: true })));

      expect(launch.env.MADE_UP_API_KEY).toBe("made-up");
    } finally {
      delete process.env.MADE_UP_API_KEY;
    }
  });

  test("a session that switches it off gets no list of withheld variables, not even an inherited one", async () => {
    const world = await launchWorld("inherited-list");
    const own = process.env[WITHHELD_NAMES_VARIABLE];
    process.env[WITHHELD_NAMES_VARIABLE] = '["MADE_UP_API_KEY"]';
    try {
      const launch = await buildPiLaunch(launchInput(world, withExtras({ withholdsSecrets: false })));

      expect(Object.keys(launch.env)).not.toContain(WITHHELD_NAMES_VARIABLE);
    } finally {
      if (own === undefined) delete process.env[WITHHELD_NAMES_VARIABLE];
      else process.env[WITHHELD_NAMES_VARIABLE] = own;
    }
  });

  test("a non-boolean switch rejects invalid_input", async () => {
    for (const withholdsSecrets of ["true", 1, null, [true], {}]) {
      const rejection = await rejectionOf(withExtras({ withholdsSecrets }));
      expect(rejection, JSON.stringify(withholdsSecrets)).toBeInstanceOf(EngineError);
      expect(rejection, JSON.stringify(withholdsSecrets)).toMatchObject({ code: "invalid_input" });
    }
  });
});

test("leading extensions load before the definition's, so that their tools win", async () => {
  const world = await launchWorld("leading-extensions");
  const definition = withExtras({ extensions: ["/extensions/prune.ts"] });

  const launch = await buildPiLaunch({ ...launchInput(world, definition), leadingExtensions: ["/engine/shell.ts"] });

  expect(valuesOf(launch.args, "--extension")).toEqual(["/engine/shell.ts", "/extensions/prune.ts", ENGINE_EXTENSION]);
});

describe("launch without a setup", () => {
  test("runs with the user's agent dir, no definition flags and the caller's extensions", async () => {
    const world = await launchWorld("without-setup");

    const launch = await buildPiLaunch(launchInput(world, undefined));

    expect(launch.args).toEqual([
      "fakePi.ts",
      "--mode",
      "rpc",
      "--session",
      world.sessionFile,
      "--provider",
      "anthropic",
      "--model",
      "claude-opus",
      "--thinking",
      "high",
      "--agent-dir",
      world.userAgentDir,
      "--extension",
      ENGINE_EXTENSION,
    ]);
    expect(existsSync(world.stateDir)).toBe(false);
  });
});

test("the engine's extensions, which load from copies, import no file of this project", async () => {
  const names = Object.values(engineExtensionPaths("/state")).map((path) => basename(path));
  expect(names).toContain("shellDescriptionExtension.ts");
  for (const name of names) {
    const source = await readFile(join(import.meta.dir, "..", "..", "src", "pi", name), "utf8");
    expect(source.match(/(from|import\()\s*"\.[^"]*"/g), name).toBeNull();
  }
});

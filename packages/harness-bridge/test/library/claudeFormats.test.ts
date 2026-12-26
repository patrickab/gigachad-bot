// `claudeFormats` on temp agent files and bundles written after the shapes of real ones.
import { afterAll, describe, expect, test } from "bun:test";
import { dirname, join } from "node:path";
import { EngineError } from "../../src/index";
import type { AgentFormatResult } from "../../src/library/claudeAgentFile";
import { claudeFormats } from "../../src/library/claudeFormats";
import { removeTemporaryDirectories, temporaryDirectory, writeText } from "../support/gitRepository";

const MANIFEST = ".claude-plugin/plugin.json";
const SKILL = "---\nname: checklist\ndescription: Checks\n---\nCheck it.";

afterAll(removeTemporaryDirectories);

/** What the first format that knows `path` reads, as the library asks them; null: none does. */
async function read(path: string): Promise<AgentFormatResult | null> {
  for (const format of claudeFormats) {
    const result = await format.read(path);
    if (result !== null) return result;
  }
  return null;
}

async function readKnown(path: string): Promise<AgentFormatResult> {
  const result = await read(path);
  if (result === null) throw new Error(`No format reads ${path}`);
  return result;
}

async function refusal(path: string): Promise<string> {
  const error = await read(path).then(() => null, (reason: unknown) => reason);
  if (error instanceof EngineError && error.code === "invalid_input") return error.message;
  throw new Error(`Not refused as invalid input: ${path}`, { cause: error });
}

async function agentFile(text: string): Promise<string> {
  const path = join(await temporaryDirectory("claude-agent"), "reviewer.md");
  await writeText(path, text);
  return path;
}

async function readAgent(frontmatter: string): Promise<AgentFormatResult> {
  return readKnown(await agentFile(`---\nname: reviewer\ndescription: Reviews\n${frontmatter}\n---\nLook at the diff.`));
}

async function bundle(files: Record<string, string>, manifest: object = {}): Promise<string> {
  const folder = await temporaryDirectory("claude-bundle");
  await writeText(join(folder, MANIFEST), JSON.stringify({ name: "kit", description: "Helps out.", ...manifest }));
  for (const [path, text] of Object.entries(files)) await writeText(join(folder, path), text);
  return folder;
}

async function readServers(mcpFile: object): Promise<AgentFormatResult> {
  return readKnown(await bundle({ ".mcp.json": JSON.stringify(mcpFile), "commands/go.md": "Go." }));
}

function fields({ unapplied }: AgentFormatResult): string[] {
  return unapplied.map(({ field }) => field).sort();
}

describe("agent file", () => {
  test("name, description, body, model, effort and tools become the agent; every other field is unapplied", async () => {
    const result = await readAgent(
      "model: sonnet\neffort: high\ntools: Read, Glob, mcp__github__get_issue\ncolor: red\nmaxTurns: 5\nempty:",
    );
    expect(result.agent).toEqual({
      name: "reviewer",
      description: "Reviews",
      prompt: "Look at the diff.",
      layers: { model: { alias: "sonnet" }, thinking: "high", tools: ["read", "find", "github/get_issue"] },
    });
    expect(fields(result)).toEqual(["color", "maxTurns"]);
    expect(result.skills).toEqual([]);
    expect(result.connectors).toEqual([]);
  });

  test("an effort that does not exist here is unapplied", async () => {
    const result = await readAgent("effort: ultra");
    expect(result.agent.layers).toEqual({});
    expect(fields(result)).toEqual(["effort"]);
  });

  test.each([
    ["model: inherit", {}],
    ["tools: '*'", {}],
    ["tools: []", { tools: [] }],
    ['tools: ["Edit", "MultiEdit", "LS"]', { tools: ["edit", "ls"] }],
    ["tools: Bash, Grep, Write, WebFetch, WebSearch", { tools: ["bash", "grep", "write", "web_fetch", "web_search"] }],
    ["tools: mcp__plugin_kit_issue_tracker__list", { tools: ["issue_tracker/list"] }],
  ])("%s", async (frontmatter, layers) => {
    const result = await readAgent(frontmatter);
    expect(result.agent.layers).toEqual(layers);
    expect(result.unapplied).toEqual([]);
  });

  test.each([
    ["a pattern gives the tool, its limit is unapplied", "tools: Bash(git add:*, git diff:*), Read", ["bash", "read"]],
    ["a tool without a counterpart is unapplied", "tools: Agent(kit:one, kit:two), Read", ["read"]],
    ["a whole connector the agent does not bring is unapplied", "tools: mcp__github, Read", ["read"]],
  ])("%s", async (_title, frontmatter, tools) => {
    const result = await readAgent(frontmatter);
    expect(result.agent.layers).toEqual({ tools });
    expect(fields(result)).toEqual(["tools"]);
  });

  test("frontmatter that is no YAML only for an unquoted value is read", async () => {
    const text = '---\nname: reviewer\ndescription: Use it. Example: say "go"\nhint: [a] [b]\nmodel: opus\n---\nGo.';
    const { agent } = await readKnown(await agentFile(text));
    expect(agent.description).toBe('Use it. Example: say "go"');
    expect(agent.layers).toEqual({ model: { alias: "opus" } });
  });

  test.each([
    ["description", "---\nname: reviewer\n---\nGo."],
    ["name", "---\ndescription: Reviews\n---\nGo."],
    ["prompt", "---\nname: reviewer\ndescription: Reviews\n---\n"],
    ["frontmatter", "---\nname: [unclosed\n---\nGo."],
    ["tools", "---\nname: reviewer\ndescription: Reviews\ntools: { a: 1 }\n---\nGo."],
  ])("is refused for its %s", async (problem, text) => {
    expect(await refusal(await agentFile(text))).toContain(problem);
  });

  test("a file without frontmatter and a missing path are of no format", async () => {
    const path = await agentFile("Just text.");
    expect(await read(path)).toBeNull();
    expect(await read(join(dirname(path), "missing.md"))).toBeNull();
  });
});

describe("bundle", () => {
  test("its only agent file gives prompt and layers, next to the bundle's skills and connectors", async () => {
    const folder = await bundle({
      "agents/reviewer.md":
        "---\nname: reviewer\ndescription: Reviews\nmodel: opus\ntools: Read, mcp__plugin_kit_docs__*\n---\nRead ${CLAUDE_PLUGIN_ROOT}/a.md",
      "skills/list/SKILL.md": SKILL,
      "skills/list/examples/SKILL.md": "an example inside the skill",
      "skills/plain/SKILL.md": "No frontmatter.",
      ".mcp.json": JSON.stringify({ docs: { type: "http", url: "https://docs.example.com/mcp" } }),
    });
    const { agent, skills, connectors, unapplied } = await readKnown(folder);
    expect(agent).toEqual({
      name: "kit",
      description: "Helps out.",
      prompt: `Read ${folder}/a.md`,
      layers: {
        model: { alias: "opus" },
        tools: ["read"],
        skills: [{ name: "checklist" }, { name: "plain" }],
        connectors: [{ name: "docs" }],
      },
    });
    expect(skills).toEqual([
      { name: "checklist", path: join(folder, "skills/list") },
      { name: "plain", path: join(folder, "skills/plain") },
    ]);
    expect(connectors.map(({ name }) => name)).toEqual(["docs"]);
    expect(unapplied).toEqual([]);
  });

  test("several agent files and commands are listed by path, their fields are unapplied once each", async () => {
    const folder = await bundle({
      "agents/one.md": "---\nname: one\ndescription: First\nmodel: opus\ntools: Read\n---\nSECRET ONE",
      "agents/two.md": "---\nname: two\ndescription: Second\nmodel: inherit\ntools: Read\n---\nTwo",
      "commands/ship.md": "---\ndescription: Ships it\nallowed-tools: Bash\n---\nRun ${CLAUDE_PLUGIN_ROOT}/ship.sh",
    });
    const result = await readKnown(folder);
    const { prompt, layers } = result.agent;
    expect(layers).toEqual({});
    expect(prompt).toStartWith("Helps out.");
    expect(prompt).not.toContain("SECRET ONE");
    for (const listed of ["agents/one.md", "agents/two.md", "commands/ship.md", "First", "Second", "Ships it"]) {
      expect(prompt).toContain(listed);
    }
    expect(prompt).toContain(`\`\${CLAUDE_PLUGIN_ROOT}\` stands for the folder \`${folder}\``);
    expect(fields(result)).toEqual(["allowed-tools", "model", "tools"]);
  });

  test("without an agent file the prompt is the description, or says what the bundle holds", async () => {
    const files = { "skills/list/SKILL.md": SKILL };
    const described = await readKnown(await bundle(files));
    const undescribed = await readKnown(await bundle(files, { description: undefined }));
    expect(described.agent.prompt).toBe("Helps out.");
    expect(described.agent.layers).toEqual({ skills: [{ name: "checklist" }] });
    expect(undescribed.agent.description).toContain("checklist");
  });

  test("places plugin.json names are read next to the default ones, those outside the bundle are not", async () => {
    const folder = await bundle(
      { "commands/go.md": "Go.", "extra/ship.md": "Ship.", "more/list/SKILL.md": SKILL, "servers.json": '{"a":{"command":"a"}}' },
      {
        commands: ["./extra/ship.md", "../outside.md"],
        skills: "./more/list",
        mcpServers: ["./servers.json", { b: { command: "b" } }],
      },
    );
    const result = await readKnown(folder);
    expect(result.agent.prompt).toContain("commands/go.md");
    expect(result.agent.prompt).toContain("extra/ship.md");
    expect(result.skills).toEqual([{ name: "checklist", path: join(folder, "more/list") }]);
    expect(result.connectors.map(({ name }) => name)).toEqual(["a", "b"]);
    expect(fields(result)).toEqual(["commands"]);
  });

  test("whatever else it holds is unapplied once per kind, facts about it are not", async () => {
    const files = { "commands/go.md": "Go.", "hooks/hooks.json": "{}", "output-styles/a.md": "A", ".lsp.json": "{}" };
    const folder = await bundle(files, { hooks: "./hooks/hooks.json", version: "1", author: {}, channels: [] });
    expect(fields(await readKnown(folder))).toEqual(["channels", "hooks", "lspServers", "outputStyles"]);
  });

  test("an unreadable agent file is reported among several and refuses the bundle when it is the only one", async () => {
    const broken = { "agents/broken.md": "---\nname: [unclosed\n---\nGo." };
    const several = await bundle({ ...broken, "agents/one.md": "---\nname: one\n---\nOne" });
    expect(fields(await readKnown(several))).toEqual(["broken.md"]);
    expect(await refusal(await bundle(broken))).toContain("broken.md");
  });

  test("is refused when it holds nothing usable, saying what it does hold", async () => {
    const message = await refusal(await bundle({ "README.md": "Hi" }, { lspServers: { go: {} } }));
    expect(message).toContain("no agent, skill, command or connector");
    expect(message).toContain("language servers");
  });

  test("is refused without a name", async () => {
    expect(await refusal(await bundle({ "commands/go.md": "Go." }, { name: undefined }))).toContain("name");
  });
});

describe("MCP servers", () => {
  const url = "https://mcp.example.com/mcp";
  const http = { type: "http", url };

  test.each([
    ["only a url", { url }, http, { type: "browser" }],
    ["streamable-http", { type: "streamable-http", url }, http, { type: "browser" }],
    [
      "a key in a header, other headers kept",
      { url, headers: { Authorization: "Bearer ${TOKEN}", "x-region": "${REGION:-eu}" } },
      { ...http, headers: { "x-region": "eu" } },
      { type: "key", header: "Authorization", prefix: "Bearer " },
    ],
    [
      "browser sign-in data",
      { url, oauth: { clientId: "abc", callbackPort: 3118, scopes: "read write" } },
      http,
      { type: "browser", scopes: ["read", "write"], ownClient: { callbackPort: 3118 } },
    ],
    [
      "a loopback address with a default",
      { url: "http://127.0.0.1:${PORT:-27182}/mcp" },
      { type: "http", url: "http://127.0.0.1:27182/mcp" },
      { type: "none" },
    ],
    ["a command", { command: "npx", args: ["x"] }, { type: "stdio", command: "npx", args: ["x"] }, { type: "none" }],
    [
      "a key in the environment",
      { command: "npx", env: { API_KEY: "${MY_KEY}", MODE: "fast" } },
      { type: "stdio", command: "npx", args: [], env: { MODE: "fast" } },
      { type: "key", environmentVariable: "API_KEY" },
    ],
  ])("%s, with and without the wrapper", async (_title, server, connection, signIn) => {
    const expected = [{ name: "docs", label: "docs", description: "Helps out.", connection, signIn }];
    const plain = await readServers({ docs: server });
    const wrapped = await readServers({ mcpServers: { docs: server } });
    expect(plain.connectors as unknown[]).toEqual(expected);
    expect(wrapped.connectors as unknown[]).toEqual(expected);
    expect(plain.unapplied).toEqual([]);
  });

  test("the bundle's folder is filled in", async () => {
    const { connectors } = await readServers({ docs: { command: "bun", args: ["${CLAUDE_PLUGIN_ROOT}/server.ts"] } });
    expect(connectors[0]!.connection).toMatchObject({ args: [expect.stringMatching(/^\/.*\/server\.ts$/)] });
  });

  test.each([
    ["sse", { type: "sse", url }],
    ["ws", { type: "ws", url }],
    ["a secret in the address", { url: `${url}?key=\${KEY}` }],
    ["a secret in the arguments", { command: "docker", args: ["-e", "TOKEN=${TOKEN}"] }],
    ["a second secret", { command: "npx", env: { ID: "${ID}", KEY: "${KEY}" } }],
    ["a secret within other text", { command: "npx", env: { KEY: "key-${KEY}" } }],
    ["a variable of Claude's own", { command: "npx", env: { DATA: "${CLAUDE_PLUGIN_DATA}" } }],
    ["a login that is written out", { url, headers: { authorization: "Bearer abc" } }],
    ["neither url nor command", {}],
  ])("%s gives no connector and an entry with the server's name", async (_title, server) => {
    const result = await readServers({ docs: server });
    expect(result.connectors).toEqual([]);
    expect(result.agent.layers).toEqual({});
    expect(fields(result)).toEqual(["mcpServers.docs"]);
  });

  test("a name parseConnector refuses, and a setting without effect, are unapplied", async () => {
    const result = await readServers({ "my docs": { url }, docs: { command: "npx", cwd: "/srv" } });
    expect(result.connectors.map(({ name }) => name)).toEqual(["docs"]);
    expect(fields(result)).toEqual(["mcpServers.docs.cwd", "mcpServers.my docs"]);
  });

  test("a written-out login never appears in an entry", async () => {
    const { unapplied } = await readServers({ docs: { url, headers: { Authorization: "Bearer abc123" } } });
    expect(JSON.stringify(unapplied)).not.toContain("abc123");
  });
});

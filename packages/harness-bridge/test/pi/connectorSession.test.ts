// A real Pi session reaching a connector through the service's relay with the login kept in the user's `mcp-auth.json`.
// - Real: the installed Pi, the Pi service with its relay, and `piConnectorLogins`. Faked: the model, a local
//   OpenAI-compatible endpoint named in the user's `models.json`, and the connector's server (`oauthMcpServer.ts`)
// - The fake model plays one script: search the tools, call the one found, answer
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { McpServer as SdkMcpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { WebStandardStreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/webStandardStreamableHttp.js";
import type { AgentDefinition, Connector, Engine, HarnessId, ModelId } from "harness-bridge";
import { connectPi, piConnectorLogins } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { sessionLaunchPaths } from "../../src/pi/launch";
import { startOAuthMcpServer, type OAuthMcpServer } from "../support/oauthMcpServer";
import { startQuietService } from "../support/quietService";

const PI_BARE = "pi-bare" as HarnessId;
const MODEL = "fake/scripted" as ModelId;
const PI_COMMAND = [fileURLToPath(new URL("../../../../node_modules/.bin/pi", import.meta.url)), "--offline"];
const NOTE = "Water the plants";
const NOTE_TOOL = "mcp__notes__find_note";
/** Shorter than the 30 s before its end in which a token is renewed. */
const DUE_LIFETIME_SECONDS = 10;
const LASTING_LIFETIME_SECONDS = 3600;
const TEST_TIMEOUT_MS = 30_000;

type ModelRequest = { messages: { role: string }[]; tools: { function: { name: string } }[] };
type ToolCall = { name: string; input: object };

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let connectorServer: OAuthMcpServer;
let model: ReturnType<typeof startScriptedModel>;
let engine: Engine;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "connector-session-"));
  [agentDir, stateDir, workspace] = [join(root, "agent"), join(root, "state"), join(root, "workspace")];
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  connectorServer = startOAuthMcpServer();
  model = startScriptedModel([{ name: "tool_search", input: { query: "find note" } }, { name: NOTE_TOOL, input: {} }]);
  const provider = { baseUrl: model.url, api: "openai-completions", apiKey: "unused", models: [{ id: "scripted" }] };
  await writeFile(join(agentDir, "models.json"), JSON.stringify({ providers: { fake: provider } }));
  const launch = { agentDir, stateDir, piCommand: PI_COMMAND };
  await startQuietService(launch);
  engine = await connectPi(launch);
});

afterEach(async () => {
  await engine.close();
  await stopService(stateDir);
  await Promise.all([connectorServer.stop(), model.stop()]);
  await rm(root, { recursive: true, force: true });
});

test(
  "a session finds a connector's tool and calls it with the user's login, renewed when due and kept out of the session",
  async () => {
    const connector: Connector = {
      name: "notes",
      label: "Notes",
      description: "The owner's notes",
      connection: { type: "http", url: connectorServer.url },
      signIn: { type: "browser" },
    };
    connectorServer.tokenLifetimeSeconds = DUE_LIFETIME_SECONDS;
    await signIn(connector);
    connectorServer.tokenLifetimeSeconds = LASTING_LIFETIME_SECONDS;
    const authorizationsOfCalls: (string | null)[] = [];
    connectorServer.mcpReply = (request) =>
      answerAsNotes(request, () => authorizationsOfCalls.push(request.headers.get("authorization")));
    const agent: AgentDefinition = {
      systemPrompt: "",
      tools: [],
      mcpServers: [
        { name: connector.name, url: connectorServer.url, description: connector.description, isOnDemand: true, signIn: { type: "browser" } },
      ],
      skills: [],
      contextFiles: [],
    };

    const session = await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace });
    const turn = await engine.send(session.id, { message: [{ type: "text", text: "Find my note" }] });
    const result = await engine.awaitTurn(turn);

    expect(result.status).toBe("completed");
    const declaredTools = model.requests.map(({ tools }) => tools.map((tool) => tool.function.name));
    expect(declaredTools[0]).not.toContain(NOTE_TOOL);
    expect(declaredTools[1]).toContain(NOTE_TOOL);
    expect(JSON.stringify(model.requests.at(-1)?.messages)).toContain(NOTE);

    expect(authorizationsOfCalls).toEqual(["Bearer access-2"]);
    expect(connectorServer.renewalCount).toBe(1);
    const logins = Object.values(JSON.parse(await readFile(join(agentDir, "mcp-auth.json"), "utf8")));
    expect(logins).toMatchObject([{ tokens: { access_token: "access-2", refresh_token: "refresh-2" } }]);

    const sessionFiles = await fileContents(sessionLaunchPaths(stateDir, session.id).agentDir);
    expect(sessionFiles.get("mcp.json")).toContain(connector.name);
    for (const [path, content] of sessionFiles) expect(content, path).not.toMatch(/(access|refresh)-\d/);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a replaced key restarts the session's Pi with it, and the ended process's token opens nothing",
  async () => {
    const signIn = { type: "key", environmentVariable: "NOTES_KEY" } as const;
    const local: Connector = { name: "local", label: "Local", description: "", connection: { type: "stdio", command: "/bin/true", args: [] }, signIn };
    const agent: AgentDefinition = {
      systemPrompt: "",
      tools: [],
      mcpServers: [
        { name: "notes", url: connectorServer.openUrl, signIn: { type: "key", header: "x-api-key", prefix: "" } },
        { name: local.name, command: "/bin/true", args: [], signIn },
      ],
      skills: [],
      contextFiles: [],
    };
    await enterKey(local, "first-key");
    const session = await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace });
    const launchedServers = async () => {
      const path = join(sessionLaunchPaths(stateDir, session.id).agentDir, "mcp.json");
      return JSON.parse(await readFile(path, "utf8")).mcpServers;
    };
    const runTurn = async () => engine.awaitTurn(await engine.send(session.id, { message: [{ type: "text", text: "Go on" }] }));

    await runTurn();
    const first = await launchedServers();
    await enterKey(local, "second-key");
    await runTurn();

    expect(first.local.env).toEqual({ NOTES_KEY: "first-key" });
    expect((await launchedServers()).local.env).toEqual({ NOTES_KEY: "second-key" });
    const withEndedToken = await fetch(first.notes.url, { method: "POST", headers: first.notes.headers, body: "{}" });
    expect(withEndedToken.status).toBe(401);
  },
  TEST_TIMEOUT_MS,
);

function enterKey(connector: Connector, key: string): Promise<void> {
  return piConnectorLogins({ agentDir }).signIn(connector, {
    signal: AbortSignal.timeout(TEST_TIMEOUT_MS),
    ask: async () => key,
    show: () => {},
  });
}

/** Signs in as an owner whose browser opens the page on this machine. */
function signIn(connector: Connector): Promise<void> {
  return piConnectorLogins({ agentDir }).signIn(connector, {
    signal: AbortSignal.timeout(TEST_TIMEOUT_MS),
    ask: () => new Promise(() => {}),
    show: (info) => {
      if (info.type === "page") void fetch(info.url);
    },
  });
}

/** Answers `request` as an MCP server with the one tool `find_note`, which calls `onCall`. */
async function answerAsNotes(request: Request, onCall: () => void): Promise<Response> {
  const offersNoEventStream = request.method !== "POST";
  if (offersNoEventStream) return new Response(null, { status: 405 });
  const server = new SdkMcpServer({ name: "notes", version: "1.0.0" });
  server.registerTool("find_note", { description: "Find a note" }, () => {
    onCall();
    return { content: [{ type: "text", text: NOTE }] };
  });
  const transport = new WebStandardStreamableHTTPServerTransport({ enableJsonResponse: true });
  await server.connect(transport);
  return transport.handleRequest(request);
}

/** An OpenAI-compatible model that makes one of `toolCalls` per request, then answers with a text. */
function startScriptedModel(toolCalls: ToolCall[]) {
  const requests: ModelRequest[] = [];
  const server = Bun.serve({
    port: 0,
    hostname: "127.0.0.1",
    async fetch(request) {
      const toolCall = toolCalls[requests.length];
      requests.push((await request.json()) as ModelRequest);
      const id = `call-${requests.length}`;
      return toolCall === undefined
        ? completion({ content: "Done" }, "stop")
        : completion({ tool_calls: [{ index: 0, id, type: "function", function: calledFunction(toolCall) }] }, "tool_calls");
    },
  });
  return { url: `http://127.0.0.1:${server.port}/v1`, requests, stop: () => server.stop(true) };
}

function calledFunction({ name, input }: ToolCall) {
  return { name, arguments: JSON.stringify(input) };
}

/** A streamed chat completion of one `delta`. */
function completion(delta: object, finishReason: string): Response {
  const chunk = { id: "completion", object: "chat.completion.chunk", created: 0, model: "scripted" };
  const chunks = [
    { ...chunk, choices: [{ index: 0, delta: { role: "assistant", ...delta }, finish_reason: null }] },
    { ...chunk, choices: [{ index: 0, delta: {}, finish_reason: finishReason }] },
  ];
  const events = [...chunks.map((data) => JSON.stringify(data)), "[DONE]"].map((data) => `data: ${data}\n\n`);
  return new Response(events.join(""), { headers: { "content-type": "text/event-stream" } });
}

/** The files below `directory`, links followed, by their path in it. */
async function fileContents(directory: string): Promise<Map<string, string>> {
  const entries = await readdir(directory, { recursive: true, withFileTypes: true });
  const paths = entries.filter((entry) => !entry.isDirectory()).map((entry) => join(entry.parentPath, entry.name));
  const contents = await Promise.all(paths.map((path) => readFile(path, "utf8")));
  return new Map(paths.map((path, index) => [path.slice(directory.length + 1), contents[index]!]));
}

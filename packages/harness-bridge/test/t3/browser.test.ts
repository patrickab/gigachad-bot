// The browser of a t3 session against the fork's real headless server, on the fake Pi and Claude CLIs.
// - Offline (default): the rig blocks the fork's chrome-headless-shell download. A tab opened from the test side
//   (`preview.open`) is listed although its browser cannot start, so the stream `browser(id)` answers opens and ends
//   `unavailable` (close 4500); a wrong tab closes 4404, a wrong ticket is refused before opening
// - Offline, the agent's tool: the built-in tool `browser` gives a Pi and a Claude agent the fork's browser MCP tools;
//   codex-bare rejects the definition. The agent's own `preview_open` needs the browser, so it fails offline
// - Opt-in (env `HARNESS_BRIDGE_BROWSER_STREAM=1`): a server that may download the browser; the agent opens a loopback
//   page with its own `preview_open`, and at least one binary frame (a JPEG) arrives from a real Chromium
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import { EngineError, type Engine, type HarnessId, type ModelId, type SessionId } from "harness-bridge";
import { connectT3 } from "harness-bridge/t3";

import * as fakeClaude from "../support/fakeClaude";
import * as fakePi from "../support/fakePi";
import { openServerPreviewTab, startT3Server, type T3Server } from "../support/t3Server";

const SERVER_START_TIMEOUT_MS = 90_000;
const TEST_TIMEOUT_MS = 60_000;
/** The fork's download wait (45 s) plus the browser's start. */
const REAL_BROWSER_TIMEOUT_MS = 180_000;
const UNAVAILABLE_CLOSE_CODE = 4500;
const TAB_GONE_CLOSE_CODE = 4404;
const IS_REAL_BROWSER_TEST_ENABLED = process.env.HARNESS_BRIDGE_BROWSER_STREAM === "1";
/** The fork's MCP entry the adapter adds for the tool `browser`, and the browser tool that opens a tab. */
const BROWSER_SERVER = "browser";
const OPEN_TOOL = "preview_open";

const PI = { harness: "pi-bare" as HarnessId, model: `${fakePi.FAKE_PI_MODEL.provider}/${fakePi.FAKE_PI_MODEL.id}` as ModelId };
const CLAUDE = { harness: "claude-bare" as HarnessId, model: fakeClaude.FAKE_CLAUDE_MODEL as ModelId };
const CODEX = { harness: "codex-bare" as HarnessId, model: "codex-model" as ModelId };

const execFileAsync = promisify(execFile);

type HarnessModel = { harness: HarnessId; model: ModelId };
/** What a stream socket did: whether it opened, its text messages, binary frame count and close code. */
type StreamOutcome = { opened: boolean; texts: string[]; binaryFrames: number; closeCode: number | null };

let root: string;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "harness-bridge-browser-"));
});

afterAll(async () => {
  if (root) await rm(root, { recursive: true, force: true });
});

/** A fresh git repository with one initial commit. */
async function createWorkspace(): Promise<string> {
  const workspace = await mkdtemp(join(root, "workspace-"));
  const git = (...args: string[]) => execFileAsync("git", args, { cwd: workspace });
  await git("init", "--quiet");
  await git("-c", "user.name=browser", "-c", "user.email=browser@invalid", "commit", "--quiet", "--allow-empty", "-m", "initial");
  return workspace;
}

async function startServerWithFakes(options: { allowsBrowserDownload: boolean }): Promise<T3Server> {
  const fakePiDirectory = await mkdtemp(join(root, "fake-pi-"));
  const fakeClaudeDirectory = await mkdtemp(join(root, "fake-claude-"));
  return startT3Server({
    providerConfig: {
      [PI.harness]: { binaryPath: await fakePi.writeFakePiLauncher(fakePiDirectory) },
      [CLAUDE.harness]: { binaryPath: await fakeClaude.writeFakeClaudeLauncher(fakeClaudeDirectory) },
    },
    ...options,
  });
}

async function createBrowserSession(engine: Engine, { harness, model }: HarnessModel): Promise<SessionId> {
  const agent = { systemPrompt: "", tools: ["browser" as const], mcpServers: [], skills: [], contextFiles: [] };
  const session = await engine.createSession({ agent, harness, model, workspace: await createWorkspace() });
  return session.id;
}

/** Runs one turn of `text` on `session`, expects it to complete and answers its assistant texts. */
async function runTurn(engine: Engine, session: SessionId, text: string): Promise<string[]> {
  const turn = await engine.send(session, { message: [{ type: "text", text }] });
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  const { items } = await engine.transcript(session);
  return items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : []));
}

/** Connects to `url` and records what happens until the socket closes or `isDone` holds; then closes it. */
function watchStream(url: string, isDone: (outcome: StreamOutcome) => boolean = () => false): Promise<StreamOutcome> {
  const outcome: StreamOutcome = { opened: false, texts: [], binaryFrames: 0, closeCode: null };
  const socket = new WebSocket(url);
  socket.binaryType = "arraybuffer";
  return new Promise((resolve) => {
    socket.addEventListener("open", () => (outcome.opened = true));
    socket.addEventListener("message", (event) => {
      if (typeof event.data === "string") outcome.texts.push(event.data);
      else outcome.binaryFrames += 1;
      if (!isDone(outcome)) return;
      socket.close();
      resolve(outcome);
    });
    socket.addEventListener("close", (event) => {
      outcome.closeCode = event.code;
      resolve(outcome);
    });
  });
}

function withSearchParam(url: string, name: string, value: string): string {
  const changed = new URL(url);
  changed.searchParams.set(name, value);
  return changed.href;
}

function messageTypesOf(outcome: StreamOutcome): string[] {
  return outcome.texts.map((text) => (JSON.parse(text) as { type: string }).type);
}

describe("offline", () => {
  let server: T3Server;
  let engine: Engine;

  beforeAll(async () => {
    server = await startServerWithFakes({ allowsBrowserDownload: false });
    engine = await connectT3(server);
  }, SERVER_START_TIMEOUT_MS);

  afterAll(async () => {
    await engine?.close();
    await server?.stop();
  });

  test("the stream endpoint accepts the URL browser(id) answers and refuses a wrong tab or ticket", async () => {
    const session = await createBrowserSession(engine, PI);
    const beforeBrowser = await engine.browser(session).catch((error: unknown) => error);
    expect(beforeBrowser).toBeInstanceOf(EngineError);
    expect(beforeBrowser).toMatchObject({ code: "not_found" });

    await openServerPreviewTab(server, session);

    const accepted = await watchStream((await engine.browser(session)).streamUrl);
    expect(accepted.opened).toBe(true);
    expect(messageTypesOf(accepted)).toEqual(["unavailable"]);
    expect(accepted.closeCode).toBe(UNAVAILABLE_CLOSE_CODE);

    const wrongTabUrl = withSearchParam((await engine.browser(session)).streamUrl, "tabId", "no-such-tab");
    expect((await watchStream(wrongTabUrl)).closeCode).toBe(TAB_GONE_CLOSE_CODE);

    const wrongTicketUrl = withSearchParam((await engine.browser(session)).streamUrl, "wsTicket", "no-such-ticket");
    expect((await watchStream(wrongTicketUrl)).opened).toBe(false);
  }, TEST_TIMEOUT_MS);

  const agentsWithTheTool = [
    { name: "Pi", harnessModel: PI, listServerTools: fakePi.listServerTools },
    { name: "Claude", harnessModel: CLAUDE, listServerTools: fakeClaude.listServerTools },
  ];
  for (const { name, harnessModel, listServerTools } of agentsWithTheTool) {
    test(`the tool browser gives a ${name} agent the browser tools`, async () => {
      const session = await createBrowserSession(engine, harnessModel);
      const [listing] = await runTurn(engine, session, listServerTools(BROWSER_SERVER));
      expect(JSON.parse(listing!)).toContain(OPEN_TOOL);
    }, TEST_TIMEOUT_MS);
  }

  test("codex-bare rejects a definition with the tool browser as unsupported, field tools", async () => {
    const error = await createBrowserSession(engine, CODEX).catch((rejection: unknown) => rejection);
    expect(error).toBeInstanceOf(EngineError);
    expect(error).toMatchObject({ code: "unsupported", field: "tools", harness: CODEX.harness });
  });
});

describe.skipIf(!IS_REAL_BROWSER_TEST_ENABLED)("with a real Chromium (HARNESS_BRIDGE_BROWSER_STREAM=1)", () => {
  let server: T3Server;
  let engine: Engine;

  beforeAll(async () => {
    server = await startServerWithFakes({ allowsBrowserDownload: true });
    engine = await connectT3(server);
  }, SERVER_START_TIMEOUT_MS);

  afterAll(async () => {
    await engine?.close();
    await server?.stop();
  });

  test("the agent opens a page with its own tool and at least one frame arrives on the stream", async () => {
    const session = await createBrowserSession(engine, PI);
    // A loopback page paints, so the screencast has something to send; a blank tab may send no frame.
    await runTurn(engine, session, fakePi.callServerTool(BROWSER_SERVER, OPEN_TOOL, { url: server.url }));

    const stream = await watchStream((await engine.browser(session)).streamUrl, (outcome) => outcome.binaryFrames > 0);
    expect(messageTypesOf(stream)).not.toContain("unavailable");
    expect(stream.binaryFrames).toBeGreaterThan(0);
  }, REAL_BROWSER_TIMEOUT_MS);
});

// The t3 adapter against the fork's real headless server: the conformance suites through the public entries,
// connectT3's own failures, the harnesses' capabilities and that nothing is left running. Turns run offline on the
// fake Pi CLI, which the rig sets as `pi-bare`'s binary; the fake Claude CLI is only `claudeAgent`'s binary, so that
// non-bare harness is listed as installed. Native Pi session files for the import suite are written outside the
// server's home; an imported session's copy is found in the server's Pi session store by the session's id. Import
// anew after a deletion is tested here, through the fork's `thread.delete` on the wire: the Engine cannot delete.
// One server for the file, stopped by its last test.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { promisify } from "node:util";

import { EngineError, type HarnessId, type ModelId, type SessionId } from "harness-bridge";
import { runConformance } from "harness-bridge/conformance";
import { connectT3 } from "harness-bridge/t3";

import { openWire } from "../../src/t3/wire";
import { writeFakeClaudeLauncher } from "../support/fakeClaude";
import {
  appendNativePiExchange,
  askDialog,
  busyUntilAborted,
  callServerTool,
  FAKE_PI_COMMANDS,
  FAKE_PI_MODEL,
  failingTurn,
  fakePiPrompt,
  FAKE_PI_EXTENSION_SCENARIOS,
  holdSteer,
  listServerTools,
  loadedDefinition,
  readFileToolCall,
  reasoning,
  reply,
  reportUsage,
  revealConversation,
  revealPrompt,
  revealSteer,
  streamedText,
  toolCall,
  writeFakePiLauncher,
  writeFileToolCall,
  writeNativePiSession,
} from "../support/fakePi";
import {
  endIdleHarnessProcess,
  isProcessAlive,
  openServerPreviewTab,
  startT3Server,
  type T3Server,
} from "../support/t3Server";

const SERVER_START_TIMEOUT_MS = 90_000;
const UNREACHABLE_URL = "http://127.0.0.1:1";

const execFileAsync = promisify(execFile);

let root: string;
let fakePiDirectory: string;
let fakeClaudeDirectory: string;
let nativeSessionDirectory: string;
let server: T3Server;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "harness-bridge-conformance-"));
  fakePiDirectory = join(root, "fake-pi");
  await mkdir(fakePiDirectory);
  fakeClaudeDirectory = join(root, "fake-claude");
  await mkdir(fakeClaudeDirectory);
  nativeSessionDirectory = join(root, "native-sessions");
  await mkdir(nativeSessionDirectory);
  server = await startT3Server({
    providerConfig: {
      "pi-bare": { binaryPath: await writeFakePiLauncher(fakePiDirectory) },
      claudeAgent: { binaryPath: await writeFakeClaudeLauncher(fakeClaudeDirectory) },
    },
  });
}, SERVER_START_TIMEOUT_MS);

afterAll(async () => {
  await server?.stop();
  if (root) await rm(root, { recursive: true, force: true });
});

/** A fresh git repository with one initial commit, removed with the file's temp root. */
async function createWorkspace(): Promise<string> {
  const workspace = await mkdtemp(join(root, "workspace-"));
  const git = (...args: string[]) => execFileAsync("git", args, { cwd: workspace });
  await git("init", "--quiet");
  await git("-c", "user.name=conformance", "-c", "user.email=conformance@invalid", "commit", "--quiet", "--allow-empty", "-m", "initial");
  return workspace;
}

runConformance({
  name: "t3",
  connect: () => connectT3(server),
  harness: "pi-bare" as HarnessId,
  model: `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId,
  workspace: createWorkspace,
  scenarios: {
    slowReply: () => streamedText(["one\n\n", "two\n\n", "three"], { pauseMs: 450 }),
    reasoning: () => fakePiPrompt(reasoning("thinking it over"), streamedText(["done"], { pauseMs: 0 })),
    toolCall: ({ fails = false } = {}) =>
      toolCall({ name: "lookup", input: { query: "x" }, output: fails ? "not found" : "found", isError: fails }),
    writeFile: writeFileToolCall,
    readFile: readFileToolCall,
    fail: () => failingTurn("scripted failure"),
    busy: busyUntilAborted,
    reportUsage,
    reply,
    loadedDefinition,
    revealPrompt,
    revealConversation,
    revealSteer,
    holdSteer,
    listServerTools,
    callServerTool,
    askDialog,
    ...FAKE_PI_EXTENSION_SCENARIOS,
  },
  toolNames: { read: "read", write: "write", edit: "edit", bash: "bash", grep: "grep", find: "find", ls: "ls" },
  extras: { extensions: [] },
  readsPiExtras: true,
  nativeSession: {
    // Outside the server's home, so the original is never in the store the import copies into.
    write: (workspace) => writeNativePiSession(nativeSessionDirectory, workspace),
    continuedFile: piSessionFileOf,
    appendExchange: appendNativePiExchange,
  },
  reportsTurnUsage: true,
  commands: FAKE_PI_COMMANDS,
  // Pi instances carry no usage limits on the fork.
  usageMeters: [],
  // The rig blocks the browser download, so the agent's own tool cannot open one: test/t3/browser.test.ts proves it.
  openBrowser: (session) => openServerPreviewTab(server, session),
  closeIdleProcess: (session) => endIdleHarnessProcess(server, session),
});

/** The Pi session file of `session` in the server's home: the import names its copy by the session's id. */
async function piSessionFileOf(session: SessionId): Promise<string> {
  const sessionStore = join(server.home, ".pi", "agent", "sessions");
  const files = await readdir(sessionStore, { recursive: true });
  const sessionFile = files.find((file) => file.endsWith(`_${session}.jsonl`));
  if (sessionFile === undefined) throw new Error(`No Pi session file of ${session} in ${sessionStore}`);
  return join(sessionStore, sessionFile);
}

async function engineErrorOf(operation: Promise<unknown>): Promise<EngineError> {
  const error = await operation.then(
    () => undefined,
    (rejection: unknown) => rejection,
  );
  expect(error).toBeInstanceOf(EngineError);
  return error as EngineError;
}

test("a non-bare harness declares no capability and pi-bare declares the engine's but its unproven", async () => {
  // `subagents` is proven on claude-bare only: Pi has no harness subagents.
  const unprovenOnPiBare = new Set(["subagents"]);
  const engine = await connectT3(server);
  try {
    const harnesses = await engine.harnesses();
    const capabilitiesOf = (id: string) => harnesses.find((harness) => harness.id === id)?.capabilities;
    const engineCapabilitiesProvenOnPiBare = new Set(
      [...engine.capabilities].filter((capability) => !unprovenOnPiBare.has(capability)),
    );
    expect(capabilitiesOf("claudeAgent")).toEqual(new Set());
    expect(capabilitiesOf("pi-bare")).toEqual(engineCapabilitiesProvenOnPiBare);
  } finally {
    await engine.close();
  }
});

test("importing on harness pi rejects unsupported with importSessions", async () => {
  const engine = await connectT3(server);
  try {
    const path = await writeNativePiSession(nativeSessionDirectory, await createWorkspace());
    const error = await engineErrorOf(engine.importNative({ harness: "pi" as HarnessId, path }));
    expect(error).toMatchObject({ code: "unsupported", capability: "importSessions" });
  } finally {
    await engine.close();
  }
});

test("a path imported again keeps one copy, and after its session was deleted gets a new session", async () => {
  const engine = await connectT3(server);
  const wire = await openWire(server);
  const harness = "pi-bare" as HarnessId;
  try {
    const path = await writeNativePiSession(nativeSessionDirectory, await createWorkspace());
    const first = await engine.importNative({ harness, path });
    expect((await engine.importNative({ harness, path })).id).toBe(first.id);
    const firstCopy = await piSessionFileOf(first.id);
    expect(await readdir(dirname(firstCopy))).toEqual([basename(firstCopy)]);

    await wire.call("orchestration.dispatchCommand", {
      type: "thread.delete",
      commandId: crypto.randomUUID(),
      threadId: first.id,
    });
    const anew = await engine.importNative({ harness, path });

    expect(anew.id).not.toBe(first.id);
    expect(await engine.getSession(anew.id)).toEqual(anew);
    expect(await piSessionFileOf(anew.id)).not.toBe(firstCopy);
    expect((await engine.importNative({ harness, path })).id).toBe(anew.id);
  } finally {
    wire.close();
    await engine.close();
  }
});

test("only pi-bare declares importSessions", async () => {
  const engine = await connectT3(server);
  try {
    const importingHarnesses = (await engine.harnesses()).filter((harness) => harness.capabilities.has("importSessions"));
    expect(importingHarnesses.map((harness) => harness.id)).toEqual(["pi-bare" as HarnessId]);
  } finally {
    await engine.close();
  }
});

test("only pi-bare declares resyncSessions", async () => {
  const engine = await connectT3(server);
  try {
    const resyncingHarnesses = (await engine.harnesses()).filter((harness) => harness.capabilities.has("resyncSessions"));
    expect(resyncingHarnesses.map((harness) => harness.id)).toEqual(["pi-bare" as HarnessId]);
  } finally {
    await engine.close();
  }
});

test("connectT3 rejects a bad token as unauthorized", async () => {
  const error = await engineErrorOf(connectT3({ url: server.url, token: "wrong-token" }));
  expect(error.code).toBe("unauthorized");
});

test("connectT3 rejects an unreachable server as unavailable", async () => {
  const error = await engineErrorOf(connectT3({ url: UNREACHABLE_URL, token: server.token }));
  expect(error.code).toBe("unavailable");
});

test("after the server stops, no server or fake Pi process is left", async () => {
  await server.stop();
  expect(isProcessAlive(-server.pid)).toBe(false);
  expect(await processesRunningFrom(fakePiDirectory)).toEqual([]);
  expect(await processesRunningFrom(fakeClaudeDirectory)).toEqual([]);
});

const PGREP_NO_MATCH_EXIT_CODE = 1;

/** PIDs whose command line names `directory`. */
async function processesRunningFrom(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === PGREP_NO_MATCH_EXIT_CODE) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line.length > 0);
}

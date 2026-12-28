// `deleteSession` on the Pi engine, on the fake Pi's native mode with throwaway agent and state dirs: deleting a
// session with a running turn ends its Pi process and leaves nothing of it in its session file or the state dir, the
// workspace keeps what the turn wrote, a later session works and a restarted service does not list it; a session an
// orphaned stand-in for a terminal Pi holds is refused open_elsewhere and keeps its file, its running turn and its
// queued messages; a terminal Pi that only runs in the same folder stops no deletion. `requireDeletable` answers that
// refusal without touching a running turn.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { appendFile, mkdir, mkdtemp, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import { EngineError, type AgentDefinition, type Engine, type HarnessId, type ModelId, type SessionId } from "harness-bridge";

import { stopService } from "../../src/pi/client";
import { busyUntilAborted, FAKE_PI_MODEL, fakePiPrompt, reply, streamedText, writeFileToolCall } from "../support/fakePi";
import { connectQuietPi, whileTerminalPiHolds, whileTerminalPiRuns } from "../support/quietService";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TEST_TIMEOUT_MS = 30_000;
const PROCESS_POLL_INTERVAL_MS = 50;
const WRITTEN_FILE = "kept.txt";
const WRITTEN_CONTENT = "kept\n";
/**
 * State files that may keep naming a deleted session: the all scope's log keeps its `session.deleted` (and earlier
 * `session.updated`) for replay, and the service's own log is a log.
 */
const STATE_FILES_KEEPING_IDS = [join("events", "all.jsonl"), "service.log"];

let root: string;
let agentDir: string;
let stateDir: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-session-deletion-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  await mkdir(agentDir);
  engine = await connectEngine();
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

function connectEngine(): Promise<Engine> {
  return connectQuietPi({ agentDir, stateDir });
}

async function newWorkspace(): Promise<string> {
  const workspace = join(root, `workspace-${crypto.randomUUID().slice(0, 8)}`);
  await mkdir(workspace);
  return workspace;
}

async function newSession(workspace: string): Promise<SessionId> {
  return (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace })).id;
}

async function sessionFileOf(session: SessionId): Promise<string> {
  const files = await Array.fromAsync(new Bun.Glob(`sessions/**/*_${session}.jsonl`).scan({ cwd: agentDir, absolute: true }));
  if (files.length !== 1) throw new Error(`Expected one session file of ${session}, found ${files.length}`);
  return files[0]!;
}

async function exists(path: string): Promise<boolean> {
  return stat(path).then(
    () => true,
    () => false,
  );
}

/** The pids of the processes whose command line names `file`. */
async function processesNaming(file: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", file]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}

/** The paths below the state dir whose name or content names `session`, but those allowed to keep ids. */
async function stateEntriesNaming(session: SessionId): Promise<string[]> {
  const paths = await readdir(stateDir, { recursive: true });
  const naming: string[] = [];
  for (const path of paths) {
    if (path.includes(session)) naming.push(path);
    else if (await isFileNaming(join(stateDir, path), session)) naming.push(path);
  }
  return naming.filter((path) => !STATE_FILES_KEEPING_IDS.includes(path));
}

async function isFileNaming(path: string, session: SessionId): Promise<boolean> {
  const stats = await stat(path).catch(() => null);
  if (stats === null || !stats.isFile()) return false;
  return (await readFile(path, "utf8")).includes(session);
}

async function waitFor(condition: () => Promise<boolean>): Promise<void> {
  while (!(await condition())) await Bun.sleep(PROCESS_POLL_INTERVAL_MS);
}

test(
  "deleting a session with a running turn leaves nothing of it but what the turn wrote to the workspace",
  async () => {
    const workspace = await newWorkspace();
    const session = await newSession(workspace);
    await engine.archive(session, true);
    const file = await sessionFileOf(session);
    await engine.send(session, {
      message: [{ type: "text", text: fakePiPrompt(writeFileToolCall(WRITTEN_FILE, WRITTEN_CONTENT), busyUntilAborted()) }],
    });
    await waitFor(async () => await exists(join(workspace, WRITTEN_FILE)));
    expect(await processesNaming(file)).not.toEqual([]);
    expect(await stateEntriesNaming(session)).not.toEqual([]);

    await engine.deleteSession(session);

    expect(await processesNaming(file)).toEqual([]);
    expect(await exists(file)).toBe(false);
    expect(await stateEntriesNaming(session)).toEqual([]);
    expect(await readFile(join(workspace, WRITTEN_FILE), "utf8")).toBe(WRITTEN_CONTENT);

    const later = await newSession(workspace);
    const laterTurn = await engine.send(later, { message: [{ type: "text", text: reply("still here") }] });
    expect(await engine.awaitTurn(laterTurn)).toMatchObject({ status: "completed" });

    await engine.close();
    await stopService(stateDir);
    engine = await connectEngine();
    const listedIds = (await engine.list({ workspace })).items.map((summary) => summary.id);
    expect(listedIds).toEqual([later]);
  },
  TEST_TIMEOUT_MS,
);

test(
  "deleting a session a terminal Pi holds rejects open_elsewhere and keeps its file",
  async () => {
    const workspace = await newWorkspace();
    const session = await newSession(workspace);
    const file = await sessionFileOf(session);
    const bytesBefore = await readFile(file);

    await whileTerminalPiHolds({ file, workspace, stateDir }, async () => {
      const refusal = await engine.deleteSession(session).catch((error: unknown) => error);
      expect(refusal).toBeInstanceOf(EngineError);
      expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
    });

    expect(await readFile(file)).toEqual(bytesBefore);
    expect((await engine.getSession(session)).id).toBe(session);
  },
  TEST_TIMEOUT_MS,
);

async function appendOutsideEntry(file: string): Promise<void> {
  const entry = { type: "custom", id: "0utside1", parentId: null, timestamp: new Date().toISOString(), customType: "outside" };
  await appendFile(file, `${JSON.stringify(entry)}\n`);
}

test.each([
  { holding: "opened the session", piArgumentsFor: (file: string) => ["--session", file], isWrittenOutside: false },
  { holding: "wrote to the session", piArgumentsFor: () => [], isWrittenOutside: true },
])(
  "a deletion refused because a terminal Pi $holding leaves the running turn and its queued message",
  async ({ piArgumentsFor, isWrittenOutside }) => {
    const workspace = await newWorkspace();
    const session = await newSession(workspace);
    const file = await sessionFileOf(session);
    const release = join(workspace, "release");
    const message = (text: string) => [{ type: "text" as const, text }];
    const runningTurn = await engine.send(session, { message: message(streamedText(["first ", "last"], { heldBy: release })) });
    const queuedTurn = await engine.send(session, { message: message(reply("queued")), delivery: "queue" });
    await waitFor(() => exists(`${release}.asked`));

    await whileTerminalPiRuns({ piArguments: piArgumentsFor(file), workspace, stateDir }, async () => {
      if (isWrittenOutside) await appendOutsideEntry(file);
      const refusal = await engine.deleteSession(session).catch((error: unknown) => error);
      expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
      expect((await engine.getSession(session)).status).toBe("running");
      expect(await engine.pendingMessages(session)).toMatchObject([{ delivery: "queue" }]);
    });
    await writeFile(release, "");

    expect(await engine.awaitTurn(runningTurn)).toMatchObject({ status: "completed" });
    expect(await engine.awaitTurn(queuedTurn)).toMatchObject({ status: "completed" });
    const { items } = await engine.transcript(session);
    const outsideWriteWarnings = items.filter((item) => item.type === "notice" && item.level === "warning");
    expect(outsideWriteWarnings).toHaveLength(isWrittenOutside ? 1 : 0);
  },
  TEST_TIMEOUT_MS,
);

test.each([
  { answer: "rejects open_elsewhere", isHeldByTerminalPi: true },
  { answer: "resolves", isHeldByTerminalPi: false },
])(
  "requireDeletable $answer during a turn, which runs on to its end",
  async ({ isHeldByTerminalPi }) => {
    const workspace = await newWorkspace();
    const session = await newSession(workspace);
    const file = await sessionFileOf(session);
    const release = join(workspace, "release");
    const prompt = streamedText(["first ", "last"], { heldBy: release });
    const turn = await engine.send(session, { message: [{ type: "text", text: prompt }] });
    await waitFor(() => exists(`${release}.asked`));
    const expectAnswer = async () => {
      const answer = engine.requireDeletable(session);
      if (!isHeldByTerminalPi) return expect(await answer).toBeUndefined();
      await expect(answer).rejects.toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
    };

    if (isHeldByTerminalPi) {
      await whileTerminalPiRuns({ piArguments: ["--session", file], workspace, stateDir }, expectAnswer);
    } else {
      await expectAnswer();
    }
    await writeFile(release, "");

    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
    expect((await engine.getSession(session)).id).toBe(session);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a session with a running turn is deleted although an unrelated terminal Pi runs in the same folder",
  async () => {
    const workspace = await newWorkspace();
    const session = await newSession(workspace);
    const file = await sessionFileOf(session);

    await whileTerminalPiRuns({ workspace, stateDir }, async () => {
      const prompt = fakePiPrompt(writeFileToolCall(WRITTEN_FILE, WRITTEN_CONTENT), busyUntilAborted());
      const turn = await engine.send(session, { message: [{ type: "text", text: prompt }] });
      await waitFor(() => exists(join(workspace, WRITTEN_FILE)));
      const turnResult = engine.awaitTurn(turn);

      await engine.deleteSession(session);

      expect(await turnResult).toMatchObject({ status: "interrupted" });
      expect(await exists(file)).toBe(false);
    });
  },
  TEST_TIMEOUT_MS,
);

test.each([
  { holding: "opens the session", piArgumentsFor: (file: string) => ["--session", file], isWrittenOutside: false },
  { holding: "writes to the session", piArgumentsFor: () => [], isWrittenOutside: true },
])(
  "a terminal Pi that $holding while the deletion interrupts the turn keeps its file",
  async ({ piArgumentsFor, isWrittenOutside }) => {
    const workspace = await newWorkspace();
    const session = await newSession(workspace);
    const file = await sessionFileOf(session);
    const release = join(workspace, "release");
    const prompt = fakePiPrompt(writeFileToolCall(WRITTEN_FILE, WRITTEN_CONTENT), busyUntilAborted({ settledHeldBy: release }));
    await engine.send(session, { message: [{ type: "text", text: prompt }] });
    await waitFor(() => exists(join(workspace, WRITTEN_FILE)));

    const refusal = engine.deleteSession(session).catch((error: unknown) => error);
    await waitFor(() => exists(`${release}.asked`));
    await whileTerminalPiRuns({ piArguments: piArgumentsFor(file), workspace, stateDir }, async () => {
      if (isWrittenOutside) await appendOutsideEntry(file);
      await writeFile(release, "");
      expect(await refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
    });

    expect(await exists(file)).toBe(true);
  },
  TEST_TIMEOUT_MS,
);

test(
  "deleting a gated session removes its tool gate",
  async () => {
    const workspace = await newWorkspace();
    const gated = await engine.createSession({
      agent: AGENT,
      harness: PI_BARE,
      model: MODEL,
      workspace,
      hooks: { beforeTool: { decide: () => ({ allow: true }) } },
    });
    expect(await stateEntriesNaming(gated.id)).not.toEqual([]);

    await engine.deleteSession(gated.id);

    expect(await stateEntriesNaming(gated.id)).toEqual([]);
  },
  TEST_TIMEOUT_MS,
);

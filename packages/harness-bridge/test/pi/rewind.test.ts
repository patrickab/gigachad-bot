// Rewind and removeTurn of the Pi engine on the fake Pi's native mode with throwaway agent and state dirs: the leaf of
// Pi's session tree moves, so the transcript, checkpoints, context usage and summary read the rewound branch (also
// after a service restart) and Pi's next turn sees only it, while every line of the session file and every workspace
// file stays as it was. A tool the session's setup dropped stays inactive after a rewind to a turn that had it, as
// after a fresh start on that turn. Rejections: a running turn, unknown ids, a rewind that would restore files. No
// process is left.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type {
  AgentDefinition,
  BuiltinTool,
  CheckpointId,
  Engine,
  HarnessId,
  ModelId,
  SessionId,
  TurnId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import {
  busyUntilAborted,
  failingTurn,
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  reply,
  revealActiveTools,
  revealConversation,
  writeFileToolCall,
} from "../support/fakePi";
import { startQuietService } from "../support/quietService";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const CONVERSATION_ONLY = { restoreFiles: false };
const TEST_TIMEOUT_MS = 30_000;

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-rewind-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  engine = await connectEngine();
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

test(
  "a rewind to the first of three turns leaves the first turn's session, also after a service restart",
  async () => {
    const session = await newSession();
    const firstTurn = await runTurn(session, writingTurn("first.txt", "answer 1"));
    const afterFirstTurn = await observedState(session);
    await runTurn(session, writingTurn("second.txt", "answer 2"));
    const lastTurn = await engine.send(session, { message: [promptOf(writeFileToolCall("third.txt", "3"), failingTurn("down"))] });
    expect(await engine.awaitTurn(lastTurn)).toMatchObject({ status: "failed" });
    expect(await engine.getSession(session)).toMatchObject({ status: "failed" });
    const linesBefore = await sessionFileLines(session);

    const [firstCheckpoint] = await engine.checkpoints(session);
    await engine.rewind(session, firstCheckpoint!.id, CONVERSATION_ONLY);

    expect(await observedState(session)).toEqual(afterFirstTurn);
    expect(await engine.getSession(session)).toMatchObject({ status: "idle" });
    expect((await sessionFileLines(session)).slice(0, linesBefore.length)).toEqual(linesBefore);
    expect(await workspaceFiles()).toMatchObject({ "first.txt": "1", "second.txt": "2", "third.txt": "3" });

    await restartService();
    expect(await observedState(session)).toEqual(afterFirstTurn);
    expect((await engine.list()).items.find((summary) => summary.id === session)).toMatchObject({ status: "idle" });

    const seen = await conversationSeenByNextTurn(session);
    expect(seen.some((text) => text.includes("answer 1"))).toBe(true);
    expect(seen.filter((text) => text.includes("answer 2") || text.includes("down"))).toEqual([]);
    const turnsAfterNextTurn = (await engine.checkpoints(session)).map((checkpoint) => checkpoint.turn);
    expect(turnsAfterNextTurn).toHaveLength(2);
    expect(turnsAfterNextTurn[0]).toBe(firstTurn);
  },
  TEST_TIMEOUT_MS,
);

test(
  "removeTurn of a middle turn answers it and the later turns; a dry run changes nothing",
  async () => {
    const session = await newSession();
    const turns = [
      await runTurn(session, writingTurn("a.txt", "answer 1")),
      await runTurn(session, writingTurn("b.txt", "answer 2")),
      await runTurn(session, writingTurn("c.txt", "answer 3")),
    ];
    const fileBefore = await sessionFileLines(session);
    const transcriptBefore = await engine.transcript(session);

    expect(await engine.removeTurn(session, turns[1]!, { dryRun: true })).toEqual(turns.slice(1));
    expect(await sessionFileLines(session)).toEqual(fileBefore);
    expect(await engine.transcript(session)).toEqual(transcriptBefore);

    expect(await engine.removeTurn(session, turns[1]!, CONVERSATION_ONLY)).toEqual(turns.slice(1));
    expect(await turnsOfTranscript(session)).toEqual([turns[0]!]);
    expect((await engine.checkpoints(session)).map((checkpoint) => checkpoint.turn)).toEqual([turns[0]!]);
    expect(await workspaceFiles()).toMatchObject({ "a.txt": "1", "b.txt": "2", "c.txt": "3" });

    const seen = await conversationSeenByNextTurn(session);
    expect(seen.some((text) => text.includes("answer 1"))).toBe(true);
    expect(seen.filter((text) => text.includes("answer 2") || text.includes("answer 3"))).toEqual([]);
  },
  TEST_TIMEOUT_MS,
);

test(
  "removing the first turn leaves a session without turns whose next turn runs",
  async () => {
    const session = await newSession();
    const turns = [await runTurn(session, writingTurn("x.txt", "answer 1")), await runTurn(session, writingTurn("y.txt", "answer 2"))];

    expect(await engine.removeTurn(session, turns[0]!, CONVERSATION_ONLY)).toEqual(turns);
    expect((await engine.transcript(session)).items).toEqual([]);
    expect(await engine.checkpoints(session)).toEqual([]);
    expect(await engine.contextUsage(session)).toMatchObject({ usedTokens: 0 });

    const seen = await conversationSeenByNextTurn(session);
    expect(seen.filter((text) => text.includes("answer"))).toEqual([]);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a tool the setup dropped since the first turn stays inactive after a rewind to that turn and after a fresh process start on it",
  async () => {
    const toolsOfSetup: BuiltinTool[] = ["read", "bash"];
    const agent = { ...AGENT, tools: toolsOfSetup };
    const session = (await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace })).id;
    expect(await activeToolsOfNextTurn(session)).toEqual(toolsOfSetup);
    await engine.setAgent(session, { ...AGENT, tools: ["read"] });
    // A running Pi process keeps its setup until it ends.
    await restartService();
    await runTurn(session, fakePiPrompt(reply("answer 2")));
    const [firstCheckpoint] = await engine.checkpoints(session);

    await engine.rewind(session, firstCheckpoint!.id, CONVERSATION_ONLY);
    expect(await activeToolsOfNextTurn(session)).toEqual(["read"]);

    await engine.rewind(session, firstCheckpoint!.id, CONVERSATION_ONLY);
    await restartService();
    expect(await activeToolsOfNextTurn(session)).toEqual(["read"]);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a running turn rejects conflict, unknown ids not_found, restoring files unsupported, each changing nothing",
  async () => {
    const session = await newSession();
    const turn = await runTurn(session, writingTurn("kept.txt", "answer 1"));
    const [checkpoint] = await engine.checkpoints(session);
    const fileBefore = await sessionFileLines(session);
    const transcriptBefore = await engine.transcript(session);

    for (const restoring of [undefined, { restoreFiles: true }]) {
      expect(await rejectionOf(engine.rewind(session, checkpoint!.id, restoring))).toMatchObject({
        code: "unsupported",
        capability: "fileRestore",
      });
      expect(await rejectionOf(engine.removeTurn(session, turn, restoring))).toMatchObject({
        code: "unsupported",
        capability: "fileRestore",
      });
    }
    const unknownCheckpoint = JSON.stringify(["checkpoint", session, "no-such-turn"]) as CheckpointId;
    const unknownTurn = JSON.stringify([session, "no-such-turn"]) as TurnId;
    expect(await rejectionOf(engine.rewind(session, unknownCheckpoint, CONVERSATION_ONLY))).toMatchObject({ code: "not_found" });
    expect(await rejectionOf(engine.removeTurn(session, unknownTurn, CONVERSATION_ONLY))).toMatchObject({ code: "not_found" });

    const runningTurn = await engine.send(session, { message: [promptOf(busyUntilAborted())] });
    try {
      expect(await rejectionOf(engine.rewind(session, checkpoint!.id, CONVERSATION_ONLY))).toMatchObject({ code: "conflict" });
      expect(await rejectionOf(engine.removeTurn(session, turn, CONVERSATION_ONLY))).toMatchObject({ code: "conflict" });
    } finally {
      await engine.interrupt(session);
      await engine.awaitTurn(runningTurn);
    }
    const linesAfter = await sessionFileLines(session);
    expect(linesAfter.slice(0, fileBefore.length)).toEqual(fileBefore);
    expect((await engine.transcript(session)).items.slice(0, transcriptBefore.items.length)).toEqual(transcriptBefore.items);
    expect(await workspaceFiles()).toMatchObject({ "kept.txt": "1" });
  },
  TEST_TIMEOUT_MS,
);

test("after stopService no process of the test is left", async () => {
  await engine.close();
  await stopService(stateDir);
  expect(await processesUnder(root)).toEqual([]);
});

async function connectEngine(): Promise<Engine> {
  await startQuietService({ agentDir, stateDir });
  return connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
}

async function restartService(): Promise<void> {
  await engine.close();
  await stopService(stateDir);
  engine = await connectEngine();
}

async function newSession(): Promise<SessionId> {
  return (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace })).id;
}

/** A turn that writes `<file>` with the content `<file's digit>` and answers `answer`. */
function writingTurn(file: string, answer: string): string {
  const content = answer.at(-1)!;
  return fakePiPrompt(writeFileToolCall(file, content), reply(answer));
}

function promptOf(...steps: string[]): { type: "text"; text: string } {
  return { type: "text", text: fakePiPrompt(...steps) };
}

async function runTurn(session: SessionId, prompt: string): Promise<TurnId> {
  const turn = await engine.send(session, { message: [{ type: "text", text: prompt }] });
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  return turn;
}

/** What a reader of the session sees: its transcript, checkpoints (without times), context usage and summary. */
async function observedState(session: SessionId) {
  const { updatedAt: _updatedAt, ...summary } = await engine.getSession(session);
  const checkpoints = (await engine.checkpoints(session)).map(({ id, turn }) => ({ id, turn }));
  const usage = await engine.contextUsage(session);
  return { transcript: (await engine.transcript(session)).items, checkpoints, usage, summary };
}

/** The conversation texts the agent holds at the start of a new turn of `session`. */
async function conversationSeenByNextTurn(session: SessionId): Promise<string[]> {
  return revealedByNextTurn(session, revealConversation());
}

/** The tool names Pi holds active as a new turn of `session` starts. */
async function activeToolsOfNextTurn(session: SessionId): Promise<string[]> {
  return revealedByNextTurn(session, revealActiveTools());
}

/** The JSON array a new turn of `session` playing the reveal directive `reveal` answers. */
async function revealedByNextTurn(session: SessionId, reveal: string): Promise<string[]> {
  const turn = await runTurn(session, fakePiPrompt(reveal));
  const { items } = await engine.transcript(session);
  const answer = items.findLast((item) => item.turn === turn && item.type === "assistant");
  if (answer?.type !== "assistant") throw new Error("The revealing turn gave no assistant item");
  return JSON.parse(answer.text) as string[];
}

async function turnsOfTranscript(session: SessionId): Promise<TurnId[]> {
  return [...new Set((await engine.transcript(session)).items.map((item) => item.turn))];
}

async function sessionFileLines(session: SessionId): Promise<string[]> {
  const sessionsDirectory = join(agentDir, "sessions");
  const files = await readdir(sessionsDirectory, { recursive: true });
  const file = files.find((name) => name.endsWith(`_${session}.jsonl`));
  if (file === undefined) throw new Error(`No session file of ${session} below ${sessionsDirectory}`);
  return (await readFile(join(sessionsDirectory, file), "utf8")).split("\n").filter((line) => line !== "");
}

async function workspaceFiles(): Promise<Record<string, string>> {
  const names = await readdir(workspace);
  const contents = await Promise.all(names.map((name) => readFile(join(workspace, name), "utf8")));
  return Object.fromEntries(names.map((name, index) => [name, contents[index]!]));
}

async function rejectionOf(operation: Promise<unknown>): Promise<unknown> {
  return operation.then(
    (value) => {
      throw new Error(`Expected a rejection, the operation resolved with ${JSON.stringify(value)}`);
    },
    (rejection: unknown) => rejection,
  );
}

async function processesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}

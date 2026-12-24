// `btw` of the Pi engine end to end on the fake Pi: what the question's context holds (the last request as other
// extensions edited it, what came since, the file's conversation in a new process and after a rewind), a question
// beside a running turn, and the failures. The prompt cache itself needs a real model and is not covered.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdir, mkdtemp, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { AgentDefinition, Engine, HarnessId, ModelId, SessionId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { busyUntilAborted, toolCall, failingTurn, fakePiNativeCommand, FAKE_PI_MODEL, FAKE_PI_MESSAGE_USAGE, reply, revealConversation } from "../support/fakePi";
import { startQuietService } from "../support/quietService";

const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const TEST_TIMEOUT_MS = 30_000;
/** Edits every request as a context pruner does: the word SECRET leaves the messages the model gets. */
const EDITING_EXTENSION = `export default function (pi) {
  pi.on("context", ({ messages }) => ({ messages: JSON.parse(JSON.stringify(messages).replaceAll("SECRET", "[pruned]")) }));
}
`;

let root: string;
let stateDir: string;
let workspace: string;
let editingExtension: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-btw-"));
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  editingExtension = join(root, "editing.ts");
  await Promise.all([mkdir(join(root, "agent")), mkdir(workspace), writeFile(editingExtension, EDITING_EXTENSION)]);
  await startQuietService({ agentDir: join(root, "agent"), stateDir });
  engine = await connectPi({ agentDir: join(root, "agent"), stateDir, piCommand: fakePiNativeCommand() });
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

const message = (text: string) => [{ type: "text" as const, text }];

async function newSession(extensions: string[] = []): Promise<SessionId> {
  const agent: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [], extras: { extensions } };
  return (await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace })).id;
}

async function runTurn(session: SessionId, text: string): Promise<void> {
  const result = await engine.awaitTurn(await engine.send(session, { message: message(text) }));
  expect(result.status).toBe("completed");
}

/** The texts of the context a question gets. */
async function contextOf(session: SessionId): Promise<string[]> {
  const result = await engine.btw(session, { message: message(revealConversation()) });
  if (result.status !== "completed") throw new Error(result.message);
  return JSON.parse(result.text) as string[];
}

test("a question gets the last request as extensions edited it and the answer that followed", async () => {
  const session = await newSession([editingExtension]);
  await runTurn(session, "SECRET plan");
  expect(await contextOf(session)).toEqual(["[pruned] plan", "fake reply to: SECRET plan"]);
  // Asking twice: the first question is in no context.
  expect(await contextOf(session)).toEqual(["[pruned] plan", "fake reply to: SECRET plan"]);
}, TEST_TIMEOUT_MS);

test("after a rewind and in a session without a turn a question gets the conversation as the file has it", async () => {
  const session = await newSession();
  expect(await contextOf(session)).toEqual([]);
  await runTurn(session, "first");
  const firstTurn = (await engine.transcript(session)).items[0]!.turn;
  await runTurn(session, "second");
  const afterFirst = (await engine.checkpoints(session)).find(({ turn }) => turn === firstTurn)!;
  await engine.rewind(session, afterFirst.id, { restoreFiles: false });
  expect(await contextOf(session)).toEqual(["first", "fake reply to: first"]);
}, TEST_TIMEOUT_MS);

test("a question beside a running turn is answered while the turn goes on", async () => {
  const session = await newSession();
  await runTurn(session, "first");
  const turn = await engine.send(session, { message: message(busyUntilAborted()) });

  expect(await engine.btw(session, { message: message(reply("still here")) })).toMatchObject({ status: "completed", text: "still here" });

  expect((await engine.getSession(session)).status).toBe("running");
  await engine.interrupt(session);
  expect(await engine.awaitTurn(turn)).toEqual({ status: "interrupted" });
}, TEST_TIMEOUT_MS);

test("a tool call, a model error and an empty answer fail, with the usage they cost, and leave no answer file", async () => {
  const session = await newSession();
  await runTurn(session, "first");
  const ask = (text: string) => engine.btw(session, { message: message(text) });

  const called = await ask(toolCall({ name: "bash", input: { command: "ls" }, output: "" }));
  expect(called).toMatchObject({ status: "failed", reason: "tool_call", usage: { inputTokens: FAKE_PI_MESSAGE_USAGE.input } });
  expect(await ask(failingTurn("overloaded"))).toMatchObject({ status: "failed", reason: "error", message: "overloaded" });
  expect(await ask(reply(""))).toMatchObject({ status: "failed", reason: "output_missing" });
  expect(await readdir(join(stateDir, "btw"))).toEqual([]);
}, TEST_TIMEOUT_MS);

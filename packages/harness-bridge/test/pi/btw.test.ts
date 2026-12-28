// Tests of `btw` on the fake Pi: which conversation a side question gets, how it runs beside a turn and how it fails.
import { beforeAll, expect, test } from "bun:test";
import { readdir, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { SessionId } from "harness-bridge";

import { EMPTY_AGENT, textMessage } from "../../src/conformance/subject";
import { busyUntilAborted, toolCall, failingTurn, FAKE_PI_MESSAGE_USAGE, reply, revealConversation } from "../support/fakePi";
import { createFakeSession, sendText } from "../support/piSessions";
import { usePi } from "../support/quietService";

const TEST_TIMEOUT_MS = 30_000;
const EDITING_EXTENSION = `export default function (pi) {
  pi.on("context", ({ messages }) => ({ messages: JSON.parse(JSON.stringify(messages).replaceAll("SECRET", "[pruned]")) }));
}
`;

const home = usePi();
let editingExtension: string;

beforeAll(async () => {
  editingExtension = join(home.root, "editing.ts");
  await writeFile(editingExtension, EDITING_EXTENSION);
});

async function newSession(extensions: string[] = []): Promise<SessionId> {
  return createFakeSession(home.engine, { agent: { ...EMPTY_AGENT, extras: { extensions } }, workspace: home.workspace });
}

async function runTurn(session: SessionId, text: string): Promise<void> {
  const result = await home.engine.awaitTurn(await sendText(home.engine, session, text));
  expect(result.status).toBe("completed");
}

async function contextOf(session: SessionId): Promise<string[]> {
  const result = await home.engine.btw(session, { message: textMessage(revealConversation()) });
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
  const firstTurn = (await home.engine.transcript(session)).items[0]!.turn;
  await runTurn(session, "second");
  const afterFirst = (await home.engine.checkpoints(session)).find(({ turn }) => turn === firstTurn)!;
  await home.engine.rewind(session, afterFirst.id, { restoreFiles: false });
  expect(await contextOf(session)).toEqual(["first", "fake reply to: first"]);
}, TEST_TIMEOUT_MS);

test("a question beside a running turn is answered while the turn goes on", async () => {
  const session = await newSession();
  await runTurn(session, "first");
  const turn = await sendText(home.engine, session, busyUntilAborted());

  expect(await home.engine.btw(session, { message: textMessage(reply("still here")) })).toMatchObject({ status: "completed", text: "still here" });

  expect((await home.engine.getSession(session)).status).toBe("running");
  await home.engine.interrupt(session);
  expect(await home.engine.awaitTurn(turn)).toEqual({ status: "interrupted" });
}, TEST_TIMEOUT_MS);

test("a tool call, a model error and an empty answer fail, with the usage they cost, and leave no answer file", async () => {
  const session = await newSession();
  await runTurn(session, "first");
  const ask = (text: string) => home.engine.btw(session, { message: textMessage(text) });

  const called = await ask(toolCall({ name: "bash", input: { command: "ls" }, output: "" }));
  expect(called).toMatchObject({ status: "failed", reason: "tool_call", usage: { inputTokens: FAKE_PI_MESSAGE_USAGE.input } });
  expect(await ask(failingTurn("overloaded"))).toMatchObject({ status: "failed", reason: "error", message: "overloaded" });
  expect(await ask(reply(""))).toMatchObject({ status: "failed", reason: "output_missing" });
  expect(await readdir(join(home.stateDir, "btw"))).toEqual([]);
}, TEST_TIMEOUT_MS);

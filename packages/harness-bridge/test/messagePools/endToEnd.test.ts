// The message pools end to end, over the package entries: the Pi engine on the fake Pi, the tool server, and outside
// sessions that are plain HTTP clients of contract `outside-session-messages`. Each test has a consumer of its own
// (`poolConsumer.ts`) on the one Pi service; a crash is a consumer in its own process that is killed.
import { afterAll, afterEach, beforeAll, beforeEach, expect, setSystemTime, test } from "bun:test";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { Engine, HarnessId, Json, ModelId, SessionId, TranscriptItem } from "harness-bridge";
import type { PostAddress } from "harness-bridge/message-pools";

import { stopService } from "../../src/pi/client";
import { callServerTool, FAKE_PI_MODEL } from "../support/fakePi";
import { callMcpTool } from "../support/mcpClient";
import { connectQuietPi, whileTerminalPiHolds } from "../support/quietService";
import {
  openPoolConsumer,
  OUTSIDE_TOKEN,
  type PoolConsumer,
  type Seating,
  SERVER_NAME,
  TOOL_NAME,
  writeSeating,
} from "./poolConsumer";

const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const LEAD: PostAddress = "post:lead";
const DAY_MS = 24 * 60 * 60 * 1000;
const POLL_INTERVAL_MS = 20;
/** Below the pools' retry interval, so that no test passes by a repeat it did not mean. */
const TEST_TIMEOUT_MS = 25_000;

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;
/** What the consumer of the running test keeps. */
let consumerDirectory: string;
let consumer: PoolConsumer;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pools-end-to-end-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  engine = await connectQuietPi({ agentDir, stateDir });
});

beforeEach(async () => {
  consumerDirectory = await mkdtemp(join(root, "consumer-"));
  consumer = await openPoolConsumer(consumerDirectory, engine);
});

afterEach(async () => {
  setSystemTime();
  await closeConsumer();
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

async function closeConsumer(): Promise<void> {
  await consumer.pools.close();
  await consumer.server.close();
}

async function reopenConsumer(): Promise<void> {
  await closeConsumer();
  consumer = await openPoolConsumer(consumerDirectory, engine);
}

const seat = (seating: Seating) => writeSeating(consumerDirectory, seating);

/** An engine session whose agent has the pools' tool. */
async function newEngineSession(): Promise<SessionId> {
  const grant = consumer.server.issue({ role: "builder", tools: [TOOL_NAME] });
  const agent = { systemPrompt: "", tools: [], mcpServers: [grant.mcpServer], skills: [], contextFiles: [] };
  const { id } = await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace });
  await grant.bind(id);
  return id;
}

const newOutsideSession = () => `terminal-${crypto.randomUUID()}` as SessionId;

/** A turn of `session` in which its agent calls the pools' tool. */
async function agentCallsTool(session: SessionId, input: { [key: string]: Json }): Promise<void> {
  const text = callServerTool(SERVER_NAME, TOOL_NAME, input);
  const turn = await engine.send(session, { message: [{ type: "text", text }] });
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
}

async function outsideCallsTool(session: SessionId, input: { [key: string]: Json }, url = consumer.server.url) {
  const headers = { Authorization: `Bearer ${OUTSIDE_TOKEN}`, "Harness-Bridge-Session": session };
  return callMcpTool({ url: `${url}/mcp`, headers }, TOOL_NAME, input);
}

type InjectedItem = Extract<TranscriptItem, { type: "context_injected" }>;

async function itemsOf<Type extends TranscriptItem["type"]>(session: SessionId, type: Type) {
  const { items } = await engine.transcript(session);
  return items.filter((item): item is Extract<TranscriptItem, { type: Type }> => item.type === type);
}

/** What `session` was woken with, once that is `count` messages and its agent is done with them. */
async function wakesOf(session: SessionId, count: number): Promise<InjectedItem[]> {
  while (true) {
    const wakes = await itemsOf(session, "context_injected");
    const isDone = (await engine.getSession(session)).status === "idle";
    if (wakes.length >= count && isDone) return wakes;
    await Bun.sleep(POLL_INTERVAL_MS);
  }
}

type OutsideMessage = { id: string; text: string };

/** Opens the event stream of an outside session; each call answers its next `message` event. */
async function openMessages(session: SessionId): Promise<() => Promise<OutsideMessage>> {
  const response = await fetch(`${consumer.server.url}/sessions/${session}/events`, {
    headers: { Authorization: `Bearer ${OUTSIDE_TOKEN}` },
  });
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  return async () => {
    while (true) {
      const event = /event: message\ndata: (.*)\n\n/.exec(buffer);
      if (event !== null) {
        buffer = buffer.slice(event.index + event[0].length);
        return JSON.parse(event[1]!) as OutsideMessage;
      }
      const chunk = await reader.read();
      if (chunk.done) throw new Error("The event stream ended");
      buffer += chunk.value;
    }
  };
}

async function confirm(session: SessionId, id: string): Promise<number> {
  const response = await fetch(`${consumer.server.url}/sessions/${session}/messages/${id}/confirm`, {
    method: "POST",
    headers: { Authorization: `Bearer ${OUTSIDE_TOKEN}` },
  });
  return response.status;
}

/** Runs `action` against a consumer in a process of its own, then kills that process. */
async function withKilledConsumer(action: (url: string) => Promise<void>): Promise<void> {
  const program = join(import.meta.dir, "poolConsumer.ts");
  const child = Bun.spawn([process.execPath, program, agentDir, stateDir, consumerDirectory], {
    stdout: "pipe",
    stderr: "ignore",
  });
  try {
    const { value } = await child.stdout.getReader().read();
    await action(new TextDecoder().decode(value).trim());
  } finally {
    child.kill("SIGKILL");
    await child.exited;
  }
}

test(
  "two engine sessions ask and answer, each woken with the other's message and nothing else",
  async () => {
    const asker = await newEngineSession();
    const answerer = await newEngineSession();
    await seat({ [asker]: asker, [answerer]: answerer });

    await agentCallsTool(asker, { action: "ask", to: answerer, message: "Which port?", default: "I take 80" });
    const [question, ...otherQuestions] = await wakesOf(answerer, 1);
    await agentCallsTool(answerer, { action: "reply", message: "Port 8080" });
    const [answer, ...otherAnswers] = await wakesOf(asker, 1);

    expect(question!.text).toContain("Which port?");
    expect(question!.text).toContain(asker);
    expect(answer!.text).toContain("Port 8080");
    expect(answer!.text).toContain(question!.key!);
    expect([...otherQuestions, ...otherAnswers]).toEqual([]);
    // The one prompt each was sent here: a message is never a user message.
    expect(await itemsOf(asker, "user")).toHaveLength(1);
    expect(await itemsOf(answerer, "user")).toHaveLength(1);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a message stored while its recipient cannot be reached arrives once after pools and server were killed",
  async () => {
    const recipient = await newEngineSession();
    const sender = newOutsideSession();
    await seat({ [recipient]: recipient, [sender]: sender });
    await closeConsumer();
    const sessionFiles = new Bun.Glob(`sessions/**/*_${recipient}.jsonl`);
    const [file] = await Array.fromAsync(sessionFiles.scan({ cwd: agentDir, absolute: true }));

    await whileTerminalPiHolds({ file: file!, workspace, stateDir }, () =>
      withKilledConsumer(async (url) => {
        const stored = await outsideCallsTool(sender, { action: "send", to: recipient, message: "first" }, url);
        expect(stored.isError).toBe(false);
      }),
    );
    expect(await itemsOf(recipient, "context_injected")).toEqual([]);

    consumer = await openPoolConsumer(consumerDirectory, engine);
    await wakesOf(recipient, 1);
    await reopenConsumer();
    await outsideCallsTool(sender, { action: "send", to: recipient, message: "second" });

    const [first, second, ...others] = await wakesOf(recipient, 2);
    expect(first!.text).toContain("first");
    expect(second!.text).toContain("second");
    expect(others).toEqual([]);
  },
  TEST_TIMEOUT_MS,
);

test(
  "an outside session is given a message until it confirms, and not again after a restart",
  async () => {
    const recipient = newOutsideSession();
    const sender = newOutsideSession();
    await seat({ [recipient]: recipient, [sender]: sender });

    const nextMessage = await openMessages(recipient);
    await outsideCallsTool(sender, { action: "send", to: recipient, message: "first" });
    const first = await nextMessage();
    expect(first.text).toContain("first");

    // Here the server closes before the pools, elsewhere after them.
    await consumer.server.close();
    await reopenConsumer();
    expect(await (await openMessages(recipient))()).toEqual(first);
    expect(await confirm(recipient, first.id)).toBe(204);

    await reopenConsumer();
    const nextAfterRestart = await openMessages(recipient);
    await outsideCallsTool(sender, { action: "send", to: recipient, message: "second" });
    expect((await nextAfterRestart()).text).toContain("second");
    expect(await confirm(recipient, first.id)).toBe(204);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a post's open question is answered by its successor",
  async () => {
    const asker = newOutsideSession();
    const predecessor = newOutsideSession();
    const successor = newOutsideSession();
    await seat({ [asker]: asker, [predecessor]: LEAD });
    await outsideCallsTool(asker, { action: "ask", to: LEAD, message: "Ship it?", default: "I wait" });

    const [question, ...others] = await consumer.pools.pending(LEAD);
    expect(question).toMatchObject({ kind: "question", from: asker, text: "Ship it?" });
    expect(others).toEqual([]);
    await consumer.pools.confirm(LEAD, [question!.id]);
    expect(await consumer.pools.pending(LEAD)).toEqual([]);

    await seat({ [asker]: asker, [successor]: LEAD });
    expect((await outsideCallsTool(predecessor, { action: "reply", message: "No" })).isError).toBe(true);
    expect((await outsideCallsTool(successor, { action: "reply", message: "Yes" })).isError).toBe(false);

    const answer = await (await openMessages(asker))();
    expect(answer.text).toContain("Yes");
    expect(answer.text).toContain(question!.id);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a delivered message stays readable for 30 days and is then deleted, an undelivered one is kept",
  async () => {
    const recipient = newOutsideSession();
    const sender = newOutsideSession();
    await seat({ [recipient]: recipient, [sender]: sender, [newOutsideSession()]: LEAD });
    const nextMessage = await openMessages(recipient);
    await outsideCallsTool(sender, { action: "send", to: recipient, message: "delivered" });
    await outsideCallsTool(sender, { action: "send", to: LEAD, message: "undelivered" });
    const { id: messageId } = await nextMessage();
    expect(await confirm(recipient, messageId)).toBe(204);
    const deliveredAt = Date.now();

    setSystemTime(deliveredAt + 29 * DAY_MS);
    await reopenConsumer();
    expect(await outsideCallsTool(recipient, { action: "read", messageId })).toMatchObject({ isError: false });

    setSystemTime(deliveredAt + 31 * DAY_MS);
    await reopenConsumer();
    expect(await outsideCallsTool(recipient, { action: "read", messageId })).toMatchObject({ isError: true });
    expect(await consumer.pools.pending(LEAD)).toMatchObject([{ text: "undelivered" }]);
  },
  TEST_TIMEOUT_MS,
);

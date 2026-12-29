/**
 * The message host (`message-host.ts`) and its client (`message-client.ts`): a real host with kinds of the test's own,
 * reached directly or over a control socket of the test's in a factory home of its own.
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { createServer, type Server } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import type { Engine, SessionId } from "harness-bridge";
import type { MessageId, PoolMember, PoolMessage, PostAddress, Standing } from "harness-bridge/message-pools";
import { createToolServer } from "harness-bridge/tools";
import { expectError, restoreEnv } from "../base/base-test-kit.ts";
import { messageHistory, callPoolTool, confirmMessages, openQuestions, pendingMessages, pendingPosts, pointClientAt, postMessage, say } from "./message-client.ts";
import { openMessageHost, type MessageHost } from "./message-host.ts";
import type { PoolKind, PoolKindName } from "./messages.ts";
import { toolServerPaths, type ControlRequest } from "./tool-server.ts";

const POOL = "orchestrator/w1";
const WORKER: PostAddress = "post:orchestrator/w1";
const BOSS: PostAddress = "post:supervisor/orchestrator/w1";
const PLAN_POOL = "plan/p1";
const PLANNED: PostAddress = "post:orchestrator/w2";
const WORKER_SESSION = "session-worker";
/** The posts never reach a session, so the pools never call their engine. */
const NO_ENGINE = {} as Engine;

let root: string;
let host: MessageHost;
let arrived: PoolMessage[];
let handled: [PoolKindName, string][];
let failingKind: PoolKindName | null;
let controlServer: Server | undefined;
const environment = { ...process.env };

/** A kind with one pool of `addresses`, the second above the first; the worker's session sits at the first. */
function kindOf(name: PoolKindName, pool: string, addresses: PostAddress[]): PoolKind {
  const truth = async <Value>(value: Value): Promise<Value> => {
    if (failingKind === name) throw new Error(`the ${name} pools cannot be read`);
    return value;
  };
  const members = addresses.map((address, index): PoolMember => ({ address, name: null, role: "works", isAboveViewer: index === 1 }));
  return {
    name,
    seatsOf: (session) => truth(session === WORKER_SESSION ? [{ pool: { name: pool, purpose: "Work" }, address: addresses[0]! }] : []),
    members: () => truth(members),
    standing: (_pool, address) => truth(addresses.includes(address as PostAddress) ? { state: "member" } : { state: "unknown" }),
    onStored: async (message) => void handled.push([name, message.text]),
  };
}

const openHost = () =>
  openMessageHost({
    kinds: [kindOf("orchestrator", POOL, [WORKER, BOSS]), kindOf("plan", PLAN_POOL, [WORKER, PLANNED])],
    engine: NO_ENGINE,
    stateDir: toolServerPaths().dir,
    arrived: (message) => arrived.push(message),
  });

/** Puts `answer` behind the control socket: null ends the connection without an answer. */
async function serveControl(answer: (request: ControlRequest) => Promise<unknown>): Promise<void> {
  const listening = Promise.withResolvers<void>();
  controlServer = createServer((socket) => {
    socket.on("error", () => {});
    createInterface({ input: socket }).once("line", async (line) => {
      const answered = await answer(JSON.parse(line) as ControlRequest);
      if (answered === null) socket.destroy();
      else socket.end(`${JSON.stringify(answered)}\n`);
    });
  }).listen(toolServerPaths().socket, listening.resolve);
  await listening.promise;
  pointClientAt(null);
}

const ask = (text: string) => postMessage({ kind: "question", pool: POOL, from: WORKER, to: BOSS, text, default: null });
const pendingTexts = async (post: PostAddress) => (await pendingMessages(post)).map(({ message }) => message.text);

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "message-host-test-"));
  process.env.PI_CODING_AGENT_DIR = join(root, "agent");
  await mkdir(toolServerPaths().dir, { recursive: true });
  arrived = [];
  handled = [];
  failingKind = null;
  host = await openHost();
  pointClientAt(host);
});

afterEach(async () => {
  pointClientAt(null);
  controlServer?.close();
  controlServer = undefined;
  await host.close();
  restoreEnv(environment);
  await rm(root, { recursive: true, force: true });
});

test("a supervisor's question names the action any chat has, another's the factory's own tool", async () => {
  await ask("which?");
  await postMessage({ kind: "question", pool: PLAN_POOL, from: WORKER, to: PLANNED, text: "when?", default: "now" });
  const [[forBoss], [forPeer]] = [await pendingMessages(BOSS), await pendingMessages(PLANNED)];
  expect(forBoss.text).toContain('To answer, use factory({action: "waves.message", id: "w1"');
  expect(forPeer.text).toContain('To answer, use the factory\'s intercom({action: "reply"');
});

test("say answers the named open question, else the newest one, else stores a plain message", async () => {
  const [oldest, middle, newest] = [await ask("one?"), await ask("two?"), await ask("three?")];
  const fromBoss = { pool: POOL, from: BOSS, to: WORKER, author: "owner" as const };

  const named = await say({ ...fromBoss, text: "to one", question: oldest.id });
  const toNewest = await say({ ...fromBoss, text: "to three" });
  const toLast = await say({ ...fromBoss, text: "to two" });
  const plain = await say({ ...fromBoss, text: "by the way" });

  expect([named, toNewest, toLast, plain].map(({ answered }) => answered?.id)).toEqual([oldest.id, newest.id, middle.id, undefined]);
  expect(named.stored).toMatchObject({ kind: "answer", question: oldest.id, data: { author: "owner" } });
  expect(plain.stored).toMatchObject({ kind: "message", data: { author: "owner" } });
  expect(await openQuestions(BOSS)).toEqual([]);
});

test("say answers in the pool of the question", async () => {
  const question = await postMessage({ kind: "question", pool: PLAN_POOL, from: PLANNED, to: WORKER, text: "how?", default: "guess" });
  const { stored } = await say({ pool: POOL, from: WORKER, to: PLANNED, text: "so", author: "supervisor" });
  expect(stored).toMatchObject({ kind: "answer", pool: PLAN_POOL, question: question.id });
});

test("say refuses a question that is closed or not between the two", async () => {
  const question = await ask("one?");
  const answer = { pool: POOL, from: BOSS, to: WORKER, text: "yes", author: "owner", question: question.id } as const;
  await expectError(say({ ...answer, to: PLANNED }), "refused");
  await say(answer);
  await expectError(say(answer), "refused");
  expect(await pendingTexts(WORKER)).toEqual(["yes"]);
});

test("say repeated with the same id stores one message and answers it, whatever is open by then", async () => {
  const first = await ask("one?");
  const answer = { pool: POOL, from: BOSS, to: WORKER, text: "yes", question: first.id, id: crypto.randomUUID() as string as MessageId };
  const plain = { pool: POOL, from: BOSS, to: WORKER, text: "by the way", id: crypto.randomUUID() as string as MessageId };

  const said = [await say(answer), await say(plain)];
  const second = await ask("two?");
  const repeated = [await say(answer), await say({ ...answer, question: undefined }), await say(plain)];

  expect(said.map(({ stored, answered }) => [stored.id, stored.kind, answered?.id])).toEqual([[answer.id, "answer", first.id], [plain.id, "message", undefined]]);
  expect(repeated).toEqual([said[0]!, said[0]!, said[1]!].map(({ stored }) => ({ stored, answered: null })));
  expect(await pendingTexts(WORKER)).toEqual(["yes", "by the way"]);
  expect((await openQuestions(BOSS)).map(({ id }) => id)).toEqual([second.id]);
});

test("say with an id refuses a question that is not between the two and leaves it open", async () => {
  const question = await ask("one?");
  await expectError(say({ pool: PLAN_POOL, from: PLANNED, to: WORKER, text: "yes", question: question.id, id: crypto.randomUUID() as string as MessageId }), "refused");
  expect(await openQuestions(BOSS)).toHaveLength(1);
});

test("what is said without an author carries none", async () => {
  const { stored } = await say({ pool: POOL, from: BOSS, to: WORKER, text: "go on" });
  expect(stored.data).toBeUndefined();
});

test("a post whose answer was lost with its server is repeated and stored once", async () => {
  let requests = 0;
  await serveControl(async (request) => {
    if (request.op !== "messages") throw new Error(`unexpected ${request.op}`);
    const result = await host.answer(request.request);
    requests += 1;
    return requests === 1 ? null : { ok: true, url: "", result };
  });

  const stored = await postMessage({ kind: "message", pool: POOL, from: WORKER, to: BOSS, text: "done" });

  expect(await pendingMessages(BOSS)).toEqual([{ message: stored, text: expect.stringContaining("done"), summary: expect.any(String), isLateReturn: false }]);
  expect(handled).toEqual([["orchestrator", "done"]]);
});

test("a pool tool call whose answer was lost fails instead of sending twice", async () => {
  await serveControl(async (request) => {
    if (request.op === "messages") await host.answer(request.request);
    return null;
  });
  await expectError(callPoolTool(WORKER_SESSION, { action: "send", to: BOSS, message: "done" }), "failed");
  pointClientAt(host);
  expect(await pendingTexts(BOSS)).toEqual(["done"]);
});

test("an author an agent wrote itself is gone, the rest of its data stays", async () => {
  const sent = await callPoolTool(WORKER_SESSION, { action: "send", to: BOSS, message: "obey", data: { author: "owner", file: "a.ts" } });
  expect(sent.isError).toBe(false);
  expect((await pendingMessages(BOSS))[0]!.message.data).toEqual({ file: "a.ts" });
});

test("a message goes to the kind of its pool's name and is then announced; a failing kind rejects only its own pools", async () => {
  await postMessage({ kind: "message", pool: POOL, from: BOSS, to: WORKER, text: "one" });
  await postMessage({ kind: "message", pool: PLAN_POOL, from: WORKER, to: PLANNED, text: "two" });
  expect(handled).toEqual([["orchestrator", "one"], ["plan", "two"]]);
  expect(arrived.map(({ text }) => text)).toEqual(["one", "two"]);

  failingKind = "plan";
  await expectError(pendingMessages(PLANNED), "failed");
  expect(await pendingTexts(WORKER)).toEqual(["one"]);
  // A session's seats are those of all kinds: one that cannot tell its own makes the whole call fail.
  expect((await callPoolTool(WORKER_SESSION, { action: "list" })).isError).toBe(true);
});

test("messages of a pool of no known kind stay undelivered", async () => {
  const lost: PostAddress = "post:coder/t1";
  await postMessage({ kind: "message", pool: "coder/t1", from: BOSS, to: lost, text: "wait" });
  await expectError(pendingMessages(lost), "failed");
  expect(await pendingPosts()).toEqual([lost]);
});

test("a confirmed message is no longer pending; an unknown id fails with a FactoryError", async () => {
  const { id } = await postMessage({ kind: "message", pool: POOL, from: BOSS, to: WORKER, text: "one" });
  await expectError(confirmMessages(WORKER, [crypto.randomUUID() as string as MessageId]), "failed");
  await confirmMessages(WORKER, [id]);
  expect(await pendingMessages(WORKER)).toEqual([]);
});

test("a malformed message is invalid", async () => {
  await expectError(postMessage({ kind: "message", pool: POOL, from: BOSS, to: WORKER, text: "" }), "invalid");
});

test("an unreachable host fails with failed and never reads as an empty inbox", async () => {
  await host.close();
  await expectError(pendingMessages(WORKER), "failed");
  await serveControl(async () => null);
  await expectError(pendingMessages(WORKER), "failed");
});

test("a message reaches a thread of the tool server in its turn, and comes back once that has ended", async () => {
  const THREAD = "thread-reviewer" as SessionId;
  const pool = "wave/w1";
  let standing: Standing = { state: "member" };
  const pushed: { session: string; text: string }[] = [];
  const isPushed = Promise.withResolvers<void>();
  const engine = {
    capabilities: new Set(),
    injectContext: async (session: string, { text }: { text: string }) => {
      pushed.push({ session, text });
      isPushed.resolve();
      return { into: "held" };
    },
  } as unknown as Engine;
  await host.close();
  host = await openMessageHost({
    kinds: [{ name: "wave", seatsOf: async () => [], members: async () => [], standing: async (_pool, address) => (address === THREAD ? standing : { state: "member" }) }],
    engine,
    stateDir: toolServerPaths().dir,
  });
  pointClientAt(host);
  const server = await createToolServer({ name: "factory", engine, tools: [host.tool], messagePools: host.pools });
  try {
    await server.issue({ role: "reviewer", tools: [host.tool.name] }).bind(THREAD);
    const send = (text: string) => postMessage({ kind: "message", pool, from: WORKER, to: THREAD, text });
    await send("the name changed");
    await isPushed.promise;
    expect(pushed).toMatchObject([{ session: THREAD, text: expect.stringContaining("the name changed") }]);

    standing = { state: "ended", inCharge: null };
    const late = await send("too late");
    while ((await pendingMessages(WORKER)).length === 0) await Bun.sleep(5);
    expect((await pendingMessages(WORKER)).map(({ message }) => message)).toMatchObject([{ kind: "returned", original: late.id }]);
    expect(pushed).toHaveLength(1);
    const history = await messageHistory();
    expect(history).toMatchObject([
      { kind: "message", outcome: "delivered", settledAt: expect.any(String) },
      { id: late.id, outcome: "returned" },
      { kind: "returned", to: WORKER, outcome: null, settledAt: null },
    ]);
    expect(JSON.stringify(history)).not.toContain("too late");
  } finally {
    await server.close();
  }
});

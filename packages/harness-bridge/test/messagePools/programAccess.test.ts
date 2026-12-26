// What the owner's program does in its own pools (`post`, `openQuestions`, `pendingPosts`, `textOf`), on pools that no
// tool server serves.
import { Database } from "bun:sqlite";
import { afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import { randomUUID } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { SessionId } from "../../src/contract";
import {
  type Address,
  type MessageId,
  type MessagePools,
  type NewPoolMessage,
  openMessagePools,
  type PoolMessage,
  type PoolOwner,
  type PostAddress,
  poolToolListing,
} from "../../src/messagePools";
import type { ToolContext } from "../../src/tools/types";
import { FakeEngine } from "../support/fakeEngine";

const LEAD: PostAddress = "post:lead";
const BUILDER: PostAddress = "post:builder";
const GONE: PostAddress = "post:gone";
const HELPER = "helper-session" as SessionId;
const CREW = { name: "crew", purpose: "Builds the thing" };

let directory: string;
let statePath: string;
let pools: MessagePools;
let reactions: PoolMessage[];
let react: () => Promise<void>;
let errorLog: ReturnType<typeof spyOn>;

const owner: PoolOwner = {
  seatsOf: async () => [{ pool: CREW, address: BUILDER }],
  members: async () =>
    [LEAD, BUILDER].map((address) => ({ address, name: null, role: "works", isAboveViewer: address === LEAD })),
  standing: async (_pool, address) => (address === GONE ? { state: "ended", inCharge: LEAD } : { state: "member" }),
  onStored: async (message) => {
    reactions.push(message);
    await react();
  },
};

const openPools = () => openMessagePools({ owner, engine: new FakeEngine([]), statePath });

beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "pool-program-"));
  statePath = join(directory, "messages.sqlite");
  reactions = [];
  react = async () => {};
  errorLog = spyOn(console, "error").mockImplementation(() => {});
  pools = await openPools();
});

afterEach(async () => {
  await pools.close();
  errorLog.mockRestore();
  await rm(directory, { recursive: true, force: true });
});

const newId = () => randomUUID() as string as MessageId;

function message(more: { id?: MessageId; to?: Address; text?: string } = {}): NewPoolMessage {
  return { kind: "message", pool: "crew", from: BUILDER, to: LEAD, text: "done", ...more };
}

function question(more: { to?: Address } = {}): NewPoolMessage {
  return { kind: "question", pool: "crew", from: BUILDER, to: LEAD, text: "which?", default: null, ...more };
}

function answerTo(asked: PoolMessage, id?: MessageId): NewPoolMessage {
  return { kind: "answer", id, question: asked.id, pool: "crew", from: LEAD, to: BUILDER, text: "this" };
}

/** Bounded by the time limit of the test. */
async function pendingOnceAny(post: PostAddress): Promise<PoolMessage[]> {
  while (!(await pools.pendingPosts()).includes(post)) await Bun.sleep(1);
  return pools.pending(post);
}

test("a post with a known id stores nothing and answers the stored message, also after a restart", async () => {
  const id = newId();
  const first = await pools.post(message({ id }));
  await pools.confirm(LEAD, [id]);
  await pools.close();
  pools = await openPools();

  expect(first.id).toBe(id);
  expect(await pools.post(message({ id, text: "other" }))).toEqual(first);
  expect(await pools.pending(LEAD)).toEqual([]);
  expect(reactions).toEqual([first]);
});

test("posts of one id at the same time store one message and all wait for its reaction", async () => {
  const id = newId();
  const reaction = Promise.withResolvers<void>();
  react = () => reaction.promise;
  let endedCount = 0;
  const posts = [1, 2, 3].map(async () => {
    const stored = await pools.post(message({ id }));
    endedCount += 1;
    return stored;
  });
  await Bun.sleep(5);
  expect(endedCount).toBe(0);

  reaction.resolve();
  const [first, ...repeated] = await Promise.all(posts);

  expect(repeated).toEqual([first!, first!]);
  expect(await pools.pending(LEAD)).toEqual([first!]);
  expect(reactions).toHaveLength(1);
});

test("a repeated answer succeeds, a second answer is a conflict and stores nothing", async () => {
  const asked = await pools.post(question());
  const answer = answerTo(asked, newId());
  const stored = await pools.post(answer);

  expect(await pools.post(answer)).toEqual(stored);
  await expect(pools.post(answerTo(asked))).rejects.toMatchObject({ name: "EngineError", code: "conflict" });
  expect(await pools.pending(BUILDER)).toEqual([stored]);
});

test("of two answers at the same time one closes the question", async () => {
  const asked = await pools.post(question());

  const results = await Promise.allSettled([pools.post(answerTo(asked)), pools.post(answerTo(asked))]);

  expect(results.map(({ status }) => status)).toEqual(["fulfilled", "rejected"]);
  expect(await pools.pending(BUILDER)).toHaveLength(1);
});

test("openQuestions shows delivered questions until they are answered", async () => {
  const first = await pools.post(question());
  const second = await pools.post(question());
  await pools.confirm(LEAD, [first.id]);
  expect(await pools.openQuestions(LEAD)).toEqual([first, second] as never);

  await pools.post(answerTo(first));

  expect(await pools.openQuestions(LEAD)).toEqual([second] as never);
});

test("pendingPosts names posts with undelivered messages and no session", async () => {
  const { id } = await pools.post(message());
  await pools.post(message({ to: BUILDER }));
  await pools.post(message({ to: HELPER }));
  expect((await pools.pendingPosts()).sort()).toEqual([BUILDER, LEAD]);

  await pools.confirm(LEAD, [id]);

  expect(await pools.pendingPosts()).toEqual([BUILDER]);
});

test("a question to an ended recipient comes back and is closed", async () => {
  const asked = await pools.post(question({ to: GONE }));

  const [returned] = await pendingOnceAny(BUILDER);

  expect(returned).toMatchObject({ kind: "returned", original: asked.id, from: GONE, inCharge: LEAD });
  expect(await pools.openQuestions(GONE)).toEqual([]);
  expect(await pools.pendingPosts()).toEqual([BUILDER]);
  expect(reactions.map(({ id }) => id)).toEqual([asked.id, returned!.id]);
});

test("textOf names the pools' tool and needs it to be made", async () => {
  const asked = await pools.post(question());
  await expect(pools.textOf(asked)).rejects.toMatchObject({ code: "invalid_input" });

  const tool = pools.tool({ name: "crew_messages" });

  const { text, summary } = await pools.textOf(asked);
  expect(text).toContain(`crew_messages({action: "reply", messageId: "${asked.id}"`);
  expect(summary).not.toContain("\n");
  expect(tool).toMatchObject(poolToolListing("crew_messages"));
});

test("the tool called directly answers what the program posted", async () => {
  const tool = pools.tool({ name: "crew_messages" });
  const asked = await pools.post({ ...question({ to: BUILDER }), from: LEAD });

  const context = { session: HELPER, signal: new AbortController().signal } as ToolContext;
  const result = await tool.call({ action: "reply", messageId: asked.id, message: "this" }, context);

  expect(result.isError).toBeUndefined();
  expect(await pools.pending(LEAD)).toMatchObject([{ kind: "answer", question: asked.id }]);
});

test.each([
  ["an id that is no UUID", { id: "one" }],
  ["the kind returned", { kind: "returned" }],
  ["no text", { text: "" }],
  ["no recipient", { to: undefined }],
  ["a question without a default field", { kind: "question" }],
  ["data that is no JSON", { data: 1n }],
])("%s is refused and nothing is stored", async (_case, malformed) => {
  await expect(pools.post({ ...message(), ...malformed } as never)).rejects.toMatchObject({ code: "invalid_input" });
  expect(await pools.pendingPosts()).toEqual([]);
});

test("a post the store cannot write is unavailable and keeps its question open", async () => {
  const asked = await pools.post(question());
  await pools.close();
  const refusal = "CREATE TRIGGER refuse BEFORE INSERT ON messages BEGIN SELECT RAISE(ABORT, 'disk full'); END";
  const database = new Database(statePath);
  database.run(refusal);
  database.close();
  pools = await openPools();

  await expect(pools.post(answerTo(asked))).rejects.toMatchObject({ name: "EngineError", code: "unavailable" });

  expect(await pools.openQuestions(LEAD)).toEqual([asked] as never);
});

test("taking and confirming a post's messages are unavailable while the store cannot be written", async () => {
  await pools.close();
  const database = new Database(statePath);
  for (const change of ["UPDATE", "DELETE"]) {
    database.run(`CREATE TRIGGER refuse_${change} BEFORE ${change} ON messages BEGIN SELECT RAISE(ABORT, 'disk full'); END`);
  }
  database.close();
  pools = await openPools();
  const taken = await pools.post(message());
  await pools.post(message({ to: GONE }));

  const unavailable = { name: "EngineError", code: "unavailable" };
  await expect(pools.confirm(LEAD, [taken.id])).rejects.toMatchObject(unavailable);
  await expect(pools.pending(GONE)).rejects.toMatchObject(unavailable);
});

test("closed pools are unavailable", async () => {
  await pools.close();

  await expect(pools.post(message())).rejects.toMatchObject({ code: "unavailable" });
  await expect(pools.openQuestions(LEAD)).rejects.toMatchObject({ code: "unavailable" });
  await expect(pools.pendingPosts()).rejects.toMatchObject({ code: "unavailable" });
});

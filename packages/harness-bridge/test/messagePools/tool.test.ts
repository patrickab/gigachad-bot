import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Json, SessionId } from "../../src/contract";
import { agentText } from "../../src/messagePools/agentText";
import { createDelivery } from "../../src/messagePools/delivery";
import { type MessageStore, openMessageStore } from "../../src/messagePools/store";
import { createPoolTool } from "../../src/messagePools/tool";
import type { Address, PoolMember, PoolMessage, PoolOwner, Seat } from "../../src/messagePools/types";
import type { ToolContext, ToolResult } from "../../src/tools/types";
import { FakeEngine } from "../support/fakeEngine";

const LEAD: Address = "post:lead";
const BUILDER: Address = "post:task-1";
const TESTER: Address = "post:task-10";
const HELPER = "helper-session" as SessionId;

const CREW = { name: "crew", purpose: "Builds the thing" };
const CLUB = { name: "club", purpose: "Talks about the thing" };

function member(address: Address, name: string | null, more: Partial<PoolMember> = {}): PoolMember {
  return { address, name, role: `role of ${address}`, isAboveViewer: false, ...more };
}

let directory: string;
let store: MessageStore;
let seats: Map<string, Seat[]>;
let pools: Map<string, PoolMember[]>;
let ended: Map<Address, Address | null>;

const owner: PoolOwner = {
  seatsOf: async (session) => seats.get(session) ?? [],
  members: async (pool) => pools.get(pool) ?? [],
  standing: async (pool, address) => {
    const inCharge = ended.get(address);
    if (inCharge !== undefined) return { state: "ended", inCharge };
    const isMember = pools.get(pool)?.some((one) => one.address === address);
    return { state: isMember ? "member" : "unknown" };
  },
};

beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "pool-tool-"));
  store = await openMessageStore(join(directory, "messages.sqlite"));
  pools = new Map([
    [
      "crew",
      [
        member(LEAD, "Lead", { isAboveViewer: true }),
        member(BUILDER, "Builder", { detail: "folder /work/api" }),
        member(TESTER, "Tester"),
        member(HELPER, null),
      ],
    ],
    ["club", [member(BUILDER, "Builder"), member("post:chair", "Chair")]],
  ]);
  seats = new Map([
    ["lead", [{ pool: CREW, address: LEAD }]],
    ["builder", [{ pool: CREW, address: BUILDER }]],
    ["tester", [{ pool: CREW, address: TESTER }]],
    [HELPER, [{ pool: CREW, address: HELPER }]],
    [
      "both",
      [
        { pool: CREW, address: "post:both" },
        { pool: CLUB, address: "post:both" },
      ],
    ],
  ]);
  ended = new Map();
});

afterEach(async () => {
  store.close();
  await rm(directory, { recursive: true, force: true });
});

async function call(session: string, input: { [key: string]: Json }): Promise<ToolResult> {
  const tool = createPoolTool({ name: "pool", textOf: (message) => agentText(message, { toolName: "pool", owner }), owner, store, post: async (draft) => store.append(draft).message });
  return tool.call(input, { session: session as SessionId } as ToolContext);
}

/** The newest message in the inbox of `address`. */
function lastTo(address: Address): PoolMessage {
  return store.undelivered(address).at(-1)!;
}

async function ask(session: string, to: string): Promise<PoolMessage> {
  const result = await call(session, { action: "ask", to, message: "which?", default: "the first" });
  expect(result.isError).toBeUndefined();
  return lastTo(to as Address);
}

test.each([
  ["an address", "post:task-1", BUILDER],
  ["a name in any case", "tester", TESTER],
  ["an address prefix", "helper", HELPER],
])("a recipient named by %s gets the message", async (_, to, address) => {
  await call("lead", { action: "send", to, message: "go" });
  expect(lastTo(address)).toMatchObject({ kind: "message", pool: "crew", from: LEAD, text: "go" });
});

test("a message the closing pools had stored is not to be sent again", async () => {
  const delivery = createDelivery({ owner, engine: new FakeEngine([]), store, agentText: async () => ({ text: "", summary: "" }) });
  const tool = createPoolTool({
    textOf: (message) => agentText(message, { toolName: "pool", owner }),
    name: "pool",
    owner,
    store,
    post: (draft) => {
      const posted = delivery.post(draft);
      void delivery.close();
      return posted;
    },
  });

  const result = await tool.call({ action: "send", to: "tester", message: "go" }, { session: "lead" as SessionId } as ToolContext);

  expect(result.isError).toBe(true);
  expect(result.text).not.toContain("Try it again");
  expect(store.undelivered(TESTER)).toHaveLength(1);
});

test("`to` decides between several pools, and `pool` where it cannot", async () => {
  await call("both", { action: "send", to: "Chair", message: "hello" });
  expect(lastTo("post:chair").pool).toBe("club");

  const undecided = await call("both", { action: "send", to: "Builder", message: "hello" });
  expect(undecided.isError).toBe(true);
  expect(store.undelivered(BUILDER)).toEqual([]);

  await call("both", { action: "send", to: "Builder", message: "hello", pool: "club" });
  expect(lastTo(BUILDER).pool).toBe("club");
});

test.each([
  ["a caller without a seat", "stranger", { action: "send", to: "Lead", message: "x" }],
  ["a pool without a seat", "lead", { action: "send", to: "Chair", message: "x", pool: "club" }],
  ["itself", "lead", { action: "send", to: "post:lead", message: "x" }],
  ["no member", "lead", { action: "send", to: "nobody", message: "x" }],
  ["several members by prefix", "lead", { action: "send", to: "post:task", message: "x" }],
  ["a question between equals without a default", "builder", { action: "ask", to: "Tester", message: "x" }],
])("refuses %s and stores nothing", async (_, session, input) => {
  expect((await call(session, input)).isError).toBe(true);
  expect(store.addressesWithUndelivered()).toEqual([]);
});

test.each([
  ["someone in charge", LEAD, LEAD as string],
  ["nobody in charge", null, "nobody"],
])("an ended address is refused and names %s, not a member it is the prefix of", async (_, inCharge, named) => {
  pools.set("crew", pools.get("crew")!.filter((one) => one.address !== BUILDER));
  ended.set(BUILDER, inCharge);

  const result = await call(HELPER, { action: "send", to: BUILDER, message: "x" });

  expect(result.isError).toBe(true);
  expect(result.text).toContain(named);
  expect(store.addressesWithUndelivered()).toEqual([]);
});

test("a question to a member above needs no default", async () => {
  await call("builder", { action: "ask", to: "Lead", message: "which?" });
  expect(lastTo(LEAD)).toMatchObject({ kind: "question", default: null });
});

test("a sender passed as input has no effect", async () => {
  await call("builder", { action: "send", to: "Lead", message: "x", from: TESTER, session: "tester" });
  expect(lastTo(LEAD).from).toBe(BUILDER);
});

test("reply answers the one open question and closes it", async () => {
  const question = await ask("lead", BUILDER);

  await call("builder", { action: "reply", message: "that one" });

  expect(lastTo(LEAD)).toMatchObject({ kind: "answer", question: question.id, from: BUILDER, text: "that one" });
  expect((await call("builder", { action: "reply", messageId: question.id, message: "again" })).isError).toBe(true);
});

test("reply with several open questions names their ids and takes the asker to choose", async () => {
  const fromLead = await ask("lead", BUILDER);
  const fromTester = await ask("tester", BUILDER);

  const refused = await call("builder", { action: "reply", message: "that one" });
  expect(refused.isError).toBe(true);
  expect(refused.text).toContain(fromLead.id);
  expect(refused.text).toContain(fromTester.id);

  await call("builder", { action: "reply", to: "post:task-10", message: "that one" });
  expect(store.openQuestions(BUILDER).map((question) => question.id)).toEqual([fromLead.id]);
});

test("reply without an open question is refused", async () => {
  expect((await call("builder", { action: "reply", message: "that one" })).isError).toBe(true);
});

test("a successor of a post answers what its predecessor left open", async () => {
  const question = await ask("lead", BUILDER);
  seats.set("successor", seats.get("builder")!);
  seats.delete("builder");

  await call("successor", { action: "reply", messageId: question.id, message: "that one" });

  expect(lastTo(LEAD)).toMatchObject({ kind: "answer", question: question.id });
});

test("an answer to an ended asker is refused and leaves the question open", async () => {
  const question = await ask("tester", BUILDER);
  ended.set(TESTER, LEAD);

  const result = await call("builder", { action: "reply", message: "that one" });

  expect(result.isError).toBe(true);
  expect(store.openQuestions(BUILDER).map((open) => open.id)).toEqual([question.id]);
});

test("read shows a message to the caller and to nobody else", async () => {
  await call("lead", { action: "send", to: "Builder", message: "secret plan" });
  const { id } = lastTo(BUILDER);

  expect((await call("builder", { action: "read", messageId: id })).text).toContain("secret plan");
  const refused = await call("tester", { action: "read", messageId: id });
  expect(refused.isError).toBe(true);
  expect(refused.text).not.toContain("secret plan");
});

test("list shows at most 30 members and how many are left out", async () => {
  pools.set(
    "crew",
    Array.from({ length: 34 }, (_, index) => member(`post:member-${index}`, `Member ${index}`)),
  );

  const { text } = await call("lead", { action: "list" });

  expect(text.match(/^• /gm)).toHaveLength(30);
  expect(text).toContain("4 more");
});

test("list only counts a pool where nobody but the caller is listed", async () => {
  pools.set("club", [member("post:both", "Both"), member("post:chair", "Chair", { isListedOnQueryOnly: true })]);
  const { text } = await call("both", { action: "list" });
  expect(text).toContain('Pool "crew"');
  expect(text).not.toContain('Pool "club"');
  expect(text).toContain("nobody but you is listed there: 1");
  expect((await call("both", { action: "list", query: "chair" })).text).toContain("post:chair");
});

test("a query shows only the pools with a match", async () => {
  const oneMatch = (await call("both", { action: "list", query: "chair" })).text;
  expect(oneMatch).toContain('Pool "club"');
  expect(oneMatch).not.toContain('Pool "crew"');
  const noMatch = (await call("both", { action: "list", query: "nobody" })).text;
  expect(noMatch).toContain("No member matches");
  expect(noMatch).not.toContain("Pool ");
});

test("a member listed on query only is found by a query and can be reached", async () => {
  pools.get("crew")!.push(member("post:archive", "Archive", { isListedOnQueryOnly: true }));

  expect((await call("lead", { action: "list" })).text).not.toContain("post:archive");
  expect((await call("lead", { action: "list", query: "ARCH" })).text).toContain("post:archive");
  expect((await call("lead", { action: "send", to: "Archive", message: "x" })).isError).toBeUndefined();
});

test("a query searches the detail too", async () => {
  const { text } = await call("lead", { action: "list", query: "/work/API" });
  expect(text).toContain(BUILDER);
  expect(text).not.toContain(TESTER);
});

test("a message is read whole, with its data and how to answer, under a one-line summary", async () => {
  const longText = `first line\n${"long ".repeat(400)}\nlast line`;
  await call("lead", { action: "ask", to: "Builder", message: longText, default: "wait", data: { retries: 3 } });
  const question = lastTo(BUILDER);

  const { text, summary } = await agentText(question, { toolName: "pool", owner });

  expect(text).toContain(longText);
  expect(text).toContain('"retries": 3');
  expect(text).toContain(`Lead (${LEAD})`);
  expect(text).toContain(`messageId: "${question.id}"`);
  expect(summary).not.toContain("\n");
  expect(summary.length).toBeLessThanOrEqual(500);
});

test("an owner that rejects leaves the sender named by its address", async () => {
  await call("lead", { action: "send", to: "Builder", message: "go" });
  const rejecting: PoolOwner = { ...owner, members: () => Promise.reject(new Error("owner is down")) };

  const { text } = await agentText(lastTo(BUILDER), { toolName: "pool", owner: rejecting });

  expect(text).toContain(LEAD);
  expect(text).toContain("go");
});

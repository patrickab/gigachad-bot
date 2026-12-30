import { describe, expect, test } from "bun:test";
import type { Address, MessageId, PoolMessage } from "harness-bridge/message-pools";
import type { DecisionAsk } from "../answers.ts";
import { answeringCall, messageData, parsePool, parsePost, type PoolRef, poolName, postAddress, type PostRef } from "./messages.ts";

const REPO = "/home/me/git/my repo";
const ENCODED_REPO = "%2Fhome%2Fme%2Fgit%2Fmy%20repo";

describe("pool names", () => {
  test.each<[string, PoolRef]>([
    [`repository/${ENCODED_REPO}`, { kind: "repository", repo: REPO }],
    ["plan/p1", { kind: "plan", plan: "p1" }],
    ["orchestrator/w1", { kind: "orchestrator", wave: "w1" }],
    ["coder/w1/api", { kind: "coder", wave: "w1", key: "api" }],
    ["coder/t1", { kind: "coder", task: "t1" }],
  ])("%s", (name, pool) => {
    expect(poolName(pool)).toBe(name);
    expect(parsePool(name)).toEqual(pool);
  });

  test.each(["", "plan", "plan/", "plan/p1/x", "scout/s1", "coder/w1/", "coder/w1/api/x", "repository/%", "repository//repo"])("unknown %p", (name) => {
    expect(parsePool(name)).toBeNull();
  });
});

describe("post addresses", () => {
  test.each<[string, PostRef]>([
    ["post:orchestrator/w1", { role: "orchestrator", wave: "w1" }],
    ["post:coder/w1/api", { role: "coder", wave: "w1", key: "api" }],
    ["post:coder/t1", { role: "coder", task: "t1" }],
    ["post:supervisor/session/s1", { role: "supervisor", session: "s1" }],
    ["post:supervisor/orchestrator/w1", { role: "supervisor", pool: "orchestrator/w1" }],
    ["post:supervisor/coder/w1/api", { role: "supervisor", pool: "coder/w1/api" }],
    ["post:supervisor/coder/t1", { role: "supervisor", pool: "coder/t1" }],
  ])("%s", (address, post) => {
    expect(postAddress(post)).toBe(address as ReturnType<typeof postAddress>);
    expect(parsePost(address)).toEqual(post);
  });

  test("the address of the former planner in a stored message still parses", () => {
    expect(parsePost(`post:planner/${ENCODED_REPO}`)).toEqual({ role: "planner", repo: REPO });
  });

  test.each([
    "s1",
    "coder/t1",
    "post:",
    "post:planner",
    "post:scout/s1",
    "post:orchestrator/w1/x",
    "post:supervisor/session/",
    "post:supervisor/plan/p1",
    "post:supervisor/repository/repo",
  ])("unknown %p", (address) => {
    expect(parsePost(address)).toBeNull();
  });
});

const ASK: DecisionAsk = {
  question: "Which store?",
  problem: "Two fit",
  implications: "Hard to undo",
  options: [
    { label: "file", implications: "simple", recommended: true },
    { label: "database", implications: "queries" },
  ],
};

describe("message data", () => {
  test("keeps a valid ask and author", () => {
    expect(messageData({ data: { ask: ASK, author: "owner" } })).toEqual({ ask: ASK, author: "owner" });
  });

  test.each<[string, PoolMessage["data"]]>([
    ["no data", undefined],
    ["data that is no object", "owner"],
    ["an ask that is no object", { ask: "Which store?" }],
    ["a free-text ask", { ask: { question: "Which store?" } }],
    ["an ask with one option", { ask: { ...ASK, options: ASK.options.slice(0, 1) } }],
    ["an ask with a mistyped field", { ask: { ...ASK, problem: 1 } }],
    ["an unknown author", { author: "coder" }],
  ])("leaves out %s", (_case, data) => {
    expect(messageData({ data })).toEqual({});
  });
});

describe("the call that answers a question to a supervisor", () => {
  const supervisorOf = (pool: string) => postAddress({ role: "supervisor", pool });
  const question = (from: Address, to: Address): PoolMessage => ({ kind: "question", id: "q1" as MessageId, pool: "p", from, to, at: "2026-01-01T00:00:00Z", text: "which?", default: null });
  const orchestrator = postAddress({ role: "orchestrator", wave: "w1" });

  test.each<[string, PoolMessage, string | undefined]>([
    ["an orchestrator's", question(orchestrator, supervisorOf("orchestrator/w1")), 'factory({action: "waves.message", id: "w1", question: "q1", text: "..."})'],
    ["a wave's coder's", question(postAddress({ role: "coder", wave: "w1", key: "api" }), supervisorOf("coder/w1/api")), 'factory({action: "tasks.message", wave: "w1", key: "api", question: "q1", text: "..."})'],
    ["a lone coder's", question(postAddress({ role: "coder", task: "t1" }), supervisorOf("coder/t1")), 'factory({action: "tasks.message", id: "t1", question: "q1", text: "..."})'],
    ["an architect's", question("a-thread" as Address, supervisorOf("architect/store")), undefined],
    ["one to an orchestrator", question(postAddress({ role: "coder", wave: "w1", key: "api" }), orchestrator), undefined],
  ])("%s", (_case, asked, expected) => {
    expect(answeringCall(asked)).toBe(expected);
  });
});

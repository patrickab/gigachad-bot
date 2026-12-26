import { describe, expect, test } from "bun:test";
import type { MessageId, PoolMessage } from "harness-bridge/message-pools";
import type { DecisionAsk } from "../answers.ts";
import { isWaking, messageData, parsePool, parsePost, type PoolRef, poolName, postAddress, type PostRef } from "./messages.ts";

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
    [`post:planner/${ENCODED_REPO}`, { role: "planner", repo: REPO }],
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

describe("waking an orchestrator", () => {
  const id = (value: string) => value as MessageId;
  const envelope = { id: id("m1"), pool: "orchestrator/w1", from: "post:supervisor/orchestrator/w1", to: "post:orchestrator/w1", at: "2026-01-01T00:00:00Z", text: "hello" } as const;
  const returned = { ...envelope, kind: "returned", inCharge: null } as const;
  const isOwnQuestion = (original: MessageId) => original === id("own-question");

  test.each<[string, PoolMessage, boolean]>([
    ["a question", { ...envelope, kind: "question", default: null }, true],
    ["an answer", { ...envelope, kind: "answer", question: id("q1") }, true],
    ["a returned question", { ...returned, original: id("own-question") }, true],
    ["a returned message", { ...returned, original: id("own-message") }, false],
    ["the owner's message", { ...envelope, kind: "message", data: { author: "owner" } }, true],
    ["the supervisor's message", { ...envelope, kind: "message", data: { author: "supervisor" } }, false],
    ["another agent's message", { ...envelope, kind: "message" }, false],
  ])("%s", (_case, message, isExpectedToWake) => {
    expect(isWaking(message, isOwnQuestion)).toBe(isExpectedToWake);
  });
});

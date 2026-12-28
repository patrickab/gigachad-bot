/** `takesUp`: which waiting pool message starts a run of a resting task, by the task's state (contract coder-build). */
import { expect, test } from "bun:test";
import type { MessageId, PoolMessage } from "harness-bridge/message-pools";
import { takesUp } from "./coder-messages.ts";

const OPEN_QUESTION = "open-question" as MessageId;
const OTHER_QUESTION = "other-question" as MessageId;

const common = { id: "m1" as MessageId, pool: "coder/t1", from: "post:supervisor/coder/t1", to: "post:coder/t1", at: "2026-01-01T00:00:00.000Z", text: "text" } as const;
const MESSAGES = {
  question: { ...common, kind: "question", default: "guess" },
  plain: { ...common, kind: "message" },
  authored: { ...common, kind: "message", data: { author: "owner" } },
  answer: { ...common, kind: "answer", question: OPEN_QUESTION },
  foreignAnswer: { ...common, kind: "answer", question: OTHER_QUESTION },
  authoredForeignAnswer: { ...common, kind: "answer", question: OTHER_QUESTION, data: { author: "supervisor" } },
  returned: { ...common, kind: "returned", original: OPEN_QUESTION, inCharge: null },
  foreignReturned: { ...common, kind: "returned", original: OTHER_QUESTION, inCharge: null },
} satisfies Record<string, PoolMessage>;

type MessageName = keyof typeof MESSAGES;
const ALL = Object.keys(MESSAGES) as MessageName[];
const ALL_BUT_RETURNED = ALL.filter((name) => MESSAGES[name].kind !== "returned");

const BEFORE_MESSAGES = "2025-12-31T23:59:59.999Z";
const inWave = { stateAt: BEFORE_MESSAGES, isWaveTask: true };
const alone = { stateAt: BEFORE_MESSAGES, isWaveTask: false };

test.each<[string, Parameters<typeof takesUp>[0], MessageName[]]>([
  ["waiting for the answer to a pool question", { state: "waiting_answer", questionMessage: OPEN_QUESTION, ...inWave }, ["authored", "answer", "authoredForeignAnswer", "returned"]],
  ["waiting for the answer to a question from before the pools", { state: "waiting_answer", ...inWave }, ALL],
  ["blocked", { state: "blocked", ...inWave }, ALL_BUT_RETURNED],
  ["waiting for its review", { state: "reviewing", ...inWave }, ALL_BUT_RETURNED],
  ["cancelled", { state: "cancelled", ...inWave }, ALL_BUT_RETURNED],
  ["cancelled after the messages", { ...inWave, state: "cancelled", stateAt: common.at }, []],
  ["interrupted", { state: "running", ...inWave }, ALL_BUT_RETURNED],
  ["done, outside a wave", { state: "done", ...alone }, ALL_BUT_RETURNED],
  ["done, in a wave", { state: "done", ...inWave }, []],
  ["merging", { state: "merging", ...alone }, []],
  ["not started", { state: null, ...inWave }, []],
])("a task %s is taken up by exactly its messages", (_, task, expected) => {
  expect(ALL.filter((name) => takesUp(task, MESSAGES[name]))).toEqual(expected);
});

test("a message of another agent of the wave takes up no task", () => {
  const fromWave = ALL.map((name) => ({ ...MESSAGES[name], pool: "wave/w1" }) as PoolMessage);
  const states = ["waiting_answer", "blocked", "reviewing", "running"] as const;
  expect(states.flatMap((state) => fromWave.filter((message) => takesUp({ state, ...inWave }, message)))).toEqual([]);
});

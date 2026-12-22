import { describe, expect, test } from "bun:test";
import { topicText, treeText, writeResultLine, type WriteOutcome } from "./lines.ts";
import type { Topic, TopicNode } from "./topics.ts";

const node = (path: string, descriptor: string, factCount: number, children: TopicNode[] = [], pinned = false): TopicNode => ({
  path,
  descriptor,
  factCount,
  pinned,
  children,
});

const tree: TopicNode[] = [
  node("inbox", "Facts without a topic yet", 2),
  node("work", "Work at ACME", 0, [
    node("work/people", "Colleagues", 1, [node("work/people/anna", "Anna, platform lead", 3)], true),
    node("work/tools", "Tools in use", 4),
  ]),
];

const fact = (id: string, text: string) => ({ id, text, at: "2025-01-01T00:00:00.000Z", by: "agent", why: "user asked" });

describe("treeText", () => {
  test.each([
    {
      name: "a tree with nesting, counts and a pinned topic",
      nodes: tree,
      under: undefined,
      text: [
        "- inbox — Facts without a topic yet (2)",
        "- work — Work at ACME (0)",
        "  - people — Colleagues (1, pinned)",
        "    - anna — Anna, platform lead (3)",
        "  - tools — Tools in use (4)",
      ].join("\n"),
    },
    {
      name: "narrowed: ancestors kept, indents kept",
      nodes: tree,
      under: "work/people",
      text: ["- work — Work at ACME (0)", "  - people — Colleagues (1, pinned)", "    - anna — Anna, platform lead (3)"].join("\n"),
    },
    { name: "an empty tree", nodes: [], under: undefined, text: "no topics" },
  ])("$name", ({ nodes, under, text }) => {
    expect(treeText(nodes, under)).toBe(text);
  });
});

describe("topicText", () => {
  test.each([
    {
      name: "a multi-line fact",
      topic: { path: "work/people/anna", descriptor: "Anna, platform lead", pinned: false, facts: [fact("fact-1", "Anna leads the platform team"), fact("fact-4", "Prefers written proposals\nbefore a meeting")] },
      text: [
        "- work/people/anna — Anna, platform lead (2)",
        "  - fact-1 — Anna leads the platform team",
        "  - fact-4 — Prefers written proposals",
        "    before a meeting",
      ].join("\n"),
    },
    {
      name: "no fact, pinned",
      topic: { path: "work/people", descriptor: "Colleagues", pinned: true, facts: [] },
      text: "- work/people — Colleagues (0, pinned)",
    },
  ] satisfies { name: string; topic: Topic; text: string }[])("$name", ({ topic, text }) => {
    expect(topicText(topic)).toBe(text);
  });
});

describe("writeResultLine", () => {
  test.each([
    { outcome: { op: "add", topic: "work/people/anna", result: { ok: true, id: "fact-4" } }, line: "ok add work/people/anna fact-4" },
    { outcome: { op: "create_topic", topic: "work/people", result: { ok: true } }, line: "ok create_topic work/people" },
    { outcome: { op: "update", topic: "work", id: "fact-1", result: { ok: true } }, line: "ok update work fact-1" },
    {
      outcome: { op: "move", topic: "inbox", id: "fact-2", to: "work/people/anna", result: { ok: true, id: "fact-5" } },
      line: "ok move inbox fact-2 to work/people/anna fact-5",
    },
    { outcome: { op: "move", topic: "work/old", to: "archive/old", result: { ok: true } }, line: "ok move work/old to archive/old" },
    {
      outcome: { op: "remove", topic: "work", id: "fact-9", result: { ok: false, code: "not_found", message: "no fact fact-9; read the topic" } },
      line: "failed remove work fact-9: not_found: no fact fact-9; read the topic",
    },
    {
      outcome: { op: "add", topic: "work", result: { ok: false, code: "aborted", message: "another edit failed\nretry it" } },
      line: "failed add work: aborted: another edit failed retry it",
    },
  ] satisfies { outcome: WriteOutcome; line: string }[])("$line", ({ outcome, line }) => {
    expect(writeResultLine(outcome)).toBe(line);
  });
});

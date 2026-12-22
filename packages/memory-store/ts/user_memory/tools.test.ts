import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { editTopics } from "./edit.ts";
import { callUserMemoryTool, USER_MEMORY_TOOLS, type UserMemoryToolName } from "./tools.ts";
import { readTopic, topicTree, type TopicNode } from "./topics.ts";

let directory: string;
let root: string;
beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "user-memory-tools-test-"));
  root = join(directory, "root");
});
afterEach(async () => {
  await rm(directory, { recursive: true, force: true });
});

const call = (name: UserMemoryToolName, args: unknown) => callUserMemoryTool(name, args, { root, actor: "agent-7" });

async function createTopics(...topics: { topic: string; descriptor: string; pinned?: boolean }[]): Promise<void> {
  const results = await editTopics(topics.map((topic) => ({ op: "create", ...topic })), { root, actor: "user" });
  expect(results.every((result) => result.ok)).toBe(true);
}

/** Asserts the answer is one failed line. */
function expectOneFailedLine(answer: { text: string; isError: boolean }): void {
  expect(answer.isError).toBe(true);
  expect(answer.text).toStartWith("failed ");
  expect(answer.text).not.toContain("\n");
}

test("exactly the four tools, with the contract's descriptions and object schemas", () => {
  const descriptions = Object.fromEntries(USER_MEMORY_TOOLS.map((tool) => [tool.name, tool.description]));
  expect(descriptions).toEqual({
    memory_tree: "List the topics under a path, each with its description and fact count.",
    memory_read: "Read the facts of one or more topics.",
    memory_remember: "Save one fact to a topic, or to the inbox without one. Returns the topic's facts.",
    memory_edit: "Update, remove, move or describe facts and topics, all in one batch.",
  });
  expect(USER_MEMORY_TOOLS).toHaveLength(4);
  for (const tool of USER_MEMORY_TOOLS) expect(tool.inputSchema.type).toBe("object");
});

describe("memory_remember", () => {
  test("into a topic stores the fact with actor and why and answers the topic's facts", async () => {
    await createTopics({ topic: "work", descriptor: "Work at ACME" });
    await call("memory_remember", { fact: "Uses Bun", why: "user asked", topic: "work" });
    const answer = await call("memory_remember", { fact: "Ships on Fridays", why: "release planning", topic: "work" });

    expect(answer).toEqual({
      text: ["ok add work fact-2", "- work — Work at ACME (2)", "  - fact-1 — Uses Bun", "  - fact-2 — Ships on Fridays"].join("\n"),
      isError: false,
    });
    const stored = (await readTopic("work", { root })).facts[1];
    expect(stored).toMatchObject({ id: "fact-2", text: "Ships on Fridays", by: "agent-7", why: "release planning" });
  });

  test("without a topic lands in the inbox", async () => {
    const answer = await call("memory_remember", { fact: "Likes tea", why: "user asked" });

    expect(answer).toEqual({ text: "ok add inbox fact-1", isError: false });
    expect((await readTopic("inbox", { root })).facts.map((fact) => fact.text)).toEqual(["Likes tea"]);
  });

  test.each([
    { name: "an unknown topic", args: { fact: "Likes tea", why: "user asked", topic: "home" } },
    { name: "an empty fact", args: { fact: "", why: "user asked" } },
    { name: "a multi-line why", args: { fact: "Likes tea", why: "user\nasked" } },
    { name: "an unknown argument", args: { fact: "Likes tea", why: "user asked", source: "chat" } },
  ])("$name answers one failed line and stores nothing", async ({ args }) => {
    expectOneFailedLine(await call("memory_remember", args));
    expect(await topicTree(undefined, { root })).toEqual([]);
  });
});

describe("memory_read", () => {
  test("shows the asked topics in order and a failed line for an unknown one", async () => {
    await createTopics({ topic: "work", descriptor: "Work at ACME" }, { topic: "home", descriptor: "Home life", pinned: true });
    await call("memory_remember", { fact: "Uses Bun", why: "user asked", topic: "work" });

    const answer = await call("memory_read", { topics: ["work", "garden", "home"] });

    expect(answer.isError).toBe(true);
    const [work, factLine, garden, home] = answer.text.split("\n");
    expect([work, factLine, home]).toEqual(["- work — Work at ACME (1)", "  - fact-1 — Uses Bun", "- home — Home life (0, pinned)"]);
    expect(garden).toStartWith("failed memory_read garden: not_found: ");
  });
});

describe("memory_tree", () => {
  beforeEach(async () => {
    await createTopics(
      { topic: "home", descriptor: "Home life" },
      { topic: "work", descriptor: "Work at ACME" },
      { topic: "work/people", descriptor: "Colleagues" },
      { topic: "work/people/anna", descriptor: "Anna, platform lead" },
    );
  });

  test("whole", async () => {
    expect(await call("memory_tree", {})).toEqual({
      text: ["- home — Home life (0)", "- work — Work at ACME (0)", "  - people — Colleagues (0)", "    - anna — Anna, platform lead (0)"].join("\n"),
      isError: false,
    });
  });

  test("under a path, with its ancestors", async () => {
    expect(await call("memory_tree", { path: "work/people" })).toEqual({
      text: ["- work — Work at ACME (0)", "  - people — Colleagues (0)", "    - anna — Anna, platform lead (0)"].join("\n"),
      isError: false,
    });
  });

  test("under an unknown path answers one failed line", async () => {
    const answer = await call("memory_tree", { path: "garden" });
    expectOneFailedLine(answer);
    expect(answer.text).toStartWith("failed memory_tree: not_found: ");
  });
});

describe("memory_edit", () => {
  test("maps create_topic and add to edits and answers one line per op", async () => {
    const answer = await call("memory_edit", {
      ops: [
        { op: "create_topic", topic: "work", descriptor: "Work at ACME", pinned: true },
        { op: "add", topic: "work", text: "Uses Bun", why: "tooling questions" },
      ],
    });

    expect(answer).toEqual({ text: "ok create_topic work\nok add work fact-1", isError: false });
    expect(await readTopic("work", { root })).toMatchObject({
      descriptor: "Work at ACME",
      pinned: true,
      facts: [{ id: "fact-1", text: "Uses Bun", by: "agent-7", why: "tooling questions" }],
    });
  });

  test("answers isError when one op failed", async () => {
    const answer = await call("memory_edit", {
      ops: [
        { op: "create_topic", topic: "home", descriptor: "Home life" },
        { op: "add", topic: "garden", text: "Grows tomatoes", why: "user asked" },
      ],
    });

    expect(answer.isError).toBe(true);
    const [created, failed] = answer.text.split("\n");
    expect(created).toBe("ok create_topic home");
    expect(failed).toStartWith("failed add garden: not_found: ");
  });

  type TopicSnapshot = { descriptor: string; pinned: boolean; facts: string[] };

  /** Every topic of the store by path, with its descriptor, pinned flag and fact texts. */
  async function storeSnapshot(): Promise<Record<string, TopicSnapshot>> {
    const flatten = (nodes: TopicNode[]): TopicNode[] => nodes.flatMap((node) => [node, ...flatten(node.children)]);
    const topics = await Promise.all(flatten(await topicTree(undefined, { root })).map((node) => readTopic(node.path, { root })));
    return Object.fromEntries(
      topics.map((topic) => [topic.path, { descriptor: topic.descriptor, pinned: topic.pinned, facts: topic.facts.map((fact) => fact.text) }]),
    );
  }

  const work = (facts: string[]): TopicSnapshot => ({ descriptor: "Work at ACME", pinned: false, facts });
  const archive = (facts: string[]): TopicSnapshot => ({ descriptor: "Old things", pinned: false, facts });
  const BUN = "Uses Bun";
  const DEPLOYS = "Deploys on Tuesdays";
  type EditCase = { op: string; edit: Record<string, unknown>; store: Record<string, TopicSnapshot>; purgedText?: string };

  test.each<EditCase>([
    {
      op: "update",
      edit: { op: "update", topic: "work", id: "fact-1", text: "Uses Bun 1.2", why: "version matters", expect: BUN },
      store: { work: work(["Uses Bun 1.2", DEPLOYS]), archive: archive([]) },
    },
    {
      op: "remove",
      edit: { op: "remove", topic: "work", id: "fact-2", why: "no longer true" },
      store: { work: work([BUN]), archive: archive([]) },
    },
    {
      op: "purge",
      edit: { op: "purge", topic: "work", id: "fact-2", why: "user asked" },
      store: { work: work([BUN]), archive: archive([]) },
      purgedText: DEPLOYS,
    },
    {
      op: "move of a fact",
      edit: { op: "move", topic: "work", id: "fact-2", to: "archive", why: "old job" },
      store: { work: work([BUN]), archive: archive([DEPLOYS]) },
    },
    {
      op: "move of a topic",
      edit: { op: "move", topic: "work", to: "archive/work", why: "old job" },
      store: { archive: archive([]), "archive/work": work([BUN, DEPLOYS]) },
    },
    {
      op: "describe",
      edit: { op: "describe", topic: "work", descriptor: "Work at Initech", pinned: true },
      store: { work: { descriptor: "Work at Initech", pinned: true, facts: [BUN, DEPLOYS] }, archive: archive([]) },
    },
  ])("passes $op through to the store", async ({ edit, store, purgedText }) => {
    await createTopics({ topic: "work", descriptor: "Work at ACME" }, { topic: "archive", descriptor: "Old things" });
    await call("memory_edit", { ops: [BUN, DEPLOYS].map((text) => ({ op: "add", topic: "work", text, why: "setup" })) });

    const answer = await call("memory_edit", { ops: [edit] });

    expect(answer.isError).toBe(false);
    expect(await storeSnapshot()).toEqual(store);
    if (purgedText !== undefined) {
      expect(await readFile(join(root, "user", "work.jsonl"), "utf8")).not.toContain(purgedText);
    }
  });
});

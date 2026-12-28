import { afterEach, beforeEach, describe, expect, mock, test } from "bun:test";
import { cpSync } from "node:fs";
import * as fileSystem from "node:fs/promises";
import { chmod, mkdir, mkdtemp, readFile, readdir, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { editTopics } from "./edit.ts";
import { INBOX_DESCRIPTOR, readTopic, topicLog, topicTree, type EditResult, type TopicEdit, type TopicNode } from "./topics.ts";

const realFileSystem = { ...fileSystem };
let beforeFileChange: (() => void) | undefined;

function announced<Args extends unknown[], Result>(change: (...args: Args) => Result): (...args: Args) => Result {
  return (...args) => {
    beforeFileChange?.();
    return change(...args);
  };
}

mock.module("node:fs/promises", () => ({
  ...realFileSystem,
  chmod: announced(realFileSystem.chmod),
  link: announced(realFileSystem.link),
  mkdir: announced(realFileSystem.mkdir),
  rename: announced(realFileSystem.rename),
  rm: announced(realFileSystem.rm),
  writeFile: announced(realFileSystem.writeFile),
}));

let directory: string;
let root: string;
beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "user-memory-edit-test-"));
  root = join(directory, "root");
});
afterEach(async () => {
  beforeFileChange = undefined;
  await rm(directory, { recursive: true, force: true });
});

function edit(edits: unknown[], actor = "agent"): Promise<EditResult[]> {
  return editTopics(edits as TopicEdit[], { root, actor });
}

async function logLines(path: string): Promise<Record<string, unknown>[]> {
  const text = await readFile(join(root, "user", `${path}.jsonl`), "utf8");
  return text.trimEnd().split("\n").map((line) => JSON.parse(line));
}

async function exists(path: string): Promise<boolean> {
  return stat(path).then(() => true, () => false);
}

const codes = (results: EditResult[]): (string | null)[] => results.map((result) => (result.ok ? null : result.code));

describe("create and add", () => {
  test("write one line per change, with the actor as by and the why as reason", async () => {
    const results = await edit([
      { op: "create", topic: "work", descriptor: "Work at ACME" },
      { op: "create", topic: "work/people", descriptor: "Colleagues", pinned: true },
      { op: "add", topic: "work/people", text: "Anna leads\nthe platform team", why: "user asked" },
    ], "user");

    expect(results).toEqual([{ ok: true }, { ok: true }, { ok: true, id: "fact-1" }]);
    expect(await exists(join(root, "user", ".memory_store"))).toBe(true);
    expect(await logLines("work")).toMatchObject([{ seq: 1, by: "user", op: "event", data: { descriptor: "Work at ACME" } }]);
    expect(await logLines("work/people")).toMatchObject([
      { seq: 1, by: "user", op: "event", data: { descriptor: "Colleagues", pinned: true } },
      { seq: 2, by: "user", op: "add", id: "fact-1", data: { text: "Anna leads\nthe platform team" }, reason: "user asked" },
    ]);
  });

  test("a later call continues the topic's fact ids", async () => {
    await edit([{ op: "create", topic: "work", descriptor: "Work" }, { op: "add", topic: "work", text: "one", why: "w" }]);
    expect(await edit([{ op: "add", topic: "work", text: "two", why: "w" }])).toEqual([{ ok: true, id: "fact-2" }]);
    expect((await readTopic("work", { root })).facts.map((fact) => fact.text)).toEqual(["one", "two"]);
  });

  test("create fails with not_found without its parent, exists for an existing topic, invalid for a bad path or descriptor", async () => {
    await edit([{ op: "create", topic: "work", descriptor: "Work" }]);
    const cases: [unknown, string][] = [
      [{ op: "create", topic: "home/garden", descriptor: "Garden" }, "not_found"],
      [{ op: "create", topic: "work", descriptor: "Work again" }, "exists"],
      [{ op: "create", topic: "a//b", descriptor: "Bad" }, "invalid"],
      [{ op: "create", topic: "../outside", descriptor: "Bad" }, "invalid"],
      [{ op: "create", topic: "home", descriptor: "" }, "invalid"],
      [{ op: "create", topic: "home", descriptor: "two\nlines" }, "invalid"],
      [{ op: "create", topic: "home" }, "invalid"],
      [{ op: "create", topic: "home", descriptor: "Home", pinned: "yes" }, "invalid"],
    ];
    for (const [badEdit, code] of cases) expect(codes(await edit([badEdit]))).toEqual([code]);
    expect((await topicTree(undefined, { root })).map((node) => node.path)).toEqual(["work"]);
  });

  test("add fails with not_found for a missing topic and invalid for an empty text or a bad why", async () => {
    await edit([{ op: "create", topic: "work", descriptor: "Work" }]);
    const cases: [unknown, string][] = [
      [{ op: "add", topic: "home", text: "fact", why: "w" }, "not_found"],
      [{ op: "add", topic: "work", text: "", why: "w" }, "invalid"],
      [{ op: "add", topic: "work", text: "  ", why: "w" }, "invalid"],
      [{ op: "add", topic: "work", text: "fact", why: "" }, "invalid"],
      [{ op: "add", topic: "work", text: "fact", why: "two\nlines" }, "invalid"],
      [{ op: "add", topic: "work", text: "fact" }, "invalid"],
    ];
    for (const [badEdit, code] of cases) expect(codes(await edit([badEdit]))).toEqual([code]);
    expect((await readTopic("work", { root })).facts).toEqual([]);
  });

  test("an add into a missing inbox creates it", async () => {
    expect(await edit([{ op: "add", topic: "inbox", text: "likes tea", why: "user asked" }])).toEqual([{ ok: true, id: "fact-1" }]);
    const inbox = await readTopic("inbox", { root });
    expect(inbox).toMatchObject({ descriptor: INBOX_DESCRIPTOR, pinned: false, facts: [{ id: "fact-1", text: "likes tea", by: "agent", why: "user asked" }] });
  });

  test("an edit that is no object and an unknown op are invalid", async () => {
    await edit([{ op: "create", topic: "work", descriptor: "Work" }]);
    const results = await edit(["create", { op: "rename", topic: "work" }]);
    expect(codes(results)).toEqual(["invalid", "invalid"]);
  });
});

describe("groups", () => {
  test("a group with one failing edit writes nothing and reports the cause and aborted, another topic's edits apply", async () => {
    const results = await edit([
      { op: "create", topic: "work", descriptor: "Work" },
      { op: "create", topic: "home", descriptor: "Home" },
      { op: "add", topic: "work", text: "kept back", why: "w" },
      { op: "add", topic: "home", text: "has a garden", why: "w" },
      { op: "add", topic: "work", text: "", why: "w" },
    ]);

    expect(codes(results)).toEqual(["aborted", null, "aborted", null, "invalid"]);
    expect(results[3]).toEqual({ ok: true, id: "fact-1" });
    expect(await exists(join(root, "user", "work.jsonl"))).toBe(false);
    expect((await readTopic("home", { root })).facts.map((fact) => fact.text)).toEqual(["has a garden"]);
  });

  test("an edit that needs what an aborted group would have made fails with its own cause and aborts its group", async () => {
    const results = await edit([
      { op: "create", topic: "work", descriptor: "Work" },
      { op: "create", topic: "work/people", descriptor: "Colleagues" },
      { op: "add", topic: "work/people", text: "Anna", why: "w" },
      { op: "add", topic: "work", text: "fact", why: "" },
    ]);

    expect(codes(results)).toEqual(["aborted", "not_found", "aborted", "invalid"]);
    expect(await topicTree(undefined, { root })).toEqual([]);
  });

  test("a group mixing update, purge and a failing edit writes nothing", async () => {
    await seed();
    const before = await readFile(join(root, "user", "work.jsonl"), "utf8");
    const results = await edit([
      { op: "update", topic: "work", id: "fact-1", text: "changed", why: "w" },
      { op: "purge", topic: "work", id: "fact-2", why: "secret" },
      { op: "remove", topic: "work", id: "fact-9", why: "w" },
    ]);

    expect(codes(results)).toEqual(["aborted", "aborted", "not_found"]);
    expect(await readFile(join(root, "user", "work.jsonl"), "utf8")).toBe(before);
  });

  test("create b then a move into b works in one call", async () => {
    await seed();
    const results = await edit([
      { op: "create", topic: "archive", descriptor: "Old things" },
      { op: "move", topic: "work", id: "fact-1", to: "archive", why: "done" },
      { op: "move", topic: "home", to: "archive/home", why: "moved out" },
    ]);

    expect(results).toEqual([{ ok: true }, { ok: true, id: "fact-1" }, { ok: true }]);
    expect(await facts("archive")).toEqual(["Anna leads the platform team"]);
    expect(await facts("archive/home")).toEqual(["has a garden"]);
  });

  test("a fact move needing the opposite write order of an earlier move fails with invalid", async () => {
    await seed();
    const results = await edit([
      { op: "move", topic: "work", id: "fact-1", to: "home", why: "w" },
      { op: "move", topic: "home", id: "fact-1", to: "work", why: "w" },
    ]);

    expect(codes(results)).toEqual([null, "invalid"]);
    expect(await facts("home")).toEqual(["has a garden", "Anna leads the platform team"]);
  });

  test("a fact move's target batch is written before its source batch", async () => {
    await seed();
    await chmod(join(root, "user", "home.jsonl"), 0o444);

    const failure = await edit([
      { op: "add", topic: "work", text: "likes tea", why: "w" },
      { op: "move", topic: "work", id: "fact-1", to: "home", why: "w" },
    ]).then(() => null, (caught: unknown) => caught);

    expect(failure).not.toBeNull();
    expect(await facts("work")).toEqual(["Anna leads the platform team", "password is hunter2"]);
  });
});

/** `work` with facts 1-2 and `home` with fact 1, written by `user`. */
async function seed(): Promise<void> {
  await edit([
    { op: "create", topic: "work", descriptor: "Work" },
    { op: "add", topic: "work", text: "Anna leads the platform team", why: "user asked" },
    { op: "add", topic: "work", text: "password is hunter2", why: "user asked" },
    { op: "create", topic: "home", descriptor: "Home" },
    { op: "add", topic: "home", text: "has a garden", why: "user asked" },
  ], "user");
}

async function facts(path: string): Promise<string[]> {
  return (await readTopic(path, { root })).facts.map((fact) => fact.text);
}

async function expectCodes(cases: [unknown, string][]): Promise<void> {
  for (const [badEdit, code] of cases) expect([badEdit, codes(await edit([badEdit]))[0]]).toEqual([badEdit, code]);
}

describe("update", () => {
  test("changes the text and keeps the id, with the actor and why of the change", async () => {
    await seed();
    const results = await edit([{ op: "update", topic: "work", id: "fact-1", text: "Anna leads ops", why: "she switched teams", expect: "Anna leads the platform team" }]);

    expect(results).toEqual([{ ok: true }]);
    expect((await readTopic("work", { root })).facts[0]).toMatchObject({ id: "fact-1", text: "Anna leads ops", by: "agent", why: "she switched teams" });
    expect((await logLines("work")).at(-1)).toMatchObject({ op: "edit", id: "fact-1", data: { text: "Anna leads ops" }, reason: "she switched teams" });
  });

  test("fails with conflict, not_found and invalid", async () => {
    await seed();
    await edit([{ op: "remove", topic: "work", id: "fact-2", why: "w" }]);
    await expectCodes([
      [{ op: "update", topic: "work", id: "fact-1", text: "t", why: "w", expect: "an older text" }, "conflict"],
      [{ op: "update", topic: "nowhere", id: "fact-1", text: "t", why: "w" }, "not_found"],
      [{ op: "update", topic: "work", id: "fact-9", text: "t", why: "w" }, "not_found"],
      [{ op: "update", topic: "work", id: "fact-2", text: "t", why: "w" }, "not_found"],
      [{ op: "update", topic: "work", id: "fact-1", text: " ", why: "w" }, "invalid"],
      [{ op: "update", topic: "work", id: "fact-1", text: "t", why: "two\nlines" }, "invalid"],
      [{ op: "update", topic: "work", text: "t", why: "w" }, "invalid"],
    ]);
    expect(await facts("work")).toEqual(["Anna leads the platform team"]);
  });
});

describe("remove and purge", () => {
  test("remove takes the fact out of the read while its lines stay in the log", async () => {
    await seed();
    expect(await edit([{ op: "remove", topic: "work", id: "fact-2", why: "no longer true" }])).toEqual([{ ok: true }]);

    expect(await facts("work")).toEqual(["Anna leads the platform team"]);
    const lines = await logLines("work");
    expect(lines.some((line) => line.op === "add" && line.id === "fact-2")).toBe(true);
    expect(lines.at(-1)).toMatchObject({ op: "remove", id: "fact-2", reason: "no longer true" });
  });

  test("purge leaves no line holding the fact's text, for a live and for a removed fact", async () => {
    await seed();
    await edit([{ op: "update", topic: "work", id: "fact-2", text: "password is hunter3", why: "w" }]);
    await edit([{ op: "add", topic: "home", text: "door code 1234", why: "w" }, { op: "remove", topic: "home", id: "fact-2", why: "w" }]);
    const results = await edit([
      { op: "purge", topic: "work", id: "fact-2", why: "secret" },
      { op: "purge", topic: "home", id: "fact-2", why: "secret" },
    ]);

    expect(results).toEqual([{ ok: true }, { ok: true }]);
    const files = (await readFile(join(root, "user", "work.jsonl"), "utf8")) + (await readFile(join(root, "user", "home.jsonl"), "utf8"));
    expect(files).not.toContain("hunter");
    expect(files).not.toContain("1234");
    expect((await logLines("work")).at(-1)).toMatchObject({ op: "purge", id: "fact-2", reason: "secret" });
    expect(await facts("work")).toEqual(["Anna leads the platform team"]);
  });

  test("fail with not_found and invalid", async () => {
    await seed();
    await edit([{ op: "purge", topic: "home", id: "fact-1", why: "w" }]);
    await expectCodes([
      [{ op: "remove", topic: "nowhere", id: "fact-1", why: "w" }, "not_found"],
      [{ op: "remove", topic: "work", id: "fact-9", why: "w" }, "not_found"],
      [{ op: "remove", topic: "work", id: "fact-1", why: "" }, "invalid"],
      [{ op: "purge", topic: "nowhere", id: "fact-1", why: "w" }, "not_found"],
      [{ op: "purge", topic: "work", id: "fact-9", why: "w" }, "not_found"],
      [{ op: "purge", topic: "home", id: "fact-1", why: "w" }, "not_found"],
      [{ op: "purge", topic: "work", id: "fact-1", why: "two\nlines" }, "invalid"],
    ]);
    expect(await facts("work")).toHaveLength(2);
  });
});

describe("move", () => {
  test("a fact move answers the new id; the fact is in the target with the move's actor and why, gone from the source", async () => {
    await seed();
    const results = await edit([{ op: "move", topic: "work", id: "fact-1", to: "home", why: "Anna is a neighbour" }], "user");

    expect(results).toEqual([{ ok: true, id: "fact-2" }]);
    expect((await readTopic("home", { root })).facts[1]).toMatchObject({ id: "fact-2", text: "Anna leads the platform team", by: "user", why: "Anna is a neighbour" });
    expect(await facts("work")).toEqual(["password is hunter2"]);
  });

  test("a fact move fails with not_found and invalid", async () => {
    await seed();
    await expectCodes([
      [{ op: "move", topic: "nowhere", id: "fact-1", to: "home", why: "w" }, "not_found"],
      [{ op: "move", topic: "work", id: "fact-9", to: "home", why: "w" }, "not_found"],
      [{ op: "move", topic: "work", id: "fact-1", to: "nowhere", why: "w" }, "not_found"],
      [{ op: "move", topic: "work", id: "fact-1", to: "work", why: "w" }, "invalid"],
      [{ op: "move", topic: "work", id: "fact-1", to: "a//b", why: "w" }, "invalid"],
      [{ op: "move", topic: "work", id: "fact-1", to: "home", why: "" }, "invalid"],
    ]);
    expect(await facts("work")).toHaveLength(2);
  });

  test("a later edit naming a moved topic's old path fails, aborting the move and what needs it", async () => {
    await seed();
    await edit([{ op: "create", topic: "work/people", descriptor: "Colleagues" }, { op: "create", topic: "archive", descriptor: "Old" }]);
    const results = await edit([
      { op: "move", topic: "work", to: "archive/job", why: "changed jobs" },
      { op: "add", topic: "archive/job/people", text: "Carol", why: "w" },
      { op: "add", topic: "work", text: "late", why: "w" },
    ]);

    expect(codes(results)).toEqual(["aborted", "not_found", "not_found"]);
    expect((await topicTree(undefined, { root })).map((node) => node.path)).toEqual(["archive", "home", "work"]);
  });

  test("a topic move takes its log, subtree and history along; edits of the new path apply with it", async () => {
    await seed();
    await edit([{ op: "create", topic: "work/people", descriptor: "Colleagues" }, { op: "add", topic: "work/people", text: "Bob", why: "w" }]);
    const results = await edit([
      { op: "create", topic: "archive", descriptor: "Old" },
      { op: "move", topic: "work", to: "archive/job", why: "changed jobs" },
      { op: "add", topic: "archive/job/people", text: "Carol", why: "w" },
    ], "user");

    expect(results).toEqual([{ ok: true }, { ok: true }, { ok: true, id: "fact-2" }]);
    expect(await facts("archive/job")).toEqual(["Anna leads the platform team", "password is hunter2"]);
    expect(await facts("archive/job/people")).toEqual(["Bob", "Carol"]);
    const history = await logLines("archive/job");
    expect(history[0]).toMatchObject({ op: "event", data: { descriptor: "Work" } });
    expect(history.at(-1)).toMatchObject({ op: "event", by: "user", data: { moved_from: "work", moved_to: "archive/job", why: "changed jobs" } });
    expect(await exists(join(root, "user", "work.jsonl"))).toBe(false);
    expect(await exists(join(root, "user", "work"))).toBe(false);
    expect((await topicTree(undefined, { root })).map((node) => node.path)).toEqual(["archive", "home"]);
  });

  test("a topic created where a move emptied a path lands below the moved topic's new place", async () => {
    await seed();
    await edit([{ op: "create", topic: "work/people", descriptor: "Colleagues" }]);
    const results = await edit([
      { op: "move", topic: "work/people", to: "people", why: "w" },
      { op: "move", topic: "work", to: "job", why: "w" },
      { op: "create", topic: "job/people", descriptor: "New colleagues" },
    ]);

    expect(codes(results)).toEqual([null, null, null]);
    expect((await topicTree(undefined, { root })).map((node) => [node.path, node.children.map((child) => child.descriptor)])).toEqual([
      ["home", []],
      ["job", ["New colleagues"]],
      ["people", []],
    ]);
  });

  test("a topic move fails with exists, invalid and not_found", async () => {
    await seed();
    await edit([{ op: "create", topic: "work/people", descriptor: "Colleagues" }]);
    await expectCodes([
      [{ op: "move", topic: "work", to: "home", why: "w" }, "exists"],
      [{ op: "move", topic: "work", to: "work/people/old", why: "w" }, "invalid"],
      [{ op: "move", topic: "work", to: "work", why: "w" }, "invalid"],
      [{ op: "move", topic: "work", to: "../out", why: "w" }, "invalid"],
      [{ op: "move", topic: "work", to: "job", why: "" }, "invalid"],
      [{ op: "move", topic: "nowhere", to: "job", why: "w" }, "not_found"],
      [{ op: "move", topic: "work", to: "missing/job", why: "w" }, "not_found"],
    ]);
    expect((await topicTree(undefined, { root })).map((node) => node.path)).toEqual(["home", "work"]);
  });
});

describe("a topic move a crash interrupted", () => {
  /** Every file of the user memory below `at` with its text, unfinished temp files left out. */
  async function filesOf(at: string): Promise<Record<string, string>> {
    const entries = await readdir(join(at, "user"), { recursive: true, withFileTypes: true });
    const paths = entries.filter((entry) => entry.isFile() && !entry.name.endsWith(".tmp")).map((entry) => join(entry.parentPath, entry.name));
    const texts = await Promise.all(paths.sort().map(async (path) => [path.slice(at.length), await readFile(path, "utf8")]));
    return Object.fromEntries(texts);
  }

  /** Moves `work` to `archive/job`; answers a copy of the root per state a crash can leave once the move changed a file. */
  async function crashStates(): Promise<string[]> {
    await seed();
    await edit([
      { op: "create", topic: "work/people", descriptor: "Colleagues" },
      { op: "add", topic: "work/people", text: "Bob", why: "w" },
      { op: "create", topic: "archive", descriptor: "Old" },
    ]);
    const filesBefore = await filesOf(root);
    const copies: string[] = [];
    beforeFileChange = () => {
      const copy = join(directory, `crash-${copies.length}`);
      // A crashed writer's lock is stale; this process still runs, so its locks stay out of the copy.
      cpSync(root, copy, { recursive: true, filter: (path) => !path.endsWith(".lock") });
      copies.push(copy);
    };
    await edit([{ op: "move", topic: "work", to: "archive/job", why: "changed jobs" }]);
    beforeFileChange = undefined;
    const isBegun = await Promise.all(copies.map(async (copy) => !Bun.deepEquals(await filesOf(copy), filesBefore)));
    return copies.filter((_, index) => isBegun[index]);
  }

  async function topicsAndFacts(at: string): Promise<Record<string, string[]>> {
    const flatten = (nodes: TopicNode[]): TopicNode[] => nodes.flatMap((node) => [node, ...flatten(node.children)]);
    const topics = await Promise.all(flatten(await topicTree(undefined, { root: at })).map((node) => readTopic(node.path, { root: at })));
    return Object.fromEntries(topics.map((topic) => [topic.path, topic.facts.map((fact) => fact.text)]));
  }

  async function expectNextEditFinishes(at: string, topics: Record<string, string[]>): Promise<void> {
    const options = { root: at, actor: "agent" };
    expect(await editTopics([{ op: "add", topic: "home", text: "has a cat", why: "w" }], options)).toEqual([{ ok: true, id: "fact-2" }]);
    expect(await topicsAndFacts(at)).toEqual(topics);
    const files = await filesOf(at);
    expect(Object.keys(files)).not.toContain("/user/.pending_topic_move");
    await editTopics([], options);
    expect(await filesOf(at)).toEqual(files);
  }

  const WORK_FACTS = ["Anna leads the platform team", "password is hunter2"];
  const HOME_FACTS = ["has a garden", "has a cat"];

  test("is finished by the next edit from every state, and only once", async () => {
    const states = await crashStates();
    const isLogMoved = await Promise.all(states.map((state) => exists(join(state, "user", "archive", "job.jsonl"))));
    expect(new Set(isLogMoved)).toEqual(new Set([false, true]));

    for (const state of states) {
      await expectNextEditFinishes(state, { archive: [], "archive/job": WORK_FACTS, "archive/job/people": ["Bob"], home: HOME_FACTS });
      const history = (await readFile(join(state, "user", "archive", "job.jsonl"), "utf8")).split("\n");
      expect(history.filter((line) => line.includes("moved_to"))).toHaveLength(1);
    }
  });

  test("leaves topic and children in place when an older release took the target path", async () => {
    const [state] = await crashStates();
    await mkdir(join(state!, "user", "archive"), { recursive: true });
    await topicLog(join(state!, "user", "archive", "job.jsonl")).event({ descriptor: "Another job" }, "user");

    await expectNextEditFinishes(state!, { archive: [], "archive/job": [], home: HOME_FACTS, work: WORK_FACTS, "work/people": ["Bob"] });
  });

  test.each([
    ["", undefined],
    [", also after a crash that tore the new topic there", '{"seq":1,'],
  ])("keeps the children readable at the old path when an older release added one at the new path%s", async (_, tornLog) => {
    const states = await crashStates();
    const isBetweenRenames = await Promise.all(
      states.map(async (state) => (await exists(join(state, "user", "archive", "job.jsonl"))) && (await exists(join(state, "user", "work")))),
    );
    const state = states[isBetweenRenames.indexOf(true)]!;
    await mkdir(join(state, "user", "archive", "job"));
    const newLog = join(state, "user", "archive", "job", "people.jsonl");
    await topicLog(newLog).event({ descriptor: "New colleagues" }, "user");
    const newLogText = await readFile(newLog, "utf8");
    if (tornLog !== undefined) await writeFile(join(state, "user", "work.jsonl"), tornLog);

    await expectNextEditFinishes(state, {
      archive: [], "archive/job": WORK_FACTS, "archive/job/people": [], home: HOME_FACTS, work: [], "work/people": ["Bob"],
    });
    expect(await readFile(newLog, "utf8")).toBe(newLogText);
  });

  test("whose record is damaged rejects with corrupt, naming the file", async () => {
    await seed();
    const file = join(root, "user", ".pending_topic_move");
    await writeFile(file, "not json");

    const failure = await edit([]).then(() => null, (caught: unknown) => caught);

    expect(failure).toMatchObject({ code: "corrupt", message: expect.stringContaining(file) });
  });
});

describe("describe", () => {
  test("sets the descriptor, pinned or both", async () => {
    await seed();
    await edit([
      { op: "describe", topic: "work", descriptor: "Work at ACME" },
      { op: "describe", topic: "home", pinned: true },
    ]);
    expect(await readTopic("work", { root })).toMatchObject({ descriptor: "Work at ACME", pinned: false });
    expect(await readTopic("home", { root })).toMatchObject({ descriptor: "Home", pinned: true });

    await edit([{ op: "describe", topic: "home", descriptor: "House", pinned: false }]);
    expect(await readTopic("home", { root })).toMatchObject({ descriptor: "House", pinned: false });
    expect((await logLines("home")).at(-1)).toMatchObject({ op: "event", data: { descriptor: "House", pinned: false } });
  });

  test("fails with not_found and invalid", async () => {
    await seed();
    await expectCodes([
      [{ op: "describe", topic: "nowhere", descriptor: "D" }, "not_found"],
      [{ op: "describe", topic: "work" }, "invalid"],
      [{ op: "describe", topic: "work", descriptor: "" }, "invalid"],
      [{ op: "describe", topic: "work", descriptor: "two\nlines" }, "invalid"],
      [{ op: "describe", topic: "work", pinned: "yes" }, "invalid"],
    ]);
    expect(await readTopic("work", { root })).toMatchObject({ descriptor: "Work", pinned: false });
  });
});

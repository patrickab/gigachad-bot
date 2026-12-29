import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { appendFile, mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readTopic, topicLog, topicTree, type TopicNode } from "./topics.ts";

let directory: string;
let root: string;
beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "user-memory-topics-test-"));
  root = join(directory, "root");
});
afterEach(async () => {
  await rm(directory, { recursive: true, force: true });
});

/** The topic's log, its folder created. */
async function logOf(path: string) {
  const segments = path.split("/");
  const folder = join(root, "user", ...segments.slice(0, -1));
  await mkdir(folder, { recursive: true });
  return topicLog(join(folder, `${segments.at(-1)}.jsonl`));
}

async function writeTopic(path: string, descriptor: string, pinned?: boolean): Promise<void> {
  await (await logOf(path)).event(pinned === undefined ? { descriptor } : { descriptor, pinned }, "user");
}

/** What a rejection with a `UserMemoryError` of `code` matches; the store's errors share some codes. */
const userMemoryError = (code: string) => ({ name: "UserMemoryError", code });

const leaf = (path: string, descriptor: string, factCount = 0, pinned = false): TopicNode => ({ path, descriptor, factCount, pinned, children: [] });

describe("topicTree", () => {
  test("a missing store is an empty tree", async () => {
    expect(await topicTree(undefined, { root })).toEqual([]);
  });

  test("nested topics of any depth come back sorted, with descriptor, fact count and pinned", async () => {
    await writeTopic("work", "Work at ACME");
    await writeTopic("work/people", "Colleagues", true);
    await writeTopic("work/people/anna", "Anna, platform lead");
    await (await logOf("work/people/anna")).add({ text: "Leads the platform team" }, "agent", "user asked");
    await writeTopic("Zoo", "Capital first");
    await writeTopic("inbox", "Facts without a topic yet");
    await writeTopic("work/a", "First");

    const anna = leaf("work/people/anna", "Anna, platform lead", 1);
    const people = { ...leaf("work/people", "Colleagues", 0, true), children: [anna] };
    const work = { ...leaf("work", "Work at ACME"), children: [leaf("work/a", "First"), people] };
    expect(await topicTree(undefined, { root })).toEqual([leaf("Zoo", "Capital first"), leaf("inbox", "Facts without a topic yet"), work]);
    expect(await topicTree("work/people", { root })).toEqual([anna]);
  });

  test("files that are no topics are ignored", async () => {
    await writeTopic("work", "Work");
    await mkdir(join(root, "user", "loose"), { recursive: true });
    await writeTopic("loose/orphan", "In a folder without a topic");
    await writeFile(join(root, "user", "old.json"), JSON.stringify({ description: "old", facts: [] }));
    await (await logOf("nodescriptor")).add({ text: "a fact without a topic" }, "user");
    await writeTopic("nodescriptor/child", "Below a log without a descriptor");

    expect(await topicTree(undefined, { root })).toEqual([leaf("work", "Work")]);
  });

  test("an unknown path rejects with not_found, a bad path with invalid, a corrupt log with corrupt", async () => {
    await writeTopic("work", "Work");
    await expect(topicTree("missing", { root })).rejects.toMatchObject(userMemoryError("not_found"));
    await expect(topicTree("a//b", { root })).rejects.toMatchObject(userMemoryError("invalid"));
    await appendFile(join(root, "user", "work.jsonl"), `{"seq":2}\n`);
    await expect(topicTree(undefined, { root })).rejects.toMatchObject(userMemoryError("corrupt"));
  });
});

describe("readTopic", () => {
  test("the reduction gives the live facts in add order, the last change of each and the latest descriptor and pinned", async () => {
    const log = await logOf("work");
    await log.event({ descriptor: "Work" }, "user");
    const first = await log.add({ text: "first" }, "agent", "first why");
    await log.add({ text: "second" }, "agent", "second why");
    await log.add({ text: "secret" }, "agent", "third why");
    const edited = await log.edit(first.id, { text: "first,\nedited" }, "user", first.seq, "corrected");
    await log.remove("fact-2", "user", "false");
    await log.purge("fact-3", "user", "secret");
    const fourth = await log.add({ text: "fourth" }, "agent");
    await log.event({ descriptor: "Work at ACME", pinned: true }, "user");
    await log.event({ moved_from: "job", moved_to: "work", why: "renamed" }, "user");
    await log.event({ descriptor: "ignored", other: 1 }, "user");

    expect(await readTopic("work", { root })).toEqual({
      path: "work",
      descriptor: "Work at ACME",
      pinned: true,
      facts: [
        { id: "fact-1", text: "first,\nedited", at: edited.at, by: "user", why: "corrected" },
        { id: "fact-4", text: "fourth", at: fourth.at, by: "agent", why: "" },
      ],
    });
  });

  test("an unknown topic rejects with not_found, a bad path with invalid, a line that is no action with corrupt", async () => {
    await writeTopic("work", "Work");
    await expect(readTopic("missing", { root })).rejects.toMatchObject(userMemoryError("not_found"));
    await expect(readTopic("work/missing", { root })).rejects.toMatchObject(userMemoryError("not_found"));
    for (const badPath of ["", "/work", "a//b", "../x", ".hidden", "a.lock"]) {
      await expect(readTopic(badPath, { root })).rejects.toMatchObject(userMemoryError("invalid"));
    }
    await appendFile(join(root, "user", "work.jsonl"), `not json\n`);
    await expect(readTopic("work", { root })).rejects.toMatchObject(userMemoryError("corrupt"));
  });
});

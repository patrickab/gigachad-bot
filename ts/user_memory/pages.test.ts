/**
 * Tests of the user_memory markdown pages (pages.ts) on a temp root with nested topics: page keys and content, links
 * that resolve, subtree rendering, and that a sync writes only changed pages and removes orphaned ones.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtemp, rename, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, posix } from "node:path";
import { editTopics } from "./edit.ts";
import { renderTopicPages, syncTopicPages } from "./pages.ts";
import { topicLog, UserMemoryError, type EditResult, type TopicEdit } from "./topics.ts";

let directory: string;
let root: string;
beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "user-memory-pages-test-"));
  root = join(directory, "root");
  await edit([
    { op: "create", topic: "home", descriptor: "Home and family" },
    { op: "create", topic: "work", descriptor: "Work at ACME" },
    { op: "create", topic: "work/people", descriptor: "Colleagues" },
    { op: "add", topic: "work/people", text: "The team meets on Mondays", why: "plan the week" },
    { op: "create", topic: "work/people/anna", descriptor: "Anna, platform lead" },
    { op: "add", topic: "work/people/anna", text: "Prefers written proposals\nbefore a meeting", why: "user asked" },
  ]);
});
afterEach(async () => {
  await rm(directory, { recursive: true, force: true });
});

async function edit(edits: TopicEdit[]): Promise<EditResult[]> {
  const results = await editTopics(edits, { root, actor: "agent-7" });
  expect(results.every((result) => result.ok)).toBe(true);
  return results;
}

/** The topic's log file under the user store (contract user-memory-storage). */
function logFile(topicPath: string): string {
  return join(root, "user", `${topicPath}.jsonl`);
}

/** The page keys every markdown link of `pages` points to, resolved against the linking page's folder. */
function linkTargets(pages: Map<string, string>): Map<string, string[]> {
  const targets = new Map<string, string[]>();
  for (const [key, page] of pages) {
    const links = [...page.matchAll(/\]\(([^)]+)\)/g)].map((match) => posix.join(posix.dirname(key), match[1] as string));
    targets.set(key, links);
  }
  return targets;
}

describe("renderTopicPages", () => {
  test("renders one page per topic with its path, descriptor, facts and linked subtopics", async () => {
    const pages = await renderTopicPages(undefined, { root });

    expect([...pages.keys()].sort()).toEqual(["home.md", "work.md", "work/people.md", "work/people/anna.md"]);
    const anna = pages.get("work/people/anna.md") as string;
    for (const expected of ["work/people/anna", "Anna, platform lead", "Prefers written proposals\nbefore a meeting", "Changed by agent-7", "user asked"]) {
      expect(anna).toContain(expected);
    }
    const people = pages.get("work/people.md") as string;
    for (const expected of ["work/people", "Colleagues", "The team meets on Mondays", "plan the week", "Anna, platform lead"]) {
      expect(people).toContain(expected);
    }
    const targets = linkTargets(pages);
    expect(targets.get("work.md")).toEqual(["work/people.md", "work/people/anna.md"]);
    expect(targets.get("work/people.md")).toEqual(["work/people/anna.md"]);
    expect(targets.get("work/people/anna.md")).toEqual([]);
  });

  test("under a path renders that topic and the topics below it only, as the whole tree does", async () => {
    const whole = await renderTopicPages(undefined, { root });
    const people = await renderTopicPages("work/people", { root });

    expect([...people.keys()].sort()).toEqual(["work/people.md", "work/people/anna.md"]);
    for (const [key, page] of people) expect(page).toBe(whole.get(key) as string);
  });

  test("rejects an unknown path with not_found", async () => {
    const error = await renderTopicPages("work/nobody", { root }).then(() => null, (caught: unknown) => caught);

    expect(error).toBeInstanceOf(UserMemoryError);
    expect((error as UserMemoryError).code).toBe("not_found");
  });
});

describe("syncTopicPages", () => {
  test("writes nothing for an unchanged store, then only the changed pages, removing the orphaned one", async () => {
    const pagesDir = join(directory, "pages");
    const first = await syncTopicPages(pagesDir, { root });
    const second = await syncTopicPages(pagesDir, { root });

    expect(first.written).toEqual(["home.md", "work.md", "work/people.md", "work/people/anna.md"]);
    expect(second.written).toEqual([]);
    expect(second.removed).toEqual([]);

    // Changed through the log, as the storage contract lays it out: the plugin's update and move are another task's.
    const annaLog = topicLog(logFile("work/people/anna"));
    await annaLog.edit("fact-1", { text: "Prefers short written proposals" }, "user", (await annaLog.since(0)).at(-1)?.seq ?? 0, "user corrected");
    const afterUpdate = await syncTopicPages(pagesDir, { root });
    expect(afterUpdate.written).toEqual(["work/people/anna.md"]);
    expect(afterUpdate.removed).toEqual([]);

    await rename(logFile("home"), logFile("work/home"));
    const afterMove = await syncTopicPages(pagesDir, { root });
    expect(afterMove.written).toEqual(["work.md", "work/home.md"]);
    expect(afterMove.removed).toEqual(["home.md"]);
  });
});

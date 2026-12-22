import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { editTopics } from "./edit.ts";
import { USER_MEMORY_RULES, userMemoryPromptBlock } from "./prompt.ts";
import type { TopicEdit } from "./topics.ts";

let directory: string;
let root: string;
beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "user-memory-prompt-test-"));
  root = join(directory, "root");
});
afterEach(async () => {
  await rm(directory, { recursive: true, force: true });
});

async function edit(...edits: TopicEdit[]): Promise<void> {
  const results = await editTopics(edits, { root, actor: "user" });
  expect(results.every((result) => result.ok)).toBe(true);
}

describe("USER_MEMORY_RULES", () => {
  test("is the rules text alone", () => {
    expect(USER_MEMORY_RULES).toStartWith("# Memory");
    expect(USER_MEMORY_RULES).toEndWith("its history stays.");
    expect(USER_MEMORY_RULES).not.toContain("<!--");
  });
});

describe("userMemoryPromptBlock", () => {
  test("the rules, the pinned topics in full and every topic in the tree", async () => {
    await edit(
      { op: "create", topic: "work", descriptor: "Work at ACME" },
      { op: "create", topic: "work/people", descriptor: "Colleagues", pinned: true },
      { op: "add", topic: "work/people", text: "Anna leads the platform team", why: "user asked" },
      { op: "add", topic: "work", text: "Ships on Fridays", why: "user asked" },
    );

    const block = await userMemoryPromptBlock({ root });

    expect(block).toBe(
      [
        USER_MEMORY_RULES,
        "",
        "## Pinned topics",
        "- work/people — Colleagues (1, pinned)",
        "  - fact-1 — Anna leads the platform team",
        "",
        "## Topic tree",
        "- work — Work at ACME (1)",
        "  - people — Colleagues (1, pinned)",
        "",
      ].join("\n"),
    );
    expect(block).not.toContain("Ships on Fridays");
  });

  test("leaves the pinned section out when nothing is pinned", async () => {
    await edit({ op: "create", topic: "work", descriptor: "Work at ACME" });

    const block = await userMemoryPromptBlock({ root });

    expect(block).toBe(`${USER_MEMORY_RULES}\n\n## Topic tree\n- work — Work at ACME (0)\n`);
  });

  test("states an empty tree", async () => {
    expect(await userMemoryPromptBlock({ root })).toBe(`${USER_MEMORY_RULES}\n\n## Topic tree\nno topics\n`);
  });
});
